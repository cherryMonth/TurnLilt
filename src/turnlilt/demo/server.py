"""Single-use loopback host for the TurnLilt demo assets."""
from __future__ import annotations

import asyncio
import secrets
from pathlib import Path

from aiohttp import WSMsgType, web

from ..stream import Connection

_WEB = Path(__file__).with_name("web")
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/ui.css": ("ui.css", "text/css"),
    "/ui.js": ("ui.js", "text/javascript"),
    "/capture.js": ("capture.js", "text/javascript"),
    "/pcm-tap.js": ("pcm-tap.js", "text/javascript"),
}


class LocalSite:
    def __init__(self, *, connection_factory=Connection):
        self._connection_factory = connection_factory
        self._token = secrets.token_urlsafe(32)
        self._sockets = set()
        self.authenticated = asyncio.Event()
        self.done = asyncio.Event()
        self.app = web.Application(client_max_size=65_536)
        self.app.on_shutdown.append(self._close_sockets)
        for path in _ASSETS:
            self.app.router.add_get(path, self._asset)
        self.app.router.add_get("/voice", self._link, allow_head=False)
        self._runner = web.AppRunner(self.app, access_log=None, shutdown_timeout=3)

    async def serve(self) -> str:
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.host = f"127.0.0.1:{self._runner.addresses[0][1]}"
        self.origin = f"http://{self.host}"
        return f"{self.origin}/#{self._token}"

    async def close(self):
        await self._runner.cleanup()

    async def _close_sockets(self, _app):
        await asyncio.gather(*(ws.close(code=1001) for ws in tuple(self._sockets)))

    async def _asset(self, req):
        if req.host != self.host or req.query_string:
            raise web.HTTPForbidden()
        name, mime = _ASSETS[req.path]
        return web.Response(
            body=(_WEB / name).read_bytes(),
            content_type=mime,
            charset="utf-8",
            headers={
                "Content-Security-Policy": (
                    "default-src 'none'; script-src 'self'; style-src 'self'; "
                    f"worker-src 'self'; media-src blob:; connect-src 'self' ws://{self.host}; "
                    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
                ),
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Permissions-Policy": "camera=(), microphone=(self), geolocation=()",
            },
        )

    async def _authorize(self, ws):
        try:
            message = await ws.receive(timeout=5)
            auth = message.json() if message.type == WSMsgType.TEXT else None
            token = auth.get("token") if isinstance(auth, dict) else None
            if (
                self.authenticated.is_set() or not isinstance(token, str)
                or auth.get("op") != "auth" or not secrets.compare_digest(token, self._token)
            ):
                return False
        except (TimeoutError, ValueError, TypeError, ConnectionError, RecursionError):
            return False
        self.authenticated.set()
        self._token = ""
        return True

    async def _link(self, req):
        if (
            req.host != self.host or req.headers.get("Origin") != self.origin
            or req.query_string or self.authenticated.is_set()
        ):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(compress=False, max_msg_size=65_536, heartbeat=15)
        await ws.prepare(req)
        self._sockets.add(ws)
        try:
            if not await self._authorize(ws):
                await ws.close(code=1008)
                return ws
            try:
                conn = self._connection_factory(ws)
                try:
                    await conn.run()
                finally:
                    await conn.shutdown()
            except Exception:
                if not ws.closed:
                    await ws.send_json({
                        "event": "error",
                        "message": "本地语音处理已停止。请检查 TurnLilt 的安装和模型配置。",
                    })
            finally:
                self.done.set()
            return ws
        finally:
            self._sockets.discard(ws)
