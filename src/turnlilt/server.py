"""TurnLilt v1. Local HTTP for clips and WAV, WebSocket for live audio."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
from dataclasses import asdict
from urllib.parse import urlsplit

from aiohttp import web

from .api import MAX_BYTES, LocalVoice, VoiceBackend, check_clip
from .stream import Connection


def check_origin(origin: str) -> str:
    """Allow one literal loopback browser origin. No wildcard or host suffixes."""
    url = urlsplit(origin)
    if not (
        url.scheme in {"http", "https"}
        and url.hostname in {"127.0.0.1", "localhost", "::1"}
        and url.port
        and origin == f"{url.scheme}://{url.netloc}"
        and "@" not in url.netloc
    ):
        raise ValueError("Expected a loopback origin with explicit port and no path")
    return origin


def error(code: str, status: int):
    return web.json_response({"error": code}, status=status)


def create_app(
    token: str,
    *,
    origin: str | None = None,
    backend: VoiceBackend | None = None,
    stream_factory=Connection,
    airi: bool = False,
) -> web.Application:
    """Use only with a listener bound to 127.0.0.1. No request or transcript logs."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("Expected a random local token of 32 to 128 URL-safe characters")
    if type(airi) is not bool:
        raise ValueError("Expected a boolean AIRI mode")
    # Packaged Electron renderers may serialize their file origin as "null".
    # Only a separately enabled AIRI listener can opt into that origin.
    if origin is not None and not (airi and origin == "null"):
        check_origin(origin)
    # AIRI may submit a new utterance while the previous response is rendering.
    # Each local instance lazily loads only the model for its own direction.
    separate_speech = airi and backend is None
    backend = backend if backend is not None else LocalVoice()
    speech_backend = LocalVoice() if separate_speech else backend
    busy = asyncio.Lock()
    speech_busy = asyncio.Lock() if separate_speech else busy
    sockets = set()

    def allowed(value):
        return isinstance(value, str) and value.isascii() and secrets.compare_digest(value, token)

    @web.middleware
    async def guard(request, handler):
        sock = request.transport.get_extra_info("sockname")
        if request.host != f"127.0.0.1:{sock[1]}" or request.query_string:
            return error("invalid_target", 403)
        caller = request.headers.get("Origin")
        if caller is not None and caller != origin:
            return error("origin_denied", 403)
        if request.method == "OPTIONS":
            if not caller:
                return error("origin_required", 403)
            return web.Response(status=204, headers={
                "Access-Control-Allow-Methods": "POST, GET",
                "Access-Control-Allow-Headers": (
                    "Authorization, Content-Type, X-TurnLilt-Consent, X-TurnLilt-Review"
                ),
            })
        # Browser WebSockets cannot set an Authorization header. The AIRI
        # stream authenticates with its first JSON frame instead, while all
        # HTTP audio routes keep the normal Bearer-header check.
        ws_frame_auth = (
            airi and request.path == "/v1/stream"
            and request.headers.get("Upgrade", "").lower() == "websocket"
        )
        if not ws_frame_auth and (airi or request.path != "/v1/stream"):
            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not allowed(auth[7:]):
                return error("unauthorized", 401)
        if "Content-Encoding" in request.headers:
            return error("unsupported_encoding", 415)
        try:
            return await handler(request)
        except web.HTTPRequestEntityTooLarge:
            return error("clip_too_large", 413)
        except web.HTTPException:
            raise
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception:
            return error("backend_unavailable", 503)

    async def headers(request, response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if origin and request.headers.get("Origin") == origin:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"

    async def health(request):
        return web.json_response({"api": 1, "busy": busy.locked() or speech_busy.locked()})

    async def transcribe(request):
        if request.headers.get("X-TurnLilt-Consent") != "1":
            return error("consent_required", 403)
        if request.content_type != "application/octet-stream":
            return error("pcm_required", 415)
        policy = request.headers.get("X-TurnLilt-Review", "off")
        try:
            pcm = await asyncio.wait_for(request.read(), 10)
        except TimeoutError:
            return error("request_timeout", 408)
        if len(pcm) > MAX_BYTES:
            return error("clip_too_large", 413)
        try:
            check_clip(pcm, True, policy)
        except ValueError:
            return error("invalid_clip_or_policy", 400)
        if busy.locked():
            return error("busy", 409)
        async with busy:
            transcript = await backend.transcribe(pcm, consent=True, review=policy)
        return web.json_response(asdict(transcript))

    async def speech(request):
        if request.content_type != "application/json":
            return error("json_required", 415)
        try:
            data = json.loads(await asyncio.wait_for(request.read(), 10))
        except TimeoutError:
            return error("request_timeout", 408)
        except (ValueError, RecursionError):
            return error("invalid_json", 400)
        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str) or not any(c.isalnum() for c in text) or len(text) > 180:
            return error("invalid_text", 400)
        if busy.locked():
            return error("busy", 409)
        async with busy:
            wav = await backend.synthesize(text)
        return web.Response(body=wav, content_type="audio/wav")

    async def stream(request):
        ws = web.WebSocketResponse(compress=False, max_msg_size=8192, heartbeat=15)
        await ws.prepare(request)
        try:
            auth = await asyncio.wait_for(ws.receive_json(), 5)
        except (ValueError, TypeError, TimeoutError, RecursionError):
            auth = None
        if not isinstance(auth, dict) or auth.get("op") != "auth" or not allowed(auth.get("token")):
            await ws.close(code=1008)
            return ws
        if busy.locked():
            await ws.close(code=1013)
            return ws
        async with busy:
            sockets.add(ws)
            try:
                if isinstance(backend, LocalVoice):
                    await backend.release()
                connection = stream_factory(ws)
                try:
                    await connection.run()
                finally:
                    await connection.shutdown()
            except Exception:
                await ws.close(code=1011)
            finally:
                sockets.discard(ws)
        return ws

    async def shutdown(app):
        for ws in tuple(sockets):
            await ws.close(code=1001)

    async def cleanup(app):
        try:
            await backend.close()
        finally:
            if separate_speech:
                await speech_backend.close()

    app = web.Application(
        middlewares=[guard], client_max_size=MAX_BYTES + 1,
        handler_args={"auto_decompress": False},
    )
    app.on_response_prepare.append(headers)
    app.on_shutdown.append(shutdown)
    app.on_cleanup.append(cleanup)
    app.router.add_get("/v1/health", health)
    if airi:
        from .airi import register

        register(app, backend, busy, speech_backend, speech_busy)
        app.router.add_get("/v1/stream", stream, allow_head=False)
        return app
    app.router.add_post("/v1/transcribe", transcribe)
    app.router.add_post("/v1/speech", speech)
    app.router.add_get("/v1/stream", stream, allow_head=False)
    return app
