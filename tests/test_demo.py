"""Exercise the browser demo's real HTTP and WebSocket entry without devices."""
from __future__ import annotations

import asyncio
import io
import threading
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import urlsplit

import aiohttp
import pytest

from turnlilt import stream
from turnlilt.demo import main
from turnlilt.demo.server import LocalSite
from turnlilt.stream import Connection


@dataclass(frozen=True)
class Settings:
    policy: str = "auto"
    review: bool = True
    semantic: bool = True
    end_ms: int = 1088
    interruption: str = "natural"


class FakeSession:
    def __init__(self, settings, emit):
        self.settings = settings
        self.emit = emit
        self.closed = False
        self.packets = []
        self.bots = []

    async def start(self):
        pass

    async def bot(self, playing):
        self.bots.append(playing)

    async def push(self, packet):
        self.packets.append(packet)
        await self.emit({"event": "draft", "text": "听写正例", "turn": 1})

    async def close(self):
        self.closed = True


class FakeVoice:
    def __init__(self):
        self.primary = None
        self.sessions = []
        self.closed = False
        self.prepares = []
        self.prepare_gate = threading.Event()
        self.prepare_gate.set()
        self.synthesis_started = threading.Event()
        self.synthesis_gate = threading.Event()
        self.synthesis_gate.set()
        self.syntheses = []

    def prepare(self, *, review=False):
        if not self.prepare_gate.wait(3):
            raise TimeoutError("Test did not release model preparation")
        self.prepares.append(review)
        self.primary = object()

    def session(self, settings, emit, *, authorized=False):
        assert authorized is True
        session = FakeSession(settings, emit)
        self.sessions.append(session)
        return session

    def synthesize(self, text, *, cancel):
        self.syntheses.append((text, cancel))
        self.synthesis_started.set()
        if not self.synthesis_gate.wait(3):
            raise TimeoutError("Test did not release synthesis")
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x00" if text == "Second" else b"\x02\x00")
        return data.getvalue()

    async def close(self):
        self.closed = True


@asynccontextmanager
async def demo(voice):
    connections = []

    def make_connection(ws):
        connections.append(ws)
        return Connection(ws, voice_factory=lambda: voice, settings_factory=Settings)

    site = LocalSite(connection_factory=make_connection)
    url = urlsplit(await site.serve())
    try:
        async with aiohttp.ClientSession(base_url=site.origin) as client:
            yield site, client, url.fragment, connections
    finally:
        voice.prepare_gate.set()
        voice.synthesis_gate.set()
        await site.close()


async def expect(ws, name):
    message = await asyncio.wait_for(ws.receive_json(), 2)
    assert message["event"] == name
    return message


@asynccontextmanager
async def authorized(site, client, token):
    async with client.ws_connect("/voice", origin=site.origin) as ws:
        await ws.send_json({"op": "auth", "token": token})
        await expect(ws, "ready")
        yield ws


def consent(op, **options):
    return {"op": op, "mode": "manual", "consent": True, **options}


def test_loopback_host_origin_and_single_use_authorization():
    async def run():
        voice = FakeVoice()
        async with demo(voice) as (site, client, token, connections):
            async with client.get("/") as page:
                html = await page.text()
                assert page.status == 200
                assert "听澜 TurnLilt" in html
                assert token not in html
                assert page.headers["Cache-Control"] == "no-store"
                assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
            for path in ("/ui.css", "/ui.js", "/capture.js", "/pcm-tap.js"):
                async with client.get(path) as asset:
                    assert asset.status == 200
            async with client.get("/", headers={"Host": "outside.invalid"}) as foreign_host:
                assert foreign_host.status == 403
            async with client.get("/?example=1") as query:
                assert query.status == 403
            with pytest.raises(aiohttp.WSServerHandshakeError) as foreign_origin:
                await client.ws_connect("/voice", origin="https://outside.invalid")
            assert foreign_origin.value.status == 403
            async with client.ws_connect("/voice", origin=site.origin) as denied:
                await denied.send_json({"op": "auth", "token": "wrong"})
                close = await asyncio.wait_for(denied.receive(), 2)
                assert close.data == 1008
                assert not connections and not voice.prepares
            async with client.ws_connect("/voice", origin=site.origin) as opened_early:
                async with authorized(site, client, token):
                    assert len(connections) == 1
                    await opened_early.send_json({"op": "auth", "token": token})
                    close = await asyncio.wait_for(opened_early.receive(), 2)
                    assert close.data == 1008
                    with pytest.raises(aiohttp.WSServerHandshakeError) as duplicate:
                        await client.ws_connect("/voice", origin=site.origin)
                    assert duplicate.value.status == 403
            await asyncio.wait_for(site.done.wait(), 2)
            assert voice.closed

    asyncio.run(run())


def test_preparing_does_not_authorize_pcm_and_can_stop_before_models_load():
    async def run():
        voice = FakeVoice()
        voice.prepare_gate.clear()
        async with demo(voice) as (site, client, token, _):
            async with authorized(site, client, token) as ws:
                await ws.send_json({"op": "start", "mode": "manual", "consent": 1})
                await expect(ws, "error")
                await ws.send_bytes(b"\x00\x00")
                await expect(ws, "error")
                await ws.send_json(consent("prepare"))
                await ws.send_json({"op": "stop"})
                await expect(ws, "stopped")
                assert not voice.prepares and not voice.sessions
                voice.prepare_gate.set()

                await ws.send_json(consent("prepare", policy="always"))
                await expect(ws, "prepared")
                assert voice.prepares == [False, True]
                assert not voice.sessions
                await ws.send_json(consent("start", policy="always"))
                await expect(ws, "listen")
                assert voice.sessions[0].settings == Settings(policy="always")

    asyncio.run(run())


def test_stop_and_restart_discards_old_session_events():
    async def run():
        voice = FakeVoice()
        async with demo(voice) as (site, client, token, _):
            async with authorized(site, client, token) as ws:
                await ws.send_json(consent("start"))
                await expect(ws, "listen")
                first = voice.sessions[0]
                await ws.send_json({"op": "bot", "playing": True})
                await ws.send_bytes(b"\x01\x00")
                await expect(ws, "draft")
                assert first.packets == [b"\x01\x00"]
                assert first.bots == [True]
                await ws.send_bytes(b"\x01")
                await expect(ws, "error")
                assert first.closed

                await ws.send_json(consent("start", policy="off"))
                await expect(ws, "listen")
                await first.emit({"event": "review", "text": "迟到", "turn": 1})
                second = voice.sessions[1]
                assert second.settings == Settings(policy="off", review=False)
                await second.emit({"event": "interrupt", "turn": 1})
                await expect(ws, "interrupt")
                await ws.send_json({"op": "stop"})
                await expect(ws, "stopped")
                assert second.closed

    asyncio.run(run())


def test_listening_stops_at_byte_and_wall_clock_limits(monkeypatch):
    t = 1.0
    monkeypatch.setattr(stream, "time", SimpleNamespace(monotonic=lambda: t))
    assert stream.SESSION_SECONDS == 90
    assert stream.MAX_PCM_BYTES == 90 * 16_000 * 2
    monkeypatch.setattr(stream, "MAX_PCM_BYTES", 2)

    async def run():
        nonlocal t
        voice = FakeVoice()
        async with demo(voice) as (site, client, token, _):
            async with authorized(site, client, token) as ws:
                await ws.send_json(consent("start"))
                await expect(ws, "listen")
                await ws.send_bytes(b"\x00\x00")
                await expect(ws, "draft")
                await ws.send_bytes(b"\x00\x00")
                await expect(ws, "stopped")
                assert voice.sessions[0].closed and len(voice.sessions[0].packets) == 1
                await ws.send_json(consent("start"))
                await expect(ws, "listen")
                t += 90
                await ws.send_bytes(b"\x00\x00")
                await expect(ws, "stopped")
                assert voice.sessions[1].closed and voice.sessions[1].packets == []

    asyncio.run(run())


def test_cancelling_synthesis_drops_previous_wav_and_accepts_new_text():
    async def run():
        voice = FakeVoice()
        voice.synthesis_gate.clear()
        async with demo(voice) as (site, client, token, _):
            async with authorized(site, client, token) as ws:
                await ws.send_json({"op": "tts", "text": " "})
                await expect(ws, "tts-error")
                await ws.send_json({"op": "tts", "text": "First"})
                assert await asyncio.to_thread(voice.synthesis_started.wait, 2)
                await ws.send_json({"op": "cancel"})
                await expect(ws, "cancelled")
                assert voice.syntheses[0][1].is_set()
                await ws.send_json({"op": "tts", "text": "Second"})
                voice.synthesis_gate.set()
                reply = await asyncio.wait_for(ws.receive_bytes(), 2)
                with wave.open(io.BytesIO(reply), "rb") as wav:
                    assert wav.readframes(1) == b"\x01\x00"

    asyncio.run(run())


def test_console_reports_browser_launch_failure_without_printing_token(monkeypatch, capsys):
    def fail_to_open(url, *, new):
        assert url.startswith("http://127.0.0.1:")
        assert "#" in url
        assert new == 1
        return False

    monkeypatch.setattr("turnlilt.demo.webbrowser.open", fail_to_open)
    with pytest.raises(SystemExit, match="could not open the default browser"):
        main()
    assert capsys.readouterr() == ("", "")
