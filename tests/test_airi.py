import asyncio
import io
import secrets
import wave

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from turnlilt.api import MAX_BYTES, Transcript
from turnlilt.server import create_app


class Voice:
    def __init__(self):
        self.calls = []
        self.pending = asyncio.Event()
        self.pending.set()
        self.started = asyncio.Event()
        self.closed = False

    async def transcribe(self, pcm, *, consent, review):
        self.calls.append((pcm, consent, review))
        self.started.set()
        await self.pending.wait()
        return Transcript("往右", .21, "往左", "complete")

    async def synthesize(self, text):
        self.calls.append(text)
        return b"RIFF"

    async def close(self):
        self.closed = True


def recording(data=bytes(32), rate=16000, channels=1):
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setparams((channels, 2, rate, 0, "NONE", "NONE"))
        audio.writeframes(data)
    return out.getvalue()


def form(audio=None, model="turnlilt", fmt="json"):
    fields = FormData()
    fields.add_field("model", model)
    fields.add_field("file", recording() if audio is None else audio,
                     filename="recording.wav", content_type="audio/wav")
    fields.add_field("response_format", fmt)
    return fields


ASR = "/v1/audio/transcriptions"
TTS = "/v1/audio/speech"
WEB = "http://localhost:5173"


def test_airi_isolated_from_the_standard_api():
    async def check():
        token = secrets.token_urlsafe()
        headers = {"Authorization": "Bearer " + token}
        with pytest.raises(ValueError):
            create_app(token, origin="null")
        async with TestClient(TestServer(create_app(token))) as c:
            assert (await c.post(ASR, headers=headers, data=form())).status == 404
            assert (await c.post(TTS, headers=headers, json={})).status == 404
        for allowed, denied in [(WEB, "null"), ("null", WEB), (None, "null")]:
            host = Voice()
            app = create_app(token, airi=True, origin=allowed, backend=host)
            async with TestClient(TestServer(app)) as c:
                assert (await c.get("/v1/models")).status == 401
                assert (await c.post(ASR, data=form())).status == 401
                assert (await c.get("/v1/stream", headers=headers)).status == 400
                assert (await c.post("/v1/transcribe", headers=headers)).status == 404
                assert (await c.options(ASR, headers={"Origin": denied})).status == 403
                if allowed:
                    r = await c.options(ASR, headers={"Origin": allowed})
                    assert r.status == 204 and r.headers["Access-Control-Allow-Origin"] == allowed
                r = await c.get("/v1/models", headers=headers)
                assert {e["id"] for e in (await r.json())["data"]} == {"turnlilt", "turnlilt-tts"}
                assert not host.calls
            assert host.closed

    asyncio.run(check())


def test_airi_wav_and_verbose_fallback():
    async def check():
        token = secrets.token_urlsafe()
        voice = Voice()
        headers = {"Authorization": "Bearer " + token, "Origin": WEB}
        async with TestClient(TestServer(create_app(token, airi=True, backend=voice, origin=WEB))) as c:
            for model, fmt in [("turnlilt", "json"), ("whisper-1", "verbose_json")]:
                data = form(model=model, fmt=fmt)
                if fmt == "verbose_json":
                    data.add_field("timestamp_granularities[]", "segment")
                data.add_field("language", "zh-CN")
                data.add_field("prompt", "ignored")
                r = await c.post(ASR, data=data, headers=headers)
                assert r.status == 200 and await r.json() == {"text": "往右"}
                assert r.headers["Cache-Control"] == "no-store"
                assert r.headers["Access-Control-Allow-Origin"] == WEB
            assert voice.calls == [(bytes(32), True, "off")] * 2

    asyncio.run(check())


def test_airi_audio_validation_before_inference():
    async def check():
        token = secrets.token_urlsafe()
        voice = Voice()
        headers = {"Authorization": "Bearer " + token}
        async with TestClient(TestServer(create_app(token, airi=True, backend=voice))) as c:
            duplicate = form()
            duplicate.add_field("model", "whisper-1")
            cases = [
                (duplicate, 400), (form(recording(b"")), 400), (form(recording()[:-1]), 400),
                (form(recording(rate=48000)), 400), (form(recording(channels=2)), 400),
                (form(b"not a wav"), 400), (form(recording(bytes(MAX_BYTES + 2))), 413),
                (form(bytes(MAX_BYTES + 17000)), 413), (form(model="other"), 400),
                (form(fmt="srt"), 400), (b"bad", 415),
            ]
            for data, status in cases:
                r = await c.post(ASR, headers=headers, data=data)
                assert r.status == status
            for opts in [{"speed": 1.5}, {"response_format": "mp3"}, {"voice": "other"},
                         {"input": "a" * 181}, {"input": ""}, {"model": "unknown"}]:
                body = {"model": "turnlilt-tts", "input": "你好", **opts}
                assert (await c.post(TTS, headers=headers, json=body)).status == 400
            assert not voice.calls
    asyncio.run(check())


def test_airi_pcm_speech_format_is_24khz_mono():
    async def check():
        token = secrets.token_urlsafe()
        voice = Voice()
        voice.synthesize = lambda text: asyncio.sleep(0, result=recording(bytes(32), 48000, 2))
        headers = {"Authorization": "Bearer " + token}
        async with TestClient(TestServer(create_app(token, airi=True, backend=voice))) as c:
            response = await c.post(TTS, headers=headers, json={
                "model": "turnlilt-tts", "input": "你好", "response_format": "pcm",
            })
            assert response.status == 200
            assert response.content_type == "audio/pcm"
            assert response.headers["X-TurnLilt-Sample-Rate"] == "24000"
            assert response.headers["X-TurnLilt-Channels"] == "1"
            assert len(await response.read()) == 8

    asyncio.run(check())


def test_airi_keeps_listening_during_synthesis(monkeypatch):
    from turnlilt import server

    async def check():
        token = secrets.token_urlsafe()
        headers = {"Authorization": "Bearer " + token}
        body = {"model": "turnlilt-tts", "input": "你好"}
        started, release = asyncio.Event(), asyncio.Event()
        engines = []

        class SlowSpeech(Voice):
            def __init__(self):
                super().__init__()
                engines.append(self)

            async def synthesize(self, text):
                started.set()
                await release.wait()
                return await super().synthesize(text)

        monkeypatch.setattr(server, "LocalVoice", SlowSpeech)
        async with TestClient(TestServer(create_app(token, airi=True))) as client:
            async def busy():
                response = await client.get("/v1/health", headers=headers)
                return (await response.json())["busy"]

            assert not await busy()
            speak = asyncio.create_task(client.post(TTS, json=body, headers=headers))
            try:
                await asyncio.wait_for(started.wait(), 2)
                assert await busy()
                assert (await client.post(TTS, json=body, headers=headers)).status == 409
                heard = await asyncio.wait_for(client.post(ASR, data=form(), headers=headers), 2)
                assert heard.status == 200 and (await heard.json())["text"] == "往右"
                assert not speak.done() and await busy()
            finally:
                release.set()
                spoken = await speak
            assert spoken.status == 200 and await spoken.read() == b"RIFF"
            assert not await busy()
        assert len(engines) == 2 and all(engine.closed for engine in engines)

    asyncio.run(check())


def test_airi_injected_backend_shares_one_slot_and_releases_it():
    async def check():
        token = secrets.token_urlsafe()
        voice = Voice()
        voice.pending.clear()
        headers = {"Authorization": "Bearer " + token}
        async with TestClient(TestServer(create_app(token, airi=True, backend=voice))) as c:
            one = asyncio.create_task(c.post(ASR, data=form(), headers=headers))
            body = {"model": "tts-1", "input": "你好", "voice": "alloy", "speed": 1}
            try:
                await asyncio.wait_for(voice.started.wait(), 2)
                assert (await c.post(TTS, json=body, headers=headers)).status == 409
                assert (await c.post(ASR, data=form(), headers=headers)).status == 409
            finally:
                voice.pending.set()
            assert (await one).status == 200
            r = await c.post(TTS, json=body, headers=headers)
            assert r.content_type == "audio/wav" and await r.read() == b"RIFF"
            assert len(voice.calls) == 2

    asyncio.run(check())


def test_airi_native_websocket_uses_first_frame_auth():
    async def check():
        token = secrets.token_urlsafe()
        voice = Voice()

        class NativeStream:
            def __init__(self, ws):
                self.ws = ws

            async def run(self):
                await self.ws.send_json({"event": "ready"})
                await self.ws.receive()

            async def shutdown(self):
                pass

        async with TestClient(TestServer(create_app(
                token, airi=True, origin="null", backend=voice, stream_factory=NativeStream))) as c:
            ws = await c.ws_connect("/v1/stream", headers={"Origin": "null"})
            await ws.send_json({"op": "auth", "token": token})
            assert (await ws.receive_json()) == {"event": "ready"}
            await ws.close()

    asyncio.run(check())
