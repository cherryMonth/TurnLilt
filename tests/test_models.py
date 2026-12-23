"""Explicit opt-in loopback exercise. Input must be a non-private test utterance."""

import asyncio
import io
import os
import secrets
import wave

import pytest
from aiohttp.test_utils import TestClient, TestServer

from turnlilt.server import create_app

pytestmark = pytest.mark.models


def test_local_voice_end_to_end():
    path = os.getenv("TURNLILT_TEST_WAV")
    if not path:
        pytest.skip("Set TURNLILT_TEST_WAV to a short, non-private speech fixture")
    with wave.open(path, "rb") as file:
        assert (file.getframerate(), file.getnchannels(), file.getsampwidth()) == (16000, 1, 2)
        assert 0 < file.getnframes() <= 16000 * 20
        pcm = file.readframes(file.getnframes())
    asyncio.run(exercise(pcm))


async def exercise(pcm):
    token = secrets.token_urlsafe()
    auth = {"Authorization": f"Bearer {token}"}
    async with TestClient(TestServer(create_app(token))) as client:
        response = await client.post("/v1/transcribe", data=pcm, headers={
            **auth, "X-TurnLilt-Consent": "1", "X-TurnLilt-Review": "always",
        })
        assert response.status == 200
        result = await response.json()
        assert result["draft"] and result["review"] and result["review_state"] == "complete"
        response = await client.post("/v1/speech", json={"text": "你好。"}, headers=auth)
        assert response.status == 200
        with wave.open(io.BytesIO(await response.read()), "rb") as audio:
            assert audio.getnframes() > 0 and audio.getframerate() == 48000

    async with TestClient(TestServer(create_app(token))) as client:
        async with client.ws_connect("/v1/stream") as ws:
            await ws.send_json({"op": "auth", "token": token})
            assert (await ws.receive_json(timeout=30))["event"] == "ready"
            await ws.send_json({
                "op": "start", "mode": "manual", "consent": True, "policy": "always",
            })
            assert (await ws.receive_json(timeout=60))["event"] == "listen"
            await ws.send_json({"op": "bot", "playing": True})
            padded = bytes(16000) + pcm + bytes(64000)
            for i in range(0, len(padded), 1024):
                await ws.send_bytes(padded[i:i + 1024])
                await asyncio.sleep(0.032)
            seen = set()
            async with asyncio.timeout(45):
                while not {"authorized", "draft", "decision", "review"} <= seen:
                    event = await ws.receive_json()
                    assert event["event"] not in {"error", "stopped"}
                    if event["event"] in {"draft", "review"}:
                        assert event["text"] and event["turn"] >= 1
                    seen.add(event["event"])
            await ws.send_json({"op": "stop"})
            async with asyncio.timeout(10):
                while (await ws.receive_json())["event"] != "stopped":
                    pass
