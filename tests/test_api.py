import asyncio
import secrets

import pytest
from aiohttp.test_utils import TestClient, TestServer

from turnlilt import LocalVoice, Transcript
from turnlilt.api import MAX_BYTES
from turnlilt.server import check_origin, create_app

ORIGIN = "http://127.0.0.1:8000"


class Stub:
    def __init__(self):
        self.calls = []
        self.closed = False

    async def transcribe(self, pcm, *, consent, review):
        self.calls.append((pcm, consent, review))
        return Transcript("左边", 0.21, "右边", "complete")

    async def synthesize(self, text):
        self.calls.append(text)
        return b"RIFF"

    async def close(self):
        self.closed = True


@pytest.mark.parametrize("value", ["*", "null", "file:///", "http://external:8000",
                                   "http://localhost:1/", "http://test@localhost:1"])
def test_browser_origin_is_exact(value):
    with pytest.raises(ValueError):
        check_origin(value)


def test_http_contract():
    async def exercise():
        stub = Stub()
        token = secrets.token_urlsafe()
        auth = {"Authorization": "Bearer " + token}
        clip = {**auth, "X-TurnLilt-Consent": "1", "X-TurnLilt-Review": "auto"}
        app = create_app(token, origin=ORIGIN, backend=stub)
        async with TestClient(TestServer(app)) as c:
            path = "/v1/transcribe"
            assert (await c.get("/v1/health")).status == 401
            assert (await c.post(path, headers=auth, data=bytes(2))).status == 403
            assert (await c.get("/v1/health?q=1", headers=auth)).status == 403
            wrong = {**clip, "Origin": "http://localhost:8000"}
            denied = await c.post(path, data=bytes(2), headers=wrong)
            assert denied.status == 403 and "Access-Control-Allow-Origin" not in denied.headers
            cors = await c.options(path, headers={"Origin": ORIGIN})
            assert cors.status == 204 and cors.headers["Access-Control-Allow-Origin"] == ORIGIN
            for data, code in [(bytes(1), 400), (bytes(MAX_BYTES + 2), 413), ("no", 415)]:
                assert (await c.post(path, data=data, headers=clip)).status == code
            assert (await c.post("/v1/speech", json={"text": " "}, headers=auth)).status == 400
            assert not stub.calls
            response = await c.post(path, data=bytes(1024), headers={**clip, "Origin": ORIGIN})
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            assert (await response.json()) == {
                "draft": "左边", "score": 0.21, "review": "右边", "review_state": "complete",
            }
            speech = await c.post("/v1/speech", json={"text": "你好"}, headers=auth)
            assert speech.content_type == "audio/wav" and await speech.read() == b"RIFF"
            assert stub.calls == [(bytes(1024), True, "auto"), "你好"]
        assert stub.closed
    asyncio.run(exercise())


def test_ws_auth_and_mutual_exclusion():
    async def exercise():
        closed = asyncio.Event()

        class Link:
            def __init__(self, ws):
                self.ws = ws

            async def run(self):
                await self.ws.send_json({"event": "ready"})
                await self.ws.receive()

            async def shutdown(self):
                closed.set()

        token = secrets.token_urlsafe()
        app = create_app(token, backend=Stub(), stream_factory=Link)
        headers = {"Authorization": "Bearer " + token}
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/v1/stream") as denied:
                await denied.send_json({"op": "auth", "token": "wrong"})
                assert (await denied.receive()).data == 1008
            async with client.ws_connect("/v1/stream") as stream:
                await stream.send_json({"op": "auth", "token": token})
                assert await stream.receive_json() == {"event": "ready"}
                async with client.ws_connect("/v1/stream") as other:
                    await other.send_json({"op": "auth", "token": token})
                    assert (await other.receive()).data == 1013
                res = await client.post("/v1/speech", json={"text": "test"}, headers=headers)
                assert res.status == 409
            await asyncio.wait_for(closed.wait(), 2)
            assert not (await (await client.get("/v1/health", headers=headers)).json())["busy"]
    asyncio.run(exercise())


def test_sdk_has_no_implicit_consent():
    async def exercise():
        async with LocalVoice() as sdk:
            with pytest.raises(PermissionError):
                await sdk.transcribe(bytes(2), consent=1)
            with pytest.raises(ValueError):
                await sdk.transcribe(bytes(3), consent=True)
            with pytest.raises(ValueError):
                await sdk.transcribe(bytes(2), consent=True, review="invalid")
            with pytest.raises(ValueError):
                await sdk.synthesize("字" * 181)
        with pytest.raises(RuntimeError):
            await sdk.synthesize("已关闭")
    asyncio.run(exercise())
