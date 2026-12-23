"""Optional AIRI HTTP contract replay with a synthetic WAV and local ASR/TTS."""

import asyncio
import importlib.util
import io
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import wave

from aiohttp.test_utils import TestServer
import pytest

from turnlilt.backends.manifest import MODELS
from turnlilt.backends.models import models_root
from turnlilt.server import create_app

pytestmark = pytest.mark.models
CLIENT = Path(__file__).with_name("airi_host.mjs")


def test_airi_local_audio_contract():
    node = shutil.which("node")
    fixture = os.getenv("TURNLILT_TEST_WAV")
    if not node or not fixture or not Path(fixture).is_file():
        pytest.skip("Requires Node 22+ and a synthetic TURNLILT_TEST_WAV")
    root = models_root()
    if not all((root / name).is_file() for group in ("xasr", "moss") for name in MODELS[group]):
        pytest.skip("Requires local X-ASR and MOSS weights")
    if importlib.util.find_spec("sentencepiece") is None:
        pytest.skip("Requires the tts extra")
    version = subprocess.check_output([node, "--version"], text=True, timeout=10)
    if int(version.lstrip("v").split(".", 1)[0]) < 22:
        pytest.skip("Requires Node 22+")

    # Repack just the samples so that recording metadata never enters the request.
    with wave.open(fixture, "rb") as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (16000, 1, 2)
        assert 0 < source.getnframes() <= 20 * 16000
        samples = source.readframes(source.getnframes())
        assert len(samples) == source.getnframes() * 2
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(samples)
    asyncio.run(_exercise(node, data.getvalue()))


async def _exercise(node, wav):
    token = secrets.token_urlsafe()
    app = create_app(token, airi=True, origin="http://localhost:5173")
    async with TestServer(app, host="127.0.0.1") as server:
        # No inherited tokens, HTTP proxies, Node hooks or debugger settings.
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
        process = await asyncio.create_subprocess_exec(
            node, str(CLIENT), str(server.port),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, env=env,
        )
        try:
            await asyncio.wait_for(process.communicate(token.encode("ascii") + b"\n" + wav), 155)
            assert process.returncode == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
