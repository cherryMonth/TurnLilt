"""Optional integration: both actual adapters submit the same non-private sample."""

import asyncio
import importlib.util
import os
from pathlib import Path
import secrets
import shutil
import sys
from types import ModuleType
import wave

from aiohttp.test_utils import TestServer
import numpy as np
import pytest

from turnlilt.server import create_app

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.models

# Keep the test off the user's fixed port. The transport shim only changes the port.
CLIENT = """
import { transcribe } from './adapters/sillytavern/client.js';
const blocks = [];
for await (const block of process.stdin) blocks.push(block);
const pcm = Buffer.concat(blocks);
const samples = Float32Array.from(
    { length: pcm.length / 2 }, (_, n) => pcm.readInt16LE(2 * n) / 32768,
);
const send = (url, init) => {
    const endpoint = new URL(url);
    endpoint.port = process.env.TURNLILT_TEST_PORT;
    init.headers.Origin = 'http://127.0.0.1:8000';
    return fetch(endpoint, init);
};
const result = await transcribe(samples, process.env.TURNLILT_TOKEN,
    AbortSignal.timeout(45000), send);
process.stdout.write(result);
"""


def test_two_hosts_one_service(monkeypatch):
    interface = os.getenv("TURNLILT_VTUBER_ASR_INTERFACE")
    audio = os.getenv("TURNLILT_TEST_WAV")
    node = shutil.which("node")
    if not (interface and audio and node):
        pytest.skip("Requires Node, TURNLILT_VTUBER_ASR_INTERFACE and TURNLILT_TEST_WAV")
    with wave.open(audio, "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2)
        assert 0 < wav.getnframes() <= 16000 * 20
        pcm = wav.readframes(wav.getnframes())
    # Prevent the host test from loading the rest of the VTuber application.
    namespace = "_turnlilt_host_test"
    package = ModuleType(namespace)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, namespace, package)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(namespace + "." + name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    load("asr_interface", interface)
    host = load("turnlilt_asr", ROOT / "adapters/open-llm-vtuber/turnlilt_asr.py")
    token = secrets.token_urlsafe()
    monkeypatch.setenv("TURNLILT_TOKEN", token)

    async def exercise():
        async with TestServer(create_app(token, origin="http://127.0.0.1:8000")) as server:
            adapter = host.VoiceRecognition(port=server.port, consent=True)
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            first = await adapter.async_transcribe_np(samples)
            assert first
            proc = await asyncio.create_subprocess_exec(
                node, "--input-type=module", "--eval", CLIENT, cwd=ROOT,
                env={**os.environ, "TURNLILT_TEST_PORT": str(server.port)},
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(pcm), 60)
                assert proc.returncode == 0
                assert first == stdout.decode("utf8")
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

    asyncio.run(exercise())
