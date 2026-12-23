"""Open-LLM-VTuber compatibility without starting a host or loading models."""

import asyncio
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

from aiohttp.test_utils import TestServer
import numpy as np
import pytest

from turnlilt.api import Transcript
from turnlilt.server import create_app

ADAPTER = Path(__file__).resolve().parents[1] / "adapters" / "open-llm-vtuber" / "turnlilt_asr.py"
TOKEN = "test_local_token_for_vtuber_adapter_000"
HOST_INTERFACE_ENV = "TURNLILT_VTUBER_ASR_INTERFACE"


class ProtocolASR:
    """Minimal protocol stand-in that delegates the host's utterance to a thread."""

    SAMPLE_RATE = 16000
    NUM_CHANNELS = 1
    SAMPLE_WIDTH = 2

    async def async_transcribe_np(self, audio):
        return await asyncio.to_thread(self.transcribe_np, np.asarray(audio, dtype=np.float32))


def load_source(name, file, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["protocol", "host"])
def adapter(request, monkeypatch):
    package_name = "_turnlilt_vtuber_test_asr"
    package = ModuleType(package_name)
    package.__path__ = []
    monkeypatch.setitem(sys.modules, package_name, package)
    interface_name = f"{package_name}.asr_interface"

    if request.param == "host":
        source = os.environ.get(HOST_INTERFACE_ENV)
        if not source:
            pytest.skip(f"Set {HOST_INTERFACE_ENV} to the installed host's asr_interface.py")
        interface = load_source(interface_name, Path(source), monkeypatch)
    else:
        interface = ModuleType(interface_name)
        interface.ASRInterface = ProtocolASR
        monkeypatch.setitem(sys.modules, interface_name, interface)

    monkeypatch.setenv("TURNLILT_TOKEN", TOKEN)
    module = load_source(f"{package_name}.turnlilt_asr", ADAPTER, monkeypatch)
    assert issubclass(module.VoiceRecognition, interface.ASRInterface)
    assert module.VoiceRecognition.SAMPLE_RATE == 16000
    assert module.VoiceRecognition.NUM_CHANNELS == 1
    assert module.VoiceRecognition.SAMPLE_WIDTH == 2
    return module


class ClipBackend:
    def __init__(self, *, hold=False):
        self.calls = []
        self.entered = asyncio.Event()
        self.returning = asyncio.Event()
        self.allow_return = asyncio.Event()
        if not hold:
            self.allow_return.set()
        self.closed = False

    async def transcribe(self, pcm, *, consent, review):
        self.calls.append((pcm, consent, review))
        self.entered.set()
        await self.allow_return.wait()
        self.returning.set()
        return Transcript(" 识别的初稿 ", 0.5, "另一份复核", "complete")

    async def close(self):
        self.closed = True


def test_adapter_requires_consent_and_local_token(adapter, monkeypatch):
    with pytest.raises(PermissionError):
        adapter.VoiceRecognition()
    with pytest.raises(PermissionError):
        adapter.VoiceRecognition(consent=1)
    monkeypatch.delenv("TURNLILT_TOKEN")
    with pytest.raises(RuntimeError, match="TURNLILT_TOKEN"):
        adapter.VoiceRecognition(consent=True)


def test_adapter_rejects_invalid_arrays_before_connecting(adapter, monkeypatch):
    connection = Mock(side_effect=AssertionError("No socket expected"))
    monkeypatch.setattr(adapter.http.client, "HTTPConnection", connection)
    voice = adapter.VoiceRecognition(consent=True)

    async def run():
        for audio in (
            np.array([np.nan], dtype=np.float32),
            np.array([np.inf], dtype=np.float64),
            np.array([-np.inf], dtype=np.float32),
            np.zeros((4, 2), dtype=np.float32),
            np.zeros(26 * voice.SAMPLE_RATE + 1, dtype=np.float32),
        ):
            with pytest.raises(ValueError):
                await voice.async_transcribe_np(audio)
        assert await voice.async_transcribe_np(np.empty(0, dtype=np.float32)) == ""
        with pytest.raises(ValueError, match="floating-point"):
            voice.transcribe_np(np.ones(4, dtype=np.int16))

    asyncio.run(run())
    connection.assert_not_called()


def test_host_array_reaches_turnlilt_http_route_as_pcm16(adapter):
    async def run():
        backend = ClipBackend()
        async with TestServer(create_app(TOKEN, backend=backend), host="127.0.0.1", port=0) as server:
            voice = adapter.VoiceRecognition(consent=True, port=server.port, timeout=5)
            # The host's async entry accepts 64-bit input and hands float32 to the adapter.
            audio = np.array([-1.25, -0.5, 0, 0.5, 1.25], dtype=np.float64)
            assert await voice.async_transcribe_np(audio) == "识别的初稿"
            expected = np.array([-32767, -16384, 0, 16384, 32767], dtype="<i2").tobytes()
            assert backend.calls == [(expected, True, "off")]

            limit = np.zeros(26 * voice.SAMPLE_RATE, dtype=np.float32)
            assert await voice.async_transcribe_np(limit) == "识别的初稿"
            assert backend.calls[-1] == (bytes(limit.size * 2), True, "off")
        assert backend.closed

    asyncio.run(run())


def test_canceling_host_wait_leaves_inflight_http_request_owned_by_server(adapter):
    async def run():
        backend = ClipBackend(hold=True)
        async with TestServer(create_app(TOKEN, backend=backend), host="127.0.0.1", port=0) as server:
            voice = adapter.VoiceRecognition(consent=True, port=server.port, timeout=5)
            task = asyncio.create_task(voice.async_transcribe_np(np.zeros(8, dtype=np.float32)))
            try:
                await asyncio.wait_for(backend.entered.wait(), 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not backend.returning.is_set()
            finally:
                backend.allow_return.set()
                await asyncio.gather(task, return_exceptions=True)
            await asyncio.wait_for(backend.returning.wait(), 3)
            assert len(backend.calls) == 1
        assert backend.closed

    asyncio.run(run())
