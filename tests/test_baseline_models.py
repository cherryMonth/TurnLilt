"""Contract checks using synthetic samples and stub decoders only."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.baseline import adapters, defaults, weights
from benchmarks.baseline.decoder import Decoder, logmel
from benchmarks.baseline.rolling import Incremental


def test_pinned_assets_must_match_before_loading(tmp_path, monkeypatch):
    monkeypatch.delenv("TURNLILT_QWEN_06B", raising=False)
    with pytest.raises(ValueError, match="TURNLILT_QWEN_06B"):
        weights.verify_model("m6")
    with pytest.raises(ValueError, match="Unknown"):
        weights.verify_model("other")
    with pytest.raises(ValueError, match="Unknown"):
        defaults.Baseline("other")

    path = tmp_path / "asset"
    path.write_bytes(b"fixture")
    expected = hashlib.sha256(b"fixture").hexdigest()
    monkeypatch.setenv("SV_ROOT", str(tmp_path))
    monkeypatch.setitem(weights._MODELS, "sv", ("SV_ROOT", "pinned", {"asset": expected}))
    assert weights.verify_model("sv") == (tmp_path.resolve(), "pinned")
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        weights.verify_model("sv")


def test_prefix_rollback_respects_byte_boundaries():
    decoder = Decoder.__new__(Decoder)
    decoder.words = {1: b"A", 2: b"\xe4", 3: b"\xb8\xad"}
    assert decoder.text([3, 151704, 1, 2, 3]) == "A中"
    assert decoder.rollback([1, 2, 3, 1, 1, 1, 1]) == [1]
    mel = logmel(np.zeros(32000, dtype=np.float32))
    assert mel.shape == (1, 200, 128)
    assert np.isfinite(mel).all()


@pytest.mark.parametrize("extra", [0, 256])
def test_qwen_forwards_every_block_and_flushes_only_the_remainder(extra):
    inputs = []

    class Model:
        def step(self, samples, prefix):
            inputs.append((len(samples), prefix))
            return list(range(9)), str(len(samples)), False

        def rollback(self, ids):
            return ids[:-5]

    with ThreadPoolExecutor(max_workers=1) as pool:
        host = SimpleNamespace(pool=pool, primary=Model(), diag=[])
        live = Incremental(host)
        length = 3 * 32000 + extra
        live.write(np.zeros(30000, np.float32))
        live.write(np.zeros(length - 30000, np.float32))
        assert live.write([], finish=True) == str(length)
    assert inputs[:3] == [(32000, []), (64000, []), (96000, [0, 1, 2, 3])]
    assert len(inputs) == 3 + bool(extra)
    assert host.diag[-1]["kind"] == ("flush" if extra else "chunk")
    assert host.diag[-1]["close_ms"] == length / 16


def test_isolated_primary_hook_restores_both_classes(monkeypatch, tmp_path):
    import sherpa_onnx

    old = adapters.engine.Live, adapters.binding.ScoredStream
    host = SimpleNamespace(primary=None, diag=[])
    monkeypatch.setattr(adapters, "verify_model", lambda key: (tmp_path, "fixture"))
    monkeypatch.setattr(sherpa_onnx.OfflineRecognizer, "from_sense_voice", lambda **kw: object())
    try:
        assert adapters.install("sv", host) == "fixture"
        assert isinstance(adapters.engine.Live(host.primary), adapters.Clip)
        assert adapters.binding.ScoredStream.preview(None, b"") == ""
        with pytest.raises(RuntimeError):
            adapters.install("sv", host)
    finally:
        adapters.uninstall(host)
    assert old == (adapters.engine.Live, adapters.binding.ScoredStream)


class FakeASR:
    def __init__(self):
        self.lengths = []

    async def async_transcribe_np(self, samples):
        self.lengths.append(len(samples))
        return "word"

    def create_stream(self):
        return self

    def accept_waveform(self, rate, samples):
        assert rate == 16000
        self.lengths.append(len(samples))

    def input_finished(self):
        self.lengths.append(0)

    def is_ready(self, stream):
        return False

    def is_endpoint(self, stream):
        return False

    def get_result(self, stream):
        return "word"


@pytest.mark.parametrize("arm,minimum,tail", [("airi", 10, 38), ("olvt", 9, 35)])
@pytest.mark.parametrize("reject", [False, True])
def test_reference_thresholds_and_pre_roll(arm, minimum, tail, reject):
    count = minimum - int(reject)
    scores = iter([0.0] * 22 + [0.9] * count + [0.0] * tail)
    host = defaults.Baseline.__new__(defaults.Baseline)
    host.arm = arm
    host.model = FakeASR()
    host.vad = SimpleNamespace(run=lambda _, data: (np.array(next(scores)), data["state"]))
    events = []
    diag = []

    async def emit(msg):
        events.append(msg["event"])

    async def run():
        async with host.session(emit, diag) as session:
            for _ in range(22 + count + tail - 1):
                await session.push(bytes(1024))
            assert "segment-stop" not in events
            await session.push(bytes(1024))

    asyncio.run(run())
    assert events[0] == "authorized"
    assert events[-1] == "segment-stop"
    assert events.count("draft") == int(not reject)
    if reject:
        assert diag == [{"rejected": count}]
    elif arm == "airi":
        assert events.count("live") == 1
        assert host.model.lengths[0] == 5760 + 512
        assert host.model.lengths[-1] == 0
    else:
        assert "live" not in events
        assert host.model.lengths == [(20 + count + tail) * 512]
