"""Run the real Pipecat pipeline with synthetic audio and fake model boundaries."""

import asyncio
from collections import deque
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pipecat")
pytest.importorskip("onnxruntime")

from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams

from turnlilt import binding, engine, review_worker
from turnlilt.binding import SoloSettings, SoloVoice


class SignalVAD(VADAnalyzer):
    """Use the real Pipecat VAD controller with a deterministic confidence signal."""

    def __init__(self, _):
        super().__init__(sample_rate=16_000, params=VADParams(
            start_secs=0.032, stop_secs=0.064, min_volume=0.0,
        ))

    def num_frames_required(self):
        return 512

    def voice_confidence(self, audio):
        return float(any(audio))


class FakePrimary:
    def __init__(self, values):
        self.values = deque(values)

    @staticmethod
    def ys_probs(stream):
        return [stream.confidence]


class FakeLive:
    def __init__(self, model):
        self.model = model
        self.stream = self
        self.final, self.confidence = model.values.popleft()

    def write(self, _samples, finish=False):
        return self.final if finish else ""


class Events(list):
    def __init__(self):
        super().__init__()
        self.changed = asyncio.Event()

    async def emit(self, event):
        self.append(event)
        self.changed.set()

    async def wait_for(self, kind, turn):
        async with asyncio.timeout(5):
            while True:
                for event in self:
                    if event["event"] == kind and event.get("turn") == turn:
                        return event
                await self.changed.wait()
                self.changed.clear()

    def turns(self, kind):
        return [item.get("turn") for item in self if item["event"] == kind]


def prepared_voice(monkeypatch, utterances):
    monkeypatch.setattr(binding, "Silero63", SignalVAD)
    monkeypatch.setattr(binding, "prepare", lambda *_: FakePrimary(utterances))
    monkeypatch.setattr(engine, "Live", FakeLive)
    voice = SoloVoice()
    voice.prepare()
    return voice


async def send_segment(session):
    speech = np.full(512, 12_000, dtype="<i2").tobytes()
    silence = bytes(len(speech))
    for packet in [speech] * 4 + [silence] * 5:
        await session.push(packet)


def test_realtime_and_batch_thread_budgets(monkeypatch):
    from turnlilt import LocalVoice
    from turnlilt.stream import Connection

    loads = []

    def prepare(key, threads):
        loads.append((key, threads))
        return object()

    monkeypatch.setattr(binding, "prepare", prepare)
    stream = Connection(ws=object())
    batch = LocalVoice()
    for voice in (stream.voice, SoloVoice(primary_threads=2), batch._get_engine()):
        voice.prepare()
        voice.prepare()
    assert loads == [("x", 1), ("x", 2), ("x", 3)]
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            SoloVoice(primary_threads=invalid)


def test_consent_options_and_log_safe_frame():
    voice = SoloVoice()
    with pytest.raises(PermissionError):
        voice.session(SoloSettings(), None, authorized=1)
    with pytest.raises(ValueError):
        SoloSettings(mode="owner")
    with pytest.raises(ValueError):
        SoloSettings(policy="off", review=True)
    with pytest.raises(ValueError):
        SoloSettings(end_ms=1088.0)
    assert binding.score([-1.0, -3.0], "avg") == pytest.approx(np.exp(-2))
    assert binding.score([float("nan")], "minimum") is None
    assert binding.score([], "minimum") is None
    for frame_type in (engine.DraftFrame, engine.LiveFrame):
        frame = frame_type("private words", "", "timestamp")
        assert "private words" not in str(frame)
        assert "private words" not in repr(frame)


def test_short_feedback_hold_and_explicit_interruption(monkeypatch):
    voice = prepared_voice(monkeypatch, [("ok", -0.1), ("no", -0.1), ("stop", -0.1)])

    async def exercise():
        events = Events()
        settings = SoloSettings(review=False, policy="off", semantic=False)
        async with voice.session(settings, events.emit, authorized=True) as session:
            with pytest.raises(RuntimeError):
                voice.session(settings, events.emit, authorized=True)
            with pytest.raises(ValueError):
                await session.push(b"x")
            await session.bot(True)
            for turn, expected in enumerate(("short-final", "hold-final", "interrupt"), start=1):
                await send_segment(session)
                await events.wait_for("segment-stop", turn)
                await events.wait_for(expected, turn)
            await events.wait_for("end", 3)

        assert events.turns("authorized") == events.turns("draft") == [1, 2, 3]
        assert events.turns("short-final") == [1]
        assert events.turns("hold-final") == [2]
        assert events.turns("interrupt") == events.turns("end") == [3]
        assert not events.turns("error") and not events.turns("review")
        assert voice.current is None
        await voice.close()

    asyncio.run(exercise())


def test_review_reuse_and_process_reaping(monkeypatch):
    voice = prepared_voice(monkeypatch, [
        ("first high confidence", -0.1), ("uncertain", -2.0),
        ("next high confidence", -0.1), ("new session", -2.0), ("same worker", -2.0),
    ])
    launch = review_worker._launch_args
    reviewer = review_worker.ReviewWorker()
    workers = []

    def new_worker():
        worker = review_worker.ReviewWorker() if workers else reviewer
        workers.append(worker)
        return worker

    def launch_test_adapter():
        command, env = launch()
        code = """
import sys
import time

from turnlilt.review_worker import _serve, _watch_parent

class FakeAdapter:
    def run_piece(self, samples):
        if sys.argv[2] == "block":
            time.sleep(60)
        return "independent review"

_watch_parent(int(sys.argv[1]))
_serve(sys.stdin.buffer, sys.stdout.buffer, FakeAdapter())
"""
        mode = "block" if len(workers) == 1 else "return"
        return [*command[:-3], "-c", code, str(os.getpid()), mode], env

    monkeypatch.setattr(review_worker, "_launch_args", launch_test_adapter)
    monkeypatch.setattr(binding, "ReviewWorker", new_worker)

    async def exercise():
        events = Events()
        settings = SoloSettings(semantic=False)
        async with voice.session(settings, events.emit, authorized=True) as session:
            await send_segment(session)
            assert not (await events.wait_for("decision", 1))["review"]
            await send_segment(session)
            assert (await events.wait_for("decision", 2))["review"]
            assert await asyncio.to_thread(reviewer.started.wait, 5)
            process = reviewer._process
            assert process is not None and process.poll() is None
            await send_segment(session)
            assert (await events.wait_for("draft", 3))["text"] == "next high confidence"
            assert not (await events.wait_for("decision", 3))["review"]
            await asyncio.wait_for(session.close(), 5)
            assert process.poll() is not None and reviewer.pid is None
            assert voice.current is None

        assert not events.turns("review")
        assert not events.turns("error")
        restarted = Events()
        async with voice.session(settings, restarted.emit, authorized=True) as session:
            await send_segment(session)
            assert (await restarted.wait_for("draft", 1))["text"] == "new session"
            assert (await restarted.wait_for("review", 1))["text"] == "independent review"
            process = workers[1]._process
            assert process is not None and process.poll() is None
            await send_segment(session)
            assert (await restarted.wait_for("draft", 2))["text"] == "same worker"
            await restarted.wait_for("review", 2)
            assert len(workers) == 2 and workers[1].pid == process.pid
        assert restarted.turns("review") == [1, 2]
        await voice.close()
        assert process.poll() is not None and workers[1].pid is None

    asyncio.run(exercise())
