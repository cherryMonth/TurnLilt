"""Shared frame processors and lifecycle for the single-speaker pipeline."""

from __future__ import annotations

import asyncio

from pipecat.audio.speech_segment_buffer import SpeechSegmentBuffer
from pipecat.audio.vad.silero import SileroOnnxModel
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService, STTService
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

from .backends import Live, floats, model_path

RATE = 16_000
MAX_PACKET_BYTES = 6_400
MAX_SESSION_BYTES = RATE * 2 * 90


class _PrivateTranscript:
    """Pipecat may stringify a frame at TRACE level. Keep speech out of it."""

    def __str__(self):
        return self.name

    __repr__ = __str__


class DraftFrame(_PrivateTranscript, TranscriptionFrame):
    pass


class LiveFrame(_PrivateTranscript, InterimTranscriptionFrame):
    pass


class Silero63(VADAnalyzer):
    """Pipecat's ONNX adapter with the V05 Silero checkpoint."""

    def __init__(self, cfg):
        super().__init__(
            sample_rate=RATE,
            params=VADParams(start_secs=0.096, stop_secs=cfg.end_ms / 1000),
        )
        self.model = SileroOnnxModel(str(model_path("vad")), force_onnx_cpu=True)

    def num_frames_required(self):
        return 512

    def voice_confidence(self, buffer):
        return self.model(floats(buffer), RATE).item()


class AuthorizedInput(FrameProcessor):
    """Keep a short in-memory pre-roll and number only accepted VAD segments."""

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.buffer = SpeechSegmentBuffer(pre_speech_secs=0.48, max_secs=2)
        self.buffer.set_sample_rate(RATE)
        self.allowed = False

    def reset(self):
        self.buffer.stop()
        self.allowed = False

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, (CancelFrame, EndFrame)):
            self.reset()
        if isinstance(frame, UserSpeakingFrame) and not self.allowed:
            return
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self.buffer.start()
            audio = self.buffer.stop()
            if self.session.closed:
                return
            self.allowed = True
            self.session.turn += 1
            await self.session.notice("authorized", turn=self.session.turn)
            await self.push_frame(frame, direction)
            if audio:
                await self.push_frame(InputAudioRawFrame(audio, RATE, 1), direction)
            return
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if self.allowed:
                await self.push_frame(frame, direction)
            else:
                await self.session.notice("unknown")
            self.reset()
            return
        if isinstance(frame, InputAudioRawFrame):
            if self.session.closed:
                return
            if not self.allowed:
                self.buffer.append(frame.audio)
                return
        await self.push_frame(frame, direction)

    async def cleanup(self):
        self.reset()
        await super().cleanup()


class StreamText(STTService):
    """K2 streaming adapter. Pipecat routes audio and owns processor lifetime."""

    def __init__(self, session):
        super().__init__(
            sample_rate=RATE,
            audio_passthrough=False,
            settings=STTSettings(model=None, language=None),
            ttfs_p99_latency=1.0,  # Pipecat's fallback metadata value.
        )
        self.s = session
        self.rec = None
        self.index = 0
        self.last = ""

    async def run_stt(self, audio):
        if self.rec is None or self.s.closed:
            return
        text = await asyncio.to_thread(self.rec.write, floats(audio))
        if not self.s.closed and text and text != self.last:
            self.last = text
            yield LiveFrame(text, "", time_now_iso8601(), result=self.index)

    async def process_frame(self, frame, direction):
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self.index += 1
            self.last = ""
            self.rec = Live(self.s.mod.primary)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and self.rec and not self.s.closed:
            text = await asyncio.to_thread(self.rec.write, [], True)
            self.rec = None
            if not self.s.closed and text:
                await self.push_frame(DraftFrame(
                    text, "", time_now_iso8601(), result=self.index, finalized=True
                ))
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.s.notice("segment-stop", turn=self.index)


class ReviewText(SegmentedSTTService):
    """Independent second pass using Pipecat's segment buffer and queue."""

    def __init__(self, session):
        super().__init__(
            sample_rate=RATE,
            audio_passthrough=False,
            trailing_silence_secs=0,
            settings=STTSettings(model=None, language=None),
            ttfs_p99_latency=1.0,
        )
        self.s = session

    @property
    def wants_wav_segments(self):
        return False

    async def run_stt(self, audio):
        if self.s.closed:
            return
        try:
            text = await asyncio.to_thread(self.s.mod.check, audio)
        except Exception:
            text = ""
        if not self.s.closed:
            yield DraftFrame(text, "", time_now_iso8601(), result=self._transcribing_segment)


class Session:
    """Pipecat session. Audio input is authorized mono 16 kHz PCM16."""

    def __init__(self, module, settings, emit, *, authorized=False):
        if authorized is not True:
            raise PermissionError("Explicit listening consent required")
        self.mod = module
        self.cfg = settings
        self.emit = emit
        self.closed = False
        self.turn = 0
        self.started = asyncio.Event()
        self.worker = None
        self.task = None
        self.processed = 0
        self._apm = None
        self._close_task = None
        self.playing = False

    async def notice(self, kind, **fields):
        if not self.closed:
            await self.emit(dict(event=kind, **fields))

    async def transcript(self, frame):
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            if self.closed or not isinstance(frame.result, int) or not 1 <= frame.result <= self.turn:
                return False
            kind = "live" if isinstance(frame, InterimTranscriptionFrame) else "draft"
            if frame.result == self.turn or kind == "draft":
                await self.notice(kind, turn=frame.result, text=frame.text)
            return frame.result == self.turn
        return True

    async def review(self, frame):
        if isinstance(frame, TranscriptionFrame):
            # Result-only. Review cannot replace a draft or drive another turn.
            if isinstance(frame.result, int) and 1 <= frame.result <= self.turn:
                await self.notice("review", turn=frame.result, text=frame.text)
            return False
        return True

    def pipeline(self):
        raise NotImplementedError

    async def start(self):
        if self.closed or self.mod.current or self.mod._closing or self.mod.primary is None:
            raise RuntimeError("Session unavailable")
        self.worker = worker = PipelineWorker(
            self.pipeline(),
            enable_rtvi=False,
            enable_turn_tracking=False,
            idle_timeout_secs=None,
            params=PipelineParams(audio_in_sample_rate=RATE),
        )

        @worker.event_handler("on_pipeline_started")
        async def ready(*_):
            self.started.set()

        @worker.event_handler("on_pipeline_error")
        async def error(*_):
            await self.notice("error")

        runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        self.mod.current = self
        try:
            await runner.add_workers(worker)
            if self.closed:
                raise RuntimeError("Session unavailable")
            self.task = asyncio.create_task(runner.run())
            await asyncio.wait_for(self.started.wait(), 10)
            if self.closed:
                raise RuntimeError("Session unavailable")
        except BaseException:
            await self.close()
            raise
        return self

    async def bot(self, playing):
        if self.closed or not self.started.is_set():
            return
        self.playing = bool(playing)
        frame = BotStartedSpeakingFrame() if playing else BotStoppedSpeakingFrame()
        await self.worker.queue_frame(frame)

    async def push(self, audio, reference=None):
        if self.closed or not self.started.is_set() or self.task.done():
            raise RuntimeError("Not listening")
        if not audio or len(audio) % 2 or len(audio) > MAX_PACKET_BYTES:
            raise ValueError("Invalid packet")
        self.processed += len(audio)
        if self.processed > MAX_SESSION_BYTES:
            await self.close()
            raise TimeoutError("Session limit")
        if reference is not None:
            audio = self._cancel_echo(audio, reference)
        await self.worker.queue_frame(InputAudioRawFrame(bytes(audio), RATE, 1))

    def _cancel_echo(self, audio, reference):
        frame_bytes = RATE * 2 // 100
        if len(audio) != len(reference) or len(audio) % frame_bytes:
            raise ValueError("AEC requires aligned 10 ms frames")

        from livekit import rtc

        if self._apm is None:
            self._apm = rtc.AudioProcessingModule(
                echo_cancellation=True, noise_suppression=True, high_pass_filter=True
            )
            self._apm.set_stream_delay_ms(0)
        frames = []
        for start in range(0, len(audio), frame_bytes):
            end = start + frame_bytes
            self._apm.process_reverse_stream(rtc.AudioFrame(reference[start:end], RATE, 1, RATE // 100))
            frame = rtc.AudioFrame(audio[start:end], RATE, 1, RATE // 100)
            self._apm.process_stream(frame)
            frames.append(bytes(frame.data))
        return b"".join(frames)

    async def _shutdown(self):
        if self.task is not None:
            if not self.task.done():
                await self.worker.cancel()
            await asyncio.wait_for(self.task, 12)

    async def _finish(self):
        try:
            await self._shutdown()
        finally:
            if self.mod.current is self:
                self.mod.current = None
            self._apm = None
            self.started.set()  # Release any start waiter that raced with close.

    async def close(self):
        if self._close_task is None:
            self.closed = True
            self._close_task = asyncio.create_task(self._finish())
        await asyncio.shield(self._close_task)

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *_):
        await self.close()
