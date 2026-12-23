"""Public single-speaker API and Pipecat turn policies."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
import math
import re
import threading

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.filters.function_filter import FunctionFilter
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy, TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.string import compile_phrase_pattern

from .backends import Live, Synthesizer, floats, model_path, pieces, prepare, unstable
from .engine import RATE, AuthorizedInput, ReviewText, Session, Silero63, StreamText
from .review_worker import PCM_LIMIT, ReviewWorker

# V05 calibration for emitted-token log scores.
THRESHOLDS = {"minimum": 0.42747856533089396, "avg": 0.7047650534992378}
_review_source = ContextVar("turnlilt_review_source", default=None)


@dataclass(frozen=True)
class SoloSettings:
    review: bool = True
    mode: str = "manual"
    interruption: str = "natural"
    end_ms: int = 1088
    semantic: bool = True
    policy: str = "auto"

    def __post_init__(self):
        if type(self.end_ms) is not int or self.end_ms not in (512, 800, 960, 1024, 1088, 1216, 2016):
            raise ValueError("Unknown silence duration")
        if not isinstance(self.review, bool):
            raise ValueError("Review requires a boolean")
        if self.mode != "manual" or self.interruption not in ("natural", "words", "voice", "patient"):
            raise ValueError("Unknown single-speaker input policy")
        if self.policy not in ("auto", "always", "off", "average"):
            raise ValueError("Unknown review policy")
        if not isinstance(self.semantic, bool) or self.review != (self.policy != "off"):
            raise ValueError("Inconsistent review options")


def score(logprobs, metric):
    """Return the selected token score, or None if the scores are invalid."""
    if logprobs is None or not len(logprobs):
        return None
    if not all(math.isfinite(value) and value <= 0 for value in logprobs):
        return None
    if metric == "minimum":
        return math.exp(min(logprobs))
    return math.exp(sum(logprobs) / len(logprobs))


def _smart_turn(cfg, module):
    model = model_path("smart")
    wait = {960: 0.256, 1024: 0.192, 1088: 0.128}.get(cfg.end_ms, 0.416)
    # A pristine analyzer template shares the loaded ONNX session only.
    template = module.smart_template
    if template is None or template.params.stop_secs != wait:
        template = LocalSmartTurnAnalyzerV3(
            cpu_count=1, smart_turn_model_path=str(model), params=SmartTurnParams(stop_secs=wait)
        )
        module.smart_template = template
    analyzer = copy(template)
    analyzer._params = template.params.model_copy(deep=True)
    # The ONNX adapter reads an environment setting by default. Disable its
    # WAV recording for this analyzer without changing the host environment.
    analyzer._log_data = False
    analyzer.clear()
    return UserTurnProcessor(user_turn_strategies=UserTurnStrategies(
        start=[VADUserTurnStartStrategy(enable_interruptions=False)],
        stop=[TurnAnalyzerUserTurnStopStrategy(wait_for_transcript=False, turn_analyzer=analyzer)],
    ))


class TurnBoundaries(FrameProcessor):
    """Present semantic turn boundaries to the VAD-segmented recognizers."""

    def __init__(self, cfg):
        super().__init__()
        self.stop_secs = cfg.end_ms / 1000

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)):
                return
            if isinstance(frame, UserStartedSpeakingFrame):
                frame = VADUserStartedSpeakingFrame()
            elif isinstance(frame, UserStoppedSpeakingFrame):
                frame = VADUserStoppedSpeakingFrame(stop_secs=self.stop_secs)
        await self.push_frame(frame, direction)


class ScoredStream(StreamText):
    """Publish the primary result and review decision before forwarding its boundary."""

    def __init__(self, session):
        super().__init__(session)
        self._audio_passthrough = session.cfg.review
        self.finishing = None
        self.last_final = 0
        self.prefix = None

    @staticmethod
    def preview(model, pcm):
        # Speculative stream gets extra context. Real transcripts never see it.
        short = Live(model)
        candidate = short.write(floats(pcm + bytes(320 * 32)))
        if not candidate:
            return ""
        confidence = score(model.ys_probs(short.stream), "minimum")
        return candidate if confidence is not None and confidence > THRESHOLDS["minimum"] else ""

    async def run_stt(self, audio):
        async for frame in super().run_stt(audio):
            self.prefix = None
            yield frame
        if self.prefix is None or self.rec is None or self.s.closed:
            return
        required = RATE * 2 * 800 // 1000
        self.prefix.extend(audio[:required - len(self.prefix)])
        if len(self.prefix) < required:
            return
        buffer, self.prefix = self.prefix, None
        if self.s.reviewer is not None and self.s.reviewer.pending:
            buffer.clear()
            return
        index = self.index
        try:
            partial = await asyncio.to_thread(self.preview, self.rec.model, bytes(buffer))
        except Exception:
            # Display-only preview must never disrupt primary recognition.
            return
        finally:
            buffer.clear()
        if partial and index == self.s.turn and not self.s.closed:
            await self.s.notice("preview", turn=index, text=partial)

    async def cleanup(self):
        self.prefix = None
        self.finishing = None
        self.rec = None
        self.last = ""
        await super().cleanup()

    async def process_frame(self, frame, direction):
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, VADUserStartedSpeakingFrame):
                self.prefix = bytearray()
                frame.metadata["solo_turn"] = self.index + 1
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                self.prefix = None
                self.finishing = self.rec
        await super().process_frame(frame, direction)

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            self.last_final = self.index
        if (isinstance(frame, VADUserStoppedSpeakingFrame)
                and direction == FrameDirection.DOWNSTREAM and self.finishing):
            if self.last_final != self.index and self.s.playing:
                await self.s.notice("empty-final", turn=self.index)
            recognizer, self.finishing = self.finishing, None
            if self.s.cfg.review and not self.s.closed:
                metric = "avg" if self.s.cfg.policy == "average" else "minimum"
                confidence = score(recognizer.model.ys_probs(recognizer.stream), metric)
                need = self.s.cfg.policy == "always" or confidence is None or confidence <= THRESHOLDS[metric]
                if not need:
                    self.s.skips.add(self.index)
                await self.s.notice("decision", turn=self.index, review=need, score=confidence)
        await super().push_frame(frame, direction)


class ConditionalReview(ReviewText):
    """Use the framework's queue and decode only the selected segments."""

    @property
    def pending(self):
        return not self._segment_queue.empty()

    async def _push_segment_frames(self, audio):
        # Restore the review context missing from the 1088 ms endpoint using
        # silence in the queued segment, without delaying the boundary.
        if audio and self.s.cfg.end_ms == 1088:
            tail_bytes = RATE * 2 * 128 // 1000
            if len(audio) + tail_bytes <= PCM_LIMIT // 2:
                audio += bytes(tail_bytes)
        await super()._push_segment_frames(audio)

    async def _handle_user_stopped_speaking(self, frame):
        if self._segment_count in self.s.skips:
            self.s.skips.discard(self._segment_count)
            self._speech_buffer.stop()
            return
        await super()._handle_user_stopped_speaking(frame)

    async def run_stt(self, audio):
        # to_thread inherits this owner. A queued decode cannot take over a later session.
        token = _review_source.set(self.s)
        try:
            frames = [frame async for frame in super().run_stt(audio)]
        finally:
            _review_source.reset(token)
        for frame in frames:
            frame.metadata["independent_review"] = True
            yield frame


class OwnedStart:
    """Bind deferred Pipecat callbacks to the accepted turn."""

    def __init__(self, session, **kwargs):
        super().__init__(**kwargs)
        self.session = session
        self.started_id = None
        self.owner = ContextVar("turnlilt_turn", default=None)

    async def handle_user_turn_started(self):
        self.started_id = self.owner.get()
        await super().handle_user_turn_started()

    async def handle_user_turn_stopped(self):
        self.owner.set(self.started_id)
        await super().handle_user_turn_stopped()


class VoiceStart(OwnedStart, VADUserTurnStartStrategy):
    async def process_frame(self, frame):
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self.owner.set(frame.metadata.get("solo_turn"))
        return await super().process_frame(frame)


class ListenFirst(OwnedStart, MinWordsUserTurnStartStrategy):
    """Keep a pause reversible until Pipecat accepts an interruption."""

    controls = tuple(compile_phrase_pattern(word) for word in (
        "停", "暂停", "停下", "停止", "安静", "等等", "等一下", "等一等",
        "stop", "pause", "wait", "hold on", "cancel",
    ))
    continuation = tuple(compile_phrase_pattern(word) for word in (
        "继续", "继续说", "接着说", "继续讲", "接着讲", "继续播放",
        "go ahead", "go on", "continue", "keep going", "resume",
    ))
    affirmative = re.compile(
        r"(?:(?:嗯|噢|哦|啊|哎|好|对|是|行|可以|明白|知道|收到|懂)(?:的|了|啊|呀|呢|哦|吧|咯|啦)?){1,3}"
        r"|(?:(?:ok(?:ay)?|yes|yeah|yep|sure|right|uh[- ]?huh|mm[- ]?hmm|of course)\s*){1,2}", re.I
    )

    @classmethod
    def can_continue(cls, text):
        parts = [part.strip() for part in re.split(r"[，,。.!！;；…]+", text) if part.strip()]
        if not parts or "?" in text or "？" in text:
            return False
        if all(cls.affirmative.fullmatch(part) for part in parts):
            return True
        last = re.sub(r"^(?:请|你|您|please\s+)*", "", parts[-1], flags=re.I)
        last = re.sub(r"[吧呀啦]$", "", last)
        return any(pattern.fullmatch(last) for pattern in cls.continuation)

    def __init__(self, session):
        super().__init__(session, min_words=3 if session.cfg.interruption == "words" else 6, use_interim=True)
        self.final_id = None
        self.allow_resume = False

    async def process_frame(self, frame):
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            # Late or already accepted transcripts cannot interrupt a new playback.
            if frame.result != self.session.turn or frame.result == self.started_id:
                return
            self.owner.set(frame.result)
        if not isinstance(frame, TranscriptionFrame):
            return await super().process_frame(frame)
        self.final_id = frame.result
        try:
            text = frame.text.strip(" \t\r\n。，？！、,?!.…")
            natural = self.session.cfg.interruption == "natural"
            self.allow_resume = not natural or self.can_continue(frame.text)
            if natural and any(pattern.fullmatch(text) for pattern in self.controls):
                await self.report_user_turn_started()
                return
            await super().process_frame(frame)
        finally:
            self.final_id = None
            self.allow_resume = False

    async def trigger_reset_aggregation(self):
        await super().trigger_reset_aggregation()
        session = self.session
        if self.final_id is not None and self.final_id == session.turn and session.playing and not session.closed:
            await session.notice("short-final" if self.allow_resume else "hold-final", turn=self.final_id)


class SoloSession(Session):
    async def _shutdown(self):
        active = self.mod.active_decoder
        decoder = None
        if active is not None and active[0] is self:
            decoder = active[1]
            self.mod.retired_decoder = decoder
        try:
            if decoder is not None:
                decoder.cancel()
            await super()._shutdown()
        finally:
            if decoder is not None:
                await asyncio.to_thread(decoder.close)

    def pipeline(self):
        self.skips = set()
        cfg = self.cfg
        start = VoiceStart(self) if cfg.interruption == "voice" else ListenFirst(self)
        turns = UserTurnProcessor(user_turn_strategies=UserTurnStrategies(
            start=[start],
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.0, wait_for_transcript=False)],
        ))

        @turns.event_handler("on_user_turn_started")
        async def began(*_):
            owner = start.owner.get()
            if owner == self.turn and self.playing:
                self.playing = False
                await self.notice("interrupt", turn=owner)

        last_end = 0

        @turns.event_handler("on_user_turn_stopped")
        async def stopped(*_):
            nonlocal last_end
            owner = start.owner.get()
            if owner is None or owner <= last_end:
                return
            last_end = owner
            await self.notice("end", turn=last_end)

        async def distinguish(frame):
            if isinstance(frame, TranscriptionFrame) and frame.metadata.get("independent_review"):
                return await self.review(frame)
            return True

        chain = [VADProcessor(vad_analyzer=Silero63(cfg))]
        if cfg.semantic:
            chain.extend([_smart_turn(cfg, self.mod), TurnBoundaries(cfg)])
        chain.extend([
            AuthorizedInput(self),
            ScoredStream(self),
            FunctionFilter(self.transcript, enable_direct_mode=True),
        ])
        self.reviewer = ConditionalReview(self) if cfg.review else None
        if self.reviewer is not None:
            chain.extend([self.reviewer, FunctionFilter(distinguish)])
        return Pipeline([*chain, turns])


class SoloVoice:
    """One local voice module per host client, with one active listening session."""

    def __init__(self, *, primary_threads: int = 1):
        # Keep streaming inference light between small, real-time packets.
        if type(primary_threads) is not int or primary_threads < 1:
            raise ValueError("Expected a positive primary thread count")
        self._primary_threads = primary_threads
        self.primary = None
        self.checker = None
        self.tts = None
        self.current = None
        self.smart_template = None
        self.active_decoder = None
        self.retired_decoder = None
        self._prepare_lock = threading.Lock()
        self._review_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._closing = False
        self._close_task = None

    def prepare(self, *, review=False):
        """Load the local decoder and optionally warm the first review process."""
        with self._prepare_lock:
            if self._closing:
                raise RuntimeError("Voice module is closing")
            if self.primary is None:
                self.primary = prepare("x", self._primary_threads)
        if review:
            with self._review_lock:
                if self._closing:
                    raise RuntimeError("Voice module is closing")
                if self.checker is None:
                    self.checker = ReviewWorker()
                    try:
                        self.checker.prepare()
                    except BaseException:
                        self.checker.close()
                        self.checker = None
                        raise

    def prepare_speech(self):
        """Warm local synthesis for a future explicit text request."""
        with self._tts_lock:
            if self._closing:
                raise RuntimeError("Voice module is closing")
            if self.tts is None:
                self.tts = Synthesizer(threads=4)
            self.tts.prepare()

    def synthesize(self, text, *, cancel=None):
        """Synthesize a WAV in memory. The caller controls any playback."""
        if not isinstance(text, str) or not text.strip() or len(text) > 180:
            raise ValueError("Invalid text")
        with self._tts_lock:
            if self._closing:
                raise RuntimeError("Voice module is closing")
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            if self.tts is None:
                self.tts = Synthesizer(threads=4)
            return self.tts.synthesize(text, cancel=cancel)

    def check(self, audio):
        """Decode one PCM segment with the independent review model."""
        owner = _review_source.get()

        def cancelled():
            return self._closing or (owner is not None and (owner.closed or self.current is not owner))

        if cancelled():
            return ""
        with self._review_lock:
            if cancelled():
                return ""
            if self.checker is None or self.checker is self.retired_decoder:
                if self.checker is not None:
                    self.checker.close()
                self.checker = ReviewWorker()
                self.retired_decoder = None
            checker = self.checker
            self.active_decoder = (owner, checker)
            try:
                parts = []
                for samples in pieces(floats(audio)):
                    if cancelled():
                        return ""
                    text = checker.run_piece(samples)
                    if cancelled() or unstable(text, len(samples) / RATE):
                        return ""
                    parts.append(text)
                return " ".join(parts).strip()
            finally:
                self.active_decoder = None

    def _free_models(self):
        try:
            with self._review_lock:
                if self.checker is not None:
                    self.checker.close()
                    self.checker = None
                self.retired_decoder = None
        finally:
            with self._prepare_lock:
                self.primary = None
            with self._tts_lock:
                self.tts = None

    async def _shutdown(self):
        try:
            try:
                if self.current is not None:
                    await self.current.close()
            finally:
                checker = self.checker
                if checker is not None:
                    checker.cancel()
                self.smart_template = None
                await asyncio.to_thread(self._free_models)
        finally:
            self._closing = False

    async def close(self):
        """Stop listening and release local models and the review process."""
        if self._close_task is None or self._close_task.done():
            self._closing = True
            self._close_task = asyncio.create_task(self._shutdown())
        await asyncio.shield(self._close_task)

    def session(self, settings, emit, *, authorized=False):
        """Create a listening session after the host obtains explicit consent."""
        if not isinstance(settings, SoloSettings):
            raise TypeError("Use SoloSettings")
        if authorized is not True:
            raise PermissionError("Explicit consent required")
        if self.current is not None or self.primary is None or self._closing:
            raise RuntimeError("Not ready")
        return SoloSession(self, settings, emit, authorized=True)
