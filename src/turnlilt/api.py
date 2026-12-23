"""Host-neutral contracts for a complete utterance. Streaming uses v1/stream."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Literal, Protocol

Review = Literal["off", "auto", "always"]
MAX_BYTES = 26 * 16_000 * 2


@dataclass(frozen=True)
class Transcript:
    draft: str
    score: float | None
    review: str | None = None
    review_state: Literal["skipped", "complete", "unavailable"] = "skipped"


class VoiceBackend(Protocol):
    """The server owns each backend. The host owns capture, consent and playback."""

    async def transcribe(self, pcm: bytes, *, consent: bool, review: Review = "off") -> Transcript: ...
    async def synthesize(self, text: str) -> bytes: ...
    async def close(self) -> None: ...


def check_clip(pcm: bytes, consent: bool, review: str) -> None:
    if consent is not True:
        raise PermissionError("Explicit consent is required for this recording")
    if not isinstance(pcm, bytes) or not 0 < len(pcm) <= MAX_BYTES or len(pcm) % 2:
        raise ValueError("Expected up to 26 seconds of mono PCM16LE at 16 kHz")
    if review not in ("off", "auto", "always"):
        raise ValueError("Invalid review policy")


class LocalVoice:
    """Reusable CPU engine for host-segmented audio, serialized per instance."""

    def __init__(self):
        self._engine = None
        self._lock = asyncio.Lock()
        self._closed = False

    def _get_engine(self):
        if self._closed:
            raise RuntimeError("Closed voice backend")
        if self._engine is None:
            from .binding import SoloVoice

            # Complete clips arrive in a burst and keep their existing throughput setting.
            self._engine = SoloVoice(primary_threads=3)
        return self._engine

    def _clip(self, pcm, policy):
        from .backends import Live, floats
        from .binding import THRESHOLDS, score

        voice = self._get_engine()
        voice.prepare(review=False)
        decoder = Live(voice.primary)
        draft = decoder.write(floats(pcm), finish=True)
        confidence = score(voice.primary.ys_probs(decoder.stream), "minimum")
        uncertain = confidence is None or confidence <= THRESHOLDS["minimum"]
        if policy == "off" or (policy == "auto" and not uncertain):
            return Transcript(draft, confidence)

        # A review is a separate hypothesis. Always preserve the first pass.
        try:
            alternative = voice.check(pcm)
        except Exception:
            alternative = ""
        if not alternative:
            return Transcript(draft, confidence, review_state="unavailable")
        return Transcript(draft, confidence, alternative, "complete")

    async def _run(self, fn, *args):
        async with self._lock:
            job = asyncio.create_task(asyncio.to_thread(fn, *args))
            try:
                return await asyncio.shield(job)
            except asyncio.CancelledError:
                # Native inference still owns its buffers until its call returns.
                await asyncio.gather(job, return_exceptions=True)
                raise

    async def transcribe(self, pcm: bytes, *, consent: bool, review: Review = "off") -> Transcript:
        check_clip(pcm, consent, review)
        return await self._run(self._clip, pcm, review)

    async def synthesize(self, text: str) -> bytes:
        if not isinstance(text, str) or not any(c.isalnum() for c in text) or len(text) > 180:
            raise ValueError("Expected 1 to 180 characters")
        return await self._run(lambda: self._get_engine().synthesize(text))

    async def release(self) -> None:
        """Drop idle models before handing the machine to a streaming session."""
        async with self._lock:
            if self._engine is not None:
                await self._engine.close()
                self._engine = None

    async def close(self) -> None:
        self._closed = True
        await self.release()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()
