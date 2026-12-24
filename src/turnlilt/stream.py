"""WebSocket transport for a single authorized TurnLilt client."""
from __future__ import annotations

import asyncio
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from aiohttp import WSMsgType

SESSION_SECONDS = 90
MAX_PCM_BYTES = SESSION_SECONDS * 16_000 * 2
MAX_PACKET_BYTES = 6_400
MAX_TEXT_LENGTH = 180


@dataclass
class _Attempt:
    settings: Any
    deadline: float
    session: Any = None
    prepared: bool = False
    starting: bool = False
    listening: bool = False
    received_bytes: int = 0
    finished: asyncio.Event = field(default_factory=asyncio.Event)


class Connection:
    """Run after the hosting service has authenticated the socket."""

    def __init__(self, ws, *, voice_factory=None, settings_factory=None):
        if voice_factory is None or settings_factory is None:
            from .binding import SoloSettings, SoloVoice

            voice_factory = voice_factory or SoloVoice
            settings_factory = settings_factory or SoloSettings
        self.ws = ws
        self.voice = voice_factory()
        self.settings_factory = settings_factory
        self._attempt = None
        self._setup_job = None
        self._primary_load = None
        self._review_load = None
        self._speech_load = None
        self._speech_stop = None
        self._speech_jobs = set()
        self._speech_lock = asyncio.Lock()
        self._playing = False

    async def _send(self, event, **fields):
        if not self.ws.closed:
            with suppress(ConnectionError):
                await self.ws.send_json({"event": event, **fields})

    def _settings(self, message):
        if message.get("consent") is not True or message.get("mode") != "manual":
            raise PermissionError("Explicit single-speaker consent required")
        options = {
            key: message[key]
            for key in ("policy", "review", "semantic", "end_ms", "interruption")
            if key in message
        }
        if "policy" in options and "review" not in options:
            options["review"] = options["policy"] != "off"
        return self.settings_factory(**options)

    def _load_primary(self):
        return asyncio.create_task(asyncio.to_thread(self.voice.prepare, review=False))

    async def _load_models(self, settings):
        if self._primary_load is None and self.voice.primary is None:
            self._primary_load = self._load_primary()
        job = self._primary_load
        if job is not None:
            try:
                await asyncio.shield(job)
            finally:
                if job.done():
                    self._primary_load = None
        if settings.policy == "always":
            if self._review_load is None:
                self._review_load = asyncio.create_task(
                    asyncio.to_thread(self.voice.prepare, review=True)
                )
            job = self._review_load
            try:
                await asyncio.shield(job)
            finally:
                if job.done():
                    self._review_load = None

    async def _observe(self, attempt, event):
        if self._attempt is not attempt or self.ws.closed:
            return
        if event["event"] == "interrupt":
            self._playing = False
        if event["event"] == "end":
            attempt.finished.set()
        await self.ws.send_json(event)

    async def _finish_input(self, padding_ms=800):
        """Flush one externally delimited input without closing the WebSocket."""
        attempt = self._attempt
        if attempt is None or not attempt.listening or attempt.session is None:
            raise PermissionError("Not listening")
        if type(padding_ms) is not int or not 0 <= padding_ms <= 2_000:
            raise ValueError("Invalid finish padding")
        # AIRI's native provider owns the speech boundary. Tail silence is only
        # a decoder flush for the local VAD, never a second recording.
        packet = bytes(1_024)
        for _ in range((padding_ms + 31) // 32):
            if self._attempt is not attempt or self.ws.closed:
                return
            await attempt.session.push(packet)
            await asyncio.sleep(0)
        try:
            await asyncio.wait_for(attempt.finished.wait(), 3)
        except TimeoutError:
            pass
        await self._stop()
        await self._send("stopped")

    async def _setup(self, attempt, *, prepare_only):
        try:
            if not attempt.prepared:
                await self._load_models(attempt.settings)
            if self._attempt is not attempt or self.ws.closed:
                return
            if time.monotonic() >= attempt.deadline:
                self._attempt = None
                self._cancel_speech()
                return await self._send("stopped")
            if prepare_only:
                attempt.prepared = True
                return await self._send("prepared")

            async def observe(event):
                await self._observe(attempt, event)

            session = attempt.session = self.voice.session(
                attempt.settings, observe, authorized=True
            )
            await session.start()
            attempt.listening = True
            if self._playing:
                await session.bot(True)
            await self._send("listen")
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception:
            if self._attempt is attempt:
                self._cancel_speech()
                try:
                    if attempt.session is not None:
                        await attempt.session.close()
                finally:
                    if self._attempt is attempt:
                        self._attempt = None
                        await self._send(
                            "error",
                            message="无法开始本地听写。请检查本地模型和听写设置。",
                        )

    def _cancel_speech(self):
        if self._speech_stop is not None:
            self._speech_stop.set()
            self._speech_stop = None

    async def _stop(self):
        self._cancel_speech()
        self._playing = False
        attempt, self._attempt = self._attempt, None
        job, self._setup_job = self._setup_job, None
        try:
            if job is not None:
                job.cancel()
                with suppress(asyncio.CancelledError, ConnectionError):
                    await job
        finally:
            if attempt is not None and attempt.session is not None:
                await attempt.session.close()

    async def _synthesize(self, text, cancel):
        try:
            async with self._speech_lock:
                if cancel.is_set():
                    return
                wav = await asyncio.to_thread(self.voice.synthesize, text, cancel=cancel)
            if not isinstance(wav, bytes) or not wav.startswith(b"RIFF"):
                raise ValueError("Expected WAV output")
            if not cancel.is_set() and not self.ws.closed:
                await self.ws.send_bytes(wav)
        except ConnectionError:
            pass
        except Exception:
            if not cancel.is_set():
                await self._send("tts-error", message="本机合成失败，请检查语音模型或缩短内容。")
        finally:
            if self._speech_stop is cancel:
                self._speech_stop = None

    async def _warm_speech(self):
        async with self._speech_lock:
            await asyncio.to_thread(self.voice.prepare_speech)

    async def _handle(self, message):
        op = message.get("op")
        if op == "finish":
            await self._finish_input(message.get("padding_ms", 800))
            return
        if op == "stop":
            await self._stop()
            return await self._send("stopped")
        if op == "cancel":
            self._cancel_speech()
        if op in ("bot", "cancel"):
            self._playing = op == "bot" and message.get("playing") is True
            if self._attempt is not None and self._attempt.listening:
                await self._attempt.session.bot(self._playing)
            if op == "cancel":
                await self._send("cancelled")
            return
        if op == "warm-tts":
            if self._speech_load is None:
                self._speech_load = asyncio.create_task(self._warm_speech())
            return
        if op == "tts":
            text = message.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH:
                return await self._send("tts-error", message="请输入 1 至 180 个字符。")
            if self._speech_stop is not None:
                return await self._send("tts-error", message="请先结束本次合成。")
            cancel = self._speech_stop = threading.Event()
            job = asyncio.create_task(self._synthesize(text, cancel))
            self._speech_jobs.add(job)
            job.add_done_callback(self._speech_jobs.discard)
            return
        if op in ("prepare", "start"):
            settings = self._settings(message)
            attempt = self._attempt
            if attempt is None:
                attempt = self._attempt = _Attempt(settings, time.monotonic() + SESSION_SECONDS)
            elif op != "start" or not attempt.prepared or attempt.starting or attempt.settings != settings:
                raise ValueError("Another listening attempt is active")
            attempt.starting = op == "start"
            self._setup_job = asyncio.create_task(self._setup(attempt, prepare_only=not attempt.starting))
            return
        raise ValueError("Unknown voice command")

    async def _push(self, packet):
        attempt = self._attempt
        if attempt is None or not attempt.listening:
            raise PermissionError("Not listening")
        if not packet or len(packet) % 2 or len(packet) > MAX_PACKET_BYTES:
            raise ValueError("Invalid PCM16 packet")
        attempt.received_bytes += len(packet)
        if attempt.received_bytes > MAX_PCM_BYTES or time.monotonic() >= attempt.deadline:
            raise TimeoutError("Session limit")
        await attempt.session.push(packet)

    async def run(self):
        self._primary_load = self._load_primary()
        await self._send("ready")
        while not self.ws.closed:
            try:
                timeout = self._attempt.deadline - time.monotonic() if self._attempt else 1_200
                if timeout <= 0:
                    raise TimeoutError
                message = await self.ws.receive(timeout=timeout)
                if message.type == WSMsgType.BINARY:
                    await self._push(message.data)
                elif message.type == WSMsgType.TEXT:
                    data = message.json()
                    if not isinstance(data, dict):
                        raise ValueError("Expected an object")
                    await self._handle(data)
                else:
                    break
            except TimeoutError:
                if self._attempt is None:
                    break
                await self._stop()
                await self._send("stopped")
            except ConnectionError:
                break
            except Exception:
                await self._stop()
                await self._send(
                    "error",
                    message="已停止收音。开始前请确认独处，并检查麦克风和本地模型。",
                )

    async def shutdown(self):
        try:
            await self._stop()
        finally:
            model_jobs = (self._primary_load, self._review_load, self._speech_load)
            jobs = [job for job in model_jobs if job is not None]
            await asyncio.gather(*jobs, *self._speech_jobs, return_exceptions=True)
            await self.voice.close()
