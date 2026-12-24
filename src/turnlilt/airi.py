"""AIRI's OpenAI-compatible audio providers, served only in explicit AIRI mode."""

from __future__ import annotations

import asyncio
import io
import struct
import wave

from aiohttp import BodyPartReader, web

from .api import MAX_BYTES, VoiceBackend

# AIRI encodes one 16 kHz mono WAV. Allow bounded space for form fields and WAV headers.
FORM_LIMIT = MAX_BYTES + 16_384
TRANSCRIPTION_MODELS = ("turnlilt", "whisper-1")
SPEECH_MODELS = ("turnlilt-tts", "tts-1")
_FIELDS = {"model", "file", "response_format", "timestamp_granularities[]",
           "temperature", "language", "prompt"}


def _error(code: str, status: int) -> web.Response:
    return web.json_response({"error": {"message": code, "type": "turnlilt_error", "code": code}},
                             status=status)


def _pcm(data: bytes) -> bytes:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("expected a WAV")
    if int.from_bytes(data[4:8], "little") != len(data) - 8:
        raise ValueError("incomplete WAV")
    with wave.open(io.BytesIO(data), "rb") as audio:
        frames = audio.getnframes()
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                audio.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("expected 16 kHz mono PCM16")
        if frames * 2 > MAX_BYTES:
            raise web.HTTPRequestEntityTooLarge(max_size=MAX_BYTES, actual_size=2 * frames)
        pcm = audio.readframes(frames + 1)
        if not pcm or len(pcm) != frames * 2:
            raise ValueError("bad frame count")
        return pcm


def _pcm24(data: bytes) -> bytes:
    """Convert local 48 kHz stereo WAV to AIRI's 24 kHz mono PCM16 form."""
    with wave.open(io.BytesIO(data), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                audio.getcomptype()) != (2, 2, 48000, "NONE"):
            raise ValueError("expected local 48 kHz stereo PCM16")
        raw = audio.readframes(audio.getnframes())
    samples = memoryview(raw).cast("h")
    out = bytearray()
    for index in range(0, len(samples) - 3, 4):
        value = (int(samples[index]) + int(samples[index + 1])) // 2
        out.extend(struct.pack("<h", value))
    return bytes(out)


async def _read_clip(request: web.Request) -> bytes:
    # request.post() would spool uploaded files to disk. Read bounded parts in memory.
    reader = await request.multipart()
    fields = {}
    async for part in reader:
        if not isinstance(part, BodyPartReader) or part.name not in _FIELDS or part.name in fields:
            raise ValueError("unexpected multipart field")
        if "Content-Encoding" in part.headers or "Content-Transfer-Encoding" in part.headers:
            raise ValueError("unexpected part encoding")
        key = part.name
        raw = bytes(await part.read(decode=False))
        if key == "file":
            fields[key] = _pcm(raw)
        elif len(raw) <= 2048:
            fields[key] = raw.decode("utf-8")
        else:
            raise ValueError("field too large")
    if fields.get("model") not in TRANSCRIPTION_MODELS or "file" not in fields:
        raise ValueError("bad model or no audio")
    if fields.get("response_format", "json") not in ("json", "verbose_json"):
        raise ValueError("unsupported response format")
    if fields.get("timestamp_granularities[]", "segment") != "segment":
        raise ValueError("unsupported granularity")
    return fields["file"]


def register(
    app: web.Application,
    backend: VoiceBackend,
    busy: asyncio.Lock,
    speech_backend: VoiceBackend,
    speech_busy: asyncio.Lock,
) -> None:
    async def models(request):
        return web.json_response({"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "turnlilt", "created": 0}
            for name in ("turnlilt", "turnlilt-tts")
        ]})

    async def transcribe(request):
        if request.content_type != "multipart/form-data":
            return _error("multipart_required", 415)
        if request.content_length is None:
            return _error("length_required", 411)
        if request.content_length > FORM_LIMIT:
            return _error("clip_too_large", 413)
        try:
            pcm = await asyncio.wait_for(_read_clip(request), 10)
        except TimeoutError:
            return _error("request_timeout", 408)
        except (ValueError, KeyError, AssertionError, EOFError, wave.Error, struct.error):
            return _error("invalid_audio_request", 400)
        if busy.locked():
            return _error("busy", 409)
        async with busy:
            # The dedicated host mode delegates recording permission to AIRI.
            transcript = await backend.transcribe(pcm, consent=True, review="off")
        # AIRI falls back to text when verbose_json has no real confidence segments.
        return web.json_response({"text": transcript.draft})

    async def speech(request):
        if request.content_type != "application/json":
            return _error("json_required", 415)
        if request.content_length is None or request.content_length > 8192:
            return _error("invalid_speech_size", 413)
        try:
            body = await asyncio.wait_for(request.json(), 10)
        except TimeoutError:
            return _error("request_timeout", 408)
        except (ValueError, LookupError, RecursionError):
            return _error("invalid_json", 400)
        if not isinstance(body, dict) or body.get("model") not in SPEECH_MODELS:
            return _error("invalid_speech_model", 400)
        text = body.get("input")
        if not isinstance(text, str) or not any(c.isalnum() for c in text) or len(text) > 180:
            return _error("invalid_text", 400)
        response_format = body.get("response_format", "wav")
        if response_format not in ("wav", "pcm"):
            return _error("unsupported_speech_format", 400)
        if (body.get("voice", "alloy") != "alloy"
                or body.get("speed", 1) != 1 or isinstance(body.get("speed"), bool)):
            return _error("expected_alloy_wav_speed_1", 400)
        if speech_busy.locked():
            return _error("busy", 409)
        async with speech_busy:
            audio = await speech_backend.synthesize(text)
        if response_format == "pcm":
            return web.Response(body=_pcm24(audio), content_type="audio/pcm",
                                headers={"X-TurnLilt-Sample-Rate": "24000",
                                         "X-TurnLilt-Channels": "1"})
        return web.Response(body=audio, content_type="audio/wav")

    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/audio/transcriptions", transcribe)
    app.router.add_post("/v1/audio/speech", speech)
