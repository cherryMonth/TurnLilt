"""Streaming X-ASR and PCM helpers for 16 kHz mono input."""

import re

import numpy as np

from .models import model_path

SAMPLE_RATE = 16000


def prepare(key, threads):
    if key != "x":
        raise ValueError(f"Unknown streaming ASR model: {key}")
    if type(threads) is not int or threads < 1:
        raise ValueError("Expected a positive number of CPU threads")
    folder = model_path("xasr")
    import sherpa_onnx as sherpa

    return sherpa.OnlineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        enable_endpoint_detection=False,
        provider="cpu",
        num_threads=threads,
    )


def _clean(value):
    value = re.sub(r"<\|[^<>]*\|>|</?s>|<unk>|<blank>", "", value).strip()
    return value if any(char.isalnum() for char in value) else ""


class Live:
    """Single-turn recognizer state. One OnlineRecognizer can create later turns."""

    def __init__(self, model):
        self.model = model
        self.stream = model.create_stream()
        self.samples = 0
        self.first = None

    def write(self, a, finish=False):
        if len(a):
            self.stream.accept_waveform(SAMPLE_RATE, a)
            self.samples += len(a)
        if finish:
            # App-generated tail lets the transducer flush promptly at the end.
            self.stream.accept_waveform(SAMPLE_RATE, np.zeros(25600, np.float32))
            self.stream.input_finished()
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
        value = _clean(self.model.get_result(self.stream))
        if self.first is None and not finish and value:
            self.first = round(self.samples * 1000 / SAMPLE_RATE, 2)
        return value


def floats(pcm):
    """Convert signed little-endian PCM16 bytes to normalized float32 samples."""
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def pieces(audio, maximum=26):
    """Yield review windows without dropping input samples."""
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Expected a positive window length in seconds")
    if len(audio) <= maximum * SAMPLE_RATE:
        yield audio
        return

    limit = min(maximum, 14)
    start = 0
    while len(audio) - start > limit * SAMPLE_RATE:
        lo = start + (SAMPLE_RATE // 2 if limit == 1 else max(1, limit - 6) * SAMPLE_RATE)
        hi = min(start + limit * SAMPLE_RATE, len(audio) - SAMPLE_RATE)
        if hi - lo < 320:
            hi = start + limit * SAMPLE_RATE
        region = audio[lo:hi]
        energies = np.mean(region[:len(region) // 320 * 320].reshape(-1, 320) ** 2, axis=1)
        width = min(12, len(energies))
        pooled = np.convolve(energies, np.ones(width), mode="valid")
        candidates = np.flatnonzero(pooled <= pooled.min() * 1.04 + 1e-9)
        cut = lo + (int(candidates[-1]) + width // 2) * 320
        yield audio[start:cut]
        start = cut
    if start < len(audio):
        yield audio[start:]


def unstable(text, seconds):
    """Reject a probable decoder loop or an implausibly long alternate draft."""
    if not text or len(text) > max(60, seconds * 42):
        return True
    words = re.findall(r"[a-z]+|[0-9]+|[^\\W_]", text.casefold())
    for size in range(1, min(17, len(words) // 5 + 1)):
        for start in range(len(words) - 5 * size + 1):
            if words[start:start + size] * 5 == words[start:start + 5 * size]:
                return True
    return False
