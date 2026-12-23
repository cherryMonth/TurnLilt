"""Primary-decoder substitutions for one isolated benchmark process per arm."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from turnlilt import binding, engine

from .weights import verify_model


class NoPreview(binding.ScoredStream):
    """Suppress the X-ASR speculative preview for models that do not support it."""

    @staticmethod
    def preview(model, pcm):
        return ""


class Clip:
    def __init__(self, host):
        self.host = host
        self.model = host.primary
        self.audio = []

    def write(self, samples, finish=False):
        if len(samples):
            self.audio.append(samples)
        if not finish:
            return ""
        start = time.perf_counter()
        signal = np.concatenate(self.audio)
        stream = self.model.create_stream()
        stream.accept_waveform(16000, signal)
        self.model.decode_streams([stream])
        text = stream.result.text
        ms = round((time.perf_counter() - start) * 1000, 2)
        self.host.diag.append(dict(ms=ms, duration=len(signal) / 16))
        return text


def install(key, host):
    """Install one candidate before any sessions are created, returning the revision."""
    if binding.ScoredStream is NoPreview or host.primary is not None:
        raise RuntimeError("Use an isolated benchmark process and an empty host")
    path, revision = verify_model(key)
    if key == "sv":
        import sherpa_onnx

        host.primary = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(path / "model.int8.onnx"),
            tokens=str(path / "tokens.txt"),
            num_threads=4,
            provider="cpu",
            use_itn=True,
        )
        recognizer = Clip
    else:
        from .decoder import Decoder
        from .rolling import Incremental

        host.primary = Decoder(path)
        host.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="online")
        recognizer = Incremental

    host._baseline_original = engine.Live, binding.ScoredStream
    engine.Live = lambda model: recognizer(host)
    binding.ScoredStream = NoPreview
    return revision


def uninstall(host):
    """Restore the process-local classes after the replay host has closed."""
    original = getattr(host, "_baseline_original", None)
    if original is None:
        return
    engine.Live, binding.ScoredStream = original
    del host._baseline_original
    if hasattr(host, "pool"):
        host.pool.shutdown(wait=True, cancel_futures=True)
        del host.pool
