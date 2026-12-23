"""Local Qwen3-ASR TermFT review through the installed transcribe.cpp bindings."""

import numpy as np

from .asr import SAMPLE_RATE
from .models import model_path

MAX_SAMPLES = 26 * SAMPLE_RATE


class Adapter:
    """Own one lazily loaded CPU decoder. Use it from one review worker."""

    threads = 6

    def __init__(self, k):
        if k != "term":
            raise ValueError(f"Unknown review model: {k}")
        self.k = k
        self.stream = False
        self._model = None
        self._session = None
        self._closed = False

    def prepare(self):
        """Validate the GGUF and prepare one CPU decoding session."""
        if self._closed:
            raise RuntimeError("Review adapter is closed")
        if self._session is not None:
            return
        path = model_path("term")
        import transcribe_cpp as tc

        if tc.native_version() != "0.6.0":
            raise RuntimeError("Review requires transcribe.cpp native version 0.6.0")
        model = tc.Model(path, backend="cpu")
        try:
            self._session = model.session(n_threads=self.threads)
        except BaseException:
            model.close()
            raise
        self._model = model

    @property
    def model(self):
        self.prepare()
        return self._model

    @property
    def session(self):
        self.prepare()
        return self._session

    def run_piece(self, samples):
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or not 0 < audio.size <= MAX_SAMPLES:
            raise ValueError("Expected 1 sample to 26 seconds of mono audio at 16 kHz")
        if not np.isfinite(audio).all():
            raise ValueError("Expected finite PCM samples")
        return self.session.run(np.ascontiguousarray(audio), timestamps="none").text.strip()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._session is not None:
                self._session.close()
        finally:
            self._session = None
            if self._model is not None:
                self._model.close()
                self._model = None
