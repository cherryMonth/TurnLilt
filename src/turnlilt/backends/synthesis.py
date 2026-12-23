"""CPU-only MOSS-TTS-Nano ONNX adapter. No devices, downloads or reference inputs."""
import io
import json
import wave
from collections.abc import Iterator
from contextlib import closing
from threading import Event

import numpy as np

from .models import model_path


def _segments(text):
    # Bound each prompt to stay within the official 375 acoustic frames.
    if not isinstance(text, str):
        raise TypeError("Expected plain text")
    text = text.strip()
    if not text or not any(c.isalnum() for c in text) or len(text) > 1200:
        raise ValueError("Expected 1 to 1200 characters of speech")
    while text:
        width = 180 if text[:180].isascii() else 68
        if len(text) <= width:
            yield text
            return
        stop = max(text.rfind(ch, 0, width) for ch in "。！？.!?\n") + 1
        if stop < width // 3:
            stop = max(text.rfind(ch, 0, width) for ch in "，、, ；;") + 1
        stop = stop or width
        yield text[:stop].strip()
        text = text[stop:].lstrip()


class Synthesizer:
    """One local CPU instance. Reuse it and consume one stream at a time."""
    sample_rate = 48000
    channels = 2
    voice = "Yuewen"

    def __init__(self, *, threads: int = 2):
        if type(threads) is not int or threads not in (1, 2, 4):
            raise ValueError("Expected one, two or four CPU threads")
        self._threads = threads
        self._tokenizer = None

    def prepare(self):
        """Validate the assets and prepare the four CPU inference sessions."""
        if self._tokenizer is not None:
            return
        data = model_path("moss")
        import onnxruntime as ort
        import sentencepiece as sp

        tokenizer = sp.SentencePieceProcessor(model_file=str(data / "tokenizer.model"))
        manifest = json.loads((data / "browser_poc_manifest.json").read_bytes())
        codes = next(voice["prompt_audio_codes"] for voice in manifest["builtin_voices"]
                     if voice["voice"] == self.voice)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = self._threads
        opt.inter_op_num_threads = 1
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opt.add_session_config_entry("session.inter_op.allow_spinning", "0")
        opt.log_severity_level = 3

        def session(name):
            return ort.InferenceSession(str(data / (name + ".onnx")), sess_options=opt,
                                        providers=["CPUExecutionProvider"])

        prefill = session("moss_tts_prefill")
        decode = session("moss_tts_decode_step")
        sample = session("moss_tts_local_fixed_sampled_frame")
        codec = session("moss_audio_tokenizer_decode_step")
        self._kv_names = [port.name for port in decode.get_inputs()[2:]]
        self._cache_ports = codec.get_inputs()[2:]
        self._manifest = manifest
        self._codes = codes
        self._prefill = prefill
        self._decode = decode
        self._sample = sample
        self._codec = codec
        self._tokenizer = tokenizer

    def _prompt(self, text):
        p = self._manifest["prompt_templates"]
        prefix = [*p["user_prompt_prefix_token_ids"], 6]
        slots = [8] * len(self._codes)
        tail = [7, *p["user_prompt_after_reference_token_ids"], *self._tokenizer.encode(text),
                *p["assistant_prompt_prefix_token_ids"], 6]
        tokens = prefix + slots + tail
        rows = np.full((1, len(tokens), 17), 1024, np.int32)
        rows[0, :, 0] = tokens
        rows[0, len(prefix):len(prefix) + len(slots), 1:] = self._codes
        return rows

    def _frames(self, text, rng):
        prompt = self._prompt(text)
        n = prompt.shape[1]
        hidden, *past = self._prefill.run(None, {
            "input_ids": prompt, "attention_mask": np.ones((1, n), np.int32)})
        seen = np.zeros((1, 16, 1024), np.int32)
        cache = {
            p.name: np.full(p.shape, -1 if "positions" in p.name else 0,
                            np.float32 if p.type == "tensor(float)" else np.int32)
            for p in self._cache_ports
        }
        row = np.empty((1, 1, 17), np.int32)
        row[0, 0, 0] = 9
        for step in range(self._manifest["generation_defaults"]["max_new_frames"]):
            u = np.minimum(0.99999994, rng.random(17)).astype(np.float32)
            more, tokens = self._sample.run(None, {
                "global_hidden": hidden.reshape(-1, 768)[-1:], "repetition_seen_mask": seen,
                "assistant_random_u": u[:1], "audio_random_u": u[None, 1:]})
            if not more.item():
                if not step:
                    raise RuntimeError("No speech generated")
                return
            frame = tokens.reshape(16).astype(np.int32, copy=False)
            seen[0, np.arange(16), frame] = 1
            pcm, length, *states = self._codec.run(None, {
                "audio_codes": frame[None, None, :], "audio_code_lengths": np.ones(1, np.int32),
                **cache})
            cache = dict(zip(cache, states, strict=True))
            audio = pcm[0, :, :length.item()].T
            if not audio.size or not np.isfinite(audio).all():
                raise RuntimeError("Invalid audio")
            yield np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2").tobytes()
            row[0, 0, 1:] = frame
            hidden, *past = self._decode.run(None, {
                "input_ids": row, "past_valid_lengths": np.array([n + step], np.int32),
                **dict(zip(self._kv_names, past, strict=True))})
        raise RuntimeError("Speech exceeded the model frame limit")

    def stream(self, text: str) -> Iterator[bytes]:
        """Yield stereo 48 kHz signed PCM16LE blocks. Close the iterator to cancel."""
        rng = np.random.default_rng(1234)
        for part in _segments(text):
            self.prepare()
            yield from self._frames(part, rng)

    def synthesize(self, text: str, *, cancel: Event | None = None) -> bytes:
        """Return the complete stream as a WAV file in memory."""
        def check_cancelled():
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Speech generation cancelled")

        check_cancelled()
        out = io.BytesIO()
        with closing(self.stream(text)) as blocks, wave.open(out, "wb") as wav:
            wav.setparams((self.channels, 2, self.sample_rate, 0, "NONE", ""))
            while True:
                check_cancelled()
                block = next(blocks, None)
                if block is None:
                    break
                check_cancelled()
                wav.writeframesraw(block)
        check_cancelled()
        return out.getvalue()
