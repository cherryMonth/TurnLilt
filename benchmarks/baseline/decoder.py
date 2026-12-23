"""Local CPU decoder for two pinned Qwen3-ASR ONNX exports.

The prompt and KV tensor layout match those exports. Every step encodes the
accumulated waveform again, using a text prefix from the preceding step.
"""

import json

import numpy as np
import onnxruntime as ort

# Empty system prompt, user role, audio start. The decoder inserts audio here.
_BEFORE_AUDIO = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
_AUDIO_PAD = 151676
_AFTER_AUDIO = [151670, 151645, 198, 151644, 77091, 198]
_ASR_TEXT = 151704
_EOS = (151643, 151645)


def _filterbank():
    """Slaney mel scale with 128 bins at 16 kHz."""
    f = np.linspace(0.0, 8000.0, 201)[None, :]
    m = np.linspace(0, 15 + np.log(8) * 27 / np.log(6.4), 130)
    b = np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))[:, None]
    u = (f - b[:-2]) / (b[1:-1] - b[:-2])
    v = (b[2:] - f) / (b[2:] - b[1:-1])
    return np.asarray((2.0 * np.maximum(0.0, np.minimum(u, v)) / (b[2:] - b[:-2])).T, np.float32)


_MEL = _filterbank()
_WIN = np.hanning(401).astype(np.float32)[:-1]


def logmel(samples):
    audio = np.pad(samples, (200, 200), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160][:-1]
    powers = np.abs(np.fft.rfft(windows * _WIN)) ** 2
    features = np.log10(np.maximum(powers @ _MEL, 1e-10))
    scaled = (np.maximum(features, features.max() - 8) + 4) * 0.25
    return np.ascontiguousarray(scaled[None], np.float32)


def _byte_map():
    included = {*range(33, 127), *range(161, 173), *range(174, 256)}
    mapping = {chr(i): i for i in included}
    rest = (i for i in range(256) if i not in included)
    mapping.update({chr(256 + index): i for index, i in enumerate(rest)})
    return mapping


class Decoder:
    def __init__(self, directory, threads=6):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.log_severity_level = 3

        def load(name):
            return ort.InferenceSession(str(directory / name), options, providers=["CPUExecutionProvider"])

        self.conv = load("conv_frontend.onnx")
        self.encoder = load("encoder.int8.onnx")
        self.dec = load("decoder.int8.onnx")
        self.kv = self.dec.get_inputs()[4:]
        for state, delta in zip(self.kv, self.dec.get_outputs()[1:], strict=True):
            expected = state.name.replace("cache_key_", "key_delta_").replace("cache_value_", "value_delta_")
            if state.type != "tensor(float)" or state.shape[2:] != [8, 128] or delta.name != expected:
                raise ValueError("Unexpected ONNX KV cache layout")
        mapping = _byte_map()
        vocab = json.loads((directory / "tokenizer/vocab.json").read_bytes())
        self.words = {i: bytes(mapping[ch] for ch in s) for s, i in vocab.items()}

    def raw(self, ids):
        return b"".join(self.words.get(n, b"") for n in ids)

    def text(self, ids):
        if _ASR_TEXT in ids:
            ids = ids[ids.index(_ASR_TEXT) + 1:]
        return self.raw(ids).decode("utf8", "replace").strip()

    def rollback(self, ids):
        prefix = ids[:-5]
        while prefix and self.raw(prefix).decode("utf8", "replace").endswith("\ufffd"):
            prefix = prefix[:-1]
        return prefix

    def step(self, samples, prefix):
        features = logmel(samples)
        conv = self.conv.run(None, {"input_features": features})[0]
        # The convolution restarts its three stride-2 layers every 100 frames.
        groups, remainder = divmod(features.shape[1], 100)
        valid = min(conv.shape[1], groups * 13 + (remainder + 7) // 8)
        mask = np.arange(conv.shape[1])[None, :] < valid
        inputs = dict(input_features=conv, feature_attention_mask=mask)
        embedding = self.encoder.run(None, inputs)[0][:, :valid, :]
        ids = _BEFORE_AUDIO + [_AUDIO_PAD] * valid + _AFTER_AUDIO + prefix
        result = prefix.copy()
        max_tokens = min(112, max(32, round(len(samples) / 16000 * 9 + 21)))
        capacity = ((len(ids) + max_tokens + 15) // 16) * 16
        if capacity > 896:
            raise ValueError("Unsupported context length for the benchmark decoder")
        cache = {state.name: np.zeros((1, capacity, 8, 128), np.float32) for state in self.kv}
        start = 0
        for n in range(max_tokens):
            stop = start + len(ids)
            values = self.dec.run(None, dict(
                cache,
                input_ids=np.array([ids], dtype=np.int64),
                audio_features=embedding,
                attention_mask=np.ones((1, len(ids)), np.int64),
                cache_position=np.arange(start, stop, dtype=np.int64),
            ))
            next_id = int(np.argmax(values[0][0, -1]))
            if next_id in _EOS:
                break
            for state, delta in zip(cache.values(), values[1:], strict=True):
                state[:, start:stop, :, :] = delta
            result.append(next_id)
            start = stop
            ids = [next_id]
            del values
        return result, self.text(result), n + 1 == max_tokens
