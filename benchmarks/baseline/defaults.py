"""Native CPU reproductions of two local ASR paths, without a browser or LLM."""

import asyncio
from collections import deque
import hashlib
import time

import numpy as np
import onnxruntime as ort

from benchmarks.compare import sense_voice
from turnlilt.backends import floats, model_path

from .weights import configured_path, verify

_AIRI_PRELOAD = "3e1c128c7fdb00c18636a3e68889bd75e55bbf779a5a980a1d08b1ec1d098c2a"
_AIRI_VAD = "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808"
_OLVT_VAD = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"


def _airi_model():
    import sherpa_onnx

    root = model_path("xasr")
    # Match the exact concatenation order of Sherpaw's preload.data.
    packed = hashlib.sha256()
    for name in ("decoder.onnx", "encoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        with (root / name).open("rb") as source:
            while block := source.read(1024 * 1024):
                packed.update(block)
    if packed.hexdigest() != _AIRI_PRELOAD:
        raise ValueError("X-ASR assets differ from the pinned Sherpaw preload")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(root / "encoder.int8.onnx"),
        decoder=str(root / "decoder.onnx"),
        joiner=str(root / "joiner.int8.onnx"),
        tokens=str(root / "tokens.txt"),
        num_threads=1,
        provider="cpu",
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=20.0,
        modeling_unit="",
        decoding_method="greedy_search",
    )


class Baseline:
    """One preloaded model with fresh VAD and recognition state per test case."""

    def __init__(self, key):
        self.arm = key
        if key == "olvt":
            path = configured_path("TL_FRONT") / "libs" / "silero_vad_v5.onnx"
            verify(path, _OLVT_VAD)
            self.model = sense_voice(configured_path("TL_VT"), configured_path("SV_ROOT"))
            self.rev = "OLVT 3afa410 + frontend 06a659b, native Silero V5 + verified OLVT class"
        elif key == "airi":
            path = configured_path("TURNLILT_AIRI_VAD")
            verify(path, _AIRI_VAD)
            self.model = _airi_model()
            self.rev = "AIRI v0.16.2 native CPU reproduction, hearing local Sherpaw 0.3.0, no LLM"
        else:
            raise ValueError(f"Unknown reference path: {key}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.vad = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def session(self, callback, diag):
        session_type = Olvt if self.arm == "olvt" else Airi
        return session_type(self, callback, diag)

    async def close(self):
        self.model = self.vad = None


class _Session:
    def __init__(self, host, callback, diag):
        self.model = host.model
        self.vad = host.vad
        self.callback = callback
        self.diag = diag
        self.positive = self.low = 0
        self.state = np.zeros((2, 1, 128), np.float32)

    def probability(self, samples):
        if len(samples) != 512:
            raise ValueError("Expected 32 ms of PCM at 16 kHz")
        out, self.state = self.vad.run(
            None, {"input": samples[None], "state": self.state, "sr": self.rate}
        )
        return out.item()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def send(self, kind, text=""):
        await self.callback(dict(event=kind, text=text))


class Olvt(_Session):
    """The frontend completes a segment before invoking the offline recognizer."""

    rate = np.array([16000], np.int64)

    def __init__(self, host, callback, diag):
        super().__init__(host, callback, diag)
        self.audio = deque(maxlen=20)
        self.jobs = []
        self.lock = asyncio.Lock()

    async def __aexit__(self, *exc):
        await asyncio.gather(*self.jobs)

    async def transcribe(self, samples):
        async with self.lock:
            start = time.perf_counter()
            text = await self.model.async_transcribe_np(samples)
            ms = round((time.perf_counter() - start) * 1000, 2)
            self.diag.append(dict(ms=ms, duration=len(samples) / 16))
            if text.strip():
                await self.send("draft", text)
            await self.send("segment-stop")

    async def push(self, pcm):
        samples = floats(pcm)
        p = self.probability(samples)
        if p >= 0.50:
            if not self.positive:
                self.audio = deque(self.audio)  # Keep the pre-roll, lift its length limit.
                await self.send("authorized")
            self.positive += 1
            self.low = 0
        elif p < 0.35 and self.positive:
            self.low += 1
        self.audio.append(samples)
        if self.low >= 35:
            if self.positive >= 9:
                job = asyncio.create_task(self.transcribe(np.concatenate(self.audio)))
                self.jobs.append(job)
            else:
                self.diag.append(dict(rejected=self.positive))
                await self.send("segment-stop")
            self.audio = deque(maxlen=20)
            self.positive = self.low = 0


class Airi(_Session):
    """Use Sherpaw sentence snapshots while the outer VAD keeps the input open."""

    rate = np.array(16000, np.int64)

    def __init__(self, host, callback, diag):
        super().__init__(host, callback, diag)
        self.audio = deque(maxlen=12)
        self.stream = None

    def feed(self, samples):
        if samples is None:
            self.stream.input_finished()
        else:
            self.stream.accept_waveform(16000, samples)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
        text = self.model.get_result(self.stream).strip()
        if text:
            self.sentences[self.index] = text
        if samples is not None and self.model.is_endpoint(self.stream):
            self.index += 1
            self.model.reset(self.stream)
        combined = ""
        for item in self.sentences.values():
            if combined and combined[-1].isascii() and item[0].isascii() and item[0].isalnum():
                combined += " "
            combined += item
        return combined

    async def push(self, pcm):
        samples = floats(pcm)
        p = self.probability(samples)
        if self.stream is None:
            if p < 0.60:
                self.audio.append(samples)
                return
            await self.send("authorized")
            self.stream = self.model.create_stream()
            self.sentences = {}
            self.index = 1
            self.previous = ""
            # 360 ms of preceding audio, kept separate from this trigger frame.
            lead = np.concatenate(self.audio)[-5760:] if self.audio else np.empty(0, np.float32)
            self.audio.append(samples)
            samples = np.concatenate([lead, samples])
        else:
            self.audio.append(samples)
        if p >= 0.18:
            self.positive += 1
            self.low = 0
        else:
            self.low += 1
        text = await asyncio.to_thread(self.feed, samples)
        if text and text != self.previous:
            await self.send("live", text)
            self.previous = text
        if self.low * 32 >= 1200:
            if self.positive * 32 >= 300:
                final = await asyncio.to_thread(self.feed, None)
                if final:
                    await self.send("draft", final)
            else:
                self.diag.append(dict(rejected=self.positive))
            await self.send("segment-stop")
            self.stream = None
            self.positive = self.low = 0
