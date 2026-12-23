"""Run one bounded TurnLilt benchmark in a fresh process. See benchmarks/README.md."""

import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import secrets
import statistics
import threading
import time
import wave

from aiohttp.test_utils import TestClient, TestServer

from turnlilt.server import create_app

MIB = 1024 ** 2
PROBES = [
    "你好，今天过得怎么样？",
    "Take the next left.",
    "等等，我改主意了。",
    "先看地图，再去 A 点。",
    "I will stay here and wait.",
    "先别说话，我听一下脚步声。",
]


def load_cases(root):
    """Verify the external corpus before starting clocks. Keep PCM in memory."""
    root = root.resolve(strict=True)
    cases = json.loads((root / "manifest.json").read_bytes())
    if not isinstance(cases, list) or not 1 <= len(cases) <= 100:
        raise ValueError("Expected 1 to 100 benchmark cases")
    samples = {}
    for case in cases:
        key = case["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key) or key in samples:
            raise ValueError("Bad or duplicate sample ID")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", case["source_id"]):
            raise ValueError("Invalid source ID")
        if case["variant"] not in ("clean", "noisy") or case["lang"] not in ("zh", "mix", "en"):
            raise ValueError("Unexpected sample label")
        path = (root / case["file"]).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix.lower() != ".wav":
            raise ValueError("Expected a WAV inside the corpus directory")
        with wave.open(str(path), "rb") as reader:
            if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected 16 kHz mono PCM16")
            n = reader.getnframes()
            if not 0 < n <= 80 * 16000:
                raise ValueError("Invalid sample length")
            pcm = reader.readframes(n)
        if len(pcm) != n * 2 or sha256(pcm).hexdigest() != case["sha256"]:
            raise ValueError(f"Unexpected PCM digest for {key}")
        if not 0 <= case["on_ms"] < case["off_ms"] <= n / 16:
            raise ValueError(f"Bad voice window for {key}")
        samples[key] = pcm
    return cases, lambda case: samples[case["id"]]


class Resources:
    """Sample the process tree including the local HTTP client, service and review worker."""

    def __init__(self):
        import psutil

        self.ps = psutil
        self.root = psutil.Process()
        self.cores = psutil.cpu_count() or 1
        self.done = threading.Event()
        self.cpu = {}
        self.rss = []
        self.free = []
        self.errors = 0

    def sample(self):
        total = 0
        for proc in [self.root, *self.root.children(recursive=True)]:
            try:
                with proc.oneshot():
                    cost = proc.cpu_times()
                    total += proc.memory_info().rss
                    self.cpu[proc.pid, proc.create_time()] = cost.user + cost.system
            except self.ps.Error:
                self.errors += 1
        self.rss.append(total / MIB)
        self.free.append(self.ps.virtual_memory().available / MIB)

    def watch(self):
        while not self.done.wait(0.25):
            self.sample()

    def __enter__(self):
        self.sample()
        self.start_cpu = sum(self.cpu.values())
        self.start_wall = time.perf_counter()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self.sample()
        elapsed = time.perf_counter() - self.start_wall
        cpu = sum(self.cpu.values()) - self.start_cpu
        self.report = {
            "duration_s": round(elapsed, 3),
            "tree_cpu_seconds": round(cpu, 3),
            "tree_cpu_pct_machine": round(100 * cpu / elapsed / self.cores, 2),
            "rss_mean_mib": round(statistics.mean(self.rss), 1),
            "rss_peak_sample_mib": round(max(self.rss), 1),
            "min_available_ram_mib": round(min(self.free), 1),
            "sample_count": len(self.rss),
            "process_read_errors": self.errors,
            "tree_vram_mib": None,
        }


async def tts(client, token):
    rows = []
    for index, text in enumerate(PROBES):
        start = time.perf_counter()
        async with client.post(
            "/v1/speech", json={"text": text}, headers={"Authorization": "Bearer " + token}
        ) as response:
            response.raise_for_status()
            wav = await response.read()
        elapsed = time.perf_counter() - start
        with wave.open(io.BytesIO(wav), "rb") as audio:
            fmt = audio.getframerate(), audio.getnchannels(), audio.getsampwidth()
            if fmt != (48000, 2, 2) or not audio.getnframes():
                raise RuntimeError("Unexpected synthesis output")
            duration = audio.getnframes() / 48000
        rows.append({"probe": index, "cold": index == 0, "audio_s": round(duration, 4),
                     "elapsed_ms": round(elapsed * 1000, 2), "rtf": round(elapsed / duration, 4)})
    return {"rows": rows, "warm_median_ms": statistics.median(r["elapsed_ms"] for r in rows[1:]),
            "warm_median_rtf": statistics.median(r["rtf"] for r in rows[1:])}


def long_decode(cases, read_pcm):
    """One uninterrupted X-ASR stream per long file, without pacing or a second VAD."""
    from turnlilt.backends import Live, floats, prepare
    from .quality import distance

    start = time.perf_counter()
    model = prepare("x", 3)
    loaded = time.perf_counter() - start
    rows = []
    for case in cases:
        if case["kind"] != "long":
            continue
        pcm = read_pcm(case)
        start = time.perf_counter()
        decoder = Live(model)
        for pos in range(0, len(pcm), 1024):
            decoder.write(floats(pcm[pos:pos + 1024]))
        text = decoder.write([], finish=True)
        elapsed = time.perf_counter() - start
        errors, units = distance(case["text"], text, case["lang"])
        rows.append({
            "id": case["id"], "lang": case["lang"], "variant": case["variant"],
            "metric": "WER" if case["lang"] == "en" else "CER",
            "edits": errors, "units": units, "audio_s": len(pcm) / 32000,
            "decode_s": round(elapsed, 4), "rtf": round(elapsed * 32000 / len(pcm), 5),
        })
    if not rows:
        raise ValueError("The full fixture set is required for long-form decoding")
    return {"load_ms": round(loaded * 1000, 2), "rows": rows}


async def measure(args, cases, read_pcm):
    if args.suite == "long":
        return await asyncio.to_thread(long_decode, cases, read_pcm)
    token = secrets.token_urlsafe()
    if args.suite == "cancel":
        from turnlilt.stream import Connection
        from .cancel import run

        connections = []

        def observe(ws):
            connections.append(Connection(ws))
            return connections[-1]

        async with TestClient(TestServer(create_app(token, stream_factory=observe))) as client:
            return await run(client, token, cases, read_pcm, connections=connections)
    async with TestClient(TestServer(create_app(token))) as client:
        if args.suite == "tts":
            return await tts(client, token)
        if args.suite == "quality":
            from .quality import run
            if getattr(args, "humdial", None):
                cases = [dict(c, source_id=c["id"].split("-")[0]) for c in cases]
        else:
            from .streaming import run
        return await run(client, token, cases, read_pcm, policy=args.policy)


def environment():
    packages = {}
    for dist in ("pipecat-ai", "sherpa-onnx", "onnxruntime", "numpy", "transcribe-cpp",
                 "sentencepiece", "psutil", "aiohttp"):
        try:
            packages[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            packages[dist] = None
    return {"python": platform.python_version(), "os": platform.system(),
            "arch": platform.machine(), "logical_cpus": os.cpu_count(), "packages": packages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["quality", "stream", "long", "tts", "cancel"])
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--corpus", type=Path)
    audio.add_argument("--humdial", type=Path, help="Pre-segmented public subset for quality only")
    parser.add_argument("--policy", choices=["off", "auto", "always"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Pick another file.")
    if args.suite not in ("quality", "stream") and args.policy:
        parser.error("--policy applies only to quality and stream")
    args.policy = args.policy or ("always" if args.suite == "cancel" else "auto")
    if args.humdial and args.suite != "quality":
        parser.error("--humdial supplies clips for quality only")
    if args.suite != "tts" and not (args.corpus or args.humdial):
        parser.error("--corpus is required for this suite")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    if args.humdial:
        from .compare import humdial

        cases, read_pcm = humdial(args.humdial.joinpath)
    else:
        cases, read_pcm = load_cases(args.corpus) if args.corpus else ([], None)
    fingerprint = sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    output = {
        "format": 1, "suite": args.suite, "utc": datetime.now(timezone.utc).isoformat(),
        "corpus_sha256": fingerprint if cases else None, "environment": environment(),
    }
    with Resources() as resources:
        output["result"] = asyncio.run(measure(args, cases, read_pcm))
    output["resources"] = resources.report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.suite, resources.report)


if __name__ == "__main__":
    main()
