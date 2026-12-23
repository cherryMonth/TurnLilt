"""Qwen3-ASR two-second chunks with a single sequential decoder worker."""

from collections import deque
from time import perf_counter

import numpy as np

CHUNK = 32000


class Incremental:
    """A single segment. Each decode sees only audio already received."""

    def __init__(self, host):
        self.host = host
        self.model = host.primary
        self.audio = []
        self.n = self.scheduled = self.done = 0
        self.ids = []
        self.diag = host.diag
        self.t0 = perf_counter()
        self.jobs = deque()
        self.latest = ""

    def step(self, samples, kind):
        start = perf_counter()
        prefix = self.model.rollback(self.ids) if self.done >= 2 else []
        self.ids, text, cap = self.model.step(samples, prefix)
        self.done += 1
        self.diag.append(dict(
            audio_ms=len(samples) / 16,
            kind=kind,
            began=round((start - self.t0) * 1000, 2),
            cost=round((perf_counter() - start) * 1000, 2),
            prefix=len(prefix),
            tokens=len(self.ids),
            limit=cap,
        ))
        return text

    def submit(self, limit, kind):
        samples = np.concatenate(self.audio)[:limit]
        self.jobs.append(self.host.pool.submit(self.step, samples, kind))
        self.scheduled = limit

    def write(self, samples, finish=False):
        if len(samples):
            self.audio.append(samples)
            self.n += len(samples)
        while self.n >= self.scheduled + CHUNK:
            self.submit(self.scheduled + CHUNK, "chunk")
        if finish and self.n > self.scheduled:
            self.submit(self.n, "flush")
        while self.jobs and (finish or self.jobs[0].done()):
            self.latest = self.jobs.popleft().result(timeout=20)
        if finish:
            if self.jobs or self.scheduled != self.n or not self.done:
                raise RuntimeError("Incomplete Qwen3-ASR segment")
            self.diag[-1]["close_ms"] = self.n / 16
        return self.latest
