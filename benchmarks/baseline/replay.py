"""Replay fixed 16 kHz audio through one warmed local frontend per process."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import psutil

from benchmarks.quality import distance
from benchmarks.run import Resources
from benchmarks.streaming import _distribution
from turnlilt.binding import SoloSettings, SoloVoice

from .fixtures import Clip, PACKET_BYTES, SAMPLE_RATE, dataset
from .signature import SIGNATURES, signature

ARMS = ("airi", "olvt", "x", "sv", "m6", "m17")
EXTERNAL = {"airi", "olvt"}
END_MS = {"airi": 1200, "olvt": 1120}
EVENTS = {"authorized", "segment-stop", "preview", "live", "draft", "end", "unknown"}


def score(clip: Clip, events, lag, diagnostics):
    """Keep counters and times. Never copy event text or any input audio into the report."""
    if any(name not in EVENTS for name, _, _ in events):
        raise RuntimeError(f"Unexpected event or review during {clip.id}")
    if sum(e == "authorized" for e, _, _ in events) != sum(e == "segment-stop" for e, _, _ in events):
        raise RuntimeError(f"Unbalanced segments for {clip.id}")
    row = clip.metadata()
    drafts = [(t, text) for name, t, text in events if name == "draft" and text.strip()]
    partials = [t for name, t, text in events if name in ("live", "preview") and text.strip()]
    separator = " " if clip.lang == "en" else ""
    output = separator.join(text for _, text in drafts)
    errors, units = distance(clip.ref, output, clip.lang)
    return dict(
        row, errors=errors, units=units, chars=len(output), drafts=len(drafts),
        latency=round(drafts[-1][0] - row["off"], 2) if drafts else None,
        first_ms=round(partials[0] - row["on"], 2) if partials else None,
        live_early=bool(partials and partials[0] < row["off"]), partial_count=len(partials),
        first_done_ms=round(drafts[0][0] - row["off"], 2) if drafts else None,
        arrivals=_distribution(lag), events=[[e, t] for e, t, _ in events], diag=diagnostics,
    )


async def replay(arm, host, clip: Clip):
    events, diagnostics, lag = [], [], []
    opened = closed = 0
    start = perf_counter()

    async def notify(message):
        nonlocal opened, closed
        timestamp = round((perf_counter() - start) * 1000, 2)
        name = message["event"]
        opened += name == "authorized"
        closed += name == "segment-stop"
        events.append((name, timestamp, message.get("text", "")))

    if arm in EXTERNAL:
        session = host.session(notify, diagnostics)
    else:
        session = host.session(SoloSettings(policy="off", review=False), notify, authorized=True)
        host.diag = diagnostics

    audio = clip.padded()
    async with session as stream:
        start = perf_counter()
        for pos in range(0, len(audio), PACKET_BYTES):
            deadline = start + (pos + PACKET_BYTES) / (2 * SAMPLE_RATE)
            await asyncio.sleep(max(0, deadline - perf_counter()))
            lag.append(1000 * (perf_counter() - deadline))
            await stream.push(audio[pos:pos + PACKET_BYTES])

        # Only the frontend can decide the boundary. Drain in-flight work without forcing a final.
        async with asyncio.timeout(24):
            await asyncio.sleep(0.055)
            while opened > closed:
                await asyncio.sleep(0.015)

    return score(clip, events, lag, diagnostics)


def _primary_revision():
    """Identify the benchmarked local source without assuming a particular Git checkout."""
    import turnlilt.binding
    import turnlilt.engine
    import turnlilt.backends.asr

    source = sha256()
    for module in (turnlilt.binding, turnlilt.engine, turnlilt.backends.asr):
        source.update(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return "TurnLilt X-ASR source " + source.hexdigest()


async def run(arm, warm, trials):
    if psutil.virtual_memory().available < 5 * 2**30:
        raise MemoryError("Need 5 GiB of available RAM for a baseline run")
    start = perf_counter()
    if arm in EXTERNAL:
        from .defaults import Baseline

        host = Baseline(arm)
    else:
        host = SoloVoice()
    try:
        if arm in EXTERNAL:
            revision = host.rev
        elif arm == "x":
            host.prepare(review=False)
            revision = _primary_revision()
        else:
            from .adapters import install

            revision = install(arm, host)
        loaded = round(perf_counter() - start, 2)
        warmup = await replay(arm, host, warm)
        if not warmup["drafts"]:
            raise RuntimeError("Warmup produced no transcript")

        rows = []
        with Resources() as resources:
            for index, clip in enumerate(trials, 1):
                rows.append(await replay(arm, host, clip))
                if index % 6 == 0 or index == len(trials):
                    print(f"{arm} {index}/{len(trials)}", flush=True)
                if psutil.virtual_memory().available < 2500 * 1024**2:
                    raise MemoryError("Insufficient memory to continue")
        if getattr(host, "checker", None) is not None:
            raise RuntimeError("A second recognizer was started")
        return dict(
            arm=arm, revision=revision, policy="off", end_ms=END_MS.get(arm, 1088),
            load_incl_check=loaded, warm=warmup, rows=rows, resources=resources.report,
        )
    finally:
        try:
            await host.close()
        finally:
            if arm in ("sv", "m6", "m17"):
                from .adapters import uninstall

                uninstall(host)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--corpus", type=Path, required=True, help="Full generated TurnLilt corpus")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--humdial", type=Path, help="Directory containing test/ or hdNNN.* files")
    source.add_argument("--game", action="store_true", help="Use the fixed 16 game inputs instead")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists. Choose a fresh file.")
    warm, trials = dataset(args.corpus, args.humdial)
    report = asyncio.run(run(args.arm, warm, trials))
    digest = signature(report["rows"])
    if digest != SIGNATURES["game" if args.game else "real"]:
        print("Input differs from the frozen reference. Do not compare across corpora.")
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(payload + "\n")
    print(f"Input signature {digest}")


if __name__ == "__main__":
    main()
