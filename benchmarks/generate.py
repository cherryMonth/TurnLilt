"""Render TurnLilt's public benchmark recordings with offline Windows SAPI.

Example:
    python benchmarks/generate.py --output ../turnlilt-audio
"""

import argparse
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
SAMPLES_PER_MS = SAMPLE_RATE // 1000
FRAME = 10 * SAMPLES_PER_MS
ENGLISH_VOICE = "Microsoft Zira Desktop"
LEAD_MS = 100
TAIL_MS = 100
LINE_GAPS_MS = (280, 440, 220, 630, 310, 420, 290, 520, 360)
NOISE_SEED = 2026122307


def read_cases():
    return json.loads((HERE / "cases.json").read_text(encoding="utf-8"))


def speech_request(case, line):
    parts = []
    for text in filter(None, line.split("|")):
        voice = case["zh_voice"] if re.search("[一-鿿]", text) else ENGLISH_VOICE
        parts.append({"voice": voice, "text": text})
    culture = "en-US" if parts[0]["voice"] == ENGLISH_VOICE else "zh-CN"
    return {"parts": parts, "culture": culture, "rate": case["rate"]}


def render(cases):
    if os.name != "nt":
        raise RuntimeError("Rendering requires Windows with the named local SAPI voices")
    powershell = shutil.which("pwsh") or shutil.which("powershell.exe")
    if not powershell:
        raise RuntimeError("PowerShell was not found")
    requests = [speech_request(case, line) for case in cases for line in case["lines"]]
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-File", str(HERE / "voices.ps1")],
        input=json.dumps(requests, ensure_ascii=True).encode("ascii"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=180,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Local SAPI failed (exit {result.returncode})\n{detail}")
    payloads = result.stdout.splitlines()
    if len(payloads) != len(requests):
        raise RuntimeError("Unexpected number of local SAPI responses")
    pcm = iter(payloads)
    rendered = {}
    for case in cases:
        max_pause_ms = 280 if case["kind"] == "long" else 180
        rendered[case["id"]] = [
            trim_sapi(base64.b64decode(next(pcm), validate=True), max_pause_ms)
            for _ in case["lines"]
        ]
    return rendered


def trim_sapi(data, max_pause_ms):
    """Retain margins and shorten long gaps inside a single SAPI line."""
    signal = np.frombuffer(data, dtype="<i2")
    blocks = [signal[pos:pos + FRAME] for pos in range(0, signal.size, FRAME)]
    voiced = [i for i, block in enumerate(blocks) if np.any(np.abs(block.astype(np.int32)) > 50)]
    if not voiced:
        raise ValueError("No speech in local SAPI response")
    chunks = []
    start = max(0, voiced[0] - 2)
    edge = max_pause_ms // 20
    for prev, following in zip(voiced, voiced[1:]):
        if following - prev - 1 > 2 * edge:
            chunks.extend(blocks[start:prev + 1 + edge])
            start = following - edge
    chunks.extend(blocks[start:voiced[-1] + 3])
    return np.concatenate(chunks)


def silence(ms, *, dtype="<i2"):
    return np.zeros(SAMPLES_PER_MS * ms, dtype=dtype)


def compose(lines):
    pieces = [silence(LEAD_MS)]
    bounds = []
    cursor = len(pieces[0])
    for index, pcm in enumerate(lines):
        if index:
            gap = silence(LINE_GAPS_MS[index - 1])
            pieces.append(gap)
            cursor += len(gap)
        pieces.append(pcm)
        bounds.append((cursor, cursor + len(pcm)))
        cursor += len(pcm)
    pieces.append(silence(TAIL_MS))
    return np.concatenate(pieces), bounds


def frame_rms(audio, size):
    full = audio[:audio.size // size * size].reshape(-1, size)
    return np.sqrt(np.mean(full ** 2, axis=1))


def activity(pcm):
    """Use two consecutive 10 ms frames over the clean clip's RMS floor."""
    levels = frame_rms(pcm.astype(np.float64) / 32768, FRAME)
    active = levels > max(levels.max() * 0.026, 0.0003)
    runs = np.flatnonzero(active[:-1] & active[1:])
    if not runs.size:
        raise ValueError("Synthetic clip has no measurable speech")
    return int(runs[0] * FRAME), int((runs[-1] + 2) * FRAME)


def pick_point(audio, segment, *, quiet):
    start, stop = segment
    energies = frame_rms(audio[start:stop], 2 * FRAME)
    left, right = (0.30, 0.59) if quiet else (0.61, 0.81)
    candidates = np.arange(max(1, int(left * energies.size)), min(energies.size - 1, int(right * energies.size)))
    if not candidates.size:
        return (start + stop) // 2
    best = np.argmin(energies[candidates]) if quiet else np.argmax(energies[candidates])
    return start + int(candidates[best]) * 2 * FRAME + (FRAME if quiet else 0)


def insert_pauses(signal, pauses):
    audio = signal.copy()
    pieces = []
    cursor = 0
    for point, length in pauses:
        edge = min(96, point - cursor, audio.size - point)
        if edge:
            audio[point - edge:point] *= np.linspace(1, 0, edge)
            audio[point:point + edge] *= np.linspace(0, 1, edge)
        pieces.extend([audio[cursor:point], silence(length, dtype=np.float64)])
        cursor = point
    pieces.append(audio[cursor:])
    return np.concatenate(pieces)


def rms(signal):
    return np.sqrt(np.mean(signal ** 2))


def noise_bed(size, rng):
    fan = np.convolve(rng.standard_normal(size), np.exp(-np.arange(40) / 9), mode="same")
    noise = fan * (0.65 / rms(fan))
    click_time = np.arange(240) / SAMPLE_RATE
    click = np.exp(-click_time * 320) * (np.sin(2 * np.pi * 1600 * click_time)
                                        + 0.3 * np.sin(2 * np.pi * 3200 * click_time))
    for point in rng.integers(0, size - len(click), size=max(1, size // 4800)):
        noise[point:point + len(click)] += 1.8 * rng.uniform(0.5, 1) * click
    beep_time = np.arange(2100) / SAMPLE_RATE
    beep = np.hanning(len(beep_time)) * (np.sin(2 * np.pi * 750 * beep_time)
                                         + 0.45 * np.sin(2 * np.pi * 1150 * beep_time))
    for point in range(7520, size - len(beep), 6 * SAMPLE_RATE):
        noise[point:point + len(beep)] += 0.46 * beep
    return noise


def disturb(pcm, segments, index, *, long):
    signal = pcm.astype(np.float64) / 32768
    if long:
        pause_plan = ((1, 320), (4, 850), (7, 1600))
        drop_plan = ((3, 40), (6, 80), (8, 160))
    else:
        pause_plan = ((0, (250, 450, 700)[index % 3]),)
        drop_plan = ((0, (40, 60, 100)[index % 3]),)
    pauses = [(pick_point(signal, segments[line], quiet=True), ms) for line, ms in pause_plan]
    mixed = insert_pauses(signal, pauses)
    noise = noise_bed(len(mixed), np.random.default_rng(NOISE_SEED + index))
    target_db = (18, 12, 15)[index % 3]
    mixed += noise * (rms(mixed) / rms(noise) * 10 ** (-target_db / 20))
    mixed *= min(1, 0.98 / np.max(np.abs(mixed)))

    def align(sample):
        return sample + sum(ms * SAMPLES_PER_MS for point, ms in pauses if point <= sample)

    for line, ms in drop_plan:
        point = align(pick_point(signal, segments[line], quiet=False))
        mixed[point:point + ms * SAMPLES_PER_MS] = 0
    on, off = activity(pcm)
    return np.rint(mixed * 32768).astype("<i2"), (align(on), align(off))


def transcript(case):
    lines = [re.sub(r"\s+([，。！？、])", r"\1", line.replace("|", " ").strip()) for line in case["lines"]]
    return (" " if case["lang"] == "en" else "").join(lines)


def write_clip(root, case, variant, pcm, marks):
    key = f'{case["id"]}-{variant}'
    relative = f"audio/{key}.wav"
    data = pcm.astype("<i2", copy=False).tobytes()
    with wave.open(str(root / relative), "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
        audio.writeframes(data)
    on, off = marks
    return {
        "id": key,
        "file": relative,
        "text": transcript(case),
        "lang": case["lang"],
        "kind": case["kind"],
        "variant": variant,
        "source_id": case["id"],
        "on_ms": on / SAMPLES_PER_MS,
        "off_ms": off / SAMPLES_PER_MS,
        "sha256": sha256(data).hexdigest(),
    }


def generate(output, suite):
    root = output.expanduser().resolve()
    if root.is_relative_to(HERE.parent):
        raise ValueError("Choose an output directory outside the TurnLilt repository")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    corpus = read_cases()
    indexed = {row["id"]: (index, row) for index, row in enumerate(corpus["sources"])}
    keys = [row["source_id"] for row in corpus["pressure"]] if suite == "pressure" else list(indexed)
    rendered = render([indexed[key][1] for key in keys])
    (root / "audio").mkdir(parents=True)
    manifest = []
    for key in keys:
        index, case = indexed[key]
        pcm, bounds = compose(rendered[key])
        noisy, noisy_marks = disturb(pcm, bounds, index, long=case["kind"] == "long")
        manifest.append(write_clip(root, case, "clean", pcm, activity(pcm)))
        manifest.append(write_clip(root, case, "noisy", noisy, noisy_marks))
    manifest_file = root / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(keys)} source clips and {len(manifest)} WAV files: {manifest_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new or empty directory outside the repository")
    parser.add_argument("--suite", choices=("all", "pressure"), default="all", help="pick a source subset")
    args = parser.parse_args()
    try:
        generate(args.output, args.suite)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Fixture generation failed: {exc}\n")


if __name__ == "__main__":
    main()
