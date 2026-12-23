"""The local-v1 corpus. Timing marks and transcripts are confined to the scorer."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import random
import wave

import numpy as np

from benchmarks.generate import disturb
from benchmarks.quality import distance
from benchmarks.run import load_cases
from benchmarks.streaming import BYTES_PER_MS, LEAD_MS, PACKET_SAMPLES, _select

from .signature import SIGNATURES, signature

PACKET_BYTES = 2 * PACKET_SAMPLES
TRAILING_MS = 1856
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Clip:
    id: str
    src: str
    kind: str
    group: str
    lang: str
    ref: str
    pcm: bytes
    on: float
    off: float

    def padded(self):
        audio = bytes(LEAD_MS * BYTES_PER_MS) + self.pcm + bytes(TRAILING_MS * BYTES_PER_MS)
        return audio + bytes(-len(audio) % PACKET_BYTES)

    def metadata(self):
        audio = self.padded()
        return {
            "id": self.id, "src": self.src, "kind": self.kind, "group": self.group,
            "lang": self.lang, "pcm": sha256(audio).hexdigest(),
            "reference": sha256(self.ref.encode()).hexdigest(),
            "on": LEAD_MS + self.on, "off": LEAD_MS + self.off,
            "audio_ms": len(audio) / BYTES_PER_MS, "units": distance(self.ref, "", self.lang)[1],
        }


def _speech(root: Path, name: str, index: int):
    """Read one annotated segment from the original tree or the numbered local cache."""
    base = root / name
    if not base.with_suffix(".json").exists():
        base = root / f"hd{index:03d}"
    annotation, audio = (base.with_suffix(ext).resolve(strict=True) for ext in (".json", ".wav"))
    if not annotation.is_relative_to(root) or not audio.is_relative_to(root):
        raise ValueError("HumDial input outside corpus")
    segments = json.loads(annotation.read_bytes())["speech_segments"]
    if not segments:
        raise ValueError(f"Empty dialogue {index}")
    ordinal = 0 if index % 4 == 0 else len(segments) - 1
    part = segments[ordinal]
    start = int(part["xmin"] * SAMPLE_RATE)
    stop = int(part["xmax"] * SAMPLE_RATE)
    offset = max(0, start - 1920)
    with wave.open(str(audio), "rb") as reader:
        frames = reader.getnframes()
        if reader.getparams()[:3] != (1, 2, SAMPLE_RATE) or not 0 < frames <= 120 * SAMPLE_RATE:
            raise ValueError(f"Unexpected audio format or duration for dialogue {index}")
        # Annotations can extend up to 20 ms beyond the physical end of the recording.
        if not (0 <= start < frames and start < stop <= frames + 320):
            raise ValueError(f"Invalid interval for dialogue {index}")
        count = min(frames, stop + 1920) - offset
        reader.setpos(offset)
        pcm = reader.readframes(count)
    lang = "zh" if name.split("/")[1] == "cn_test_nondev" else "en"
    ref = part["text"].strip().replace("[break]", " ")
    if len(pcm) != count * 2 or count > 26 * SAMPLE_RATE or not distance(ref, "", lang)[1]:
        raise ValueError(f"Unscorable dialogue {index}")
    source = f"new{index:03d}"
    return Clip(
        f"{source}-{ordinal}", source, name.split("/")[2], "hd", lang, ref, pcm,
        (start - offset) / 16, min(len(pcm) / BYTES_PER_MS, (stop - offset) / 16),
    )


def _controls():
    rng = np.random.default_rng(7801)
    signals = (
        bytes(64000),
        np.rint(rng.normal(0, 240, 48000)).astype("<i2").tobytes(),
        bytes(32000) + np.array([8000], dtype="<i2").tobytes() + bytes(32000),
    )
    for index, pcm in enumerate(signals):
        yield Clip(f"control{index}", f"ctl{index}", "control", "control", "zh", "",
                   pcm, 0, len(pcm) / BYTES_PER_MS)


def _real(root):
    root = root.resolve(strict=True)
    names = Path(__file__).with_name("humdial.txt").read_text(encoding="ascii").splitlines()
    if len(names) != 56 or len(set(names)) != 56:
        raise ValueError("Expected the fixed HumDial index")
    # Seven categories, two languages, four source dialogues per cell.
    # Use the first segment of dialogue 1 and the last segment of dialogue 2.
    clips = [_speech(root, name, i) for i, name in enumerate(names) if i % 4 in (0, 1)]
    noisy = []
    for j, clip in enumerate(clips):
        if j % 4 in (0, 3):
            samples = np.frombuffer(clip.pcm, dtype="<i2")
            mixed, _ = disturb(samples, [(0, len(samples))], 700 + j, long=False)
            noisy.append(replace(
                clip, id=clip.id + "-noise", group="noise", pcm=mixed.tobytes(),
                off=clip.off + (len(mixed) - len(samples)) / 16,
            ))
    trials = clips + noisy + list(_controls())
    random.Random(203).shuffle(trials)
    if signature(item.metadata() for item in trials) != SIGNATURES["real"]:
        raise ValueError("Unexpected v1 HumDial audio, references, labels or ordering")
    return trials


def dataset(corpus: Path, humdial: Path | None):
    """Return one excluded warmup and the exact replay sequence."""
    items, read_pcm = load_cases(corpus)
    by_id = {item["id"]: item for item in items}

    def materialize(key):
        if key not in by_id:
            raise ValueError(f"Missing fixture {key}. Use the full generated corpus.")
        item = by_id[key]
        return Clip(key, item["source_id"], item["kind"], item["variant"], item["lang"],
                    item["text"], read_pcm(item), item["on_ms"], item["off_ms"])

    if humdial is None:
        warm = materialize("barge04-clean")
        trials = [materialize(clip.id) for clip in _select(items, read_pcm)]
        if len(trials) != 16 or any(row.id == warm.id for row in trials):
            raise ValueError("Expected 16 pressure clips and an independent warmup")
        return warm, trials
    warm = replace(materialize("barge01-clean"), id="warm", src="warm", kind="warm", group="warm")
    return warm, _real(humdial)
