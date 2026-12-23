"""Fixture generation checks with a SAPI stand-in and optional generated WAVs."""

from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import wave

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("turnlilt_benchmark_generate", ROOT / "benchmarks" / "generate.py")
assert SPEC is not None and SPEC.loader is not None
fixture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixture)


def synthetic_line():
    period = np.arange(4800) / fixture.SAMPLE_RATE
    samples = np.rint(3000 * np.sin(2 * np.pi * 550 * period)).astype("<i2")
    return np.concatenate([fixture.silence(20), samples, fixture.silence(20)])


def check_manifest(root, sources):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 2 * len(sources)
    expected = {f"{key}-{variant}" for key in sources for variant in ("clean", "noisy")}
    assert {row["id"] for row in manifest} == expected
    by_id = {row["id"]: row for row in manifest}
    for row in manifest:
        assert row.keys() == {
            "id", "file", "text", "lang", "kind", "variant", "source_id", "on_ms", "off_ms", "sha256"
        }
        assert row["file"] == f'audio/{row["id"]}.wav'
        assert row["lang"] in {"zh", "en", "mix"}
        assert row["kind"] in {"barge", "backchannel", "quiet", "long"}
        assert row["text"] and "|" not in row["text"]
        with wave.open(str(root / row["file"]), "rb") as audio:
            assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
            pcm = audio.readframes(audio.getnframes())
        assert hashlib.sha256(pcm).hexdigest() == row["sha256"]
        assert 0 <= row["on_ms"] < row["off_ms"] <= len(pcm) / 32
        if row["variant"] == "clean":
            assert fixture.activity(np.frombuffer(pcm, dtype="<i2")) == (
                row["on_ms"] * 16, row["off_ms"] * 16
            )
        else:
            clean = by_id[f'{row["source_id"]}-clean']
            for key in ("source_id", "text", "kind", "lang"):
                assert clean[key] == row[key]
            assert row["on_ms"] == clean["on_ms"]
            assert row["off_ms"] > clean["off_ms"]
            assert row["sha256"] != clean["sha256"]
    return by_id


def test_public_cases_and_frozen_pressure_selection():
    corpus = fixture.read_cases()
    cases = {row["id"]: row for row in corpus["sources"]}
    assert len(cases) == len(corpus["sources"]) == 42
    assert Counter(row["kind"] for row in cases.values()) == {
        "barge": 24, "backchannel": 6, "quiet": 6, "long": 6
    }
    assert Counter(row["lang"] for row in cases.values()) == {"zh": 26, "en": 7, "mix": 9}
    pressure = [(row["source_id"], row["variant"]) for row in corpus["pressure"]]
    assert pressure == [
        ("barge10", "clean"), ("barge07", "clean"), ("barge08", "clean"),
        ("backchannel01", "clean"), ("barge15", "noisy"), ("barge23", "clean"),
        ("barge24", "noisy"), ("backchannel05", "clean"), ("barge01", "clean"),
        ("barge03", "noisy"), ("quiet05", "clean"), ("barge14", "clean"),
        ("barge20", "noisy"), ("barge19", "clean"), ("barge02", "clean"),
        ("backchannel06", "clean"),
    ]
    assert all(ident in cases for ident, _ in pressure)
    english_then_chinese = fixture.speech_request(cases["backchannel05"], cases["backchannel05"]["lines"][0])
    assert english_then_chinese["culture"] == "en-US"
    assert [part["voice"] for part in english_then_chinese["parts"]] == [
        fixture.ENGLISH_VOICE, cases["backchannel05"]["zh_voice"]
    ]


def test_clip_trim_and_activity_keep_two_sample_windows():
    line = np.concatenate([fixture.silence(200), synthetic_line(), fixture.silence(200)])
    trimmed = fixture.trim_sapi(line.tobytes(), 180)
    assert 300 * 16 < len(trimmed) < len(line)
    on, off = fixture.activity(trimmed)
    assert (on, off) == (20 * 16, 320 * 16)


@pytest.mark.parametrize("long,lines,extra_ms", [(False, 1, 450), (True, 10, 2770)])
def test_disturbance_is_seeded_and_aligns_clean_activity(long, lines, extra_ms):
    pcm, bounds = fixture.compose([synthetic_line() for _ in range(lines)])
    clean_on, clean_off = fixture.activity(pcm)
    first, marks = fixture.disturb(pcm, bounds, 1, long=long)
    second, repeated_marks = fixture.disturb(pcm, bounds, 1, long=long)
    assert first.tobytes() == second.tobytes()
    assert marks == repeated_marks == (clean_on, clean_off + extra_ms * 16)
    assert len(first) == len(pcm) + extra_ms * 16
    assert np.count_nonzero(first[:clean_on]) > 0
    assert int(np.max(np.abs(first.astype(np.int32)))) < 32767
    other_seed, _ = fixture.disturb(pcm, bounds, 4, long=long)
    assert len(first) == len(other_seed)
    assert first.tobytes() != other_seed.tobytes()


def test_pressure_generator_writes_paired_wavs_and_refuses_overwrite(monkeypatch, tmp_path):
    corpus = fixture.read_cases()
    expected = [row["source_id"] for row in corpus["pressure"]]

    def render(cases):
        assert [row["id"] for row in cases] == expected
        return {row["id"]: [synthetic_line() for _ in row["lines"]] for row in cases}

    monkeypatch.setattr(fixture, "render", render)
    fixture.generate(tmp_path, "pressure")
    check_manifest(tmp_path, expected)
    with pytest.raises(ValueError, match="new or empty"):
        fixture.generate(tmp_path, "pressure")


def test_optional_sapi_artifacts_match_manifest():
    root = os.environ.get("TURNLILT_BENCHMARK_AUDIO")
    if not root:
        pytest.skip("Set TURNLILT_BENCHMARK_AUDIO to the generated full-suite directory")
    corpus = fixture.read_cases()
    manifest = check_manifest(Path(root), [row["id"] for row in corpus["sources"]])
    for item in corpus["sources"]:
        clean = manifest[f'{item["id"]}-clean']
        if item["kind"] == "long":
            assert 45000 <= clean["off_ms"] - clean["on_ms"] < 85000
