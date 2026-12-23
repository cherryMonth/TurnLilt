"""Integrity and reproducibility checks for the public benchmark entry point."""

from hashlib import sha256
import json
from pathlib import Path
import wave

import pytest

from benchmarks.run import load_cases
from benchmarks.summary import summarize


def fixture(root):
    pcm = bytes(3200)
    with wave.open(str(root / "sample.wav"), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        file.writeframes(pcm)
    return {"id": "case-clean", "file": "sample.wav", "source_id": "case",
            "variant": "clean", "kind": "barge", "lang": "zh", "text": "你好",
            "on_ms": 1, "off_ms": 99, "sha256": sha256(pcm).hexdigest()}


def test_pcm_validation(tmp_path):
    entry = fixture(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([entry]))
    cases, reader = load_cases(tmp_path)
    assert reader(cases[0]) == bytes(3200)
    for rows in ([entry, entry], [{**entry, "off_ms": 101}], [{**entry, "sha256": "0"*64}]):
        manifest.write_text(json.dumps(rows))
        with pytest.raises(ValueError):
            load_cases(tmp_path)


def test_audio_stays_in_corpus(tmp_path):
    entry = fixture(tmp_path)
    child = tmp_path / "inputs"
    child.mkdir()
    (child / "manifest.json").write_text(json.dumps([{**entry, "file": "../sample.wav"}]))
    with pytest.raises(ValueError):
        load_cases(child)


def test_published_tables_and_score_denominators():
    folder = Path(__file__).resolve().parents[1] / "benchmarks/results"
    assert summarize(folder) + "\n" == (folder / "tables.md").read_text(encoding="utf8")
    for suite in ("quality", "quality-off"):
        result = json.loads((folder / f"{suite}.json").read_bytes())["result"]
        rows = [r for r in result["rows"] if r["status"] == "ok"]
        overall = result["summary"]["overall"]
        assert len(rows) == overall["measured"]
        for metric, stats in overall["metrics"].items():
            selected = [r for r in rows if r["metric"] == metric and r["reference_units"]]
            assert sum(r["draft_edits"] for r in selected) == stats["draft_edits"]
            assert sum(r["reference_units"] for r in selected) == stats["reference_units"]
            paired = [r for r in selected if r["review_state"] == "complete"]
            assert sum(r["reference_units"] for r in paired) == stats["paired"]["reference_units"]
            assert sum(r["review_edits"] for r in paired) == stats["paired"]["review_edits"]
            assert sum(r["draft_edits"] for r in paired) == stats["paired"]["draft_edits"]


def test_stream_sample_relationships():
    path = Path(__file__).resolve().parents[1] / "benchmarks/results/stream.json"
    result = json.loads(path.read_bytes())["result"]
    rows = result["samples"]
    valid = [r for r in rows if r["timing_ms"]["draft_after_offset_ms"] is not None]
    assert all(r["segmentation"] == "single" and not r["early_cut_signals"] for r in valid)
    assert len(valid) == result["summary"]["timing_ms"]["draft_after_offset_ms"]["n"]
    assert sum(r["correct_control"] is True for r in rows) == result["summary"]["controls"]["correct"]
