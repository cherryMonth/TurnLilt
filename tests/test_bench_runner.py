"""Integrity and reproducibility checks for the public benchmark entry point."""

from hashlib import sha256
import json
from pathlib import Path
import wave

import pytest

from benchmarks.run import load_cases
from benchmarks.summary import paired, summarize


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


def test_paired_tables_match_reports_and_reject_mismatched_inputs(tmp_path):
    folder = Path(__file__).resolve().parents[1] / "benchmarks/results"
    assert paired(folder) + "\n" == (folder / "paired.md").read_text(encoding="utf8")
    for name, review in (("humdial", "humdial-review"), ("synthetic", "quality")):
        data = json.loads((folder / f"paired-{name}.json").read_bytes())
        other = json.loads((folder / f"{review}.json").read_bytes())
        clips = [r for r in other["result"]["rows"] if r["status"] == "ok"]
        assert all(r["tl"]["errors"] == c["draft_edits"] for r, c in zip(data["rows"], clips, strict=True))
        assert all(not r[m]["has_tag"] and r[m]["ms"] > 0 for r in data["rows"] for m in ("sv", "tl"))
    metrics = tmp_path / "paired-humdial.json"
    metrics.write_bytes((folder / metrics.name).read_bytes())
    target = tmp_path / "humdial-review.json"
    report = json.loads((folder / target.name).read_bytes())
    report["result"]["rows"].reverse()
    target.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="segment order"):
        paired(tmp_path)
    report["corpus_sha256"] = "different"
    target.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="review run"):
        paired(tmp_path)


def test_cross_table_excludes_insertions_against_empty_references(tmp_path):
    folder = Path(__file__).resolve().parents[1] / "benchmarks/results"
    for name in ("quality-off", "quality", "stream", "long", "tts", "cancel"):
        path = folder / (name + ".json")
        report = json.loads(path.read_bytes())
        if name == "quality":
            report["result"]["rows"].append(dict(status="ok", lang="zh", variant="clean",
                                                  draft_edits=5, reference_units=0))
        (tmp_path / path.name).write_text(json.dumps(report))
    assert summarize(tmp_path) == summarize(folder)


def test_humdial_reference_erratum_is_reflected_in_both_archives():
    from benchmarks.quality import _summary

    folder = Path(__file__).resolve().parents[1] / "benchmarks/results"
    note = json.loads((folder / "humdial-pause-erratum.json").read_bytes())
    paired_run = json.loads((folder / "paired-humdial.json").read_bytes())
    review = json.loads((folder / "humdial-review.json").read_bytes())
    assert note["new_corpus_sha256"] == paired_run["corpus_sha256"] == review["corpus_sha256"]
    assert note["old_corpus_sha256"] != note["new_corpus_sha256"]
    clipped = {r["id"]: r for r in paired_run["rows"]}
    rows = {r["id"]: r for r in review["result"]["rows"]}
    assert len(rows) == len(clipped) == 65
    assert {r["id"] for r in note["cases"]} == {key for key, r in clipped.items() if r["kind"] == "pause"}
    for change in note["cases"]:
        row, other = rows[change["id"]], clipped[change["id"]]
        assert change["old_units"] - change["units"] == (5 if row["lang"] == "zh" else 1)
        assert change["units"] == row["reference_units"] == other["units"]
        assert change["after"]["tl"] == row["draft_edits"] == other["tl"]["errors"]
        assert change["after"]["sv"] == other["sv"]["errors"]
        assert change["after"]["review"] == row["review_edits"]
    assert _summary(list(rows.values())) == review["result"]["summary"]["overall"]
