"""The released score tables must be reproducible without audio or models."""

import json

import pytest

from benchmarks.baseline import report


def candidate(suite):
    """Build a valid event timeline for the compact counts in the published archive."""
    run = report.read_archive(suite)["x"]
    for row in run["rows"]:
        events = [["authorized", 1]] * row["drafts"]
        if row["first_ms"] is not None:
            events.append(["live", row["on"] + row["first_ms"]])
        if row["drafts"]:
            events.append(["draft", row["off"] + row["first_done_ms"]])
        if row["drafts"] == 2:
            events.append(["draft", row["off"] + row["latency"]])
        events += [["segment-stop", row["off"] + row["latency"]]] * row["drafts"] if row["drafts"] else []
        row["events"] = sorted(events, key=lambda e: e[1])
    return run


def test_single_thread_replay_preserves_per_clip_scores_and_controls():
    data = json.loads((report.ARCHIVE.parent / "stream-threads" / "metrics.json").read_bytes())
    for suite in ("real", "game"):
        original = report.read_archive(suite)["x"]
        run = data[suite]
        archive = json.loads((report.ARCHIVE / f"{suite}.json").read_bytes())
        assert run["signature"] == archive["signature"]
        assert run["columns"] == archive["columns"]
        run["rows"] = [
            {**item, **dict(zip(run["columns"], counts, strict=True))}
            for item, counts in zip(archive["inputs"], run["rows"], strict=True)
        ]
        report.validate(run, suite, archived=True)
        for before, after in zip(original["rows"], run["rows"], strict=True):
            for field in ("id", "errors", "drafts"):
                assert before[field] == after[field]
            assert report.single(before) == report.single(after)
        assert run["resources"]["tree_cpu_pct_machine"] < original["resources"]["tree_cpu_pct_machine"]

    service = json.loads((report.ARCHIVE / "service.json").read_bytes())
    current, old = data["stream"], service["stream"]
    assert current["synthetic_sha256"] == service["synthetic_sha256"]
    assert current["settings"] == old["settings"]
    for before, after in zip(old["samples"], current["samples"], strict=True):
        for field in ("id", "expected_control", "segmentation", "control", "correct_control"):
            assert before[field] == after[field]


def test_rebuild_published_tables():
    assert report.render() + "\n" == (report.ARCHIVE / "tables.md").read_text(encoding="utf8")
    for suite, size in [("real", 45), ("game", 16)]:
        for run in report.read_archive(suite).values():
            assert len(run["rows"]) == size
            assert not any({"ref", "text", "events", "diag"} & row.keys() for row in run["rows"])
    assert "1172 / 1211 | 23/28" in report.render()


@pytest.mark.parametrize("real,game", [(True, False), (False, True), (True, True)])
def test_compare_each_or_both_inputs(tmp_path, real, game):
    x, g = tmp_path / "candidate.json", tmp_path / "game.json"
    x.write_text(json.dumps(candidate("real")), encoding="utf8")
    g.write_text(json.dumps(candidate("game")), encoding="utf8")
    result = report.render(x if real else None, g if game else None)
    assert ("AIRI 本地 | 24 | -28.7 | +3" in result) == real
    assert ("OLVT 本地 | 15 | -135.2 | +1" in result) == game
    assert result.count("CPU 差值") == real + game


@pytest.mark.parametrize("fault", [
    "order", "policy", "review", "latency", "missing", "first", "earlier",
    "nan", "inf", "negative_cpu", "errors", "drafts", "audio",
])
def test_invalid_runs_cannot_be_ranked(fault, tmp_path):
    current = candidate("game")
    row = current["rows"][0]
    if fault == "order":
        current["rows"].reverse()
    elif fault == "policy":
        current["policy"] = "auto"
    elif fault == "review":
        row["events"].append(["review", 9000])
    elif fault == "latency":
        row["latency"] = 0
    elif fault == "missing":
        current["rows"].pop()
    elif fault == "first":
        row["first_done_ms"] = None
    elif fault == "earlier":
        row["events"][0][1] = -1
    elif fault in ("nan", "inf"):
        current["resources"]["tree_cpu_pct_machine"] = float(fault)
    elif fault == "negative_cpu":
        current["resources"]["tree_cpu_seconds"] = -8
    elif fault == "audio":
        row["pcm"] = "changed"
    else:
        row[fault] = -1
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(current), encoding="utf8")
    with pytest.raises(ValueError):
        report.render(game_candidate=path)


def test_no_shared_single_drafts_cannot_produce_a_speedup():
    early = dict(drafts=1, latency=-50, errors=0, lang="zh")
    split = dict(early, drafts=2, latency=5)
    missed = dict(early, drafts=0, latency=None, errors=3)
    baseline = [dict(early, latency=100)] * 3
    assert report._delta([early, split, missed], baseline)[:4] == (0, "—", "-3", "+3")
