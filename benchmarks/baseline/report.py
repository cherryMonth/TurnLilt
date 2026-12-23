"""Recompute the v1 paired report from public counts, using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .signature import SIGNATURES, signature

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "baseline-v1"
ANCHORS = ("airi", "olvt", "x")
LABELS = {
    "airi": "AIRI 本地", "olvt": "OLVT 本地", "x": "听澜 X-ASR",
    "sv": "听澜 SenseVoice", "m6": "Qwen3-ASR 0.6B", "m17": "Qwen3-ASR 1.7B",
    "candidate": "本轮候选",
}
CHANGES = {f"barge{n:02d}" for n in (1, 2, 7, 8, 10, 14, 15, 19, 20, 23, 24)}
EVENTS = {"authorized", "segment-stop", "preview", "live", "draft", "end", "unknown"}


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _read(path):
    def finite(s):
        return _number(float(s))

    return json.loads(path.read_bytes(), parse_float=finite, parse_constant=finite)


def _events(row):
    """Check a new run against its event timestamps before discarding the trace."""
    if row.get("review_requested") or row.get("review"):
        raise ValueError("Review was enabled in a replay row")
    counts = {"authorized": 0, "segment-stop": 0}
    times, partials = [], []
    previous = 0
    for event, timestamp in row["events"]:
        if event not in EVENTS or _number(timestamp) < previous:
            raise ValueError("Unexpected event, review or reversed clock")
        previous = timestamp
        if event in counts:
            counts[event] += 1
        if counts["segment-stop"] > counts["authorized"]:
            raise ValueError("Segment stopped before it opened")
        if event == "draft":
            if len(times) >= counts["authorized"]:
                raise ValueError("Draft without a matching segment")
            times.append(round(timestamp - row["off"], 2))
        if event in ("preview", "live"):
            partials.append(round(timestamp - row["on"], 2))
    if (counts["authorized"] != counts["segment-stop"] or len(times) > counts["authorized"]
            or row["drafts"] != len(times) or row["first_ms"] != next(iter(partials), None)
            or row["first_done_ms"] != next(iter(times), None)
            or row["latency"] != next(reversed(times), None)):
        raise ValueError("Timing or count inconsistent with replay events")


def validate(run, suite, *, archived=False):
    rows = run["rows"]
    if (run["policy"] != "off" or run.get("review") or run.get("settings", {}).get("review")
            or signature(rows) != SIGNATURES[suite]):
        raise ValueError("Expected review off and the frozen input signature in replay order")
    resources = run["resources"]
    cpu = _number(resources["tree_cpu_pct_machine"])
    peak = _number(resources["rss_peak_sample_mib"])
    if not 0 <= cpu <= 100 or peak <= 0 or resources.get("process_read_errors", 0):
        raise ValueError("Invalid or incomplete resource samples")
    if _number(resources["duration_s"]) <= 0 or _number(resources["tree_cpu_seconds"]) < 0:
        raise ValueError("Invalid resource timing")
    if not archived and "warm" in run:
        _events(run["warm"])
    for row in rows:
        if not archived:
            _events(row)
        if any(type(row[k]) is not int or row[k] < 0 for k in ("drafts", "errors")):
            raise ValueError("Invalid count")
        first, last = row["first_done_ms"], row["latency"]
        if row["first_ms"] is not None and _number(row["first_ms"]) < -row["on"]:
            raise ValueError("Partial arrived before capture")
        if row["drafts"] == 0:
            if first is not None or last is not None or row["errors"] != row["units"]:
                raise ValueError("A missing draft must count as deletions and have no timing")
        elif not -row["off"] <= _number(first) <= _number(last) or (row["drafts"] == 1 and first != last):
            raise ValueError("Invalid first or last draft timing")


def read_archive(suite):
    data = _read(ARCHIVE / f"{suite}.json")
    names = ANCHORS if suite == "game" else (*ANCHORS, "sv", "m6", "m17")
    if data["signature"] != SIGNATURES[suite] or set(data["runs"]) != set(names):
        raise ValueError("Incomplete v1 archive")
    for run in data["runs"].values():
        run["rows"] = [
            {**item, **dict(zip(data["columns"], counts, strict=True))}
            for item, counts in zip(data["inputs"], run["rows"], strict=True)
        ]
        validate(run, suite, archived=True)
    return data["runs"]


def single(row):
    return row["drafts"] == 1 and row["latency"] >= 0


def correct(row):
    return single(row) and not row["errors"]


def _times(numbers):
    times = sorted(numbers)
    if not times:
        return "—"
    return f"{median(times):.0f} / {times[math.ceil(len(times) * 0.95) - 1]:.0f}"


def _edits(rows, lang):
    return sum(r["errors"] for r in rows if r["lang"] == lang)


def _rate(rows, lang):
    units = sum(r["units"] for r in rows if r["lang"] == lang)
    edits = _edits(rows, lang)
    return f"{edits}/{units} ({100 * edits / units:.2f}%)" if units else "—"


def _table(headers, body):
    lines = ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in body)
    return "\n".join(lines)


def _summary(rows):
    eligible = [r for r in rows if single(r)]
    return (
        f"{len(eligible)}/{len(rows)}", _times(r["latency"] for r in eligible),
        f"{sum(map(correct, rows))}/{len(rows)}", sum(r["drafts"] > 1 for r in rows),
        sum(not r["drafts"] for r in rows),
        sum(r["drafts"] > 0 and r["first_done_ms"] < 0 for r in rows),
        *(_rate(rows, lang) for lang in ("zh", "en", "mix")),
    )


def _delta(rows, base):
    differences = [
        row["latency"] - ref["latency"]
        for row, ref in zip(rows, base, strict=True) if single(row) and single(ref)
    ]
    counts = [f"{sum(map(correct, rows)) - sum(map(correct, base)):+d}"]
    for lang in ("zh", "en", "mix"):
        counts.append(f"{_edits(rows, lang) - _edits(base, lang):+d}"
                      if any(r["lang"] == lang for r in rows) else "—")
    return (len(differences), f"{median(differences):+.1f}" if differences else "—", *counts)


def _sections(suite, candidate):
    runs = read_archive(suite)
    if candidate is not None:
        current = _read(candidate)
        validate(current, suite)
        runs["candidate"] = current

    if suite == "real":
        groups = {
            "真人对话 · 28 段": lambda r: r["group"] == "hd",
            "同源加噪 · 14 段": lambda r: r["group"] == "noise",
        }
        title = "真人、扰动和无语音对照"
    else:
        groups = {
            "游戏指令与附和 · 16 段": lambda r: True,
            "其中改口、撤销与指令转向 · 11 段": lambda r: r["src"] in CHANGES,
        }
        title = "合成游戏语音"
    yield "## " + title
    for label, include in groups.items():
        subset = {k: [r for r in run["rows"] if include(r)] for k, run in runs.items()}
        yield "### " + label
        yield _table(
            ("路径", "单稿", "P50 / P95 ms", "一次交对", "拆稿", "无稿", "早交",
             "中文 CER", "英文 WER", "混说 CER"),
            ((LABELS[key], *_summary(rows)) for key, rows in subset.items()),
        )
        if candidate is not None:
            yield _table(
                ("候选减参照", "共同单稿", "逐句差中位 ms", "交对数差", "中文错字差",
                 "英文错词差", "混说错字差"),
                ((LABELS[k], *_delta(subset["candidate"], subset[k])) for k in ANCHORS),
            )

    yield "### " + title + " · 进程树资源"
    headers = ["路径", "平均 CPU", "峰值 RSS MiB"]
    values = []
    for key, run in runs.items():
        resource = run["resources"]
        values.append([LABELS[key], f"{resource['tree_cpu_pct_machine']:.2f}%",
                       f"{resource['rss_peak_sample_mib']:.1f}"])
        if suite == "real":
            values[-1].append(sum(r["drafts"] for r in run["rows"] if r["group"] == "control"))
    if suite == "real":
        headers.append("3 段无语音误出稿数")
    yield _table(headers, values)
    if candidate is not None:
        current = runs["candidate"]["resources"]
        diff = []
        for key in ANCHORS:
            ref = runs[key]["resources"]
            diff.append([LABELS[key],
                         f"{current['tree_cpu_pct_machine'] - ref['tree_cpu_pct_machine']:+.2f}",
                         f"{current['rss_peak_sample_mib'] - ref['rss_peak_sample_mib']:+.1f}"])
        yield _table(("候选减参照", "CPU 差值（百分点）", "峰值 RSS 差值 MiB"), diff)


def render(candidate=None, game_candidate=None):
    sections = [
        "# 本地语音基准 v1",
        "固定参照为 AIRI 桌面推荐的本地 Sherpaw 配置、OLVT 默认分段与 SenseVoice、"
        "听澜 ba25949 的 X-ASR。均关闭复核。两款外部应用按原生 CPU 组件重放，"
        "不含完整客户端或云端改写。",
        "单稿要求只交一稿且不早于标注话尾，延迟从话尾算到该稿到达。"
        "早交统计首稿早于话尾，可与拆稿重叠。一次交对还要求全文编辑数为零。"
        "全量错误率保留拆稿、早交和无稿，顺序拼接后计编辑数。改口只检查逐字转写。",
        "每条路径分别预热后统计整个回放进程树。平均 CPU 以整机为 100%，"
        "常驻内存每 250 ms 采样。扰动副本与原录音共享来源，不增加独立样本数。",
    ]
    if candidate is not None or game_candidate is not None:
        sections.append("差值均为候选减参照。延迟只纳入双方都满足单稿条件的同一句，"
                        "交对数与错误数比较覆盖全组。")
    return "\n\n".join([*sections, *_sections("real", candidate), *_sections("game", game_candidate)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, help="One matching 45-input replay JSON")
    parser.add_argument("--game-candidate", type=Path, help="One matching 16-input game JSON")
    args = parser.parse_args(argv)
    try:
        print(render(args.candidate, args.game_candidate))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
