"""Build a Markdown comparison from the checked-in or locally generated metrics."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def paired(directory):
    """Recompute both local comparisons without importing the speech stack."""
    lines = ["# 同一段音频的两路整句识别", "",
             "每路先预热一次。耗时从异步调用到拿到文字，单位 ms。P95 用最近秩。"
             "中文与混说为字符错误率，英文为词错误率。详见[实验条件](../protocol.md)。"]
    pairs = (("humdial", "HumDial 公开录音切片", 65, "humdial-review"),
             ("synthetic", "合成短句及其扰动版", 72, "quality"))
    for name, label, count, review_name in pairs:
        data = json.loads((directory / f"paired-{name}.json").read_bytes())
        review = json.loads((directory / f"{review_name}.json").read_bytes())
        rows = data["rows"]
        if (not data["corpus_sha256"] or data["corpus_sha256"] != review["corpus_sha256"]
                or review["suite"] != "quality" or review["result"]["policy"] != "auto"):
            raise ValueError(f"Mismatched review run for {name}")
        checked = [r for r in review["result"]["rows"] if r["status"] == "ok"]
        if (len(rows) != count or len(checked) != count or len({r["id"] for r in rows}) != count
                or any((r["id"], r["lang"], r["variant"], r["units"]) !=
                       (c["id"], c["lang"], c["variant"], c["reference_units"])
                       for r, c in zip(rows, checked))):
            raise ValueError(f"Unexpected segment order or sample count for {name}")
        lines.extend(["", f"## {label}", "", "|分组|段数|听澜首遍|VTuber 的 SenseVoice|",
                      "|---|---:|---:|---:|"])
        for lang in ("zh", "mix", "en"):
            group = [r for r in rows if r["lang"] == lang]
            if not group:
                continue
            units = sum(r["units"] for r in group)
            scores = []
            for model in ("tl", "sv"):
                errors = sum(r[model]["errors"] for r in group)
                scores.append(f"{errors} / {units} ({errors / units:.2%})")
            lines.append(f"|{lang}|{len(group)}|{'|'.join(scores)}|")
        costs = [sorted(r[k]["ms"] for r in rows) for k in ("tl", "sv")]
        for title, fn in (("P50", median), ("P95", lambda x: x[math.ceil(0.95 * len(x)) - 1])):
            lines.append(f"|{title} ms|{count}|{fn(costs[0]):.1f}|{fn(costs[1]):.1f}|")
        better = sum(r["tl"]["errors"] < r["sv"]["errors"] for r in rows)
        worse = sum(r["tl"]["errors"] > r["sv"]["errors"] for r in rows)
        diff = sum(r["tl"]["errors"] != c["draft_edits"] for r, c in zip(rows, checked))
        lines.extend(["", f"听澜首遍编辑数较少 {better} 段，持平 {count - better - worse} 段，较多 {worse} 段。"
                      f"另跑 HTTP 按需复核时，首遍编辑数有 {diff} 段与上述结果不同。", "",
                      "|返回候选的子集|段数|初稿错误率|候选错误率|", "|---|---:|---:|---:|"])
        candidates = [c for c in checked if c["review_edits"] is not None]
        for lang in ("zh", "mix", "en"):
            group = [c for c in candidates if c["lang"] == lang]
            if not group:
                continue
            n = sum(c["reference_units"] for c in group)
            start, end = (sum(c[k] for c in group) for k in ("draft_edits", "review_edits"))
            lines.append(f"|{lang}|{len(group)}|{start} / {n} ({start/n:.2%})|{end} / {n} ({end/n:.2%})|")
        improved = sum(c["review_edits"] < c["draft_edits"] for c in candidates)
        worsened = sum(c["review_edits"] > c["draft_edits"] for c in candidates)
        wait = [c["elapsed_ms"] for c in checked if not c["cold_start"]]
        lines.extend(["", f"候选 {len(candidates)} / {count}，改善 {improved}，"
                      f"持平 {len(candidates)-improved-worsened}，变差 {worsened}。"
                      f"HTTP 自动复核策略排除首个请求，后续 {len(wait)} 次中位用时 {median(wait):.1f} ms，含跳过复核的请求。"])
        for state, title in (("complete", "实际返回候选"), ("skipped", "跳过复核")):
            times = [c["elapsed_ms"] for c in checked if not c["cold_start"] and c["review_state"] == state]
            if times:
                lines.append(f"\n- {title} {len(times)} 次，HTTP 中位用时 {median(times):.1f} ms。")
    return "\n".join(lines)


def summarize(directory):
    def load(name):
        return json.loads((directory / (name + ".json")).read_bytes())

    reports = {name: load(name) for name in ("quality-off", "quality", "long", "stream", "cancel", "tts")}
    corpus = {report["corpus_sha256"] for key, report in reports.items() if key != "tts"}
    if len(corpus) != 1 or not next(iter(corpus)):
        raise ValueError("Use one complete fixture manifest for all comparisons")
    for key, report in reports.items():
        if report["suite"] != key.removesuffix("-off") or report["format"] != 1:
            raise ValueError(f"Wrong result type for {key}")

    quality = reports["quality"]["result"]
    baseline = reports["quality-off"]["result"]
    if (quality["policy"], baseline["policy"]) != ("auto", "off"):
        raise ValueError("Use auto and off policies in the named files")
    if reports["stream"]["result"]["policy"] != "auto":
        raise ValueError("Expected auto review for stream.json")
    lines = ["## 整句 API", "", "|复核|成功 / 尝试|首请求 ms|后续 P50 ms|后续 P95 ms|后续 RTF 中位|",
             "|---|---:|---:|---:|---:|---:|"]

    for group in (baseline, quality):
        total = group["summary"]["overall"]
        latency = total["latency"]
        count = total["measured"] + total["errors"]
        if not latency["count"]:
            raise ValueError("No warm latency samples")
        lines.append(f"|{group['policy']}|{total['measured']} / {count}|"
                     f"{group['cold_start']['elapsed_ms']:.1f}|{latency['p50_ms']:.1f}|"
                     f"{latency['p95_ms']:.1f}|{latency['p50_rtf']:.3f}|")

    lines.extend(["", "## 按语言和录音条件计分", "",
                  "|输入|语种|条件|条数|指标|错误数 / 参考单元|初稿错误率|",
                  "|---|---|---|---:|---|---:|---:|"])
    for label, rows, edits, units in (
        ("整句", [row for row in quality["rows"] if row["status"] == "ok"], "draft_edits", "reference_units"),
        ("长段", reports["long"]["result"]["rows"], "edits", "units"),
    ):
        for lang in ("zh", "mix", "en"):
            for variant in ("clean", "noisy"):
                subset = [r for r in rows if r["lang"] == lang and r["variant"] == variant and r[units]]
                errors = sum(r[edits] for r in subset)
                n = sum(r[units] for r in subset)
                if n:
                    metric = "WER" if lang == "en" else "CER"
                    lines.append(f"|{label}|{lang}|{variant}|{len(subset)}|{metric}|"
                                 f"{errors} / {n}|{errors / n:.2%}|")
    lines.extend(["", "## 同一句复核对照", "",
                  "|指标|复核条数|参考单元|初稿错误率|复核错误率|",
                  "|---|---:|---:|---:|---:|"])
    total = quality["summary"]["overall"]
    for metric, stats in total["metrics"].items():
        paired = stats["paired"]
        if paired["reference_units"]:
            lines.append(f"|{metric.upper()}|{paired['cases']}|{paired['reference_units']}|"
                         f"{paired['draft_rate']:.2%}|{paired['review_rate']:.2%}|")
    review = total["review"]
    lines.extend(["", f"返回候选 {review['reviewed']} 句，错误减少 {review['improved']} 句，"
                  f"持平 {review['unchanged']} 句，增加 {review['worsened']} 句。"
                  f"跳过 {review['skipped']} 句，不可用 {review['unavailable']} 句。"])

    stream = reports["stream"]["result"]["summary"]
    controls = stream["controls"]
    lines.extend(["", "## 实时回放", "",
                  "|客户端收到的信号|有效样本|P50 ms|P95 ms|",
                  "|---|---:|---:|---:|"])
    for key, title in (
        ("pause_signal_onset_ms", "起声到暂停信号"),
        ("first_text_onset_ms", "起声到首段文字，含预览"),
        ("first_live_onset_ms", "起声到常规流式文字"),
        ("draft_after_offset_ms", "停声到单份非早切初稿"),
        ("review_after_draft_ms", "初稿到复核"),
        ("review_after_offset_ms", "停声到复核"),
        ("interrupt_signal_onset_ms", "起声到确认打断"),
    ):
        stats = stream["timing_ms"][key]
        if stats["n"]:
            lines.append(f"|{title}|{stats['n']}|{stats['p50']:.1f}|{stats['p95']:.1f}|")
    lines.extend(["", f"计划 {stream['total']} 句，实际送入 {stream['attempted']} 句。"
                  f"播放控制正确 {controls['correct']} 句，错误 {controls['incorrect']} 句，"
                  f"无法评分 {controls['unscorable']} 句。提前截断 {stream['early_cut']} 句，"
                  f"无法配对 {stream['unassigned']} 组。"])
    cancel = reports["cancel"]["result"]
    tts = reports["tts"]["result"]
    lines.extend(["", "## 取消与发声", "",
                  f"- 单次复核取消到停止回执 {cancel['stop_ack_ms']} ms，"
                  f"到允许重新听写 {cancel['stop_to_reopen_ms']} ms。"
                  f"回执时进程{'已' if cancel['worker_reaped_at_ack'] else '尚未'}回收，"
                  f"收到复核结果 {cancel['reviews_received']} 份。",
                  f"- 合成完整 WAV 首次 {tts['rows'][0]['elapsed_ms']:.1f} ms，"
                  f"后续 {len(tts['rows']) - 1} 次中位 {tts['warm_median_ms']:.1f} ms，"
                  f"RTF 中位 {tts['warm_median_rtf']:.4f}。"])
    lines.extend(["", "## 本地进程树采样", "",
                  "|任务|墙钟秒|平均 CPU 占整机|平均 RSS MiB|采样峰值 RSS MiB|",
                  "|---|---:|---:|---:|---:|"])
    for key, report in reports.items():
        r = report["resources"]
        lines.append(f"|{key}|{r['duration_s']:.1f}|{r['tree_cpu_pct_machine']:.2f}%|"
                     f"{r['rss_mean_mib']:.1f}|{r['rss_peak_sample_mib']:.1f}|")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--paired", action="store_true", help="Compare the paired ASR runs and review subsets")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = paired(args.directory) if args.paired else summarize(args.directory)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as output:
            output.write(report + "\n")
    else:
        print(report)
