"""Whole-utterance WER and CER through the TurnLilt HTTP API.

Normalize both sides with NFKC and Unicode casefold. English WER uses
alphanumeric tokens, retaining medial apostrophes and digit separators.
Chinese and mixed-language CER counts Unicode code points after removing
whitespace, control/format characters, and punctuation, except dots or
commas between digits. Compare written digits literally after normalization.
For example, 三, three, and 3 are different, and 3.5 differs from 35.
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
import wave
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from aiohttp import ClientError

from turnlilt.api import MAX_BYTES

if TYPE_CHECKING:
    from aiohttp.test_utils import TestClient

_METRICS = {"en": "wer", "zh": "cer", "mix": "cer"}
_WORDS = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:'[^\W_]+)*")
_SAMPLE_RATE = 16_000


def _units(text: str, lang: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if lang == "en":
        return _WORDS.findall(normalized.replace("’", "'").replace("ʼ", "'"))
    if lang not in _METRICS:
        raise ValueError("Expected language 'en', 'zh', or 'mix'")
    return [
        ch for i, ch in enumerate(normalized)
        if (not ch.isspace() and unicodedata.category(ch)[0] not in ("C", "P"))
        or (
            ch in ".,"
            and 0 < i < len(normalized) - 1
            and normalized[i - 1].isdecimal()
            and normalized[i + 1].isdecimal()
        )
    ]


def _edits(a: list[str], b: list[str]) -> int:
    # Levenshtein with unit costs, using one row for the shorter sequence.
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, start=1):
        diagonal, row[0] = row[0], i
        for j, right in enumerate(b, start=1):
            above = row[j]
            row[j] = min(above + 1, row[j - 1] + 1, diagonal + (left != right))
            diagonal = above
    return row[-1]


def distance(ref: str, hyp: str, lang: str) -> tuple[int, int]:
    """Return the minimum edits and the number of normalized reference units."""
    reference = _units(ref, lang)
    return _edits(reference, _units(hyp, lang)), len(reference)


def _rate(edits: int, reference_units: int) -> float | None:
    return edits / reference_units if reference_units else None


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _metric_summary(rows: list[dict]) -> dict:
    speech = [row for row in rows if row["reference_units"]]
    paired = [row for row in speech if row["review_edits"] is not None]
    silence = [row for row in rows if not row["reference_units"]]
    silence_review = [row for row in silence if row["review_edits"] is not None]
    reference_units = sum(row["reference_units"] for row in speech)
    draft_edits = sum(row["draft_edits"] for row in speech)
    paired_units = sum(row["reference_units"] for row in paired)
    paired_draft = sum(row["draft_edits"] for row in paired)
    paired_review = sum(row["review_edits"] for row in paired)
    return {
        "cases": len(speech),
        "reference_units": reference_units,
        "draft_edits": draft_edits,
        "draft_rate": _rate(draft_edits, reference_units),
        "paired": {
            "cases": len(paired),
            "reference_units": paired_units,
            "draft_edits": paired_draft,
            "draft_rate": _rate(paired_draft, paired_units),
            "review_edits": paired_review,
            "review_rate": _rate(paired_review, paired_units),
        },
        "empty_reference": {
            "cases": len(silence),
            "draft_false_positives": sum(row["draft_edits"] > 0 for row in silence),
            "draft_insertions": sum(row["draft_edits"] for row in silence),
            "reviewed": len(silence_review),
            "review_false_positives": sum(row["review_edits"] > 0 for row in silence_review),
            "review_insertions": sum(row["review_edits"] for row in silence_review),
        },
    }


def _summary(rows: list[dict]) -> dict:
    measured = [row for row in rows if row["status"] == "ok"]
    warm = [row for row in measured if not row["cold_start"]]
    paired = [row for row in measured if row["review_edits"] is not None]
    delta = [row["review_edits"] - row["draft_edits"] for row in paired]
    elapsed = [row["elapsed_ms"] for row in warm]
    rtf = [row["rtf"] for row in warm]
    return {
        "cases": len(rows),
        "measured": len(measured),
        "skipped": sum(row["status"] == "skipped" for row in rows),
        "errors": sum(row["status"] == "error" for row in rows),
        "metrics": {
            metric: _metric_summary([row for row in measured if row["metric"] == metric])
            for metric in ("cer", "wer")
        },
        "review": {
            "reviewed": len(paired),
            "coverage": _rate(len(paired), len(measured)),
            "skipped": sum(row["review_state"] == "skipped" for row in measured),
            "unavailable": sum(row["review_state"] == "unavailable" for row in measured),
            "improved": sum(change < 0 for change in delta),
            "worsened": sum(change > 0 for change in delta),
            "unchanged": sum(change == 0 for change in delta),
        },
        "latency": {
            "count": len(warm),
            "p50_ms": _quantile(elapsed, 0.50),
            "p95_ms": _quantile(elapsed, 0.95),
            "p50_rtf": _quantile(rtf, 0.50),
            "p95_rtf": _quantile(rtf, 0.95),
        },
    }


async def _request(client: TestClient, headers: dict[str, str], pcm: bytes, row: dict):
    started = time.perf_counter()
    try:
        async with client.post("/v1/transcribe", headers=headers, data=pcm) as response:
            row["http_status"] = response.status
            if response.status != 200:
                row["reason"] = "http_error"
                await response.read()
                return None
            try:
                return await response.json()
            except (ValueError, ClientError, RecursionError):
                row["reason"] = "invalid_response"
                return None
    except (ClientError, OSError, TimeoutError):
        row["reason"] = "request_error"
        return None
    finally:
        row["elapsed_ms"] = (time.perf_counter() - started) * 1_000
        row["rtf"] = row["elapsed_ms"] / (1_000 * row["audio_seconds"])


def _score(row: dict, result: object, reference: list[str]):
    if not isinstance(result, dict) or not isinstance(result.get("draft"), str):
        row["reason"] = "invalid_response"
        return
    state, review = result.get("review_state"), result.get("review")
    if state not in ("skipped", "complete", "unavailable") or (
        state == "complete" and (not isinstance(review, str) or not review.strip())
    ):
        row["reason"] = "invalid_response"
        return
    score = result.get("score")
    if type(score) in (int, float) and 0 <= score <= 1:
        row["asr_score"] = score
    row["status"] = "ok"
    row["review_state"] = state
    row["draft_edits"] = _edits(reference, _units(result["draft"], row["lang"]))
    row["draft_rate"] = _rate(row["draft_edits"], row["reference_units"])
    if state == "complete":
        row["review_edits"] = _edits(reference, _units(review, row["lang"]))
        row["review_rate"] = _rate(row["review_edits"], row["reference_units"])


async def run(
    client: TestClient,
    token: str,
    cases: list[dict],
    read_pcm: Callable[[dict], bytes],
    *,
    policy: str = "auto",
) -> dict:
    """Measure an ordered batch with a fresh backend and anonymous case IDs.

    An HTTP attempt is timed from dispatch through reading the response. The
    first attempt is reported separately. Warm percentiles include later
    successful requests only. PCM reading and text scoring are outside timing.
    """
    if policy not in ("off", "auto", "always"):
        raise ValueError("Expected review policy 'off', 'auto', or 'always'")
    headers = {
        "Authorization": "Bearer " + token,
        "Content-Type": "application/octet-stream",
        "X-TurnLilt-Consent": "1",
        "X-TurnLilt-Review": policy,
    }
    rows = []
    by_variant, by_lang = defaultdict(list), defaultdict(list)
    cold_start = None
    for case in cases:
        lang, variant = case["lang"], case["variant"]
        reference = _units(case["text"], lang)
        row = dict.fromkeys((
            "reason", "audio_seconds", "elapsed_ms", "rtf", "http_status",
            "draft_edits", "draft_rate", "asr_score", "review_state", "review_edits", "review_rate",
        ))
        row.update(
            id=case["id"], source_id=case["source_id"], kind=case.get("kind"),
            variant=variant, lang=lang, metric=_METRICS[lang], status="error",
            reference_units=len(reference), cold_start=False,
        )
        rows.append(row)
        by_variant[variant].append(row)
        by_lang[lang].append(row)
        try:
            pcm = read_pcm(case)
        except (OSError, ValueError, EOFError, wave.Error):
            row["reason"] = "pcm_unavailable"
            continue
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2:
            row["reason"] = "invalid_pcm"
            continue
        row["audio_seconds"] = len(pcm) / (2 * _SAMPLE_RATE)
        if len(pcm) > MAX_BYTES:
            row.update(status="skipped", reason="over_26_seconds")
            continue
        row["cold_start"] = cold_start is None
        result = await _request(client, headers, pcm, row)
        if row["reason"] is None:
            _score(row, result, reference)
        if row["cold_start"]:
            cold_start = {
                key: row[key]
                for key in ("id", "status", "reason", "audio_seconds", "elapsed_ms", "rtf", "http_status")
            }
    return {
        "policy": policy,
        "cases_total": len(rows),
        "rows": rows,
        "cold_start": cold_start,
        "summary": {
            "overall": _summary(rows),
            "by_variant": {group: _summary(items) for group, items in by_variant.items()},
            "by_lang": {group: _summary(items) for group, items in by_lang.items()},
        },
    }
