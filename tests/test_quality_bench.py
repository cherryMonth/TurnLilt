from __future__ import annotations

import asyncio
import json
import secrets
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from benchmarks import quality
from turnlilt import Transcript
from turnlilt.api import MAX_BYTES
from turnlilt.server import create_app


@pytest.mark.parametrize(
    "ref,hyp,lang,expected",
    [
        ("Hello, WORLD!", "ｈｅｌｌｏ world", "en", (0, 2)),
        ("I don’t know", "I don't know", "en", (0, 3)),
        ("three red apples", "3 red apples", "en", (1, 3)),
        ("take ３．５", "take 35", "en", (1, 2)),
        ("今 天，真好。", "今天真好", "zh", (0, 4)),
        ("你开Ａ组 １２", "你开a组13", "mix", (1, 6)),
        ("温度是３．５", "温度是35", "mix", (1, 6)),
        ("标点，", "", "zh", (2, 2)),
        ("　… ", "无", "zh", (1, 0)),
        ("a b c", "x a b z", "en", (2, 3)),
    ],
)
def test_distance_normalizes_and_counts_units(ref, hyp, lang, expected):
    assert quality.distance(ref, hyp, lang) == expected


def make_case(id, text, pcm, *, lang="zh", variant="clean", kind="barge"):
    return {
        "id": id, "source_id": "pair_" + id, "variant": variant, "lang": lang, "kind": kind,
        "text": text, "path": "private/path.wav", "pcm": pcm,
    }


def test_whole_utterance_quality_uses_paired_reviews_and_real_route(monkeypatch):
    class Backend:
        def __init__(self):
            self.calls = []

        async def transcribe(self, pcm, *, consent, review):
            assert consent is True
            assert review == "always"
            self.calls.append((pcm[0], len(pcm)))
            return {
                1: Transcript("hello there", 0.33, "hello world", "complete"),
                2: Transcript("一二三四", 0.83, "一二三再", "complete"),
                3: Transcript("one two three four five six seven eight", 0.9),
                4: Transcript("计划 A 组", 0.2, "计划 C 组", "complete"),
                5: Transcript("声", None, None, "unavailable"),
                6: Transcript("", None),
            }[pcm[0]]

        async def close(self):
            pass

    def pcm(marker, size=32_000):
        return bytes([marker, 0]) * (size // 2)

    cases = [
        make_case("long", "长", pcm(9, MAX_BYTES + 2), kind="long"),
        make_case("en1", "hello world", pcm(1), lang="en"),
        make_case("zh1", "一二三四", pcm(2), variant="noisy"),
        make_case("en2", "one two three four five six seven eight", pcm(3), lang="en"),
        make_case("mix1", "计划 B 组", pcm(4), lang="mix", variant="noisy"),
        make_case("silence", "", pcm(5), kind="quiet"),
        make_case("boundary", "计界", pcm(6, MAX_BYTES), kind="long"),
        make_case("bad_pcm", "损坏", b"\x00"),
    ]

    times = iter((0, 1, 2, 2.25, 3, 3.5, 4, 4.75, 5, 6, 7, 9))
    monkeypatch.setattr(quality, "time", SimpleNamespace(perf_counter=lambda: next(times)))

    async def exercise():
        token = secrets.token_urlsafe()
        backend = Backend()
        async with TestClient(TestServer(create_app(token, backend=backend))) as client:
            report = await quality.run(client, token, cases, lambda case: case["pcm"], policy="always")
        assert backend.calls == [(1, 32_000), (2, 32_000), (3, 32_000), (4, 32_000), (5, 32_000), (6, MAX_BYTES)]
        return report

    result = asyncio.run(exercise())
    assert result["cases_total"] == 8
    rows = {row["id"]: row for row in result["rows"]}
    assert rows["long"]["status"] == "skipped"
    assert rows["long"]["reason"] == "over_26_seconds"
    assert rows["long"]["audio_seconds"] > 26
    assert rows["long"]["elapsed_ms"] is None
    assert not rows["long"]["cold_start"]
    assert rows["boundary"]["audio_seconds"] == 26
    assert rows["boundary"]["draft_rate"] == 1
    assert rows["bad_pcm"]["reason"] == "invalid_pcm"
    assert rows["en1"]["draft_rate"] == 0.5
    assert rows["en1"]["asr_score"] == 0.33
    assert rows["en1"]["review_rate"] == 0
    assert rows["en2"]["review_rate"] is None
    assert rows["zh1"]["review_rate"] == 0.25
    assert rows["silence"]["draft_edits"] == 1 and rows["silence"]["draft_rate"] is None
    assert result["cold_start"]["id"] == "en1"
    assert result["cold_start"]["elapsed_ms"] == 1_000

    summary = result["summary"]
    overall = summary["overall"]
    assert overall["measured"] == 6
    assert overall["skipped"] == 1
    assert overall["errors"] == 1
    assert overall["review"] == {
        "reviewed": 3, "coverage": 0.5, "skipped": 2, "unavailable": 1,
        "improved": 1, "worsened": 1, "unchanged": 1,
    }
    assert overall["latency"] == {
        "count": 5, "p50_ms": 750, "p95_ms": pytest.approx(1_800),
        "p50_rtf": 0.5, "p95_rtf": pytest.approx(0.95),
    }
    wer = overall["metrics"]["wer"]
    assert wer["draft_rate"] == 0.1
    assert wer["paired"]["draft_rate"] == 0.5
    assert wer["paired"]["review_rate"] == 0
    cer = overall["metrics"]["cer"]
    assert cer["reference_units"] == 10 and cer["draft_rate"] == 0.3
    assert cer["empty_reference"]["draft_false_positives"] == 1
    assert summary["by_variant"]["noisy"]["review"]["reviewed"] == 2
    assert summary["by_lang"]["mix"]["metrics"]["cer"]["draft_rate"] == 0.25
    assert "private/path.wav" not in json.dumps(result)
    assert "hello world" not in json.dumps(result, ensure_ascii=False)
    assert "计划 C 组" not in json.dumps(result, ensure_ascii=False)


def test_http_and_missing_pcm_errors_are_reported_without_response_or_path():
    async def exercise():
        async def fixture(request):
            pcm = await request.read()
            if pcm == b"\x01\x00":
                return web.Response(text="private server detail", status=503)
            return web.json_response({"draft": "private draft", "review_state": "complete"})

        def read_pcm(case):
            if case["id"] == "missing":
                raise FileNotFoundError("private path")
            return case["pcm"]

        app = web.Application()
        app.router.add_post("/v1/transcribe", fixture)
        cases = [
            make_case("missing", "未就绪", None),
            make_case("http", "错误", b"\x01\x00"),
            make_case("malformed", "错误", b"\x02\x00"),
        ]
        async with TestClient(TestServer(app)) as client:
            return await quality.run(client, secrets.token_urlsafe(), cases, read_pcm)

    result = asyncio.run(exercise())
    assert [row["reason"] for row in result["rows"]] == ["pcm_unavailable", "http_error", "invalid_response"]
    assert result["cold_start"]["http_status"] == 503
    assert result["summary"]["overall"]["errors"] == 3
    assert result["summary"]["overall"]["review"]["coverage"] is None
    assert result["summary"]["overall"]["latency"]["p50_ms"] is None
    assert result["summary"]["overall"]["metrics"]["cer"]["draft_rate"] is None
    assert "private" not in json.dumps(result)
