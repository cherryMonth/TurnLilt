"""Exercise the paired comparison with generated audio and in-process doubles."""

import asyncio
from hashlib import sha256
import json
import sys
from types import ModuleType, SimpleNamespace
import wave

import numpy as np
import pytest

from benchmarks import compare


def write_wav(path, pcm, rate=16000):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(pcm)


@pytest.fixture
def dialogues(tmp_path):
    paths = (compare.HERE / "humdial.txt").read_text(encoding="ascii").splitlines()
    samples = np.arange(12000, dtype="<i2").tobytes()
    audio = tmp_path / "shared.wav"
    write_wav(audio, samples)
    first = {"xmin": 0.0625, "xmax": 0.25, "text": "测试片段"}
    second = {"xmin": 0.5, "xmax": 0.6875, "text": "hello again"}
    annotations = {}
    for i, path in enumerate(paths):
        annotation = tmp_path / f"annotation-{i}.json"
        annotation.write_text(
            json.dumps({"speech_segments": [first, second] if i < 30 else [first]}),
            encoding="utf-8",
        )
        annotations[f"{path}.json"] = annotation
    resolved = []

    def resolve(name):
        resolved.append(name)
        if name.endswith(".json"):
            return annotations[name]
        return audio

    return paths, samples, audio, annotations, resolved, resolve


def test_humdial_reads_pinned_pairs_and_clamps_crop_padding(dialogues):
    paths, samples, _, _, resolved, resolve = dialogues
    cases, read_pcm = compare.humdial(resolve)

    assert len(paths) == len(set(paths)) == 35
    assert len(cases) == len({row["id"] for row in cases}) == 65
    assert resolved == [f"{path}.{suffix}" for path in paths for suffix in ("json", "wav")]
    first, last_in_clip = cases[:2]
    assert (first["id"], first["kind"], first["lang"], first["variant"]) == (
        "hd01-1", "ask", "zh", "public"
    )
    assert cases[4]["id"] == "hd03-1"
    assert cases[4]["lang"] == "en"
    assert last_in_clip["id"] == "hd01-2"
    for row, expected in (
        (first, samples[:5920 * 2]),
        (last_in_clip, samples[6080 * 2:]),
    ):
        assert read_pcm(row) == expected
        assert row["sha256"] == sha256(expected).hexdigest()


def test_humdial_replaces_only_break_markers_in_references(dialogues):
    paths, samples, _, annotations, _, resolve = dialogues
    for index, text in [(0, "中[break]文[noise]"), (2, "[break]take a break[break]now[break]")]:
        source = annotations[f"{paths[index]}.json"]
        annotation = json.loads(source.read_bytes())
        annotation["speech_segments"][0]["text"] = text
        source.write_text(json.dumps(annotation), encoding="utf-8")

    cases, read_pcm = compare.humdial(resolve)
    chinese, english = cases[0], cases[4]
    assert chinese["text"] == "中 文[noise]"
    assert english["text"] == " take a break now "
    assert compare.distance(chinese["text"], "中文[noise]", "zh")[0] == 0
    assert compare.distance(english["text"], "take a break now", "en") == (0, 4)
    for row in (chinese, english):
        assert read_pcm(row) == samples[:5920 * 2]
        assert row["sha256"] == sha256(read_pcm(row)).hexdigest()


@pytest.mark.parametrize(
    "fault,message",
    [
        ("format", "Unexpected format or duration"),
        ("bounds", "Invalid segment"),
        ("empty", "Unscorable segment"),
        ("break_only", "Unscorable segment"),
        ("too_long", "Unscorable segment"),
        ("count", "65-segment subset"),
    ],
)
def test_humdial_rejects_invalid_reference_input(dialogues, fault, message):
    paths, samples, audio, annotations, _, resolve = dialogues
    if fault == "format":
        write_wav(audio, samples, rate=8000)
    else:
        part = {"xmin": 0.0625, "xmax": 0.25, "text": "测试片段"}
        if fault == "bounds":
            part["xmax"] = 0.8
        elif fault == "empty":
            part["text"] = "，。"
        elif fault == "break_only":
            part["text"] = "[break] [break]"
        elif fault == "too_long":
            part["xmax"] = 26.1
            write_wav(audio, bytes(27 * 32000))
        target = paths[-1] if fault == "count" else paths[0]
        annotations[f"{target}.json"].write_text(
            json.dumps({"speech_segments": [] if fault == "count" else [part]}),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match=message):
        compare.humdial(resolve)


def test_paired_measurement_uses_same_pcm_warms_both_and_excludes_text(monkeypatch):
    calls = []
    sherpa = ModuleType("sherpa_onnx")
    sherpa.__version__ = "fixture-version"
    monkeypatch.setitem(sys.modules, "sherpa_onnx", sherpa)
    reference = "reference fixture phrase"
    vtuber_text = "<|en|> adapter [break] fixture phrase"

    class Voice:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            calls.append(("closed", None))

        async def transcribe(self, data, *, consent, review):
            assert consent is True
            assert review == "off"
            calls.append(("tl", data))
            return SimpleNamespace(draft=reference)

    class SenseVoice:
        async def async_transcribe_np(self, audio):
            assert audio.dtype == np.float32 and audio.ndim == 1
            calls.append(("sv", (audio * 32768).astype("<i2").tobytes()))
            return vtuber_text

    monkeypatch.setattr(compare, "LocalVoice", Voice)
    cases = [
        {
            "id": name,
            "kind": "ask",
            "lang": "en",
            "variant": "public",
            "text": reference,
            "file": "fixture/omitted.wav",
        }
        for name in ("too-long", "clip1", "clip2", "clip3", "clip4", "limit")
    ]
    pcm = {
        "too-long": bytes(compare.MAX_BYTES + 2),
        **{
            f"clip{i}": np.array([-32768, -i, i, 32767], dtype="<i2").tobytes()
            for i in range(1, 5)
        },
        "limit": bytes(compare.MAX_BYTES),
    }

    report = asyncio.run(compare.compare(cases, lambda row: pcm[row["id"]], SenseVoice()))

    expected_order = [
        ("sv", "clip1"), ("tl", "clip1"),  # Warm both with the first eligible clip.
        ("tl", "clip1"), ("sv", "clip1"),
        ("sv", "clip2"), ("tl", "clip2"),
        ("sv", "clip3"), ("tl", "clip3"),
        ("tl", "clip4"), ("sv", "clip4"),
        ("tl", "limit"), ("sv", "limit"),
    ]
    assert calls == [(engine, pcm[name]) for engine, name in expected_order] + [("closed", None)]
    assert [row["id"] for row in report["rows"]] == ["clip1", "clip2", "clip3", "clip4", "limit"]
    assert report["sherpa"] == "fixture-version"
    for row in report["rows"]:
        assert set(row) == {"id", "kind", "lang", "variant", "units", "sv", "tl"}
        assert row["units"] == 3
        assert row["tl"]["errors"] == 0
        assert row["sv"]["errors"] == 3
        assert row["sv"]["has_tag"] is True
        assert row["tl"]["has_tag"] is False
    serialized = json.dumps(report)
    for value in (reference, vtuber_text, "adapter fixture phrase", "fixture/omitted.wav"):
        assert value not in serialized
