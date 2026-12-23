"""No model weights, microphone or network required."""

import asyncio
from dataclasses import replace
import json
import wave

import pytest

from benchmarks.baseline import fixtures, replay
from benchmarks.baseline.signature import signature


@pytest.fixture
def clip():
    return fixtures.Clip("sample", "source", "ask", "hd", "en", "alpha beta", bytes(6400), 50, 180)


def test_public_and_flat_humdial_fixtures_are_identical(tmp_path):
    name = "test/en_test_nondev/ask/0000_0000"
    part = {"xmin": 0.0625, "xmax": 0.125, "text": "a[break]break"}
    pcm = bytes(8000)
    for base in (tmp_path / name, tmp_path / "hd001"):
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".json").write_text(
            json.dumps({"speech_segments": [part, part]}), encoding="utf8"
        )
        with wave.open(str(base.with_suffix(".wav")), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(pcm)
    first = fixtures._speech(tmp_path, name, 1)
    assert first.id == "new001-1" and first.ref == "a break"
    assert first.pcm == pcm[:7840]
    (tmp_path / name).with_suffix(".json").unlink()
    assert fixtures._speech(tmp_path, name, 1) == first
    with pytest.raises(FileNotFoundError):
        fixtures._speech(tmp_path, name, 2)


def test_score_preserves_splits_misses_and_input_identity(clip):
    events = [
        ("authorized", 400, ""), ("live", 450, "early words"),
        ("draft", 490, "alpha"), ("segment-stop", 491, ""),
        ("authorized", 495, ""), ("draft", 750, "beta"), ("segment-stop", 751, ""),
    ]
    row = replay.score(clip, events, [1, 2], [])
    assert row["latency"] == 250 and row["first_done_ms"] == -10
    assert row["drafts"] == 2 and row["errors"] == 0 and row["units"] == 2
    assert row["first_ms"] == 80 and row["live_early"]
    assert "alpha" not in json.dumps(row) and "early words" not in json.dumps(row)
    missed = replay.score(clip, [], [1], [])
    assert missed["latency"] is None and missed["errors"] == 2 and missed["drafts"] == 0
    assert signature([row]) == signature([missed])
    assert signature([row]) != signature([replace(clip, off=181).metadata()])


@pytest.mark.parametrize("event", ["error", "decision", "review", "authorized", "segment-stop"])
def test_do_not_publish_a_failed_or_unbalanced_run(clip, event):
    with pytest.raises(RuntimeError):
        replay.score(clip, [(event, 100, "")], [1], [])


def test_replay_uses_real_packet_size_and_review_off(clip, monkeypatch):
    packets = []

    class Host:
        def session(self, cfg, callback, *, authorized):
            assert cfg.review is False and cfg.policy == "off" and authorized
            self.callback = callback
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def push(self, packet):
            packets.append(packet)
            if len(packets) == 1:
                await self.callback({"event": "authorized"})
            if len(packets) == len(clip.padded()) // 1024:
                await self.callback({"event": "draft", "text": clip.ref})
                await self.callback({"event": "segment-stop"})

    async def instant(_):
        pass

    monkeypatch.setattr(replay.asyncio, "sleep", instant)
    row = asyncio.run(replay.replay("x", Host(), clip))
    assert all(len(packet) == 1024 for packet in packets)
    assert b"".join(packets) == clip.padded()
    assert row["drafts"] == 1 and row["errors"] == 0


def test_cli_rejects_overwrite_and_does_not_save_partial_results(tmp_path):
    result = tmp_path / "replay.json"
    command = ["x", "--game", "--corpus", str(tmp_path), "--output", str(result)]
    with pytest.raises(FileNotFoundError):
        replay.main(command)
    assert not result.exists()

    result.write_bytes(b"keep")
    with pytest.raises(SystemExit) as stopped:
        replay.main(command)
    assert stopped.value.code == 2 and result.read_bytes() == b"keep"
