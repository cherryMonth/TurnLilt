"""Benchmark analysis and protocol replay with deterministic, model-free events."""

import asyncio
import json
from pathlib import Path

from benchmarks import streaming


V05_ORDER = (
    "barge10-clean", "barge07-clean", "barge08-clean", "backchannel01-clean",
    "barge15-noisy", "barge23-clean", "barge24-noisy", "backchannel05-clean",
    "barge01-clean", "barge03-noisy", "quiet05-clean", "barge14-clean",
    "barge20-noisy", "barge19-clean", "barge02-clean", "backchannel06-clean",
)


def _case(ident):
    source, variant = ident.split("-")
    return {
        "id": ident, "source_id": source, "variant": variant, "lang": "zh",
        "kind": source.rstrip("0123456789"), "on_ms": 1, "off_ms": 8,
        "text": "private reference", "file": "private/path.wav",
    }


def _clip(end_ms=1000):
    return bytes(end_ms * streaming.BYTES_PER_MS)


def test_preserves_pressure_order_and_bounds_groups():
    manifest = json.loads(Path(streaming.__file__).with_name("cases.json").read_bytes())
    cases = [
        dict(_case(f'{item["id"]}-{variant}'), kind=item["kind"], lang=item["lang"])
        for item in reversed(manifest["sources"])
        for variant in ("noisy", "clean")
    ]
    reads = []

    def read(case):
        reads.append(case["id"])
        return _clip()

    selected = streaming._select(cases, read)
    assert tuple(reads) == V05_ORDER
    assert sum(clip.variant == "noisy" for clip in selected) == 4
    assert streaming.PACKET_SAMPLES == 512
    group = streaming._plan(selected, 7000)
    assert [mark.clip.id for mark in group] == list(V05_ORDER[:2])
    assert group[-1].end_ms <= 7000


def _event(event, turn, audio_ms, time_ms=None, **fields):
    return {
        "event": event, "turn": turn, "submitted_audio_ms": audio_ms,
        "time_ms": audio_ms if time_ms is None else time_ms, **fields,
    }


def test_missing_and_split_turns_cannot_displace_later_events():
    clips = [
        streaming._Clip(str(index), f"barge{index}", "clean", "barge", "zh", 100, 900, _clip())
        for index in range(4)
    ]
    marks = streaming._plan(clips, 20_000)
    missing, split, valid, early = marks
    events = [
        _event("authorized", 1, missing.start_ms + 3),
        _event("interrupt", 1, missing.start_ms + 4),
        _event("authorized", 8, split.on_ms + 30),
        _event("authorized", 12, split.on_ms + 320),
        _event("draft", 12, split.off_ms + 9, nonempty=True),
        _event("authorized", 41, valid.on_ms + 120),
        _event("live", 41, valid.on_ms + 310, nonempty=True),
        _event("interrupt", 41, valid.on_ms + 310),
        _event("decision", 41, valid.off_ms + 600, review=True),
        _event("draft", 41, valid.off_ms + 610, nonempty=True),
        _event("authorized", 55, early.on_ms + 85),
        _event("draft", 55, early.off_ms - 120, nonempty=True),
        _event("segment-stop", 55, early.off_ms - 112),
        _event("review", 41, early.off_ms + 33, nonempty=True),
        _event("draft", 100, early.off_ms + 35, nonempty=True),
    ]
    tracks, unassigned = streaming._match(marks, events)
    rows = [streaming._measure(mark, tracks[mark.clip.id], 1, "auto") for mark in marks]
    assert [row["segmentation"] for row in rows] == ["missing", "split", "single", "single"]
    assert [record["reason"] for record in unassigned] == ["outside_speech_window", "no_authorization"]
    assert rows[2]["correct_control"] is True
    assert rows[2]["timing_ms"]["pause_signal_onset_ms"] == 120
    assert rows[2]["timing_ms"]["draft_after_offset_ms"] == 610
    assert rows[2]["timing_ms"]["review_after_draft_ms"] == early.off_ms + 33 - valid.off_ms - 610
    assert rows[3]["early_cut_signals"] == ["segment-stop", "draft"]
    assert rows[3]["draft_state"] == "early_cut"
    assert rows[3]["timing_ms"]["draft_after_offset_ms"] is None
    assert streaming._distribution([None, 2, 6, 8, 16]) == {"n": 4, "p50": 7, "p95": 16, "max": 16}


def test_replay_auth_control_pcm_and_privacy(monkeypatch):
    monkeypatch.setattr(streaming, "LEAD_MS", 2)
    monkeypatch.setattr(streaming, "TAIL_MS", 2)
    monkeypatch.setattr(streaming, "SETTLE_SECONDS", 0.001)
    private = "private recognition"

    class Socket:
        def __init__(self):
            self.queue = asyncio.Queue()
            self.ops = []
            self.samples = 0
            self.closed = False

        async def send_json(self, message):
            op = message["op"]
            self.ops.append(op)
            if op == "start":
                assert message["consent"] is True and message["interruption"] == "natural"
            reply = {"auth": "ready", "start": "listen", "stop": "stopped"}.get(op)
            if reply:
                await self.queue.put({"event": reply})

        async def send_bytes(self, packet):
            assert len(packet) == 14 * streaming.BYTES_PER_MS
            self.samples += 1
            turn = self.samples * 7
            event = "short-final" if "backchannel" in V05_ORDER[self.samples - 1] else "interrupt"
            for kind in ("authorized", "live", "draft", event, "decision", "segment-stop"):
                await self.queue.put({"event": kind, "turn": turn, "text": private, "review": False})
            await asyncio.sleep(0)

        async def receive_json(self):
            return await self.queue.get()

        async def close(self):
            self.closed = True

    class Client:
        def __init__(self):
            self.socket = Socket()

        async def ws_connect(self, path):
            assert path == "/v1/stream"
            return self.socket

    client = Client()
    report = asyncio.run(streaming.run(client, "private token", list(map(_case, V05_ORDER)), lambda _: _clip(10)))
    assert client.socket.ops == ["auth", "start", *(["bot"] * 16), "stop"]
    assert client.socket.closed
    assert report["groups"][0]["status"] == "ok"
    assert report["summary"]["controls"]["correct"] == 16
    assert report["summary"]["timing_ms"]["interrupt_signal_onset_ms"]["n"] == 13
    assert report["summary"]["timing_ms"]["first_live_onset_ms"]["n"] == 16
    assert "private" not in json.dumps(report)
