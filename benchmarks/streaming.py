"""Real-time replay through the authenticated TurnLilt WebSocket."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from statistics import median
import time

from aiohttp import ClientError

BYTES_PER_MS = 32
PACKET_SAMPLES = 512
LEAD_MS = 320
TAIL_MS = 1810
SESSION_SECONDS = 90
DRAIN_SECONDS = 32
MIN_DRAIN_SECONDS = 8
STOP_RESERVE_SECONDS = 2
START_TIMEOUT_SECONDS = 50
STOP_TIMEOUT_SECONDS = 15
ONSET_TOLERANCE_MS = 96
LATE_AUTHORIZATION_MS = 350
SETTLE_SECONDS = 0.25

TEXT_EVENTS = frozenset({"preview", "live", "draft", "review"})
CONTROL_EVENTS = {
    "interrupt": "interrupt", "short-final": "resume",
    "hold-final": "hold", "empty-final": "empty",
}
TURN_EVENTS = TEXT_EVENTS | CONTROL_EVENTS.keys() | {
    "authorized", "segment-stop", "decision", "end",
}
METRICS = (
    "first_text_onset_ms", "first_live_onset_ms", "first_preview_onset_ms",
    "draft_after_offset_ms", "review_after_draft_ms", "review_after_offset_ms",
    "pause_signal_onset_ms", "interrupt_signal_onset_ms",
)


def _distribution(values):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    return {
        "n": len(ordered), "p50": round(median(ordered), 2),
        "p95": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 2),
        "max": round(ordered[-1], 2),
    }


@dataclass(frozen=True)
class _Clip:
    id: str
    source_id: str
    variant: str
    kind: str
    lang: str
    on_ms: float
    off_ms: float
    pcm: bytes

    @property
    def duration_ms(self):
        return len(self.pcm) / BYTES_PER_MS

    @property
    def metadata(self):
        return {
            "id": self.id, "source_id": self.source_id, "variant": self.variant,
            "kind": self.kind, "lang": self.lang,
            "expected_control": "resume" if self.kind == "backchannel" else "interrupt",
        }


@dataclass(frozen=True)
class _Mark:
    clip: _Clip
    start_ms: float

    @property
    def on_ms(self):
        return self.start_ms + LEAD_MS + self.clip.on_ms

    @property
    def off_ms(self):
        return self.start_ms + LEAD_MS + self.clip.off_ms

    @property
    def end_ms(self):
        return self.start_ms + LEAD_MS + self.clip.duration_ms + TAIL_MS

    def accepts(self, audio_ms):
        earliest = max(self.start_ms + LEAD_MS, self.on_ms - ONSET_TOLERANCE_MS)
        latest = min(self.end_ms, self.off_ms + LATE_AUTHORIZATION_MS)
        return earliest <= audio_ms <= latest


def _tag(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value):
        raise ValueError("Case IDs and tags must be short public identifiers")
    return value


def _select(cases, read_pcm):
    pressure = json.loads(Path(__file__).with_name("cases.json").read_bytes())["pressure"]
    indexed = defaultdict(list)
    for case in cases:
        indexed[case["source_id"], case["variant"]].append(case)
    selected = []
    ids = set()
    for preset in pressure:
        key = preset["source_id"], preset["variant"]
        if len(indexed[key]) != 1:
            raise ValueError("The pressure sequence requires exactly one of each selected corpus case")
        case = indexed[key][0]
        ident, kind, lang = (_tag(case[name]) for name in ("id", "kind", "lang"))
        if ident in ids or kind not in {"barge", "backchannel", "quiet", "long"}:
            raise ValueError("Invalid pressure case identifier or category")
        ids.add(ident)
        pcm = read_pcm(case)
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2:
            raise ValueError("Expected mono PCM16LE bytes for each pressure case")
        on_ms, off_ms = (float(case[name]) for name in ("on_ms", "off_ms"))
        if not 0 <= on_ms < off_ms <= len(pcm) / BYTES_PER_MS:
            raise ValueError("Speech annotation falls outside its PCM clip")
        selected.append(_Clip(ident, *key, kind, lang, on_ms, off_ms, pcm))
    return selected


def _plan(clips, budget_ms):
    marks = []
    offset = 0.0
    for clip in clips:
        mark = _Mark(clip, offset)
        if mark.end_ms > budget_ms:
            break
        marks.append(mark)
        offset = mark.end_ms
    return marks


class _Capture:
    def __init__(self, clock_start):
        self.clock_start = clock_start
        self.sent = 0
        self.events = []
        self.changed = asyncio.Event()
        self.stopped_ms = None
        self.problem = None

    def elapsed(self):
        return (time.perf_counter() - self.clock_start) * 1000

    async def read(self, ws):
        try:
            while True:
                message = await ws.receive_json()
                stamp = round(self.elapsed(), 2)
                event = message.get("event") if isinstance(message, dict) else None
                if event == "stopped":
                    self.stopped_ms = stamp
                    return
                if event == "error":
                    self.problem = "server_error"
                if not isinstance(event, str) or event not in TURN_EVENTS | {"unknown", "error"}:
                    event = "unexpected"
                turn = message.get("turn") if isinstance(message, dict) else None
                record = {
                    "event": event,
                    "turn": turn if type(turn) is int and turn > 0 else None,
                    "time_ms": stamp,
                    "submitted_audio_ms": self.sent / BYTES_PER_MS,
                }
                if event in TEXT_EVENTS:
                    text = message.get("text")
                    record["nonempty"] = isinstance(text, str) and bool(text.strip())
                if event == "decision":
                    choice = message.get("review")
                    record["review"] = choice if type(choice) is bool else None
                self.events.append(record)
                self.changed.set()
        except (ConnectionError, ClientError, RuntimeError, TypeError, ValueError):
            self.problem = "receive_failed"
        finally:
            self.changed.set()


def _match(marks, events):
    """Anchor each turn to the speech window at its authorization.

    Turn numbers only join events within an attempt. Duplicate anchors and
    out-of-window audio stay visible without shifting other samples.
    """
    by_turn = defaultdict(list)
    unassigned = []
    by_sample = defaultdict(list)
    for event in events:
        if event["turn"] is None:
            unassigned.append({"reason": "without_turn", "events": [event]})
        else:
            by_turn[event["turn"]].append(event)
    for observations in by_turn.values():
        starts = [event for event in observations if event["event"] == "authorized"]
        candidates = [
            mark.clip.id for mark in marks
            if any(mark.accepts(event["submitted_audio_ms"]) for event in starts)
        ]
        if len(candidates) == 1:
            by_sample[candidates[0]].append(observations)
        else:
            reason = "no_authorization" if not starts else "outside_speech_window"
            if candidates:
                reason = "ambiguous_authorization"
            unassigned.append({"reason": reason, "candidates": candidates, "events": observations})
    return by_sample, unassigned


def _delta(event, origin):
    if event is not None and origin is not None:
        return round(event["time_ms"] - origin, 2)
    return None


def _measure(mark, tracks, group, policy):
    row = {
        **mark.clip.metadata,
        "group": group,
        "attempted": True,
        "start_ms": mark.start_ms,
        "on_ms": mark.on_ms,
        "off_ms": mark.off_ms,
        "end_ms": mark.end_ms,
        "tracks": tracks,
        "timing_ms": dict.fromkeys(METRICS),
    }
    starts = sum(event["event"] == "authorized" for track in tracks for event in track)
    row["segmentation"] = "single" if starts == 1 else ("split" if starts > 1 else "missing")
    row.update(
        control=None, correct_control=None, review_state=None, review_requested=None,
        draft_state=None,
        early_cut_signals=[
            kind for kind in ("segment-stop", "draft")
            if any(event["event"] == kind and event["submitted_audio_ms"] < mark.off_ms
                   for track in tracks for event in track)
        ],
        early_authorization=any(
            event["event"] == "authorized" and event["submitted_audio_ms"] < mark.on_ms
            for track in tracks for event in track
        ),
    )
    # Multiple segments can have individually plausible timings. Aggregate
    # neither as the latency of a complete expected utterance.
    if starts != 1:
        return row

    track = tracks[0]
    events = defaultdict(list)
    for event in track:
        events[event["event"]].append(event)

    def first(kind):
        return next((event for event in events[kind] if event.get("nonempty") is True), None)

    controls = [
        CONTROL_EVENTS[event["event"]] for event in track if event["event"] in CONTROL_EVENTS
    ]
    control = controls[0] if len(controls) == 1 else ("conflict" if controls else "none")
    row["control"] = control
    row["correct_control"] = control == row["expected_control"]
    draft = first("draft") if len(events["draft"]) == 1 else None
    review = first("review") if len(events["review"]) == 1 else None
    row["draft_state"] = (
        ("early_cut" if row["early_cut_signals"] else "complete_signal") if draft else
        "multiple" if len(events["draft"]) > 1 else "empty" if events["draft"] else "missing"
    )
    decisions = events["decision"]
    requested = decisions[0]["review"] if len(decisions) == 1 else None
    row["review_requested"] = requested
    if len(decisions) > 1 or len(events["review"]) > 1:
        row["review_state"] = "multiple"
    elif policy == "off":
        row["review_state"] = "unexpected" if events["review"] or decisions else "disabled"
    elif requested is True:
        row["review_state"] = "received" if review else "empty" if events["review"] else "missing"
    elif events["review"]:
        row["review_state"] = "unexpected"
    else:
        row["review_state"] = "skipped" if requested is False else "decision_missing"

    first_text = next((
        event for event in track
        if event["event"] in {"preview", "live", "draft"} and event.get("nonempty") is True
    ), None)
    row["timing_ms"] = {
        "first_text_onset_ms": _delta(first_text, mark.on_ms),
        "first_live_onset_ms": _delta(first("live"), mark.on_ms),
        "first_preview_onset_ms": _delta(first("preview"), mark.on_ms),
        "draft_after_offset_ms": _delta(draft, mark.off_ms) if not row["early_cut_signals"] else None,
        "review_after_draft_ms": _delta(review, draft["time_ms"] if draft else None),
        "review_after_offset_ms": _delta(review, mark.off_ms),
        "pause_signal_onset_ms": _delta(events["authorized"][0], mark.on_ms),
        "interrupt_signal_onset_ms": _delta(
            events["interrupt"][0] if len(events["interrupt"]) == 1 else None, mark.on_ms,
        ),
    }
    return row


def _waiting(events, policy):
    expected = {event["turn"] for event in events if event["event"] == "authorized"}
    stopped = {event["turn"] for event in events if event["event"] == "segment-stop"}
    if expected - stopped:
        return True
    if policy == "off":
        return False
    choices = {event["turn"]: event["review"] for event in events if event["event"] == "decision"}
    completed = {event["turn"] for event in events if event["event"] == "review"}
    return bool(expected - choices.keys() or {turn for turn, review in choices.items() if review} - completed)


async def _drain(capture, deadline, policy):
    end = min(time.perf_counter() + DRAIN_SECONDS, deadline - STOP_RESERVE_SECONDS)
    await asyncio.sleep(max(0, min(SETTLE_SECONDS, end - time.perf_counter())))
    while _waiting(capture.events, policy) and capture.stopped_ms is None and not capture.problem:
        left = end - time.perf_counter()
        if left <= 0:
            return False
        capture.changed.clear()
        try:
            await asyncio.wait_for(capture.changed.wait(), left)
        except TimeoutError:
            return False
    return not capture.problem and not _waiting(capture.events, policy)


async def _replay(ws, marks, deadline, group, setup_ms, policy):
    capture = _Capture(time.perf_counter())
    receiver = asyncio.create_task(capture.read(ws))
    jitter = []
    audio_elapsed = drain_elapsed = stop_elapsed = None
    drained = False
    stop_sent = False
    attempted = 0
    try:
        for mark in marks:
            if capture.problem or capture.stopped_ms is not None:
                break
            await ws.send_json({"op": "bot", "playing": True})
            payload = bytes(LEAD_MS * BYTES_PER_MS) + mark.clip.pcm + bytes(TAIL_MS * BYTES_PER_MS)
            attempted += 1
            for start in range(0, len(payload), PACKET_SAMPLES * 2):
                if capture.problem or capture.stopped_ms is not None:
                    break
                count = min(PACKET_SAMPLES * 2, len(payload) - start)
                due_ms = (capture.sent + count) / BYTES_PER_MS
                due = capture.clock_start + due_ms / 1000
                if due >= deadline - STOP_RESERVE_SECONDS:
                    capture.problem = "audio_deadline"
                    break
                delay = due - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                capture.sent += count
                await ws.send_bytes(payload[start:start + count])
                jitter.append(capture.elapsed() - due_ms)
        audio_elapsed = capture.elapsed()
        drained = await _drain(capture, deadline, policy)
        drain_elapsed = capture.elapsed() - audio_elapsed
        if capture.stopped_ms is None and not receiver.done():
            stop = capture.elapsed()
            await ws.send_json({"op": "stop"})
            stop_sent = True
            await asyncio.wait_for(receiver, STOP_TIMEOUT_SECONDS)
            if capture.stopped_ms is not None:
                stop_elapsed = capture.stopped_ms - stop
    except TimeoutError:
        capture.problem = "stop_timeout"
    except (ConnectionError, ClientError, RuntimeError, TypeError, ValueError):
        capture.problem = "send_failed"
    finally:
        if not receiver.done():
            receiver.cancel()
        await asyncio.gather(receiver, return_exceptions=True)
    by_sample, unassigned = _match(marks[:attempted], capture.events)
    rows = [_measure(mark, by_sample[mark.clip.id], group, policy) for mark in marks[:attempted]]
    status = capture.problem or (
        "stopped_early" if not stop_sent and capture.stopped_ms is not None
        else "stop_unconfirmed" if capture.stopped_ms is None
        else "ok"
    )

    def rounded(value):
        return round(value, 2) if value is not None else None

    return rows, {
        "group": group, "status": status, "setup_ms": round(setup_ms, 2),
        "planned_audio_ms": marks[-1].end_ms,
        "submitted_audio_ms": capture.sent / BYTES_PER_MS,
        "audio_elapsed_ms": rounded(audio_elapsed), "drain_ms": rounded(drain_elapsed),
        "stop_ms": rounded(stop_elapsed), "drained": drained, "packets": len(jitter),
        "send_jitter_ms": _distribution(jitter),
        "notices": dict(Counter(event["event"] for event in capture.events)),
        "unassigned": unassigned,
    }


def _summary(rows, groups):
    return {
        "total": len(rows),
        "attempted": sum(row["attempted"] for row in rows),
        "segmentation": dict(Counter(row["segmentation"] for row in rows)),
        "draft": dict(Counter(row["draft_state"] for row in rows if row["draft_state"] is not None)),
        "review": dict(Counter(row["review_state"] for row in rows if row["review_state"] is not None)),
        "controls": {
            "correct": sum(row["correct_control"] is True for row in rows),
            "incorrect": sum(row["correct_control"] is False for row in rows),
            "unscorable": sum(row["correct_control"] is None for row in rows),
            "unexpected_interrupt": sum(
                row["expected_control"] == "resume"
                and any(e["event"] == "interrupt" for track in row["tracks"] for e in track)
                for row in rows
            ),
            "unassigned_interrupt_signals": sum(
                event["event"] == "interrupt" for group in groups
                for rejected in group.get("unassigned", []) for event in rejected["events"]
            ),
        },
        "early_cut": sum(bool(row["early_cut_signals"]) for row in rows),
        "early_authorization": sum(row["early_authorization"] for row in rows),
        "unassigned": sum(len(group.get("unassigned", [])) for group in groups),
        "timing_ms": {
            metric: _distribution(row["timing_ms"][metric] for row in rows)
            for metric in METRICS
        },
    }


async def run(client, token: str, cases: list[dict], read_pcm, *, policy="auto") -> dict:
    """Replay the selected cases at 1× from an already started local TestClient."""
    if policy not in {"off", "auto", "average", "always"}:
        raise ValueError("Unknown review policy")
    clips = _select(cases, read_pcm)
    settings = {
        "mode": "manual", "semantic": True, "end_ms": 1088, "interruption": "natural",
        "review": policy != "off", "policy": policy,
    }
    ws = await client.ws_connect("/v1/stream")
    groups = []
    rows = []
    try:
        await ws.send_json({"op": "auth", "token": token})
        if (await asyncio.wait_for(ws.receive_json(), 5)).get("event") != "ready":
            raise RuntimeError("Benchmark stream did not accept authentication")
        while len(rows) < len(clips):
            group = len(groups) + 1
            setup_started = time.perf_counter()
            await ws.send_json({"op": "start", "consent": True, **settings})
            try:
                reply = await asyncio.wait_for(ws.receive_json(), START_TIMEOUT_SECONDS)
            except (TimeoutError, ConnectionError, ClientError, RuntimeError, TypeError, ValueError):
                groups.append({"group": group, "status": "listen_unconfirmed"})
                break
            setup = time.perf_counter() - setup_started
            if not isinstance(reply, dict) or reply.get("event") != "listen":
                groups.append({"group": group, "status": "listen_failed", "setup_ms": round(setup * 1000, 2)})
                break
            deadline = setup_started + SESSION_SECONDS
            budget_ms = (deadline - time.perf_counter() - MIN_DRAIN_SECONDS - STOP_RESERVE_SECONDS) * 1000
            marks = _plan(clips[len(rows):], budget_ms)
            if not marks:
                groups.append({"group": group, "status": "insufficient_audio_budget"})
                break
            measured, report = await _replay(ws, marks, deadline, group, setup * 1000, policy)
            groups.append(report)
            rows.extend(measured)
            if report["status"] != "ok":
                break
    finally:
        await ws.close()
    for clip in clips[len(rows):]:
        rows.append({
            **clip.metadata, "group": None, "attempted": False, "segmentation": "not_attempted",
            "tracks": [], "timing_ms": dict.fromkeys(METRICS), "control": None,
            "correct_control": None, "early_cut_signals": [], "early_authorization": False,
            "draft_state": None, "review_requested": None, "review_state": None,
        })
    return {
        "policy": policy,
        "settings": {**settings, "rate": 1.0, "packet_samples": PACKET_SAMPLES,
                     "lead_ms": LEAD_MS, "tail_ms": TAIL_MS},
        "summary": _summary(rows, groups),
        "samples": rows,
        "groups": groups,
    }
