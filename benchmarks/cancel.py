"""Cancel after the real review worker confirms receipt, then reopen the same socket."""

import asyncio
from time import perf_counter

from turnlilt.stream import Connection


async def run(client, token, cases, read_pcm, *, connections):
    case = next(c for c in cases if c["source_id"] == "barge07" and c["variant"] == "clean")
    pcm = bytes(10240) + read_pcm(case) + bytes(64000)
    start = {"op": "start", "consent": True, "mode": "manual", "policy": "always"}
    events = []

    async with client.ws_connect("/v1/stream") as ws:
        async def receive(kind):
            async with asyncio.timeout(60):
                while True:
                    message = await ws.receive_json()
                    events.append(message["event"])
                    if message["event"] == "error":
                        raise RuntimeError("Server rejected the cancellation probe")
                    if message["event"] == kind:
                        return message

        async def feed():
            origin = perf_counter()
            for pos in range(0, len(pcm), 1024):
                packet = pcm[pos:pos + 1024]
                due = origin + (pos + len(packet)) / 32000
                await asyncio.sleep(max(0, due - perf_counter()))
                await ws.send_bytes(packet)

        await ws.send_json({"op": "auth", "token": token})
        await receive("ready")
        await ws.send_json(start)
        await receive("listen")
        conn: Connection = connections[0]
        reviewer = conn.voice.checker
        sender = asyncio.create_task(feed())
        try:
            decision = await receive("decision")
            if not decision["review"] or not await asyncio.to_thread(reviewer.started.wait, 5):
                raise RuntimeError("No confirmation from the native review process")
            # The work must still be in flight at stop, not just queued.
            await asyncio.sleep(0.25)
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

        if not reviewer.started.is_set() or not reviewer.pid:
            raise RuntimeError("Review already finished before the stop request")
        stop = perf_counter()
        await ws.send_json({"op": "stop"})
        await receive("stopped")
        stopped = perf_counter()
        reaped = reviewer.pid is None
        await ws.send_json({**start, "policy": "off"})
        await receive("listen")
        listening = perf_counter()
        await asyncio.sleep(0.5)
        await ws.send_json({"op": "stop"})
        await receive("stopped")
        return {
            "case": case["id"], "worker_receipt_confirmed": True,
            "worker_reaped_at_ack": reaped, "reviews_received": events.count("review"),
            "stop_ack_ms": round((stopped - stop) * 1000, 2),
            "stop_to_reopen_ms": round((listening - stop) * 1000, 2),
            "reopen_policy": "off", "post_reopen_observation_ms": 500,
        }
