import asyncio
from types import SimpleNamespace

from turnlilt.stream import Connection, _Attempt


class Socket:
    closed = False

    def __init__(self):
        self.events = []

    async def send_json(self, value):
        self.events.append(value)


class Session:
    def __init__(self, attempt):
        self.attempt = attempt
        self.packets = []
        self.closed = False

    async def push(self, audio):
        self.packets.append(audio)
        self.attempt.finished.set()

    async def close(self):
        self.closed = True


class Voice:
    primary = object()

    async def close(self):
        pass


def test_finish_flushes_external_boundary_without_closing_socket():
    async def check():
        socket = Socket()
        connection = Connection(socket, voice_factory=Voice, settings_factory=lambda **_: None)
        attempt = _Attempt(SimpleNamespace(), 100.0, listening=True)
        session = Session(attempt)
        attempt.session = session
        connection._attempt = attempt

        await connection._handle({"op": "finish", "padding_ms": 64})

        assert len(session.packets) == 2
        assert all(packet == bytes(1024) for packet in session.packets)
        assert session.closed
        assert connection._attempt is None
        assert socket.events == [{"event": "stopped"}]

    asyncio.run(check())


def test_finish_rejects_invalid_padding():
    async def check():
        socket = Socket()
        connection = Connection(socket, voice_factory=Voice, settings_factory=lambda **_: None)
        attempt = _Attempt(SimpleNamespace(), 100.0, listening=True)
        attempt.session = Session(attempt)
        connection._attempt = attempt
        for value in (-1, 2001, True, 1.5):
            try:
                await connection._handle({"op": "finish", "padding_ms": value})
            except PermissionError:
                pass
            except ValueError:
                pass
            else:
                raise AssertionError(value)

    asyncio.run(check())
