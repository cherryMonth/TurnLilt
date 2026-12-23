"""Isolate native review in a local process with anonymous, framed pipes."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess
import sys
import sysconfig
import threading
import time

PCM_LIMIT = 26 * 16_000 * 4
TEXT_LIMIT = 64 * 1024
SIZE = struct.Struct("<I")


class ReviewError(RuntimeError):
    """The local review process was unavailable or could not decode."""


class ReviewAborted(ReviewError):
    """The owner cancelled the review session."""


def _recv(pipe, size):
    data = pipe.read(size)
    if len(data) != size:
        raise EOFError("Review pipe closed")
    return data


def _watch_parent(parent_pid):
    """Exit even if the parent disappears during a blocking native call."""
    if os.getppid() != parent_pid:
        raise RuntimeError("Review worker requires a live parent")

    if os.name != "nt":
        def watch():
            while os.getppid() == parent_pid:
                time.sleep(0.25)
            os._exit(1)
    else:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        handle = kernel.OpenProcess(0x100000, False, parent_pid)  # SYNCHRONIZE
        if not handle:
            raise OSError("Review parent is unavailable")

        def watch():
            kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
            os._exit(1)

    threading.Thread(target=watch, name="turnlilt-review-parent", daemon=True).start()


def _serve(src, dst, adapter):
    import numpy as np

    dst.write(b"R" + SIZE.pack(os.getpid()))
    dst.flush()
    while header := src.read(SIZE.size):
        size, = SIZE.unpack(header)
        if not 0 < size <= PCM_LIMIT or size % 4:
            raise ValueError("Invalid review PCM")
        samples = np.frombuffer(_recv(src, size), dtype="<f4")
        dst.write(b"B")
        dst.flush()
        try:
            result = adapter.run_piece(samples).encode("utf-8")
            if len(result) > TEXT_LIMIT:
                raise ValueError("Oversize review response")
            dst.write(b"D" + SIZE.pack(len(result)) + result)
        except Exception:
            dst.write(b"E")
        finally:
            del samples
        dst.flush()


def _child():
    if len(sys.argv) != 2:
        raise RuntimeError("Review worker requires a live parent")
    _watch_parent(int(sys.argv[1]))
    # Preserve the protocol channel while redirecting native diagnostics.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as dst:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        from .backends import Adapter

        adapter = Adapter("term")
        try:
            adapter.prepare()
            _serve(sys.stdin.buffer, dst, adapter)
        finally:
            adapter.close()


def _launch_args():
    command = [sys.executable, "-P", "-s", "-B", "-X", "utf8"]
    env = os.environ.copy()
    inherited = (value for value in env.get("PYTHONPATH", "").split(os.pathsep) if value)
    locations = (str(Path(__file__).resolve().parents[1]), *inherited)
    if os.name == "nt":
        # A Windows venv redirector spawns an extra process. Start the real
        # interpreter directly so the owned PID is the one doing inference.
        command[0] = getattr(sys, "_base_executable", None) or sys.executable
        command.append("-S")
        locations += (sysconfig.get_path("purelib"), sysconfig.get_path("platlib"))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(locations))
    command.extend(("-m", "turnlilt.review_worker", str(os.getpid())))
    return command, env


class ReviewWorker:
    """Own one reusable CPU decoder. Cancellation can signal it during a pipe read."""

    def __init__(self):
        self._state = threading.Lock()
        self._io = threading.Lock()
        self._process = None
        self._closed = False
        self._signalled = False
        self.started = threading.Event()

    @property
    def pid(self):
        with self._state:
            return self._process.pid if self._process is not None else None

    def _open(self):
        with self._state:
            if self._closed:
                raise ReviewAborted("Review cancelled")
            if self._process is None:
                command, env = _launch_args()
                self._process = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    close_fds=True,
                )
            return self._process

    def _kill(self, process):
        # Called with _state held. Signal once, then wait for real exit.
        if process is not None and not self._signalled:
            if process.poll() is None:
                process.kill()
            self._signalled = True

    def _expire(self, process):
        with self._state:
            if process is self._process:
                self._kill(process)

    def cancel(self):
        """Signal immediately. close() waits and releases the process and pipes."""
        with self._state:
            self._closed = True
            self._kill(self._process)

    def _reap(self):
        # Called with _io held. New requests cannot replace a live process.
        with self._state:
            process = self._process
            if process is None:
                return
            self._kill(process)
        if os.name == "nt":
            import _winapi

            if _winapi.WaitForSingleObject(process._handle, 5_000) != _winapi.WAIT_OBJECT_0:
                raise TimeoutError("Review process is still exiting")
        process.wait(timeout=5)
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()
            except OSError:
                # Closing a writer may flush into a pipe that has already exited.
                pass
        with self._state:
            self._process = None
            self._signalled = False

    def close(self):
        self.cancel()
        with self._io:
            self._reap()

    def prepare(self):
        self._transfer(None)

    def run_piece(self, samples):
        import numpy as np

        data = np.ascontiguousarray(samples, dtype="<f4").tobytes()
        if not 0 < len(data) <= PCM_LIMIT:
            raise ValueError("Invalid review duration")
        return self._transfer(data).strip()

    def _transfer(self, data):
        with self._io:
            timer = None
            try:
                cold = self._process is None
                process = self._open()
                timer = threading.Timer(90, self._expire, args=(process,))
                timer.daemon = True
                timer.start()
                if cold and _recv(process.stdout, 5) != b"R" + SIZE.pack(process.pid):
                    raise ValueError("Invalid review worker identity")
                if self._closed:
                    raise ReviewAborted("Review cancelled")
                if data is None:
                    return
                process.stdin.write(SIZE.pack(len(data)))
                process.stdin.write(data)
                process.stdin.flush()
                if _recv(process.stdout, 1) != b"B":
                    raise ValueError("Missing review start confirmation")
                self.started.set()
                status = _recv(process.stdout, 1)
                if self._closed:
                    raise ReviewAborted("Review cancelled")
                if status == b"E":
                    raise ReviewError("Review failed")
                if status != b"D":
                    raise ValueError("Invalid review status")
                size, = SIZE.unpack(_recv(process.stdout, SIZE.size))
                if size > TEXT_LIMIT:
                    raise ValueError("Invalid review result")
                result = _recv(process.stdout, size).decode("utf-8")
                if self._closed:
                    raise ReviewAborted("Review cancelled")
                return result
            except (OSError, EOFError, ValueError) as error:
                self._reap()
                if self._closed:
                    raise ReviewAborted("Review cancelled") from error
                raise ReviewError("Review worker unavailable") from error
            finally:
                if timer is not None:
                    timer.cancel()
                self.started.clear()


if __name__ == "__main__":
    _child()
