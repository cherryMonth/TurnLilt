"""Place next to Open-LLM-VTuber's asr_interface.py. No TurnLilt import required."""

import http.client
import json
import os
import re

import numpy as np

from .asr_interface import ASRInterface


class VoiceRecognition(ASRInterface):
    """One host-segmented utterance in, one draft out. The host owns consent."""

    def __init__(self, *, consent=False, port=17865, timeout=45):
        if consent is not True:
            raise PermissionError("Enable only for an explicitly authorized single user")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid TurnLilt port")
        if not isinstance(timeout, (int, float)) or not 1 <= timeout <= 120:
            raise ValueError("Invalid TurnLilt timeout")
        self._token = os.environ.get("TURNLILT_TOKEN", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", self._token):
            raise RuntimeError("Set the local TURNLILT_TOKEN in the host environment")
        self._port = port
        self._timeout = timeout

    def transcribe_np(self, audio: np.ndarray) -> str:
        if audio.ndim != 1 or audio.size > 26 * self.SAMPLE_RATE:
            raise ValueError("Expected at most 26 seconds of mono audio")
        if not audio.size:
            return ""
        if audio.dtype.kind != "f" or not np.isfinite(audio).all():
            raise ValueError("Expected finite, normalized floating-point samples")
        pcm = np.rint(np.clip(audio.astype(np.float32), -1, 1) * 32767).astype("<i2")
        # Direct connection, no system proxy, redirects, retries or audio files.
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=self._timeout)
        try:
            connection.request("POST", "/v1/transcribe", pcm.tobytes(), headers={
                "Authorization": "Bearer " + self._token,
                "Content-Type": "application/octet-stream",
                "X-TurnLilt-Consent": "1",
                "X-TurnLilt-Review": "off",
            })
            result = connection.getresponse()
            if result.status != 200:
                raise RuntimeError(f"TurnLilt transcription failed (HTTP {result.status})")
            payload = json.loads(result.read(65536))
            if not isinstance(payload, dict) or not isinstance(payload.get("draft"), str):
                raise RuntimeError("Unexpected TurnLilt v1 result")
            return payload["draft"].strip()
        finally:
            connection.close()
