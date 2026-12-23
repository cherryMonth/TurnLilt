"""Stable v1 input identity, also usable without inference dependencies."""

from hashlib import sha256
import json

PAIRED_FIELDS = (
    "id", "src", "group", "kind", "lang", "pcm", "reference", "on", "off", "audio_ms", "units",
)
SIGNATURES = {
    "real": "6611664495a8a00bc2aeea53cadeec42feb486f9f283bfa7ccb2bb65ecb1961c",
    "game": "be11d429adb09b14fdde69682f17af544b5fe3ea31015e91982c099d8d919999",
}


def signature(rows):
    """Hash ordered input metadata only. Keep v1's JSON spacing and number types."""
    paired = [[row[field] for field in PAIRED_FIELDS] for row in rows]
    return sha256(json.dumps(paired, allow_nan=False).encode()).hexdigest()
