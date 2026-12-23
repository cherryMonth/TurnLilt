"""Pinned local assets for benchmark-only decoders. Never download on load."""

import hashlib
import os
from pathlib import Path

from benchmarks.compare import SV_MODEL, SV_TOKENS

# File SHA-256, including the tokenizer files shared by the two pinned revisions.
_TOKENIZER = {
    "tokenizer/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer/tokenizer_config.json": "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    "tokenizer/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
_MODELS = {
    "sv": ("SV_ROOT", SV_MODEL, {"model.int8.onnx": SV_MODEL, "tokens.txt": SV_TOKENS}),
    "m6": (
        "TURNLILT_QWEN_06B",
        "mccma/sherpa-onnx-qwen3-asr-0.6B-q8-2026-12-11@b1f0cd6f992d8ab43abac98980b0dcee7992e9a1",
        {
            "conv_frontend.onnx": "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
            "decoder.int8.onnx": "05b74e04457ca5147745a277c3fa5c94fe49c73e8b023fb8c877584cfebf738a",
            "decoder.q8a4g4.onnx.data": "d6f221d906b2eb47d775777c5c2007d1c47062e0dd032618b257fcb15fdca847",
            "encoder.int8.onnx": "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9",
            **_TOKENIZER,
        },
    ),
    "m17": (
        "TURNLILT_QWEN_17B",
        "mccma/sherpa-onnx-qwen3-asr-1.7B-q8-2026-12-10@f3a7b44c355ddfa4c2ecdd571e16a2bd7c127b24",
        {
            "conv_frontend.onnx": "fa894a4ba53da6a4238f2a6ca0b09362e505d39cecbd646051b033e2e8d7e2fb",
            "decoder.int8.onnx": "3fe2fa1e02234e073802f1518dcdee52f7de71da5760aec1bedba0871b5ab385",
            "decoder.q8a4g4.onnx.data": "67cc4a922100d65b77e87f0a41bf28b579cd2aa1a633625eeaa7b15c8c66ef6f",
            "encoder.int8.onnx": "436fbd910a0c8914851e5ac1354e807be9f283d08a5da728adaa609731c41469",
            **_TOKENIZER,
        },
    ),
}


def configured_path(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"Set {variable} to an existing local path")
    return Path(value).expanduser().resolve(strict=True)


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def verify_model(key: str) -> tuple[Path, str]:
    if key not in _MODELS:
        raise ValueError(f"Unknown benchmark model: {key}")
    variable, revision, files = _MODELS[key]
    root = configured_path(variable)
    for name, digest in files.items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Asset outside {variable}: {name}")
        verify(path, digest)
    return root, revision
