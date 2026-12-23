"""Offline preparation and SHA-256 verification for TurnLilt weights."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile

from .manifest import MODELS
from .models import ModelAssetsError, asset_target, check_digest, model_path, models_root

_SILERO_WHEEL_SHA = "4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90"
_SILERO_MEMBER = "silero_vad/data/silero_vad.onnx"


def _publish(staged, target):
    if os.name == "nt":
        staged.rename(target)  # Windows rename refuses to overwrite.
    else:
        target.hardlink_to(staged)


def _import_model(name, source, *, hardlink):
    root = models_root()
    entries = MODELS[name]
    pending = []
    for relative, digest in entries.items():
        target = asset_target(root, relative)
        # A one-file group accepts any basename for its source file.
        asset = (source / target.name if source.is_dir() else source).resolve()
        check_digest(asset, digest, label=asset.name)
        if target.exists():
            check_digest(target, digest, label=relative)
        else:
            pending.append((asset, target, digest, relative))

    for asset, target, digest, relative in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".turnlilt-", dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            if hardlink:
                staged.hardlink_to(asset)
            else:
                shutil.copyfile(asset, staged)
            check_digest(staged, digest, label=relative)
            _publish(staged, target)


def _extract_silero(wheel):
    root = models_root()
    relative, expected = next(iter(MODELS["vad"].items()))
    target = asset_target(root, relative)
    check_digest(wheel, _SILERO_WHEEL_SHA, label=wheel.name)
    if target.exists():
        check_digest(target, expected, label=relative)
        return
    with ZipFile(wheel) as archive:
        model = archive.read(_SILERO_MEMBER)
    if hashlib.sha256(model).hexdigest() != expected:
        raise ModelAssetsError(f"Unexpected SHA-256 for {_SILERO_MEMBER}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".turnlilt-", dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        staged.write_bytes(model)
        _publish(staged, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    check = commands.add_parser("check", help="verify selected model groups or all groups")
    check.add_argument("models", nargs="*", metavar="MODEL", help=", ".join(MODELS))

    install = commands.add_parser("import", help="verify and install paths from existing local files")
    install.add_argument("model", choices=MODELS)
    install.add_argument("source", type=Path, help="local file or directory")
    install.add_argument("--hardlink", action="store_true", help="link same-volume files without copying")

    silero = commands.add_parser("silero", help="extract the ONNX file from the pinned local Silero wheel")
    silero.add_argument("wheel", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.action == "check":
            for name in dict.fromkeys(args.models or MODELS):
                model_path(name)
                print(f"{name}: OK")
        elif args.action == "import":
            _import_model(args.model, args.source, hardlink=args.hardlink)
            print(f"{args.model}: OK")
        else:
            _extract_silero(args.wheel)
            print("vad: OK")
    except (ModelAssetsError, OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.exit(1, f"Model preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
