"""Paired, warm, local clip ASR against the Open-LLM-VTuber 1.2.1 adapter."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time
import wave

from benchmarks.quality import distance
from turnlilt import LocalVoice
from turnlilt.api import MAX_BYTES
from turnlilt.backends import floats

HERE = Path(__file__).parent
# Pinned v1.2.1 (3afa410), LF line endings. Only run trusted local source.
VT_FILES = {
    "__init__": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "asr_interface": "01512d27333849e4300492ed086563f1dce780404c0edaf296d7e6f2ef3d9e54",
    "utils": "b4e968d70dd6ad6cc468969ff9d643f81bbeba6db9671804d57537a6006fee26",
    "sherpa_onnx_asr": "02e1f4499210dd993d40b64db3f8a68a7f2721ca38089ea80b6f89796d001df7",
}
SV_MODEL = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"
SV_TOKENS = "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"


def sense_voice(checkout, weights):
    from loguru import logger

    root = (checkout / "src/open_llm_vtuber").resolve(strict=True)
    for name, digest in VT_FILES.items():
        data = (root / "asr" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected VTuber source file: {name}")
    model = (weights / "model.int8.onnx").resolve(strict=True)
    tokens = (weights / "tokens.txt").resolve(strict=True)
    if sha256(model.read_bytes()).hexdigest() != SV_MODEL or sha256(tokens.read_bytes()).hexdigest() != SV_TOKENS:
        raise ValueError("Use the audited SenseVoice INT8 model and tokens")
    sys.path.append(str(root))
    import asr
    if Path(asr.__file__).resolve() != root / "asr/__init__.py":
        raise ImportError("Another asr package is installed. Use an isolated environment.")
    from asr.sherpa_onnx_asr import VoiceRecognition

    logger.disable("asr")
    return VoiceRecognition(model_type="sense_voice", sense_voice=str(model), tokens=str(tokens),
                            num_threads=4, use_itn=True, provider="cpu")


def humdial(resolve):
    """Read the fixed public subset in order. Never serialize the transcript or audio."""
    cases, audio = [], {}
    paths = (HERE / "humdial.txt").read_text(encoding="ascii").splitlines()
    for i, path in enumerate(paths):
        annotation = json.loads(resolve(path + ".json").read_bytes())
        with wave.open(str(resolve(path + ".wav")), "rb") as reader:
            if reader.getparams()[:3] != (1, 2, 16000) or reader.getnframes() > 16000 * 120:
                raise ValueError(f"Unexpected format or duration for sample {i}")
            frames = reader.readframes(reader.getnframes())
        lang = "zh" if path.split("/")[1] == "cn_test_nondev" else "en"
        for j, part in enumerate(annotation["speech_segments"]):
            start = int(part["xmin"] * 16000)
            end = int(part["xmax"] * 16000)
            if not 0 <= start < end <= len(frames) // 2:
                raise ValueError(f"Invalid segment for sample {i}")
            pcm = frames[2 * max(0, start - 1920):2 * (end + 1920)]
            key = f"hd{i + 1:02d}-{j + 1}"
            reference = part["text"].replace("[break]", " ")
            if not 0 < len(pcm) <= MAX_BYTES or not distance(reference, "", lang)[1]:
                raise ValueError(f"Unscorable segment: {key}")
            audio[key] = pcm
            cases.append(dict(id=key, kind=path.split("/")[2], lang=lang, variant="public",
                              text=reference, sha256=sha256(pcm).hexdigest()))
    if len(cases) != 65 or len(set(paths)) != 35:
        raise ValueError("Expected the fixed 35-dialogue, 65-segment subset")
    return cases, lambda case: audio[case["id"]]


async def compare(cases, pcm, sv):
    import sherpa_onnx

    digest = sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    short = [c for c in cases if len(pcm(c)) <= MAX_BYTES]
    rows = []
    async with LocalVoice() as tl:
        first = pcm(short[0])
        await sv.async_transcribe_np(floats(first))
        await tl.transcribe(first, consent=True, review="off")
        for i, case in enumerate(short):
            data = pcm(case)
            sample = floats(data)
            row = {k: case[k] for k in ("id", "kind", "lang", "variant")}
            for which in (("tl", "sv") if i % 4 in (0, 3) else ("sv", "tl")):
                start = time.perf_counter()
                if which == "sv":
                    output = await sv.async_transcribe_np(sample)
                else:
                    output = (await tl.transcribe(data, consent=True, review="off")).draft
                ms = (time.perf_counter() - start) * 1000
                errors, row["units"] = distance(case["text"], output, case["lang"])
                row[which] = dict(errors=errors, ms=round(ms, 3), has_tag=bool(re.search(r"<[|].*?[|]>", output)))
            rows.append(row)
    return dict(corpus_sha256=digest, sherpa=sherpa_onnx.__version__, model_sha256=SV_MODEL, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--corpus", type=Path, help="Full synthetic fixture directory")
    group.add_argument("--humdial", type=Path, help="Directory containing the official test/ tree")
    parser.add_argument("--vtuber", type=Path, required=True, help="Trusted v1.2.1 checkout")
    parser.add_argument("--weights", type=Path, required=True, help="Local SenseVoice INT8 directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.corpus:
        from benchmarks.run import load_cases

        cases, pcm = load_cases(args.corpus)
        if len(cases) != 84 or sum(len(pcm(c)) <= MAX_BYTES for c in cases) != 72:
            parser.error("Expected all 84 synthetic cases including 72 short clips")
    else:
        cases, pcm = humdial(args.humdial.joinpath)
    report = asyncio.run(compare(cases, pcm, sense_voice(args.vtuber, args.weights)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
