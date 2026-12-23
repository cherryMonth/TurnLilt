"""Offline conversion of the pinned TermFT MLX release for transcribe.cpp.

Run after preparing the two inputs described in docs/models.md:
    python -m turnlilt.backends.convert_termft model.safetensors Qwen3-ASR-1.7B-zh-TW-Q8_0.gguf term.gguf

The GGUF supplies architecture, tokenizer and tensor descriptors only. We
never read its payload in conversion mode. The two frontend constants are
computed from DSP parameters. All learned values come from TermFT. MLX
affine -> float32 -> GGML Q8_0 is lossy, including the BF16 audio matrices.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha1, sha256
import json
from math import prod
import os
from pathlib import Path
import struct

import numpy as np

from .manifest import MODELS


REPO = "MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit"
REVISION = "94a9881bc4d499309d47de4ba39b7cab47bde5f5"
SOURCE_SHA = "316b22f82b49ee40f49b6a022ee954b9e3b98dacbc89bfebfa7508de78c09d00"
SOURCE_SIZE = 2463307541
SCHEMA_SHA = "81354d5ef7fe74303f1d2e05d0264f5f5dde4a96ffb0f143712fc5def89a6e6f"
# Maxkuo/Qwen3-ASR-1.7B-zh-TW-GGUF @ f8c9aef94329e30f6c408a6d5c9255d83367a406
HEADER_SIZE = 5978907  # exact end of tensor directory, before alignment
HEADER_SHA = "13884ac5f45844da30915f86675582bfb294db2d219b2b5a3f94abdbb23f0ccb"
F32, Q8_0 = 0, 8
ALIGN = 32
CHUNK_ELEMS = 1 << 20


def require(condition, why):
    if not condition:
        raise ValueError(why)


def aligned(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def take(f, n):
    b = f.read(n)
    require(len(b) == n, f"short read at {f.tell()}, wanted {n} bytes")
    return b


def digest(f):
    f.seek(0)
    h = sha256()
    for chunk in iter(lambda: f.read(8 << 20), b""):
        h.update(chunk)
    f.seek(0)
    return h.hexdigest()


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple  # C order, i.e. reverse of the GGML extent list
    kind: int
    offset: int

    @property
    def nbytes(self):
        if self.kind == F32:
            return prod(self.shape) * 4
        require(self.kind == Q8_0 and self.shape[-1] % 32 == 0, self.name)
        return prod(self.shape) // 32 * 34


def gg_string(s):
    data = s.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def verify_tokenizer(tokens, merges):
    """Compare reconstructed tokenizer files to TermFT Git blob IDs."""
    vocab = {token: i for i, token in enumerate(tokens[:151643])}
    extra = {tokens[i]: i for i in range(151643, 151705)}
    files = {
        "4783fe10ac3adce15ac8f358ef5462739852c569":
            json.dumps(vocab, ensure_ascii=False, separators=(",", ":")),
        "0392e6cfed1ceb0679ecad2450fbacc40dfca138":
            json.dumps(extra, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7":
            "#version: 0.2\n" + "\n".join(merges) + "\n",
    }
    for expected, content in files.items():
        b = content.encode("utf-8")
        git_blob = f"blob {len(b)}\0".encode("ascii") + b
        require(sha1(git_blob).hexdigest() == expected, "TermFT token table mismatch")


def make_header(data, check_tokens=False):
    """Check byte identity before parsing. Rebuild model attribution only."""
    require(sha256(data).hexdigest() == HEADER_SHA, "wrong GGUF template header")
    magic, version, nt, nk = struct.unpack_from("<4sIQQ", data)
    require((magic, version, nt, nk) == (b"GGUF", 3, 709, 77), "bad GGUF v3")
    pos = 24

    def get(fmt):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, data, pos)[0]
        pos += struct.calcsize("<" + fmt)
        return value

    def string():
        nonlocal pos
        size = get("Q")
        pos += size
        return data[pos-size:pos].decode("utf-8")

    fields = []
    token_arrays = {}
    for _ in range(nk):
        start = pos
        key = string()
        kind = get("I")
        count = 1
        if kind == 9:  # array
            kind, count = get("I"), get("Q")
        if check_tokens and key in {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"}:
            token_arrays[key] = [string() for _ in range(count)]
        elif kind == 8:  # strings, including tokenizer tokens and merges
            for _ in range(count):
                length = get("Q")
                pos += length
        else:
            pos += count * {4: 4, 5: 4, 6: 4, 7: 1}[kind]
        if key.startswith(("stt.", "tokenizer.")) or key in {
                "general.architecture", "general.file_type", "general.basename",
                "general.languages"}:
            fields.append(data[start:pos])

    if check_tokens:
        verify_tokenizer(token_arrays["tokenizer.ggml.tokens"],
                         token_arrays["tokenizer.ggml.merges"])
    for key, value in {
        "general.name": "Qwen3-ASR 1.7B TermFT (MLX 8-bit to Q8_0)",
        "general.author": "MoYoYoTech",
        "general.license": "apache-2.0",
        "general.source.url": f"https://huggingface.co/{REPO}/tree/{REVISION}",
        "general.description": (
            f"All learned weights from {REPO} model.safetensors sha256 {SOURCE_SHA}. "
            "Offline Q8_0 conversion. Qwen3-ASR tokenizer and architecture metadata "
            "from Maxkuo/Qwen3-ASR-1.7B-zh-TW-GGUF, header sha256 " + HEADER_SHA
        ),
    }.items():
        fields.append(gg_string(key) + struct.pack("<I", 8) + gg_string(value))

    directory = data[pos:]
    tensors = []
    cursor = 0
    for _ in range(nt):
        name = string()
        dims = tuple(get("Q") for _ in range(get("I")))
        t = Tensor(name, dims[::-1], get("I"), get("Q"))
        require(t.offset == aligned(cursor), f"noncontiguous tensor {name}")
        cursor = t.offset + t.nbytes
        tensors.append(t)
    require(pos == len(data) and len({t.name for t in tensors}) == nt, "bad directory")
    header = struct.pack("<4sIQQ", magic, version, nt, len(fields))
    header += b"".join(fields) + directory
    return header.ljust(aligned(len(header)), b"\0"), tensors


def validate_schema(schema):
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("ascii")
    require(sha256(canonical).hexdigest() == SCHEMA_SHA, "wrong MLX tensor schema")
    entries = {k: v for k, v in schema.items() if k != "__metadata__"}
    cursor = 0
    for k, t in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = t["data_offsets"]
        nbytes = prod(t["shape"]) * {"U32": 4, "BF16": 2}[t["dtype"]]
        require(cursor == start and end == start + nbytes, f"invalid MLX span {k}")
        cursor = end
    require(cursor == 2463182080, "unexpected MLX payload length")
    return entries


def source_name(name):
    if name.startswith("enc.conv."):
        _, _, i, suffix = name.split(".")
        return f"audio_tower.conv2d{1+int(i)}.{suffix}"
    if name.startswith(("dec.blocks.", "enc.blocks.")):
        side, _, i, rest = name.split(".", 3)
        component, suffix = rest.rsplit(".", 1)
        if side == "enc":
            mapped = {
                "norm_attn": "self_attn_layer_norm", "norm_ffn": "final_layer_norm",
                "attn.q": "self_attn.q_proj", "attn.k": "self_attn.k_proj",
                "attn.v": "self_attn.v_proj", "attn.out": "self_attn.out_proj",
                "ffn.fc1": "fc1", "ffn.fc2": "fc2",
            }[component]
            return f"audio_tower.layers.{i}.{mapped}.{suffix}"
        mapped = {
            "norm_attn": "input_layernorm", "norm_ffn": "post_attention_layernorm",
            "attn.q": "self_attn.q_proj", "attn.k": "self_attn.k_proj",
            "attn.v": "self_attn.v_proj", "attn.o": "self_attn.o_proj",
            "attn.q_norm": "self_attn.q_norm", "attn.k_norm": "self_attn.k_norm",
            "ffn.up": "mlp.up_proj", "ffn.down": "mlp.down_proj",
            "ffn.gate": "mlp.gate_proj",
        }[component]
        return f"model.layers.{i}.{mapped}.{suffix}"
    if name.startswith("enc."):
        return "audio_tower." + name[4:]
    return {
        "dec.token_embd.weight": "model.embed_tokens.weight",
        "dec.output_norm.weight": "model.norm.weight",
    }[name]

def frontend():
    # Slaney mel conversion at 16 kHz, n_fft=400. Match the float32
    # triangular filters before applying area normalization.
    mel = np.linspace(0, 15 + 27*np.log(8)/np.log(6.4), 130)
    hz = np.where(mel < 15, mel*200/3, 1000*np.exp((mel-15)*np.log(6.4)/27))
    widths = np.diff(hz)
    delta = hz[:, None] - np.arange(201)*40
    triangles = np.minimum(-delta[:-2]/widths[:-1, None], delta[2:]/widths[1:, None])
    bank = np.maximum(0, triangles).astype("<f4")
    bank *= (2 / (hz[2:] - hz[:-2]))[:, None]
    window = (0.5 - 0.5*np.cos(2*np.pi*np.arange(400)/400)).astype("<f4")
    return {"frontend.mel_filterbank": bank, "frontend.window": window}


def plan(tensors, entries, frontend_values):
    """Bind every source exactly once and check shapes before opening output."""
    used = set()
    bindings = {}

    def bind(name, dtype, shape):
        require(name not in used, f"duplicate MLX binding {name}")
        entry = entries[name]
        require((entry["dtype"], tuple(entry["shape"])) == (dtype, shape),
                f"shape or dtype mismatch {name}")
        used.add(name)
        return entry

    for t in tensors:
        if t.name in frontend_values:
            require(t.kind == F32 and frontend_values[t.name].shape == t.shape, t.name)
            continue
        name = source_name(t.name)
        if len(t.shape) == 4:
            out, channels, h, w = t.shape
            require(t.kind == F32 and t.name.startswith("enc.conv."), name)
            binding = (bind(name, "BF16", (out, h, w, channels)),)
        elif len(t.shape) == 2 and t.name.startswith("dec."):
            rows, cols = t.shape
            require(t.kind == Q8_0 and cols % 64 == 0, name)
            prefix = name.removesuffix(".weight")
            binding = (bind(name, "U32", (rows, cols // 4)),
                       bind(prefix + ".scales", "BF16", (rows, cols // 64)),
                       bind(prefix + ".biases", "BF16", (rows, cols // 64)))
        else:
            require((len(t.shape), t.kind) in {(1, F32), (2, Q8_0)}, name)
            binding = (bind(name, "BF16", t.shape),)
        bindings[t.name] = binding
    require(used == entries.keys(), "unconsumed source tensors")
    require(len(bindings) == 707, "wrong learned tensor count")
    return bindings


def bf16(raw):
    # Numeric little-endian uint16 -> upper 16 bits of IEEE-754 binary32.
    bits = np.frombuffer(raw, "<u2").astype("<u4")
    bits <<= 16
    return bits.view("<f4")


def decode(packed, scales, biases):
    # Each U32 stores four unsigned lanes, low byte first. The MLX affine
    # scale may be negative. Do not center the integers around 128.
    x = np.frombuffer(packed, np.uint8).reshape(-1, 64).astype("<f4")
    x *= bf16(scales)[:, None]
    x += bf16(biases)[:, None]
    return x


def q8(x):
    """ggml quantize_row_q8_0_ref, little-endian fp16 delta and 32 int8s."""
    blocks = x.reshape(-1, 32)
    d = np.max(np.abs(blocks), axis=1) / np.float32(127.0)
    require(np.isfinite(d).all() and np.max(d) <= 65504, "bad Q8_0 scale")
    inverse = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    y = blocks * inverse[:, None]
    # C roundf rounds half away from zero. Avoid abs(x) + 0.5f at
    # values immediately below half, which can itself round up.
    mag = np.abs(y)
    nearest = np.floor(mag)
    nearest += mag - nearest >= np.float32(0.5)
    require(np.max(nearest) <= 127, "Q8_0 saturation")
    raw = np.empty((len(d), 34), dtype=np.uint8)
    raw[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    raw[:, 2:].view(np.int8)[:] = np.copysign(nearest, y)
    return raw


def convert_rows(f, base, t, binding):
    width = prod(t.shape[1:])
    step = max(1, CHUNK_ELEMS // width)
    for row in range(0, t.shape[0], step):
        n = min(step, t.shape[0] - row)

        def read(entry):
            start, end = entry["data_offsets"]
            stride = (end - start) // t.shape[0]
            f.seek(base + start + row * stride)
            return take(f, n * stride)

        if len(binding) == 3:
            x = decode(*(read(entry) for entry in binding))
        else:
            x = bf16(read(binding[0]))
            if len(t.shape) == 4:
                # MLX OHWI -> PyTorch OIHW. The GGML extents run W,H,I,O.
                _, channels, h, w = t.shape
                x = x.reshape(n, h, w, channels).transpose(0, 3, 1, 2)
        # conv_out is already channel-major [C,F]. Q/K stay split-half
        # (NeoX RoPE). GGUF only reverses dimension descriptors.
        if t.kind == Q8_0:
            yield q8(x)
        else:
            require(np.isfinite(x).all(), f"non-finite {t.name}")
            yield np.ascontiguousarray(x, dtype="<f4")


def write_payload(out, header, tensors, bindings, constants, src, base):
    out.write(header)
    for index, t in enumerate(tensors):
        gap = len(header) + t.offset - out.tell()
        require(0 <= gap < ALIGN, t.name)
        out.write(b"\0"*gap)
        if t.name in constants:
            out.write(constants[t.name])
        else:
            for array in convert_rows(src, base, t, bindings[t.name]):
                out.write(array)
        require(out.tell() == len(header) + t.offset + t.nbytes, f"bad length {t.name}")
        if t.name == "dec.token_embd.weight" or index % 100 == 0:
            print(f"{index+1}/{len(tensors)} {t.name}  {out.tell():,} bytes", flush=True)
    out.write(b"\0" * (aligned(out.tell()) - out.tell()))
    out.flush()
    os.fsync(out.fileno())
    return out.tell()

def check_math():
    """Small in-memory tests, including signs, lane order and halfway cases."""
    from io import BytesIO
    import math

    require(np.array_equal(bf16(bytes.fromhex("803f 00c0")), [1, -2]), "BF16")
    lanes = bytes(range(128))
    vals = decode(lanes, bytes.fromhex("803f 00c0"), bytes.fromhex("0040 803f"))
    expected = [v + 2 if v < 64 else 1 - 2*v for v in range(128)]
    require(vals.ravel().tolist() == expected, "MLX affine groups")
    blocks = np.vstack((vals.reshape(-1, 32), np.zeros((2, 32), "<f4")))
    blocks[-1, :8] = [-127, 127, -0.5, 0.5, 1.5, -1.5, 0.49999997, -0.49999997]
    reference = bytearray()
    for block in blocks:
        d = np.float32(max(abs(float(x)) for x in block) / 127)
        inv = np.float32(1 / float(d)) if d else np.float32(0)
        q = [int(math.copysign(math.floor(abs(float(x * inv)) + 0.5), x)) for x in block]
        reference += struct.pack("<e32b", d, *q)
    require(q8(blocks).tobytes() == reference, "GGML Q8_0 bytes")

    x = np.arange(2*3*3*4, dtype="<f4").reshape(2, 3, 3, 4)
    packed = (x.view("<u4") >> 16).astype("<u2").tobytes()
    f = BytesIO(b"prefix" + packed)
    t = Tensor("enc.conv.1.weight", (2, 4, 3, 3), F32, 0)
    array, = convert_rows(f, 6, t, ({"data_offsets": [0, len(packed)]},))
    require(all(array[o, c, h, w] == x[o, h, w, c] for o, c, h, w in np.ndindex(t.shape)),
            "OHWI -> OIHW")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("term", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check-headers", action="store_true",
                        help="validate input headers, tokenizer and synthetic math only")
    args = parser.parse_args()
    if (args.output is None) != args.check_headers:
        parser.error("supply an output path only in conversion mode")
    check_math()
    constants = frontend()
    with args.template.open("rb") as gg:
        header, tensors = make_header(take(gg, HEADER_SIZE), check_tokens=True)
        if args.check_headers:
            for t in tensors:
                if t.name in constants:
                    gg.seek(aligned(HEADER_SIZE) + t.offset)
                    require(take(gg, t.nbytes) == constants[t.name].tobytes(),
                            f"frontend mismatch {t.name}")
    expected_size = len(header) + aligned(tensors[-1].offset + tensors[-1].nbytes)
    with args.term.open("rb") as src:
        length = os.fstat(src.fileno()).st_size
        if args.check_headers and length <= 256 * 1024:
            schema = json.loads(take(src, length))
        else:
            require(length == SOURCE_SIZE, "wrong TermFT size")
            if not args.check_headers:
                require(not args.output.exists(), "output already exists")
                print("Verifying TermFT model.safetensors SHA-256...", flush=True)
                require(digest(src) == SOURCE_SHA, "wrong TermFT digest")
            size, = struct.unpack("<Q", take(src, 8))
            require(size == SOURCE_SIZE - 2463182080 - 8, "wrong TermFT header size")
            schema = json.loads(take(src, size))
        entries = validate_schema(schema)
        bindings = plan(tensors, entries, constants)
        print(f"MLX {len(entries)} tensors -> {len(bindings)} learned + {len(constants)} "
              f"computed. GGUF {len(header):,} header bytes, {expected_size:,} total bytes.",
              flush=True)
        if args.check_headers:
            print("Header, TermFT token tables, frontend and synthetic math checks passed.")
            return
        base = src.tell()
        pending = args.output.with_name(args.output.name + ".partial")
        with pending.open("xb") as out:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                total = write_payload(out, header, tensors, bindings, constants, src, base)
            require(total == expected_size, "wrong final size")
        with pending.open("rb") as result:
            require(os.fstat(result.fileno()).st_size == expected_size, "truncated output")
            require(take(result, len(header)) == header, "written header mismatch")
            output_digest = digest(result)
            require(output_digest == MODELS["term"]["term/term.gguf"],
                    "Output differs from the pinned TermFT SHA-256")
        if os.name == "nt":
            pending.rename(args.output)  # Windows rename fails if destination exists
        else:
            os.link(pending, args.output)  # atomically refuse to clobber on POSIX
            pending.unlink()
        print(f"SHA256 {output_digest}  {args.output}", flush=True)


if __name__ == "__main__":
    main()
