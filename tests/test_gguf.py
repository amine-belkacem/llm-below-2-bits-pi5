"""GGUF header parsing and byte accounting, on small files written by the test itself."""

import struct

import pytest

from below2bits.footprint import (
    bytes_by_family,
    effective_bandwidth,
    measured_bpw,
    tensor_family,
    weight_bytes_per_token,
)
from below2bits.gguf import GGML_TYPES, read_header
from helpers import check

TYPE_ID = {name: tid for tid, (name, _, _) in GGML_TYPES.items()}


def _string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, metadata, tensors, version=3, magic=b"GGUF"):
    """metadata: {key: str | int}, tensors: [(name, shape, type_name)]. No tensor data."""
    out = magic + struct.pack("<IQQ", version, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += _string(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + _string(value)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", value)
    offset = 0
    for name, shape, type_name in tensors:
        out += _string(name) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", d) for d in shape)
        out += struct.pack("<IQ", TYPE_ID[type_name], offset)
        offset += 1024
    path.write_bytes(out)
    return path


TIED = [
    ("token_embd.weight", (8, 4), "F16"),        # 32 values x 2 B            =  64 B
    ("blk.0.attn_norm.weight", (8,), "F32"),     #  8 values x 4 B            =  32 B
    ("blk.0.ffn_down.weight", (64, 2), "Q8_0"),  # 128 values = 4 blocks x 34 = 136 B
]
OUTPUT = ("output.weight", (32, 4), "Q4_0")      # 128 values = 4 blocks x 18 =  72 B


def test_header_metadata_and_tensors(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen3",
                                            "qwen3.block_count": 1}, TIED)
    h = read_header(path)
    check(h.version, 3, "version GGUF")
    check(h.metadata["general.architecture"], "qwen3", "architecture")
    check(h.metadata["qwen3.block_count"], 1, "nombre de blocs")
    check([t.name for t in h.tensors], [t[0] for t in TIED], "noms des tenseurs")
    check([t.n_bytes for t in h.tensors], [64, 32, 136], "octets par tenseur")


def test_measured_bpw_and_bytes_per_token_tied(tmp_path):
    h = read_header(write_gguf(tmp_path / "tied.gguf", {}, TIED))
    # 8 x (64 + 32 + 136) / (32 + 8 + 128) = 8 x 232 / 168 = 11.047619...
    check(measured_bpw(h), 8 * 232 / 168, "bpw mesure")
    # no output.weight: the embedding table is the output projection, read in full
    check(weight_bytes_per_token(h), 232, "octets lus par token (embeddings lies)")


def test_bytes_per_token_with_separate_output(tmp_path):
    h = read_header(write_gguf(tmp_path / "sep.gguf", {}, TIED + [OUTPUT]))
    # total 232 + 72 = 304, minus the embedding table (one row looked up) 64 -> 240
    check(weight_bytes_per_token(h), 240, "octets lus par token (sortie separee)")
    check(bytes_by_family(h), {"token_embd": 64, "norm": 32, "ffn_down": 136, "output": 72},
          "octets par famille")


def test_bad_magic_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="magic"):
        read_header(write_gguf(tmp_path / "bad.gguf", {}, TIED, magic=b"GGML"))


def test_truncated_file_is_rejected(tmp_path):
    path = write_gguf(tmp_path / "t.gguf", {"general.architecture": "qwen3"}, TIED)
    path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(ValueError, match="truncated"):
        read_header(path)


def test_shape_not_multiple_of_block_is_an_error(tmp_path):
    h = read_header(write_gguf(tmp_path / "odd.gguf", {}, [("blk.0.attn_q.weight", (30,), "Q8_0")]))
    with pytest.raises(ValueError, match="block size"):
        _ = h.tensors[0].n_bytes


@pytest.mark.parametrize("name,label", [
    # bpw printed by `llama-quantize --help` at the pinned tag
    ("Q1_0", 1.125), ("IQ1_S", 1.56), ("TQ1_0", 1.69), ("IQ1_M", 1.75),
    ("IQ2_XXS", 2.06), ("TQ2_0", 2.06), ("Q2_0", 2.25), ("IQ2_XS", 2.31),
    ("IQ3_XXS", 3.06), ("IQ3_S", 3.44), ("IQ4_XS", 4.25), ("IQ4_NL", 4.50),
])
def test_type_table_matches_llama_quantize(name, label):
    _, block, size = GGML_TYPES[TYPE_ID[name]]
    check(size * 8 / block, label, f"bpw du type {name}", rel=0, abs_=0.0051)


@pytest.mark.parametrize("name,family", [
    ("blk.0.attn_q.weight", "attn_qk"), ("blk.12.attn_k.weight", "attn_qk"),
    ("blk.3.attn_v.weight", "attn_v"), ("blk.3.attn_output.weight", "attn_output"),
    ("blk.3.ffn_gate.weight", "ffn_gate_up"), ("blk.3.ffn_up.weight", "ffn_gate_up"),
    ("blk.3.ffn_down.weight", "ffn_down"), ("blk.3.attn_q_norm.weight", "norm"),
    ("blk.3.ffn_norm.weight", "norm"), ("output_norm.weight", "norm"),
    ("output.weight", "output"), ("token_embd.weight", "token_embd"),
    ("rope_freqs.weight", "other"),
])
def test_tensor_family(name, family):
    check(tensor_family(name), family, f"famille de {name}")


def test_effective_bandwidth():
    # 1.2 GB read per token x 10 tokens/s = 12 GB/s
    check(effective_bandwidth(1.2e9, 10.0), 1.2e10, "bande passante effective")
    with pytest.raises(ValueError):
        effective_bandwidth(1e9, 0.0)
