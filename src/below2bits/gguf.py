"""Minimal reader for the GGUF header: metadata and tensor table, never the weights.

Why not the `gguf` package from llama.cpp? I only need the tensor names, shapes and types,
and I want the byte accounting (which drives the "measured bpw" axis of every figure) to be
code I can read in one sitting. The format is documented in ggml/include/gguf.h.

Layout (little endian, version 3):
    magic "GGUF" | uint32 version | uint64 n_tensors | uint64 n_kv
    n_kv x (string key, uint32 value_type, value)
    n_tensors x (string name, uint32 n_dims, uint64 dims[n_dims], uint32 ggml_type, uint64 offset)
    padding to `general.alignment` (default 32), then the tensor data.
A string is uint64 length + UTF-8 bytes, without terminator.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# ggml_type id -> (name, elements per block, bytes per block).
# Ids come from `enum ggml_type` in ggml.h and sizes from the static_asserts in
# ggml-common.h, both read at the pinned llama.cpp tag (see LLAMA_CPP_VERSION).
# Cross-check: bytes * 8 / elements gives the bpw printed by llama-quantize --help
# (IQ1_S 50*8/256 = 1.5625, Q1_0 18*8/128 = 1.125, ...), see tests/test_gguf.py.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}

# Metadata value types (enum gguf_type in gguf.h) -> struct format, or None for the
# variable-length ones handled by hand.
_SCALAR_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_STRING, _ARRAY = 8, 9


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.type_id][0]

    @property
    def n_elements(self) -> int:
        return prod(self.shape)

    @property
    def n_bytes(self) -> int:
        _, block, size = GGML_TYPES[self.type_id]
        if self.n_elements % block:
            raise ValueError(f"{self.name}: {self.n_elements} elements is not a multiple "
                             f"of the {self.type_name} block size {block}")
        return self.n_elements // block * size


@dataclass(frozen=True)
class GGUFHeader:
    version: int
    metadata: dict[str, object]
    tensors: tuple[TensorInfo, ...]

    def tensor(self, name: str) -> TensorInfo | None:
        for t in self.tensors:
            if t.name == name:
                return t
        return None


class _Reader:
    def __init__(self, f: BinaryIO):
        self._f = f

    def _read(self, n: int) -> bytes:
        data = self._f.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF header")
        return data

    def scalar(self, fmt: str):
        return struct.unpack(fmt, self._read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = self.scalar("<Q")
        if length > 1 << 30:  # a corrupted length would otherwise try to allocate gigabytes
            raise ValueError(f"implausible string length {length}")
        return self._read(length).decode("utf-8")

    def value(self, vtype: int):
        if vtype in _SCALAR_FORMATS:
            return self.scalar(_SCALAR_FORMATS[vtype])
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            elem_type = self.scalar("<I")
            count = self.scalar("<Q")
            return [self.value(elem_type) for _ in range(count)]
        raise ValueError(f"unknown GGUF metadata type {vtype}")


def read_header(path: str | Path) -> GGUFHeader:
    with open(path, "rb") as f:
        r = _Reader(f)
        if r._read(4) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (bad magic)")
        version = r.scalar("<I")
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"{path}: GGUF version {version} not supported")
        n_tensors = r.scalar("<Q")
        n_kv = r.scalar("<Q")

        metadata: dict[str, object] = {}
        for _ in range(n_kv):
            key = r.string()
            metadata[key] = r.value(r.scalar("<I"))

        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.scalar("<I")
            shape = tuple(r.scalar("<Q") for _ in range(n_dims))
            type_id = r.scalar("<I")
            offset = r.scalar("<Q")
            if type_id not in GGML_TYPES:
                raise ValueError(f"{name}: ggml type {type_id} is not in the table")
            tensors.append(TensorInfo(name, shape, type_id, offset))
    return GGUFHeader(version, metadata, tuple(tensors))
