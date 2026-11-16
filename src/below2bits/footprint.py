"""What a quantized model really costs: measured bpw, bytes per token, effective bandwidth.

The nominal bpw of a format (IQ1_S = 1.56) is not what a model file pays: llama.cpp keeps
the embeddings, the output matrix and the norms at a higher precision. Every figure in this
repo therefore uses the *measured* bpw, computed from the tensor table of the GGUF file.
The tokenizer stored in the metadata is left out on purpose: for Qwen3-0.6B it is several
MB, which would inflate the bpw of the smallest model by a few percent.
"""

from __future__ import annotations

import re
from collections import defaultdict

from .gguf import GGUFHeader

# Raspberry Pi 5 memory: LPDDR4X-4267 on a 32-bit bus.
# 4267e6 transfers/s x 4 bytes = 17.068 GB/s. A theoretical ceiling, never reached.
PI5_PEAK_BANDWIDTH_BYTES_PER_S = 4267e6 * 4

_BLOCK = re.compile(r"^blk\.(\d+)\.(.+)\.(weight|bias|scale)$")

# Tensor families used by the per-tensor study (part C). Order matters: first match wins.
_FAMILIES = (
    ("attn_qk", re.compile(r"^attn_(q|k)$")),
    ("attn_v", re.compile(r"^attn_v$")),
    ("attn_output", re.compile(r"^attn_output$")),
    ("ffn_gate_up", re.compile(r"^ffn_(gate|up)$")),
    ("ffn_down", re.compile(r"^ffn_down$")),
    ("norm", re.compile(r"norm")),
)


def tensor_family(name: str) -> str:
    """Map a GGUF tensor name to the family it belongs to.

    >>> tensor_family("blk.3.ffn_down.weight")
    'ffn_down'
    """
    if name.startswith("token_embd."):
        return "token_embd"
    if name.startswith("output_norm."):
        return "norm"
    if name.startswith("output."):
        return "output"
    m = _BLOCK.match(name)
    if m is None:
        return "other"
    for family, pattern in _FAMILIES:
        if pattern.search(m.group(2)):
            return family
    return "other"


def measured_bpw(header: GGUFHeader) -> float:
    """8 x (bytes of all tensors) / (number of weights)."""
    n_bytes = sum(t.n_bytes for t in header.tensors)
    n_weights = sum(t.n_elements for t in header.tensors)
    if n_weights == 0:
        raise ValueError("model has no tensors")
    return 8 * n_bytes / n_weights


def bytes_by_family(header: GGUFHeader) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for t in header.tensors:
        out[tensor_family(t.name)] += t.n_bytes
    return dict(out)


def weight_bytes_per_token(header: GGUFHeader) -> int:
    """Bytes of weights read to generate one token (batch 1, short context).

    Every matrix is read once per token, except the token embedding table: generation only
    looks up one row of it, which I count as zero. When the model has no separate output
    matrix (tied embeddings, as in Qwen3 0.6B to 4B), the embedding table *is* the output
    projection and is read in full. KV cache reads are ignored: at the 128-token depth of
    tg128 they are well under 1 % of the weights for these models.
    """
    has_output = header.tensor("output.weight") is not None
    total = 0
    for t in header.tensors:
        if t.name.startswith("token_embd.") and has_output:
            continue
        total += t.n_bytes
    return total


def effective_bandwidth(bytes_per_token: float, tokens_per_s: float) -> float:
    """Bytes/s the CPU actually streamed during generation."""
    if bytes_per_token <= 0 or tokens_per_s <= 0:
        raise ValueError("bytes per token and tokens/s must be positive")
    return bytes_per_token * tokens_per_s
