"""Describe quantized models from their GGUF header: hash, measured bpw, bytes per token.

    python scripts/model_manifest.py models/qwen3-1.7b-*.gguf --imatrix models/qwen3-1.7b.imatrix

Writes results/models/<file stem>.json for each model (requirement R2). The weights stay
out of git; these small files are what ties every result to the exact file that produced it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from below2bits.footprint import bytes_by_family, measured_bpw, weight_bytes_per_token  # noqa: E402
from below2bits.gguf import read_header  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(path: Path, imatrix: Path | None) -> dict:
    header = read_header(path)
    types = Counter()
    for t in header.tensors:
        types[t.type_name] += t.n_elements
    n_weights = sum(types.values())
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "file_bytes": path.stat().st_size,
        "architecture": header.metadata.get("general.architecture"),
        "n_weights": n_weights,
        "tensor_bytes": sum(t.n_bytes for t in header.tensors),
        "measured_bpw": measured_bpw(header),
        "weight_bytes_per_token": weight_bytes_per_token(header),
        "bytes_by_family": bytes_by_family(header),
        # share of the weights stored in each ggml type, e.g. {"IQ1_S": 0.93, "Q6_K": 0.05}
        "type_share": {k: round(v / n_weights, 5) for k, v in types.most_common()},
        "quantize_file_type": header.metadata.get("general.file_type"),
        "imatrix_sha256": sha256_file(imatrix) if imatrix else None,
        "llama_cpp": (ROOT / "LLAMA_CPP_VERSION").read_text().strip(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--imatrix", type=Path, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "models")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        info = describe(model, args.imatrix)
        (args.out / f"{model.stem}.json").write_text(
            json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{model.name:40s} {info['measured_bpw']:6.3f} bpw  "
              f"{info['weight_bytes_per_token'] / 1e6:8.1f} MB/token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
