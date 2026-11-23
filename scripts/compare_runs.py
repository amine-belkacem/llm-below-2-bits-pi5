"""Share of identical answers between two runs of the same configuration (C1, C2).

    python scripts/compare_runs.py results/raw/qwen3-1.7b-Q8_0 results/repeat/qwen3-1.7b-Q8_0

C1 (same machine, re-run) expects 100 %. C2 (PC vs Pi) expects at least 99 %: the two
CPUs sum floating-point numbers in a different order, so a near-tie between two letters
can flip, but rarely.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(run_dir: Path) -> dict[tuple[str, str], object]:
    preds = {}
    for path in run_dir.glob("*.jsonl"):
        if path.name == "runs.jsonl":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            preds[(path.stem, r["id"])] = r["pred"]
    return preds


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--min", type=float, default=1.0, help="required share of identical answers")
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    common = sorted(a.keys() & b.keys())
    if not common:
        print("ECHEC comparaison : aucun item commun")
        return 1
    same = sum(a[k] == b[k] for k in common)
    share = same / len(common)
    diff = [k for k in common if a[k] != b[k]]
    print(f"{same}/{len(common)} identical answers ({share:.4f}); differing: {diff[:10]}")
    if share < args.min:
        print(f"ECHEC accord : obtenu {share:.4f}, attendu >= {args.min}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
