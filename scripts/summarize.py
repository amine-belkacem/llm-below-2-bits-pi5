"""First-look table of a run: accuracy per configuration and set, with Wilson intervals.

    python scripts/summarize.py                 # every config in results/raw
    python scripts/summarize.py --split dev

This is the quick check after a night of runs on the Pi, not the analysis: the paired
statistics and the figures come in J2 (analysis/), once the whole matrix exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from below2bits.stats import wilson_interval  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", type=Path, default=ROOT / "results" / "raw")
    p.add_argument("--split", default="test")
    args = p.parse_args()

    rows = defaultdict(lambda: {"n": 0, "right": 0, "no_letter": 0, "wall": 0.0})
    for path in sorted(args.raw.glob(f"*/*_{args.split}*.jsonl")):
        if path.name == "runs.jsonl":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = (r["config"], r["set"] + (f"+{r['shift']}" if r.get("shift") else ""))
            row = rows[key]
            row["n"] += 1
            row["right"] += bool(r["correct"])
            row["no_letter"] += bool(r.get("no_letter"))
            row["wall"] += r["wall_s"]

    print(f"{'config':30s} {'set':16s} {'n':>4s} {'acc':>6s} {'95% CI':>15s} "
          f"{'no letter':>9s} {'s/item':>7s}")
    for (config, name), r in sorted(rows.items()):
        low, high = wilson_interval(r["right"], r["n"])
        print(f"{config:30s} {name:16s} {r['n']:4d} {r['right'] / r['n']:6.3f} "
              f"[{low:.3f}, {high:.3f}] {r['no_letter']:9d} {r['wall'] / r['n']:7.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
