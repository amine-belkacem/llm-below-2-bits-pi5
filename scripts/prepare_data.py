"""Download the pinned sources and build every item set used by the evaluation.

    python scripts/prepare_data.py            # writes data/prepared/*.jsonl
    python scripts/prepare_data.py --check    # same, then compares with the committed manifest

The item files are not committed (see below2bits/data.py). What is committed is
results/data_manifest.json: the SHA-256 of each prepared file and the list of item ids.
If the PC and the Pi produce the same manifest, they evaluate exactly the same questions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from below2bits import arith, data  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "prepared"
MANIFEST = ROOT / "results" / "data_manifest.json"


def build() -> dict:
    paths = {s.name: data.fetch(s, RAW) for s in data.SOURCES}
    files: dict[str, dict] = {}

    def emit(name: str, rows: list[dict]) -> None:
        digest = data.write_jsonl(OUT / f"{name}.jsonl", rows)
        files[name] = {"sha256": digest, "n": len(rows), "ids": [r["id"] for r in rows]}

    # Parallel EN/FR sets: the same indices are drawn once and used for both languages,
    # so a gap between languages cannot come from different questions.
    mmlu = data.load_mmlu_pair(paths["mmlu_en"], paths["mmlu_fr"])
    test, dev = data.split_test_dev(len(mmlu), data.N_TEST, data.N_DEV, data.SEED)
    for split, idx in (("test", test), ("dev", dev)):
        emit(f"mmlu_en_{split}", [mmlu[i][0] for i in idx])
        emit(f"mmlu_fr_{split}", [mmlu[i][1] for i in idx])

    bele = data.load_belebele_pair(paths["belebele_en"], paths["belebele_fr"])
    test, dev = data.split_test_dev(len(bele), data.N_TEST, data.N_DEV, data.SEED)
    for split, idx in (("test", test), ("dev", dev)):
        emit(f"belebele_en_{split}", [bele[i][0] for i in idx])
        emit(f"belebele_fr_{split}", [bele[i][1] for i in idx])

    passages = data.belebele_passages(bele)
    emit("passages_en", [p[0] for p in passages])
    emit("passages_fr", [p[1] for p in passages])

    arc = data.load_arc_challenge(paths["arc_challenge"])
    test, dev = data.split_test_dev(len(arc), data.N_TEST, data.N_DEV, data.SEED)
    emit("arc_test", [arc[i] for i in test])
    emit("arc_dev", [arc[i] for i in dev])

    gsm = data.load_gsm8k(paths["gsm8k"])
    test, dev = data.split_test_dev(len(gsm), data.N_GSM8K, data.N_GSM8K // 2, data.SEED)
    emit("gsm8k_test", [gsm[i] for i in test])
    emit("gsm8k_dev", [gsm[i] for i in dev])

    # Arithmetic: the dev set comes from another seed, minus any operation already in test.
    arith_test = arith.generate(data.SEED)
    taken = {(i.op, i.a, i.b) for i in arith_test}
    arith_dev = [i for i in arith.generate(data.SEED + 1) if (i.op, i.a, i.b) not in taken]
    emit("arith_test", [i.to_dict() for i in arith_test])
    emit("arith_dev", [i.to_dict() for i in arith_dev][: data.N_DEV])

    return {
        "seed": data.SEED,
        "sources": [{"name": s.name, "repo": s.repo, "revision": s.revision, "path": s.path,
                     "sha256": s.sha256, "licence": s.licence} for s in data.SOURCES],
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="fail if the result differs from the committed manifest")
    args = parser.parse_args()

    manifest = build()
    if args.check:
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        bad = [k for k in manifest["files"]
               if committed["files"].get(k, {}).get("sha256") != manifest["files"][k]["sha256"]]
        if bad:
            print("ECHEC data manifest: these sets differ from the committed ones: "
                  + ", ".join(bad))
            return 1
        print(f"OK: {len(manifest['files'])} item sets identical to the committed manifest")
        return 0
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
    for name, f in manifest["files"].items():
        print(f"{name:20s} n={f['n']:4d}  {f['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
