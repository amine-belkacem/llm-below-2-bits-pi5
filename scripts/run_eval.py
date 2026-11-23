"""Evaluate one model configuration on the item sets.

    python scripts/run_eval.py --model models/qwen3-1.7b-IQ1_S.gguf --config qwen3-1.7b-IQ1_S \
        --server ~/llama.cpp/build/bin/llama-server

Starts its own llama-server, runs the requested sets, and writes one JSONL file per set
under results/raw/<config>/. Re-running the same command resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from below2bits import harness  # noqa: E402

PREPARED = ROOT / "data" / "prepared"
# set name -> (task, language, file stem). Every set has a _test and a _dev file.
SETS = {
    "arith": ("arith", "en", "arith"),
    "arc": ("arc", "en", "arc"),
    "gsm8k": ("gsm8k", "en", "gsm8k"),
    "mmlu_en": ("mmlu", "en", "mmlu_en"),
    "mmlu_fr": ("mmlu", "fr", "mmlu_fr"),
    "belebele_en": ("belebele", "en", "belebele_en"),
    "belebele_fr": ("belebele", "fr", "belebele_fr"),
}
# cheapest first: a broken setup shows up in minutes, not after an hour of GSM8K
DEFAULT_ORDER = ["arith", "arc", "mmlu_en", "mmlu_fr", "belebele_en", "belebele_fr", "gsm8k"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", required=True, help="name used in results/raw/<config>/")
    p.add_argument("--server", type=Path, required=True, help="path to llama-server")
    p.add_argument("--sets", nargs="+", default=DEFAULT_ORDER, choices=sorted(SETS))
    p.add_argument("--split", default="test", choices=["test", "dev"])
    p.add_argument("--limit", type=int, default=None, help="items per set (smoke runs)")
    p.add_argument("--shift", type=int, default=0, help="rotate MCQ options (bias check)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--no-chat", action="store_true", help="base model without chat template")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "raw")
    args = p.parse_args()

    out_dir = args.out / args.config
    out_dir.mkdir(parents=True, exist_ok=True)
    header = {
        "config": args.config, "model_file": args.model.name,
        "model_sha256": sha256_file(args.model),
        "llama_cpp": (ROOT / "LLAMA_CPP_VERSION").read_text().strip(),
        "host": platform.node(), "machine": platform.machine(),
        "threads": args.threads, "ctx": args.ctx, "chat": not args.no_chat,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(out_dir / "runs.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(header) + "\n")

    server = harness.LlamaServer(args.server, args.model, port=args.port, ctx=args.ctx,
                                 threads=args.threads, log_path=out_dir / "server.log")
    with server:
        client = harness.Client(server.url, chat=not args.no_chat)
        for name in args.sets:
            task, lang, stem = SETS[name]
            items = harness.read_items(PREPARED / f"{stem}_{args.split}.jsonl")
            suffix = f"_shift{args.shift}" if args.shift else ""
            out_path = out_dir / f"{name}_{args.split}{suffix}.jsonl"
            meta = {"config": args.config, "set": name, "task": task, "lang": lang,
                    "split": args.split, "shift": args.shift}
            runner = harness.task_runner(task, lang, args.shift)
            t0, n, right, no_letter = time.time(), 0, 0, 0
            for rec in harness.run_set(client, items, runner, out_path, meta, args.limit):
                n += 1
                right += rec["correct"]
                no_letter += rec.get("no_letter", False)
            done = len(harness.done_ids(out_path))
            print(f"{args.config:28s} {name:12s} +{n:4d} items in {time.time() - t0:7.1f} s"
                  f"  ({done}/{len(items)} done, this batch {right}/{max(n, 1)} right,"
                  f" no letter {no_letter})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
