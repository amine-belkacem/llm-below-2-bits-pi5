"""End-to-end run against a real llama-server (spec §10).

Needs two environment variables, set by the CI `integration` job:
    LLAMA_SERVER  path to the llama-server binary of the pinned llama.cpp release
    TEST_MODEL    path to SmolLM2-135M-Instruct-Q4_0.gguf (92 MB, Apache 2.0)
Without them the test is skipped, so a plain `pytest` stays offline and fast.

SmolLM2-135M is far too small for MMLU: the point is not its
score but that the whole chain works with the real server (process start, health check,
HTTP API, chat template, log-prob format, JSONL output, resume).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import check

ROOT = Path(__file__).resolve().parents[1]
SERVER = os.environ.get("LLAMA_SERVER")
MODEL = os.environ.get("TEST_MODEL")
SETS = ["arith", "arc", "mmlu_fr", "belebele_en", "gsm8k"]

pytestmark = pytest.mark.skipif(not (SERVER and MODEL), reason="LLAMA_SERVER/TEST_MODEL unset")


def run(out_dir: Path) -> str:
    cmd = [sys.executable, str(ROOT / "scripts" / "run_eval.py"), "--model", MODEL,
           "--config", "tiny", "--server", SERVER, "--limit", "3",
           "--split", "dev", "--ctx", "2048", "--threads", "2", "--port", "8097",
           "--out", str(out_dir), "--sets", *SETS]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, f"ECHEC run_eval : code {done.returncode}\n{done.stderr[-2000:]}"
    return done.stdout


def test_full_chain_and_resume(tmp_path):
    run(tmp_path)
    out = tmp_path / "tiny"
    for name in SETS:
        lines = (out / f"{name}_dev.jsonl").read_text(encoding="utf-8").splitlines()
        check(len(lines), 3, f"items ecrits pour {name}")
        rec = json.loads(lines[0])
        for key in ("id", "config", "set", "pred", "answer", "correct", "prompt_n", "wall_s"):
            assert key in rec, f"ECHEC champ {key} absent de {name} : obtenu {sorted(rec)}"
        if name in ("arc", "mmlu_fr", "belebele_en"):
            assert isinstance(rec["letter_logprobs"], dict), "ECHEC log-probas des lettres"
    header = json.loads((out / "runs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    check(len(header["model_sha256"]), 64, "empreinte du modele dans l'en-tete")

    # same command again: everything is already done, nothing may be appended
    stdout = run(tmp_path)
    for name in SETS:
        n = len((out / f"{name}_dev.jsonl").read_text(encoding="utf-8").splitlines())
        check(n, 3, f"reprise sans doublon pour {name}")
    assert "+   0 items" in stdout, f"ECHEC reprise : sortie {stdout!r}"
