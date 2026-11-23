#!/usr/bin/env bash
# J1 on the Pi: Qwen3-1.7B at Q8_0, IQ2_XXS and IQ1_S, every capability, plus the checks
# that decide whether the instrument can be trusted (C1, position bias, timing for R10).
#
# Usage (on the Pi, repo root, desktop stopped, governor performance):
#     bash bench/run_j1.sh 2>&1 | tee results/j1_pi.log
# It can be stopped and restarted: every step skips what is already done.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PY="$REPO_ROOT/.venv/bin/python"
SERVER="${LLAMA_DIR:-$HOME/llama.cpp}/build/bin/llama-server"
MODELS="${MODELS_DIR:-$HOME/models}"
NAME=qwen3-1.7b
REVISION=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
LEVELS=(Q8_0 IQ2_XXS IQ1_S)

stamp() { echo "== $(date '+%F %T') $*"; }

stamp "item sets and calibration text (rebuilt here, compared with the committed hashes)"
"$PY" scripts/prepare_data.py --check
[[ -f data/calib/calibration_enfr.txt ]] || "$PY" scripts/make_calibration.py --check
"$PY" scripts/make_calibration.py --verify

stamp "quantization"
bash bench/quantize_model.sh Qwen/Qwen3-1.7B "$REVISION" "$NAME" "${LEVELS[@]}"

for level in "${LEVELS[@]}"; do
    stamp "speed and memory: $level"
    [[ -f "results/bench/$NAME-$level/llama_bench.json" ]] || \
        bash bench/bench_model.sh "$MODELS/$NAME-$level.gguf" "$NAME-$level"
done

for level in "${LEVELS[@]}"; do
    stamp "evaluation: $level"
    "$PY" scripts/run_eval.py --model "$MODELS/$NAME-$level.gguf" --config "$NAME-$level" \
        --server "$SERVER"
done

stamp "C1: re-run of 100 items per set on Q8_0, must give identical answers"
"$PY" scripts/run_eval.py --model "$MODELS/$NAME-Q8_0.gguf" --config "$NAME-Q8_0" \
    --server "$SERVER" --limit 100 --sets arith arc mmlu_en mmlu_fr --out results/repeat
"$PY" scripts/compare_runs.py "results/raw/$NAME-Q8_0" "results/repeat/$NAME-Q8_0" --min 1.0 || true

stamp "position bias: MMLU-EN on Q8_0 with the options rotated by one"
"$PY" scripts/run_eval.py --model "$MODELS/$NAME-Q8_0.gguf" --config "$NAME-Q8_0" \
    --server "$SERVER" --sets mmlu_en --shift 1

stamp "summary"
"$PY" scripts/summarize.py
