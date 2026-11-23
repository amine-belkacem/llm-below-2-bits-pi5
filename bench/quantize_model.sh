#!/usr/bin/env bash
# Build every quantization level of one model, on the Pi.
#
# Usage:  bash bench/quantize_model.sh <hf_repo> <revision> <short_name> [LEVEL ...]
# e.g.    bash bench/quantize_model.sh Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
#             qwen3-1.7b Q8_0 IQ2_XXS IQ1_S
#
# Steps, all with the llama.cpp tag pinned in LLAMA_CPP_VERSION:
#   1. download the official safetensors at a fixed revision
#   2. convert to a BF16 GGUF (the only lossless step)
#   3. quantize to Q8_0, the reference
#   4. importance matrix on the frozen EN+FR calibration text, computed on Q8_0
#      (BF16 8B is 16 GB and does not fit next to the OS in the Pi's 16 GB)
#   5. every other level from BF16, all with the same imatrix
#   6. one manifest per file in results/models/
# Already existing outputs are kept, so the script can be re-run after an interruption.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: $0 <hf_repo> <revision> <short_name> [LEVEL ...]" >&2
    exit 2
fi
REPO_ID="$1"; REVISION="$2"; NAME="$3"; shift 3
LEVELS=("$@")
if [[ ${#LEVELS[@]} -eq 0 ]]; then
    LEVELS=(Q8_0 Q4_K_M Q2_K IQ2_M IQ2_XXS IQ1_M IQ1_S Q1_0)
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
BIN="$LLAMA_DIR/build/bin"
MODELS="${MODELS_DIR:-$HOME/models}"
HF_DIR="$MODELS/hf/$NAME"
CALIB="$REPO_ROOT/data/calib/calibration_enfr.txt"
CONVERT_VENV="$LLAMA_DIR/.venv-convert"
PY="$REPO_ROOT/.venv/bin/python"

mkdir -p "$MODELS" "$HF_DIR"
"$PY" "$REPO_ROOT/scripts/make_calibration.py" --verify

# Conversion needs torch and the llama.cpp gguf package: kept in their own venv so the
# evaluation environment stays small.
if [[ ! -x "$CONVERT_VENV/bin/python" ]]; then
    python3 -m venv "$CONVERT_VENV"
    "$CONVERT_VENV/bin/pip" install --quiet -r "$LLAMA_DIR/requirements/requirements-convert_hf_to_gguf.txt"
    "$CONVERT_VENV/bin/pip" install --quiet "huggingface_hub>=0.24"
fi

# 1. download (pinned revision; resumes if interrupted)
"$CONVERT_VENV/bin/python" - "$REPO_ID" "$REVISION" "$HF_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1:4]
snapshot_download(repo, revision=rev, local_dir=out,
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
EOF

BF16="$MODELS/$NAME-BF16.gguf"
Q8="$MODELS/$NAME-Q8_0.gguf"
IMATRIX="$MODELS/$NAME.imatrix"

# 2. BF16
if [[ ! -f "$BF16" ]]; then
    "$CONVERT_VENV/bin/python" "$LLAMA_DIR/convert_hf_to_gguf.py" "$HF_DIR" \
        --outtype bf16 --outfile "$BF16"
fi
# 3. reference
if [[ ! -f "$Q8" ]]; then
    "$BIN/llama-quantize" "$BF16" "$Q8" Q8_0
fi
# 4. importance matrix, 512-token chunks over the whole calibration text
if [[ ! -f "$IMATRIX" ]]; then
    "$BIN/llama-imatrix" -m "$Q8" -f "$CALIB" -o "$IMATRIX" -c 512 -t 4 --no-ppl
fi
# 5. levels
for level in "${LEVELS[@]}"; do
    out="$MODELS/$NAME-$level.gguf"
    [[ "$level" == "Q8_0" || -f "$out" ]] && continue
    "$BIN/llama-quantize" --imatrix "$IMATRIX" "$BF16" "$out" "$level" 4
done
# 6. manifests
files=()
for level in "${LEVELS[@]}"; do files+=("$MODELS/$NAME-$level.gguf"); done
"$PY" "$REPO_ROOT/scripts/model_manifest.py" "${files[@]}" --imatrix "$IMATRIX"
