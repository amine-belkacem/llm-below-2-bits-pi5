#!/usr/bin/env bash
# Build llama.cpp on the Raspberry Pi 5 at the release pinned in LLAMA_CPP_VERSION,
# and create the Python environment used by the evaluation harness.
#
# Usage (on the Pi, from the repo root):  bash bench/pi_setup.sh
# The llama.cpp checkout goes to ~/llama.cpp, outside the repo. It is the same tag as in
# pi5-llm-quant-map, so speed numbers of the two projects can be compared.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="$(tr -d '[:space:]' < "$REPO_ROOT/LLAMA_CPP_VERSION")"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This script is meant for a 64-bit OS on the Pi (aarch64), found $(uname -m)." >&2
    exit 1
fi

sudo apt-get update
sudo apt-get install -y build-essential cmake git time python3-venv

if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
git -C "$LLAMA_DIR" fetch --tags --quiet
git -C "$LLAMA_DIR" checkout --quiet "$TAG"

# GGML_NATIVE compiles for the Cortex-A76 it runs on (NEON + dot product). Curl is off:
# models are downloaded explicitly, never by the binaries.
# LLAMA_BUILD_NUMBER is given explicitly (b12387 -> 12387): the server build fetches web UI
# assets for that version number, and a clone without full history reports "b1", whose
# assets do not exist. This is what broke my first build on the PC.
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_NUMBER="${TAG#b}"
cmake --build "$LLAMA_DIR/build" -j4 --target \
      llama-server llama-bench llama-perplexity llama-quantize llama-imatrix

python3 -m venv "$REPO_ROOT/.venv"
"$REPO_ROOT/.venv/bin/pip" install --quiet -r "$REPO_ROOT/requirements-dev.txt"
"$REPO_ROOT/.venv/bin/pip" install --quiet -e "$REPO_ROOT" --no-deps

echo
echo "llama.cpp $TAG ($(git -C "$LLAMA_DIR" rev-parse --short HEAD)) built in $LLAMA_DIR/build/bin"
"$LLAMA_DIR/build/bin/llama-quantize" --help 2>&1 | grep -E "Q1_0|IQ1_S|TQ1_0" || true
