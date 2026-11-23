#!/usr/bin/env bash
# Speed and memory of one model on the Pi (spec §4, requirements R4 and R5).
#
# Usage: bash bench/bench_model.sh path/to/model.gguf <config_name>
#
#   speed : llama-bench pp512 + tg128, 4 threads, 5 repetitions
#   memory: peak RSS of llama-bench with a 2048-token prompt and 16 generated tokens,
#           i.e. weights + KV cache + compute buffers for a 2064-token context
# Board state (temperature, clock, throttling, governor, desktop on/off) is logged before
# and after, as in pi5-llm-quant-map: a speed number without it cannot be trusted.
set -euo pipefail

if [[ $# -ne 2 || ! -f "$1" ]]; then
    echo "usage: $0 path/to/model.gguf <config_name>" >&2
    exit 2
fi
MODEL="$1"; CONFIG="$2"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LLAMA_DIR:-$HOME/llama.cpp}/build/bin"
OUT="$REPO_ROOT/results/bench/$CONFIG"
mkdir -p "$OUT"
CPUFREQ=/sys/devices/system/cpu/cpu0/cpufreq

board_state() {
    local when="$1"
    echo "temp_c_${when}: $(awk '{printf "%.1f", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp)"
    echo "cpu_khz_${when}: $(cat "$CPUFREQ/scaling_cur_freq")"
    if command -v vcgencmd > /dev/null; then
        echo "throttled_${when}: $(vcgencmd get_throttled)"
    else
        echo "throttled_${when}: unavailable (no vcgencmd)"
    fi
}

governor="$(cat "$CPUFREQ/scaling_governor")"
if [[ "$governor" != "performance" ]]; then
    echo "warning: governor is '$governor', not 'performance' (see docs/RASPBERRY_PI.md)" >&2
fi

{
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel: $(uname -r)"
    grep PRETTY_NAME /etc/os-release
    echo "governor: $governor"
    echo "graphical_session_active: $(systemctl is-active display-manager 2>/dev/null || true)"
    echo "llama_cpp_tag: $(tr -d '[:space:]' < "$REPO_ROOT/LLAMA_CPP_VERSION")"
    echo "model_file: $(basename "$MODEL")"
    echo "model_sha256: $(sha256sum "$MODEL" | cut -d' ' -f1)"
    board_state before
} > "$OUT/env.txt"

"$BIN/llama-bench" -m "$MODEL" -p 512 -n 128 -t 4 -r 5 -o json > "$OUT/llama_bench.json"

# GNU time (not the bash builtin) reports the peak RSS of the whole process.
/usr/bin/time -v "$BIN/llama-bench" -m "$MODEL" -p 2048 -n 16 -t 4 -r 1 -o json \
    > "$OUT/rss_run.json" 2> "$OUT/time.txt"

board_state after >> "$OUT/env.txt"
echo "$CONFIG: results in $OUT"
grep -E "temp_c|cpu_khz" "$OUT/env.txt"
