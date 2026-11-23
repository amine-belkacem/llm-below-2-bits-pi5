# What breaks first below 2 bits? Small LLMs on a Raspberry Pi 5

[![tests](https://github.com/amine-belkacem/llm-below-2-bits-pi5/actions/workflows/tests.yml/badge.svg)](https://github.com/amine-belkacem/llm-below-2-bits-pi5/actions/workflows/tests.yml)

At 4 bits per weight, small LLMs are still fine. Below 2 bits (ternary, binary) they fall
apart, and how they fall apart is poorly understood. I want to know **which capabilities
go first**: arithmetic, reasoning, knowledge, or French, and whether the speed gained on a
Raspberry Pi 5 is worth what is lost.

**Status: J1 in progress. Harness validated on the PC; first Pi campaign pending. No results
here yet.** The full method is fixed in [docs/SPEC.md](docs/SPEC.md) before the first run.

## Plan in one paragraph

Qwen3 0.6B, 1.7B, 4B and 8B, each quantized by llama.cpp at 8 levels from Q8_0 (8.5 bpw)
down to Q1_0 (1.125 bpw, one sign bit per weight), plus BitNet b1.58 2B4T, a model trained
with ternary weights. Each configuration answers the same fixed items: generated arithmetic,
ARC-Challenge, GSM8K, MMLU in English and in French (same questions), Belebele in both
languages. Speed, peak memory and effective memory bandwidth are measured on the Pi.
Comparisons are paired on items (McNemar with Holm correction, paired bootstrap), and a
capability is called "broken" only when the upper bound of its retention interval drops
below 90 %.

## What is in the repo

| Path | What it does |
|---|---|
| `src/below2bits/gguf.py` | reads the GGUF tensor table (names, shapes, types) without loading weights |
| `src/below2bits/footprint.py` | measured bpw, weight bytes read per token, effective bandwidth |
| `src/below2bits/stats.py` | Wilson, exact McNemar, Holm, paired bootstrap, retention, rupture threshold |
| `src/below2bits/arith.py` | seeded arithmetic items with digit and carry counts |
| `src/below2bits/scoring.py` | letter scoring from top-k log-probs, numeric answer extraction |
| `src/below2bits/data.py` | pinned dataset sources, SHA-256 checks, EN/FR pairing |
| `scripts/prepare_data.py` | rebuilds all item sets; `--check` compares with the committed manifest |
| `results/data_manifest.json` | hashes and item ids of every set (the data itself is not committed) |
| `bench/pi_setup.sh` | builds the pinned llama.cpp and the Python venv on the Pi |
| `src/below2bits/harness.py` | drives llama-server: chat template, pre-filled reply, top-k log-probs, resumable JSONL |
| `bench/quantize_model.sh` | HF weights -> BF16 -> Q8_0 -> imatrix -> every level, plus one manifest per file |
| `bench/bench_model.sh` | llama-bench speed (5 runs) and peak RSS, with board state logged |
| `bench/run_j1.sh` | the whole J1 campaign on the Pi, resumable |

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps
python -m pytest
python scripts/prepare_data.py --check
```

## Data and licences

Nothing is redistributed: every source is downloaded from a pinned Hugging Face revision
and checked against its SHA-256. MMLU (MIT), MMMLU (MIT), Belebele (CC BY-SA 4.0),
ARC (CC BY-SA 4.0), GSM8K (MIT). Model weights are never committed.

## Related

[pi5-llm-quant-map](https://github.com/amine-belkacem/pi5-llm-quant-map) maps the cost of
the 2 to 8-bit formats on the same board. This repo takes over below 2 bits and asks a
different question: not "how much worse" but "worse at what".

## Licence

MIT for the code.
