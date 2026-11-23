# Specification

I wrote this before running a single evaluation. Its job is to fix the method, the item
sets and the decision rules ahead of the results, so that nothing gets tuned after I see
the numbers. Changes after J0 are listed at the end with their date and reason.

## 1. Goal

On a Raspberry Pi 5 (16 GB), measure **which capabilities of a small LLM disappear first**
when going from 8 bits per weight down to about 1 bit, and decide with numbers whether the
speed and memory gained are worth the loss.

- **Q1.** In which order do arithmetic, reasoning, knowledge and French break? At equal
  memory, is a large model compressed hard better than a small model compressed lightly?
  Does a model *trained* ternary beat a model ternarized after training?
- **Q2.** On the same questions, does French degrade faster than English?
- **Q3.** Which tensors carry which capability, and can a mixed recipe buy a lost
  capability back for a known cost in MB?

## 2. What is tested

### Models

| Role | Models | Licence | Why |
|---|---|---|---|
| Main family | Qwen3 0.6B, 1.7B, 4B, 8B | Apache 2.0 | One family, four sizes: the size effect is isolated; decent French |
| Trained ternary | BitNet b1.58 2B4T (Microsoft) | MIT | Trained with ternary weights from the start |
| Optional (J7) | Falcon3 1.58-bit, Falcon-E | TII Falcon License 2.0 | Official GGUFs are in bitnet.cpp's `i2_s` format only, see §12 |

Qwen3 is used in its post-trained form with thinking disabled (`enable_thinking=False`):
it is what would actually be deployed, and BitNet 2B4T is post-trained too.

### Quantization levels (llama.cpp, pinned in `LLAMA_CPP_VERSION`)

| Format | Nominal bpw | Note |
|---|---|---|
| Q8_0 | 8.5 | reference |
| Q4_K_M | ~4.8 | the usual "safe" choice |
| Q2_K | ~2.6 | |
| IQ2_M | 2.7 | needs an imatrix |
| IQ2_XXS | 2.06 | needs an imatrix |
| IQ1_M | 1.75 | needs an imatrix |
| IQ1_S | 1.56 | needs an imatrix |
| Q1_0 | 1.125 | sign of each weight + one fp16 scale per 128 weights: true binary |
| TQ1_0 / TQ2_0 | 1.69 / 2.06 | ternary models only |

- **x axis = measured bpw** = 8 × (bytes of all tensors) / (number of weights), read from
  the GGUF tensor table (`below2bits.footprint`). Not the nominal value, because llama.cpp
  keeps embeddings, output and norms at a higher precision. Not the file size either: the
  tokenizer in the metadata would inflate the 0.6B by a few percent.
- **Reference = Q8_0**, because the 8B in BF16 (16 GB) fits neither on the Pi nor on my
  PC. The gap Q8_0 vs BF16 is measured (KL divergence) on 0.6B and 1.7B to back this.
- **One imatrix per model**, from one frozen calibration text shared by every level. The
  effect of the calibration text is the subject of pi5-llm-quant-map, not of this repo.

## 3. Capabilities and item sets

All sets are rebuilt by `scripts/prepare_data.py` from pinned Hugging Face revisions with
a checked SHA-256. No dataset file is committed; `results/data_manifest.json` holds the
hashes and item ids. Seed 2026.

| Capability | Source (licence) | Test n | Dev n | Scoring |
|---|---|---|---|---|
| Arithmetic | generated (`below2bits.arith`): add/sub 2-5 digits, mul 2×2 and 3×2 | 400 | 200 | direct answer, greedy, exact match |
| Reasoning | ARC-Challenge (CC BY-SA 4.0), 4-choice items only | 400 | 200 | MCQ, log-likelihood |
| Multi-step reasoning | GSM8K test (MIT) | 200 | 100 | generation with reasoning, final number |
| Knowledge EN / FR | MMLU (MIT) / MMMLU FR_FR (MIT), **same rows** | 400 + 400 | 200 + 200 | MCQ, log-likelihood |
| Comprehension EN / FR | Belebele eng_Latn / fra_Latn (CC BY-SA 4.0), paired | 400 + 400 | 200 + 200 | MCQ, log-likelihood |
| Language EN / FR | the 488 unique Belebele passages (FLORES-200 text) | 488 + 488 | – | perplexity |
| Overall damage | KL divergence and top-1 agreement vs Q8_0 | | | `llama-perplexity --kl-divergence` |

- MCQ items are scored from the log-probabilities of the first answer token (A/B/C/D),
  read through llama-server. One prefill per item, about ten times cheaper than generating.
  Items where no letter appears in the top-k count as wrong, and their rate is logged.
- n = 400: Wilson half-width at p = 0.5 is 1.96 × √(0.25/400) = 0.049. Comparisons are
  paired on the same items (McNemar), which is more sensitive than comparing intervals.
- The dev sets are disjoint from the test sets and only serve to choose the part C recipes.

## 4. Board measurements (Pi only)

- Speed: `llama-bench` pp512 and tg128, 4 threads, 5 repetitions, mean ± sample std.
  Desktop stopped (`multi-user.target`), governor `performance`.
- Memory: peak RSS (`/usr/bin/time -v`) at a 2048-token context.
- Effective bandwidth: weight bytes read per token (`footprint.weight_bytes_per_token`)
  × tg tok/s, next to the 17.07 GB/s theoretical peak and a measured copy bandwidth.
- Energy (J6, USB-C power meter): J/token, idle power subtracted.

## 5. Architecture

```
        PC (Windows)                                  Raspberry Pi 5 16 GB (Kali arm64)
 ┌───────────────────────────────┐            ┌────────────────────────────────────────┐
 │ prepare_data.py -> item sets  │            │ llama.cpp (pinned): quantize, imatrix   │
 │ harness (same evals, parallel)│ ◄────────► │ llama-server + harness: MCQ, gen, PPL   │
 │ analysis + figures            │  results/  │ llama-bench, time -v, copy bandwidth    │
 └───────────────┬───────────────┘  *.jsonl   └───────────────────┬────────────────────┘
                 └────────────────────────┬────────────────────────┘
                                          ▼
              below2bits.stats: Wilson, paired bootstrap, McNemar + Holm,
              retention, rupture threshold, Pareto fronts  ->  figures/ (make figures)
```

Quality does not depend on the machine (greedy decoding, same weights), so evaluations
can run on both machines; speed is only ever measured on the Pi. A shared subset checks
that both machines give the same answers (C2).

## 6. Technical choices

| Choice | Rejected alternative | Reason |
|---|---|---|
| llama.cpp, pinned tag | ONNX Runtime, MLC | the only engine with IQ1, Q1_0 and TQ formats and mature NEON kernels |
| own harness on llama-server | lm-evaluation-harness | its GGUF backend needs prompt log-probs that llama-server does not reliably return; lm-eval stays as a cross-check with HF transformers on the PC (C3) |
| one model family | a mix of families | isolates size; a 2nd family (SmolLM3-3B or Llama-3.2-3B) checks the trend in J7 |
| Q8_0 reference | BF16 | BF16 8B does not fit in memory; the gap is measured on small models |
| paired statistics | comparing means | every configuration answers the same items |
| part C recipe chosen on dev, judged on test | same set for both | otherwise the gain is overfitted to the questions |
| own GGUF header reader | the `gguf` Python package | the bpw accounting drives every figure; 150 lines I can check |

## 7. Decision rules

- **Normalized retention:** R(b) = (acc(b) − chance) / (acc_Q8 − chance), chance = 0.25
  for a 4-choice MCQ and 0 for exact-match tasks.
- **Rupture threshold of a capability:** the highest measured bpw whose 95 % paired
  bootstrap upper bound of R is below 0.90 (`stats.rupture_bpw`).
- **"X breaks before Y"** is claimed only when significant after Holm correction;
  otherwise the README reports a partial order with ties.
- **Iso-memory front:** at 1, 2 and 4 GB peak RSS, the best configuration per capability.

## 8. Part C: per-tensor study (Qwen3-4B)

- Down: uniform Q4_K_M, one tensor family at a time to IQ1_S (attn_q/k, attn_v,
  attn_output, ffn_gate/up, ffn_down, token_embd, output), plus depth thirds.
- Up: uniform IQ1_M, one family at a time back to Q4_K.
- KL divergence and every capability on the dev sets -> tensor × capability heat map.
- Greedy recipe (best capability gain per MB) under a size budget, judged on the test sets.
- `llama-quantize --tensor-type name=type` and `--tensor-type-file` exist at the pinned tag.

## 9. Requirements

| ID | Requirement |
|---|---|
| R1 | 4 Qwen3 sizes × 8 levels, plus at least one trained ternary model, on every capability |
| R2 | each GGUF has a manifest: SHA-256, measured bpw, llama.cpp tag, imatrix hash |
| R3 | every result is stored per item (JSONL), so every statistic can be recomputed |
| R4 | speed: 5 repetitions, mean ± std, conditions logged (SoC temperature, clock, governor) |
| R5 | memory: peak RSS at a fixed 2048-token context |
| R6 | effective bandwidth for every configuration, next to the measured ceiling |
| R7 | FR − EN gap with a paired bootstrap interval for every configuration |
| R8 | part C heat map and at least one recipe judged on the test sets |
| R9 | every figure rebuilt by `make figures` from `results/`; fixed seeds; project palette |
| R10 | one full configuration of the 8B in at most 8 h on the Pi (measured in J1; otherwise n is reduced and the new precision documented) |

## 10. Test plan

- Unit tests (pytest), each expected value derived by hand in the test's comments; failure
  messages read `ECHEC <what> : obtenu …, attendu …`. At J0, five tests (McNemar, Holm,
  tensor bytes, carries, peak RSS) were run with a deliberately wrong expected value and
  all five failed with the right message.
- Integration test (J1): the harness against a llama-server running the 1.2 MB
  `stories260K.gguf` (ggml-org/models, MIT), 10 items per set.
- Evaluation sanity checks: random answers give ~25 % on every MCQ; permuting the choices
  on the reference model moves accuracy by at most 3 points; harness vs lm-eval (C3);
  PC vs Pi answers (C2).
- CI on every push: ruff, pytest on Python 3.12 and 3.13, item-set rebuild compared with
  the committed manifest, shellcheck.

## 11. Success criteria

| ID | Criterion | Threshold |
|---|---|---|
| C1 | same-machine reproducibility | 100 % identical answers when re-running 2 configurations |
| C2 | PC / Pi agreement | ≥ 99 % identical answers on 200 shared items |
| C3 | harness validity | within 2 points of lm-eval on MMLU (Qwen3-0.6B, PC) |
| C4 | speed stability | coefficient of variation of tg128 ≤ 3 % over 5 runs |
| C5 | physical sanity | effective bandwidth ≤ measured bandwidth for every configuration |
| C6 | coverage | ≥ 6 levels between 1.1 and 8.5 bpw per size, ≥ 1 trained ternary model |
| C7 | rigour | every rupture-order claim has p < 0.05 after Holm, else reported as a tie |
| C8 | Q2 | FR − EN gap with its interval for 100 % of the configurations |
| C9 | Q3 | recipe judged on the test sets; a negative result is published as such |
| C10 | figures | `make figures` rebuilds every figure from `results/` |
| C11 | CI | green on every push |

None of these criteria fixes the outcome in advance. "French breaks first" is a
hypothesis; the project succeeds if the measurement is clean, whichever way it goes.

## 12. Known limits

- One main model family: conclusions hold for Qwen3, the second family only checks trends.
- Zero-shot prompts with a fixed format: other formats would move absolute numbers, not
  the comparison between levels.
- MMMLU-FR is a translation and keeps some US-centred questions. That is accepted: the
  point is to have the same questions in both languages.

## Changes since the first draft (J0, 2026-11-16)

Things I checked in the llama.cpp sources at the pinned tag and on Hugging Face before
writing any evaluation code:

- **True 1-bit is available.** My first draft said the floor was IQ1_S (1.56 bpw) and that
  binary weights could only be simulated in PyTorch. The pinned llama.cpp has `Q1_0`
  (`ggml-common.h`: 128 weights = 16 bytes of signs + 1 fp16 scale, 1.125 bpw) with a NEON
  dot product in `ggml-cpu/arch/arm/quants.c`. Q1_0 becomes a measured level, speed included.
- **BitNet 2B4T converts with mainline llama.cpp.** `conversion/bitnet.py` registers
  `BitNetForCausalLM` with `microsoft/bitnet-b1.58-2B-4T` as example, so the model can be
  converted to TQ1_0 / TQ2_0 and run by the same engine as Qwen3. To be confirmed on the
  real weights in J3.
- **Falcon3 1.58-bit moves to the options.** Its official GGUFs use bitnet.cpp's `i2_s`
  format; running it in llama.cpp would need a conversion I have not verified.
- **FLORES-200 replaced by the Belebele passages.** FLORES+ is gated and asks not to be
  re-hosted; Belebele carries the same parallel passages (488) without a gate.
- **bpw from the tensor table**, not from the file size (tokenizer metadata).
- **MMMLU-FR alignment checked**: same subject and same answer letter on all 14 042 rows.
- **Python 3.12 and 3.13** in CI (Kali rolling ships 3.13), instead of 3.11 and 3.12.
- **8 levels instead of 7** (Q1_0 added): 32 Qwen3 configurations.

## Changes during J1 (2026-11-23), all decided before any low-bit run

- **Prompt format, fixed on dev items with the Q8_0 reference only.** Left free, Qwen3's
  first answer token is "Answer" or "The", so scoring position 1 would measure phrasing
  habits. The reply is now pre-filled with "Answer:" (French: "Réponse :") after the
  official chat template, and the next token is the letter. Three variants were compared
  on 50 dev items per set with Qwen3-0.6B Q8_0 (chat + "Answer:", chat + "Answer: **",
  raw text without template): 25/23/23 right on MMLU-EN, 31/31/26 on ARC, 18/17/20 on
  MMLU-FR, never a missing letter. The differences are within noise, so I kept the most
  standard one, the first.
- **Arithmetic reply pre-filled with the operation** ("23 + 69 ="). Left free, the model
  restated the operation and the first number extracted was an operand: 0/10 on easy
  additions in the smoke run, a scoring bug and not a model failure. After the fix: 20/20.
  GSM8K extraction now gives priority to `\boxed{…}`, which Qwen3 uses even when asked
  for "####".
- **Calibration text for the importance matrices:** 160 English + 160 French Wikipedia
  lead sections (2 400 characters each, 690 053 characters in total), interleaved.
  Bilingual on purpose: an English-only text would protect the weights English needs and
  bias part B. Built twice from the API with the same SHA-256 (`61f8e00a…`), pinned in
  `results/calibration_manifest.json`.
- **Quantization runs on the Pi** (16 GB). My PC has 7.3 GB, too little for the 4B and 8B.
  The importance matrix is computed on Q8_0 for every size, since BF16 8B does not fit.
  The same imatrix is passed to every level, K-quants included.
- **Integration test model:** SmolLM2-135M-Instruct Q4_0 (Apache 2.0) instead of
  stories260K, whose 128-token context cannot hold a prompt. It also covers the chat
  template path. The test found a real bug (a limited run resumed on the wrong items).
