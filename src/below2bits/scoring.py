"""Turning model outputs into right/wrong.

Multiple-choice items are scored from the log-probabilities of the first answer token,
read from llama-server (`n_probs`). A model can spell the same letter as "A" or " A";
both variants are merged with a log-sum-exp, since they are the same answer.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

LETTERS = "ABCD"


@dataclass(frozen=True)
class ChoiceScore:
    letter: str | None          # predicted letter, None if no letter was in the top-k
    logprobs: dict[str, float]  # merged log-probability per letter found in the top-k


def _logsumexp(values: Sequence[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def score_choice(top_logprobs: Iterable[tuple[str, float]], letters: str = LETTERS) -> ChoiceScore:
    """Pick the most likely answer letter among the top-k first tokens.

    Letters missing from the top-k get no entry. If none of them shows up the item counts
    as wrong, and the run records it: a high "no letter" rate means the prompt format
    broke, not that the model forgot the subject.
    """
    found: dict[str, list[float]] = {}
    for token, logprob in top_logprobs:
        key = token.strip()
        if len(key) == 1 and key in letters:
            found.setdefault(key, []).append(logprob)
    merged = {k: _logsumexp(v) for k, v in found.items()}
    if not merged:
        return ChoiceScore(None, {})
    best = max(merged, key=lambda k: (merged[k], -letters.index(k)))
    return ChoiceScore(best, merged)


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _normalize_number(raw: str) -> str:
    text = raw.replace(",", "")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def extract_final_number(text: str) -> str | None:
    """Final numeric answer of a generated solution.

    The last LaTeX "\\boxed{42}" wins if present (Qwen3's habit, even when asked for
    "####"), then GSM8K-style "#### 42", then "answer is 42", then the last number in the
    text. Thousands separators are removed and "42.0" becomes "42" so that formatting
    never decides correctness.
    """
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    for content in reversed(boxed):
        numbers = _NUMBER.findall(content)
        if numbers:
            return _normalize_number(numbers[-1])
    marker = text.rfind("####")
    if marker != -1:
        numbers = _NUMBER.findall(text[marker:])
        if numbers:
            return _normalize_number(numbers[0])
    m = re.search(r"answer is[^\d-]*(-?\d[\d,]*(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if m:
        return _normalize_number(m.group(1))
    numbers = _NUMBER.findall(text)
    return _normalize_number(numbers[-1]) if numbers else None


def extract_first_number(text: str) -> str | None:
    """First number of a direct answer (arithmetic items are answered without reasoning)."""
    m = _NUMBER.search(text)
    return _normalize_number(m.group(0)) if m else None


def gsm8k_reference(answer_field: str) -> str:
    """Reference answer of a GSM8K item, written after '####' in the dataset."""
    if "####" not in answer_field:
        raise ValueError("GSM8K answer field has no '####' marker")
    return _normalize_number(answer_field.rsplit("####", 1)[1].strip())
