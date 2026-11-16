"""Statistics that decide what gets claimed in the README.

Every evaluation item is answered by every model configuration, so comparisons are
*paired*: the right tools are McNemar's exact test and a paired bootstrap, not two
independent confidence intervals that overlap or not.

summarize() and wilson_interval() come from my pi5-llm-quant-map repo (same code, same
tests) so that both projects report numbers the same way.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Two-sided 95 % quantile of the standard normal distribution.
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    std: float  # sample standard deviation (ddof = 1)

    @property
    def cv(self) -> float:
        if self.mean == 0:
            raise ValueError("coefficient of variation is undefined for a zero mean")
        return self.std / self.mean


def summarize(samples: Sequence[float]) -> Summary:
    """Mean and sample standard deviation (ddof = 1) of repeated measurements."""
    n = len(samples)
    if n < 2:
        raise ValueError(f"need at least 2 samples to estimate a spread, got {n}")
    mean = math.fsum(samples) / n
    var = math.fsum((x - mean) ** 2 for x in samples) / (n - 1)
    return Summary(n=n, mean=mean, std=math.sqrt(var))


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for an accuracy measured on n questions."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value.

    only_a = items that configuration A got right and B got wrong, only_b the reverse.
    Items both got right (or both wrong) carry no information about which is better.
    Under H0 each discordant item goes either way with probability 1/2, so
    p = min(1, 2 * P(X <= min(only_a, only_b))) with X ~ Binomial(only_a + only_b, 1/2).
    """
    if only_a < 0 or only_b < 0:
        raise ValueError("discordant counts must be non-negative")
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def discordant_counts(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> tuple[int, int]:
    if len(correct_a) != len(correct_b):
        raise ValueError("both configurations must be scored on the same items")
    only_a = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a and not b)
    only_b = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if b and not a)
    return only_a, only_b


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order.

    Sorted ascending, the i-th smallest (i from 0) is multiplied by (m - i), then a running
    maximum keeps the adjusted values monotone.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted


def retention(acc: float, acc_ref: float, chance: float) -> float:
    """Share of the above-chance accuracy that survives quantization.

    R = (acc - chance) / (acc_ref - chance). R = 1: nothing lost, R = 0: the model now
    answers like a coin. Without the chance correction, a 4-choice MCQ would look 25 %
    "retained" even for a model that has completely collapsed.
    """
    if acc_ref <= chance:
        raise ValueError(f"reference accuracy {acc_ref} is not above chance {chance}")
    return (acc - chance) / (acc_ref - chance)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Percentile bootstrap CI of mean(a) - mean(b), resampling items (not configurations)."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("need two non-empty score vectors over the same items")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(diffs, [alpha, 1 - alpha])
    return Interval(float(a.mean() - b.mean()), float(low), float(high))


def retention_bootstrap(
    correct: Sequence[bool],
    correct_ref: Sequence[bool],
    chance: float,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Paired bootstrap CI of the normalized retention R.

    A resample where the reference falls to chance or below has no defined R. With 400
    items and a reference well above chance this does not happen in practice; if it does
    for more than 1 % of the resamples, the capability is too close to chance to be
    analysed and I raise instead of quietly dropping them.
    """
    c = np.asarray(correct, dtype=float)
    r = np.asarray(correct_ref, dtype=float)
    if c.shape != r.shape or c.ndim != 1 or c.size == 0:
        raise ValueError("need two non-empty correctness vectors over the same items")
    estimate = retention(c.mean(), r.mean(), chance)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, c.size, size=(n_boot, c.size))
    acc = c[idx].mean(axis=1)
    acc_ref = r[idx].mean(axis=1)
    valid = acc_ref > chance
    if (~valid).mean() > 0.01:
        raise ValueError("reference is too close to chance for a retention interval")
    ratios = (acc[valid] - chance) / (acc_ref[valid] - chance)
    alpha = (1 - level) / 2
    low, high = np.quantile(ratios, [alpha, 1 - alpha])
    return Interval(float(estimate), float(low), float(high))


def rupture_bpw(
    levels: Sequence[tuple[float, float]], threshold: float = 0.90
) -> float | None:
    """Highest bpw whose retention upper bound is below the threshold.

    levels: (measured bpw, upper bound of the retention CI). Returns None when the
    capability never clearly breaks in the tested range. Using the upper bound means a
    capability is declared broken only when even the optimistic end of the interval says so.
    """
    broken = [bpw for bpw, high in levels if high < threshold]
    return max(broken) if broken else None
