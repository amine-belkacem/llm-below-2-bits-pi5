import pytest

from below2bits.stats import (
    discordant_counts,
    holm,
    mcnemar_exact,
    paired_bootstrap_diff,
    retention,
    retention_bootstrap,
    rupture_bpw,
    summarize,
    wilson_interval,
)
from helpers import check

# --- carried over from pi5-llm-quant-map ------------------------------------------

def test_summary_mean_std_cv():
    # 10, 12, 14 -> mean 12, std (ddof=1) = sqrt((4 + 0 + 4) / 2) = 2, cv = 2/12
    s = summarize([10.0, 12.0, 14.0])
    check(s.mean, 12.0, "moyenne")
    check(s.std, 2.0, "ecart-type")
    check(s.cv, 1 / 6, "coefficient de variation")


def test_summary_rejects_single_sample():
    with pytest.raises(ValueError):
        summarize([3.0])


def test_wilson_reference_case():
    # n = 250, k = 150, z = 1.96 (full derivation in pi5-llm-quant-map/tests/test_stats.py):
    # denom = 1.0153664, centre = 0.5984866, half = 0.0602861 -> [0.5382005, 0.6587727]
    low, high = wilson_interval(150, 250, z=1.96)
    check(low, 0.5382005, "borne basse Wilson", rel=0, abs_=1e-6)
    check(high, 0.6587727, "borne haute Wilson", rel=0, abs_=1e-6)


def test_wilson_half_width_used_to_size_the_item_sets():
    # The spec sizes every set at n = 400 for a half-width <= 4.9 points at p = 0.5:
    # 1.96 * sqrt(0.25 / 400) = 1.96 * 0.025 = 0.049 (Wilson is a hair narrower).
    low, high = wilson_interval(200, 400)
    half = (high - low) / 2
    assert half <= 0.049, f"ECHEC demi-largeur : obtenu {half}, attendu <= 0.049"


@pytest.mark.parametrize("k,n", [(-1, 10), (11, 10), (0, 0)])
def test_wilson_rejects_impossible_counts(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


# --- paired comparisons ------------------------------------------------------------

def test_mcnemar_reference_case():
    # b = 10, c = 2 -> n = 12, k = 2
    # P(X <= 2) = (C(12,0) + C(12,1) + C(12,2)) / 2^12 = (1 + 12 + 66) / 4096 = 79 / 4096
    # p = 2 * 79 / 4096 = 0.03857421875
    check(mcnemar_exact(10, 2), 0.03857421875, "p McNemar (10, 2)")
    check(mcnemar_exact(2, 10), 0.03857421875, "p McNemar symetrique (2, 10)")


def test_mcnemar_balanced_is_capped_at_one():
    # b = c = 3 -> 2 * (1 + 6 + 15 + 20) / 64 = 2 * 42 / 64 = 1.3125, capped to 1
    check(mcnemar_exact(3, 3), 1.0, "p McNemar equilibre")
    check(mcnemar_exact(0, 0), 1.0, "p McNemar sans discordance")


def test_discordant_counts():
    a = [True, True, False, False, True]
    b = [True, False, True, False, False]
    # only a: items 1 and 4 -> 2 ; only b: item 2 -> 1
    check(discordant_counts(a, b), (2, 1), "paires discordantes")


def test_discordant_counts_need_same_items():
    with pytest.raises(ValueError):
        discordant_counts([True], [True, False])


def test_holm_reference_case():
    # p = [0.01, 0.04, 0.03], m = 3, sorted: 0.01 (i0), 0.03 (i2), 0.04 (i1)
    # 3 * 0.01 = 0.03 ; 2 * 0.03 = 0.06 ; 1 * 0.04 = 0.04 -> running max 0.06
    # back in input order: [0.03, 0.06, 0.06]
    got = holm([0.01, 0.04, 0.03])
    for g, e, i in zip(got, [0.03, 0.06, 0.06], range(3), strict=True):
        check(g, e, f"Holm p ajuste #{i}")


def test_holm_caps_at_one():
    check(holm([0.6, 0.7]), [1.0, 1.0], "Holm plafonne a 1")


# --- retention and rupture ---------------------------------------------------------

def test_retention_reference_case():
    # (0.55 - 0.25) / (0.85 - 0.25) = 0.30 / 0.60 = 0.5
    check(retention(0.55, 0.85, 0.25), 0.5, "retention normalisee")
    # a model answering at chance keeps nothing
    check(retention(0.25, 0.85, 0.25), 0.0, "retention au hasard", abs_=1e-12)


def test_retention_needs_reference_above_chance():
    with pytest.raises(ValueError):
        retention(0.3, 0.25, 0.25)


def test_paired_bootstrap_identical_columns():
    scores = [1, 0, 1, 1, 0, 1, 0, 0]
    iv = paired_bootstrap_diff(scores, scores, n_boot=500)
    check((iv.estimate, iv.low, iv.high), (0.0, 0.0, 0.0), "bootstrap de deux colonnes identiques")


def test_paired_bootstrap_constant_gap():
    # a always right, b always wrong: every resample gives exactly 1 - 0 = 1
    iv = paired_bootstrap_diff([1] * 20, [0] * 20, n_boot=500)
    check((iv.estimate, iv.low, iv.high), (1.0, 1.0, 1.0), "bootstrap d'un ecart constant")


def test_paired_bootstrap_is_reproducible():
    a, b = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1], [0, 0, 1, 0, 0, 1, 0, 0, 1, 1]
    # estimate: 7/10 - 4/10 = 0.3
    first = paired_bootstrap_diff(a, b, n_boot=2000, seed=7)
    second = paired_bootstrap_diff(a, b, n_boot=2000, seed=7)
    check(first.estimate, 0.3, "ecart moyen")
    check(first, second, "meme graine, meme intervalle")
    assert first.low <= 0.3 <= first.high, f"ECHEC intervalle {first} ne contient pas 0.3"


def test_retention_bootstrap_perfect_model():
    # level = reference on every item -> R = 1 in every resample
    correct = [True] * 30 + [False] * 10
    iv = retention_bootstrap(correct, correct, chance=0.25, n_boot=500)
    check((iv.estimate, iv.low, iv.high), (1.0, 1.0, 1.0), "retention d'un modele identique")


def test_retention_bootstrap_refuses_reference_at_chance():
    ref = [True] * 1 + [False] * 3  # 25 % = chance
    with pytest.raises(ValueError):
        retention_bootstrap(ref, ref, chance=0.25, n_boot=200)


def test_rupture_is_highest_broken_level():
    levels = [(8.5, 1.02), (4.8, 0.97), (2.06, 0.85), (1.56, 0.40)]
    check(rupture_bpw(levels), 2.06, "seuil de rupture")


def test_rupture_takes_the_highest_even_if_not_monotone():
    # noise can make a lower level look better; the first clear break going down wins
    levels = [(4.8, 0.88), (2.7, 0.95), (1.56, 0.30)]
    check(rupture_bpw(levels), 4.8, "seuil de rupture non monotone")


def test_no_rupture():
    check(rupture_bpw([(8.5, 1.0), (1.56, 0.93)]), None, "pas de rupture")
