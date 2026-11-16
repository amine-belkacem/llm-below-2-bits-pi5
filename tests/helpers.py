"""Comparison helper: every failure says what came out and what was expected."""

import math


def check(got, expected, what, rel=1e-9, abs_=0.0):
    if isinstance(expected, float) or isinstance(got, float):
        ok = math.isclose(got, expected, rel_tol=rel, abs_tol=abs_)
    else:
        ok = got == expected
    assert ok, f"ECHEC {what} : obtenu {got!r}, attendu {expected!r}"
