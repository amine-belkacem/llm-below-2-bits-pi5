import math
from collections import Counter

import pytest

from below2bits.arith import CELLS, ITEMS_PER_CELL, count_borrows, count_carries, generate
from below2bits.scoring import (
    extract_final_number,
    extract_first_number,
    gsm8k_reference,
    score_choice,
)
from helpers import check

# --- arithmetic generator ----------------------------------------------------------

@pytest.mark.parametrize("a,b,expected", [
    (123, 456, 0),  # 3+6, 2+5, 1+4: no column reaches 10
    (58, 67, 2),    # 8+7 = 15 (carry), 5+6+1 = 12 (carry)
    (999, 1, 3),    # 9+1, 9+0+1, 9+0+1: three carries
])
def test_count_carries(a, b, expected):
    check(count_carries(a, b), expected, f"retenues de {a} + {b}")


@pytest.mark.parametrize("a,b,expected", [
    (53, 27, 1),    # 3 < 7 borrow, then 5-1 = 4 >= 2
    (1000, 1, 3),   # 0-1, 0-0-1, 0-0-1 borrow, then 1-0-1 = 0 does not
    (987, 123, 0),
])
def test_count_borrows(a, b, expected):
    check(count_borrows(a, b), expected, f"emprunts de {a} - {b}")


def test_generator_shape_and_answers():
    items = generate(2026)
    check(len(items), len(CELLS) * ITEMS_PER_CELL, "nombre d'items")
    per_cell = Counter((i.op, i.digits_a, i.digits_b) for i in items)
    check(set(per_cell.values()), {ITEMS_PER_CELL}, "items par case")
    check(len({i.id for i in items}), len(items), "identifiants uniques")
    for i in items:
        expected = {"add": i.a + i.b, "sub": i.a - i.b, "mul": i.a * i.b}[i.op]
        check(i.answer, expected, f"reponse de {i.id}")
        check((len(str(max(i.a, i.b))), len(str(min(i.a, i.b)))),
              (max(i.digits_a, i.digits_b), min(i.digits_a, i.digits_b)), f"chiffres de {i.id}")
        assert i.answer >= 0, f"ECHEC {i.id} : obtenu {i.answer}, attendu >= 0"


def test_generator_is_deterministic():
    check(generate(5), generate(5), "meme graine, memes items")
    assert generate(5) != generate(6), "ECHEC deux graines differentes donnent les memes items"


# --- multiple-choice scoring -------------------------------------------------------

def test_score_choice_merges_spellings():
    # " A" and "A" both at -1.2 -> merged A = -1.2 + ln 2 = -0.506853, B = -0.5 -> B wins
    top = [(" A", -1.2), ("B", -0.5), ("A", -1.2), (" hello", -0.1)]
    got = score_choice(top)
    check(got.letter, "B", "lettre choisie")
    check(got.logprobs["A"], -1.2 + math.log(2), "log-proba fusionnee de A")
    check(sorted(got.logprobs), ["A", "B"], "lettres trouvees")


def test_score_choice_without_letter():
    got = score_choice([("The", -0.3), (" answer", -1.0)])
    check((got.letter, got.logprobs), (None, {}), "aucune lettre dans le top-k")


def test_score_choice_tie_goes_to_first_letter():
    check(score_choice([("C", -1.0), ("B", -1.0)]).letter, "B", "egalite parfaite")


# --- numeric answers ---------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("3 + 4 = 7 apples.\n#### 1,234", "1234"),
    ("She pays 3 times, so the answer is $18.", "18"),
    ("x = 5, total 12.50", "12.5"),
    ("He ends with -3 points", "-3"),
    ("42.0", "42"),
    ("I am not sure.", None),
])
def test_extract_final_number(text, expected):
    check(extract_final_number(text), expected, f"reponse finale de {text!r}")


def test_boxed_answer_wins():
    # real Qwen3-0.6B output (smoke run, dev item): boxed value, then a stray "####" line
    text = "200 + 60 = 260\n$$\n\n### Final Answer:\n$$\n\\boxed{260}\n$$\n\n#### Step 2"
    check(extract_final_number(text), "260", "valeur encadree prioritaire")
    check(extract_final_number("\\boxed{1,200 \\text{ feet}}"), "1200", "boxed avec unite")


def test_extract_first_number():
    check(extract_first_number(" 1,075\nExplanation: 25 + 1050"), "1075", "premier nombre")
    check(extract_first_number("none"), None, "pas de nombre")


def test_gsm8k_reference():
    check(gsm8k_reference("16 - 3 - 4 = <<16-3-4=9>>9\n#### 18"), "18", "reponse GSM8K")
    with pytest.raises(ValueError):
        gsm8k_reference("no marker")
