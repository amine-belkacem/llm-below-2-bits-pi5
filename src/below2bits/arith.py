"""Synthetic arithmetic items with a difficulty knob.

Public math benchmarks have very likely been seen during pre-training. Freshly generated
operations have not, and their difficulty is controlled exactly: number of digits, and
for additions the number of carries, which is where small models usually slip.

The set is fully determined by the seed, so the PC and the Pi evaluate the same items
without shipping a data file.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

# (operation, digits of a, digits of b) -> 40 items each, 10 cells, 400 items in total.
CELLS: tuple[tuple[str, int, int], ...] = (
    ("add", 2, 2), ("add", 3, 3), ("add", 4, 4), ("add", 5, 5),
    ("sub", 2, 2), ("sub", 3, 3), ("sub", 4, 4), ("sub", 5, 5),
    ("mul", 2, 2), ("mul", 3, 2),
)
ITEMS_PER_CELL = 40
_SYMBOL = {"add": "+", "sub": "-", "mul": "*"}


@dataclass(frozen=True)
class ArithItem:
    id: str
    op: str
    digits_a: int
    digits_b: int
    a: int
    b: int
    answer: int
    carries: int  # carries of an addition, borrows of a subtraction, 0 for products

    @property
    def expression(self) -> str:
        return f"{self.a} {_SYMBOL[self.op]} {self.b}"

    def to_dict(self) -> dict:
        return asdict(self) | {"expression": self.expression}


def count_carries(a: int, b: int) -> int:
    """Carries produced by the column addition a + b (a, b >= 0)."""
    carries = carry = 0
    while a or b:
        carry = 1 if (a % 10 + b % 10 + carry) >= 10 else 0
        carries += carry
        a //= 10
        b //= 10
    return carries


def count_borrows(a: int, b: int) -> int:
    """Borrows of the column subtraction a - b, for a >= b >= 0."""
    if a < b:
        raise ValueError("count_borrows expects a >= b")
    borrows = borrow = 0
    while a or b:
        borrow = 1 if (a % 10 - borrow) < (b % 10) else 0
        borrows += borrow
        a //= 10
        b //= 10
    return borrows


def _random_with_digits(rng: random.Random, digits: int) -> int:
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def generate(seed: int = 2026) -> list[ArithItem]:
    rng = random.Random(seed)
    items: list[ArithItem] = []
    for op, da, db in CELLS:
        seen: set[tuple[int, int]] = set()
        while len(seen) < ITEMS_PER_CELL:
            a, b = _random_with_digits(rng, da), _random_with_digits(rng, db)
            if op == "sub" and a < b:
                a, b = b, a  # keep results non-negative: a sign error is a different skill
            if (a, b) in seen:
                continue
            seen.add((a, b))
            if op == "add":
                answer, carries = a + b, count_carries(a, b)
            elif op == "sub":
                answer, carries = a - b, count_borrows(a, b)
            else:
                answer, carries = a * b, 0
            items.append(ArithItem(f"arith-{op}{da}x{db}-{len(seen) - 1:02d}",
                                   op, da, db, a, b, answer, carries))
    return items
