"""Evaluation data: download pinned files, check their hash, build the item sets.

No dataset is stored in this repository. The licences would allow it (MIT, CC BY-SA 4.0),
but benchmark files sitting in public repos end up in the next crawl and contaminate
future models. Instead, every source is pinned to a Hugging Face commit and a SHA-256,
and the prepared item sets are rebuilt identically on the PC and on the Pi.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SEED = 2026
N_TEST = 400   # items per capability and language (Wilson half-width <= 4.9 points)
N_DEV = 200    # disjoint items, only used to choose the mixed recipes of part C
N_GSM8K = 200  # generation is ~50x more expensive than a multiple-choice item


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    revision: str
    path: str
    sha256: str
    licence: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.path}"

    @property
    def local_name(self) -> str:
        return f"{self.name}{Path(self.path).suffix}"


SOURCES: tuple[Source, ...] = (
    Source("mmlu_en", "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe",
           "all/test-00000-of-00001.parquet",
           "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7", "MIT"),
    Source("mmlu_fr", "openai/MMMLU", "325a01dc3e173cac1578df94120499aaca2e2504",
           "test/mmlu_FR-FR.csv",
           "9e306e122e61513f2f0cdfae7eaceaaebac86e5bfa1ddbe63ec4e8562729ca50", "MIT"),
    Source("belebele_en", "facebook/belebele", "7899cdfa4e1e0d733fd77c848e2c273cb1d32be2",
           "data/eng_Latn.jsonl",
           "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31", "CC BY-SA 4.0"),
    Source("belebele_fr", "facebook/belebele", "7899cdfa4e1e0d733fd77c848e2c273cb1d32be2",
           "data/fra_Latn.jsonl",
           "11c3cd50907631642e6dca8396974e4d0dfbf6603e0f6e35d6c1e64eed662060", "CC BY-SA 4.0"),
    Source("arc_challenge", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
           "ARC-Challenge/test-00000-of-00001.parquet",
           "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9", "CC BY-SA 4.0"),
    Source("gsm8k", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
           "main/test-00000-of-00001.parquet",
           "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59", "MIT"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(source: Source, raw_dir: Path) -> Path:
    """Download one source if missing, then refuse it if the hash does not match."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / source.local_name
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(source.url, timeout=120) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.replace(target)
    digest = sha256_file(target)
    if source.sha256 and digest != source.sha256:
        raise ValueError(f"{source.name}: SHA-256 {digest} differs from the pinned "
                         f"{source.sha256}; the file changed or the download is corrupt")
    return target


# --- readers -----------------------------------------------------------------------

def _read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq  # only needed for data preparation, not for scoring

    return pq.read_table(path).to_pylist()


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_csv(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def mcq(item_id: str, question: str, choices: list[str], answer: int, **extra) -> dict:
    if len(choices) != 4 or not 0 <= answer < 4:
        raise ValueError(f"{item_id}: expected 4 choices and an answer index in 0..3")
    return {"id": item_id, "question": question, "choices": choices, "answer": answer, **extra}


def load_mmlu_pair(en_path: Path, fr_path: Path) -> list[tuple[dict, dict]]:
    """MMLU test items paired with their French translation from MMMLU.

    MMMLU keeps the row order of the MMLU test split; check_mmlu_alignment() verifies it
    on the subject column before any pairing is trusted.
    """
    en_rows = _read_parquet(en_path)
    fr_rows = _read_csv(fr_path)
    check_mmlu_alignment(en_rows, fr_rows)
    letters = "ABCD"
    pairs = []
    for i, (en, fr) in enumerate(zip(en_rows, fr_rows, strict=True)):
        item_id = f"mmlu-{i:05d}"
        pairs.append((
            mcq(item_id, en["question"], list(en["choices"]), int(en["answer"]),
                subject=en["subject"]),
            mcq(item_id, fr["Question"], [fr[c] for c in letters], letters.index(fr["Answer"]),
                subject=fr["Subject"]),
        ))
    return pairs


def check_mmlu_alignment(en_rows: list[dict], fr_rows: list[dict]) -> None:
    if len(en_rows) != len(fr_rows):
        raise ValueError(f"MMLU has {len(en_rows)} rows, MMMLU-FR {len(fr_rows)}")
    letters = "ABCD"
    for i, (en, fr) in enumerate(zip(en_rows, fr_rows, strict=True)):
        if en["subject"] != fr["Subject"]:
            raise ValueError(f"row {i}: subject {en['subject']!r} vs {fr['Subject']!r}")
        if letters[int(en["answer"])] != fr["Answer"]:
            raise ValueError(f"row {i}: answer {en['answer']} vs {fr['Answer']}")


def load_belebele_pair(en_path: Path, fr_path: Path) -> list[tuple[dict, dict]]:
    """Belebele questions paired across languages by (passage link, question number)."""
    def index(rows):
        return {(r["link"], int(r["question_number"])): r for r in rows}

    en, fr = index(_read_jsonl(en_path)), index(_read_jsonl(fr_path))
    if en.keys() != fr.keys():
        raise ValueError("Belebele EN and FR do not contain the same questions")
    pairs = []
    for n, key in enumerate(sorted(en)):
        item_id = f"belebele-{n:04d}"
        out = []
        for row in (en[key], fr[key]):
            choices = [row[f"mc_answer{k}"] for k in range(1, 5)]
            out.append(mcq(item_id, row["question"], choices, int(row["correct_answer_num"]) - 1,
                           passage=row["flores_passage"], link=row["link"]))
        pairs.append((out[0], out[1]))
    return pairs


def belebele_passages(pairs: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    """Unique parallel passages (FLORES-200 sentences), used for EN/FR perplexity.

    FLORES+ itself is gated and asks not to be re-hosted; Belebele ships the same
    passages without a gate, under CC BY-SA 4.0.
    """
    seen: dict[str, tuple[dict, dict]] = {}
    for en, fr in pairs:
        if en["link"] not in seen:
            seen[en["link"]] = ({"id": en["link"], "text": en["passage"]},
                                {"id": fr["link"], "text": fr["passage"]})
    return [seen[k] for k in sorted(seen)]


def load_arc_challenge(path: Path) -> list[dict]:
    """ARC-Challenge test items with exactly 4 choices labelled A-D (the large majority)."""
    items = []
    for row in _read_parquet(path):
        labels = list(row["choices"]["label"])
        if labels != list("ABCD"):
            continue
        items.append(mcq(f"arc-{row['id']}", row["question"], list(row["choices"]["text"]),
                         labels.index(row["answerKey"])))
    return items


def load_gsm8k(path: Path) -> list[dict]:
    from .scoring import gsm8k_reference

    return [{"id": f"gsm8k-{i:04d}", "question": r["question"],
             "answer": gsm8k_reference(r["answer"])}
            for i, r in enumerate(_read_parquet(path))]


# --- selection ---------------------------------------------------------------------

def split_test_dev(n_total: int, n_test: int, n_dev: int, seed: int) -> tuple[list[int], list[int]]:
    """Disjoint random index sets, sorted, reproducible from the seed."""
    if n_test + n_dev > n_total:
        raise ValueError(f"cannot draw {n_test} + {n_dev} items from {n_total}")
    chosen = random.Random(seed).sample(range(n_total), n_test + n_dev)
    return sorted(chosen[:n_test]), sorted(chosen[n_test:])


def write_jsonl(path: Path, rows: list[dict]) -> str:
    """Write rows with a stable layout and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return sha256_file(path)
