"""Parsers for the board measurements: `llama-bench -o json` and `/usr/bin/time -v`.

Taken from pi5-llm-quant-map. llama-bench prints its own mean and standard deviation,
but I recompute both from the per-repetition samples so every published number goes
through below2bits.stats, whatever llama-bench version wrote the file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .stats import Summary, summarize

REQUIRED_KEYS = (
    "build_commit", "model_filename", "model_type", "model_size", "model_n_params",
    "n_threads", "n_prompt", "n_gen", "samples_ts",
)


@dataclass(frozen=True)
class BenchResult:
    build_commit: str
    model_filename: str
    model_type: str
    model_size_bytes: int
    n_params: int
    n_threads: int
    n_prompt: int
    n_gen: int
    n_depth: int
    tokens_per_s: Summary

    @property
    def test_name(self) -> str:
        """Same naming as llama-bench's table: pp512, tg128, and '@ d4096' for depth runs."""
        if self.n_prompt > 0 and self.n_gen == 0:
            name = f"pp{self.n_prompt}"
        elif self.n_gen > 0 and self.n_prompt == 0:
            name = f"tg{self.n_gen}"
        else:
            name = f"pp{self.n_prompt}+tg{self.n_gen}"
        return f"{name} @ d{self.n_depth}" if self.n_depth else name


def _parse_entry(entry: dict, index: int) -> BenchResult:
    missing = [k for k in REQUIRED_KEYS if k not in entry]
    if missing:
        raise ValueError(f"entry {index}: missing keys {missing}")
    samples = entry["samples_ts"]
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"entry {index}: samples_ts must be a non-empty list")
    return BenchResult(
        build_commit=str(entry["build_commit"]),
        model_filename=str(entry["model_filename"]),
        model_type=str(entry["model_type"]),
        model_size_bytes=int(entry["model_size"]),
        n_params=int(entry["model_n_params"]),
        n_threads=int(entry["n_threads"]),
        n_prompt=int(entry["n_prompt"]),
        n_gen=int(entry["n_gen"]),
        n_depth=int(entry.get("n_depth", 0)),
        tokens_per_s=summarize([float(x) for x in samples]),
    )


def parse_llama_bench(text: str) -> list[BenchResult]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"llama-bench output is not valid JSON: {exc}") from None
    if not isinstance(data, list):
        raise ValueError("expected a JSON list (one entry per test), got " + type(data).__name__)
    return [_parse_entry(entry, i) for i, entry in enumerate(data)]


def load_llama_bench(path: str | Path) -> list[BenchResult]:
    return parse_llama_bench(Path(path).read_text(encoding="utf-8"))


_MAX_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_gnu_time_max_rss(text: str) -> int:
    """Peak RSS in bytes. GNU time's "kbytes" are KiB (it reads ru_maxrss), hence x 1024."""
    match = _MAX_RSS.search(text)
    if match is None:
        raise ValueError("no 'Maximum resident set size' line found; was /usr/bin/time -v used?")
    return int(match.group(1)) * 1024
