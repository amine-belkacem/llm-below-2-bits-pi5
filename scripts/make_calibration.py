"""Build the frozen EN+FR calibration text used for every importance matrix.

    python scripts/make_calibration.py            # writes data/calib/calibration_enfr.txt
    python scripts/make_calibration.py --verify   # hashes the local file (no network)
    python scripts/make_calibration.py --check    # rebuilds from the API and compares

Why bilingual: IQ1/IQ2 quantization weights each column by how much it is used on the
calibration text. An English-only text would protect the weights English needs and
could make French break earlier for a reason that has nothing to do with the bit width.
Part B compares the two languages, so both get the same share.

Source: Wikipedia (wikimedia/wikipedia, 20231101 dumps, CC BY-SA 3.0 / GFDL), read through
the Hugging Face datasets-server at fixed row offsets. That API is not pinned to a commit,
so the result is pinned instead: the SHA-256 of the text and the article ids are committed
in results/calibration_manifest.json, and --check fails loudly if anything moved.
None of the evaluation sets comes from Wikipedia (Belebele uses Wikinews, Wikivoyage and
Wikibooks text through FLORES), so calibration and evaluation do not overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "calib" / "calibration_enfr.txt"
MANIFEST = ROOT / "results" / "calibration_manifest.json"

API = "https://datasets-server.huggingface.co/rows"
CONFIGS = {"en": "20231101.en", "fr": "20231101.fr"}
ARTICLES_PER_LANG = 160
CHARS_PER_ARTICLE = 2400   # the lead section, ~500-600 tokens: ~90k tokens per language
MIN_CHARS = 1200           # skip stubs; the next row is taken instead


def fetch_rows(config: str, offset: int, length: int) -> dict:
    url = (f"{API}?dataset=wikimedia/wikipedia&config={config}&split=train"
           f"&offset={offset}&length={length}")
    # The API rate-limits bursts (HTTP 429): pause between calls, back off on errors.
    for attempt in range(8):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.loads(resp.read())
        except OSError:
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"datasets-server unreachable: {url}")


def pick_articles(lang: str) -> list[dict]:
    config = CONFIGS[lang]
    total = fetch_rows(config, 0, 1)["num_rows_total"]
    step = total // ARTICLES_PER_LANG
    picked = []
    for k in range(ARTICLES_PER_LANG):
        # up to 50 rows from each evenly spaced offset (some regions are full of stubs);
        # the first article long enough wins
        rows = fetch_rows(config, k * step, 50)["rows"]
        for r in rows:
            text = r["row"]["text"].strip()
            if len(text) >= MIN_CHARS:
                cut = text[:CHARS_PER_ARTICLE]
                cut = cut[: cut.rfind(" ")]  # do not end in the middle of a word
                picked.append({"id": r["row"]["id"], "title": r["row"]["title"], "text": cut})
                break
        else:
            raise RuntimeError(f"no article >= {MIN_CHARS} chars near offset {k * step}")
    return picked


def build() -> tuple[str, dict]:
    articles = {lang: pick_articles(lang) for lang in CONFIGS}
    # interleave EN and FR so any prefix of the file is still balanced
    blocks = []
    for en, fr in zip(articles["en"], articles["fr"], strict=True):
        blocks += [en["text"], fr["text"]]
    text = "\n\n".join(blocks) + "\n"
    manifest = {
        "source": "wikimedia/wikipedia via datasets-server",
        "configs": CONFIGS,
        "articles_per_lang": ARTICLES_PER_LANG,
        "chars_per_article": CHARS_PER_ARTICLE,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "n_chars": len(text),
        "ids": {lang: [a["id"] for a in arts] for lang, arts in articles.items()},
    }
    return text, manifest


def verify() -> int:
    """Hash the local text against the manifest, without touching the network."""
    committed = json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"]
    if not OUT.exists():
        print(f"ECHEC calibration : {OUT} absent (copy it from the PC or rebuild it)")
        return 1
    got = hashlib.sha256(OUT.read_bytes()).hexdigest()
    if got != committed:
        print(f"ECHEC calibration : obtenu {got}, attendu {committed}")
        return 1
    print("OK: calibration text matches the committed manifest")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true",
                       help="only hash the local file against the manifest (no network)")
    group.add_argument("--check", action="store_true",
                       help="rebuild from the API and compare with the manifest")
    args = parser.parse_args()
    if args.verify:
        return verify()
    text, manifest = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    if args.check:
        return verify()
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"{OUT} : {manifest['n_chars']} chars, sha256 {manifest['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
