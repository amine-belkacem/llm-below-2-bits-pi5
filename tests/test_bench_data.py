import json
from pathlib import Path

import pytest

from below2bits import data
from below2bits.bench_io import load_llama_bench, parse_gnu_time_max_rss, parse_llama_bench
from helpers import check

DATA = Path(__file__).parent / "data"


# --- llama-bench and GNU time (fixture written by hand, round numbers) ---------------

def test_llama_bench_handmade_file():
    pp, tg = load_llama_bench(DATA / "llama_bench_handmade.json")
    check((pp.test_name, tg.test_name), ("pp512", "tg128 @ d4096"), "noms des tests")
    # 29, 30, 31 -> mean 30, std = sqrt((1 + 0 + 1) / 2) = 1
    check((pp.tokens_per_s.mean, pp.tokens_per_s.std), (30.0, 1.0), "pp512 moyenne, ecart-type")
    # 5.5, 6.0, 6.5 -> mean 6, std = sqrt((0.25 + 0 + 0.25) / 2) = 0.5
    check((tg.tokens_per_s.mean, tg.tokens_per_s.std), (6.0, 0.5), "tg128 moyenne, ecart-type")


def test_llama_bench_missing_samples_is_an_error():
    entry = json.loads((DATA / "llama_bench_handmade.json").read_text())[0]
    del entry["samples_ts"]
    with pytest.raises(ValueError, match="samples_ts"):
        parse_llama_bench(json.dumps([entry]))


def test_parse_gnu_time():
    # 123 456 KiB x 1024 = 126 418 944 bytes
    text = "\tMaximum resident set size (kbytes): 123456\n\tExit status: 0\n"
    check(parse_gnu_time_max_rss(text), 126_418_944, "RSS max (octets)")


# --- item selection ----------------------------------------------------------------

def test_split_test_dev_is_disjoint_and_reproducible():
    test, dev = data.split_test_dev(1000, 400, 200, seed=3)
    check((len(test), len(dev)), (400, 200), "tailles test / dev")
    check(set(test) & set(dev), set(), "intersection test / dev")
    check(data.split_test_dev(1000, 400, 200, seed=3), (test, dev), "meme graine")


def test_split_refuses_too_many_items():
    with pytest.raises(ValueError):
        data.split_test_dev(500, 400, 200, seed=0)


def test_mcq_validation():
    with pytest.raises(ValueError):
        data.mcq("x", "q?", ["a", "b", "c"], 0)
    with pytest.raises(ValueError):
        data.mcq("x", "q?", ["a", "b", "c", "d"], 4)


def test_mmlu_alignment_detects_shifted_rows():
    en = [{"subject": "anatomy", "answer": 0}, {"subject": "virology", "answer": 2}]
    fr_ok = [{"Subject": "anatomy", "Answer": "A"}, {"Subject": "virology", "Answer": "C"}]
    data.check_mmlu_alignment(en, fr_ok)
    with pytest.raises(ValueError, match="row 0"):
        data.check_mmlu_alignment(en, list(reversed(fr_ok)))
    with pytest.raises(ValueError, match="answer"):
        data.check_mmlu_alignment(en, [fr_ok[0], {"Subject": "virology", "Answer": "B"}])


def _belebele_row(link, qn, question, answer):
    row = {"link": link, "question_number": qn, "flores_passage": f"passage {link}",
           "question": question, "correct_answer_num": str(answer)}
    row.update({f"mc_answer{k}": f"choice {k}" for k in range(1, 5)})
    return row


def test_belebele_pairs_and_passages(tmp_path):
    en = [_belebele_row("l2", 1, "Q2?", 3), _belebele_row("l1", 1, "Q1?", 1),
          _belebele_row("l1", 2, "Q1b?", 4)]
    fr = [_belebele_row("l1", 2, "Q1b ?", 4), _belebele_row("l1", 1, "Q1 ?", 1),
          _belebele_row("l2", 1, "Q2 ?", 3)]
    for name, rows in (("en", en), ("fr", fr)):
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pairs = data.load_belebele_pair(tmp_path / "en.jsonl", tmp_path / "fr.jsonl")
    # sorted by (link, question number): (l1,1), (l1,2), (l2,1)
    check([(e["question"], f["question"]) for e, f in pairs],
          [("Q1?", "Q1 ?"), ("Q1b?", "Q1b ?"), ("Q2?", "Q2 ?")], "appariement EN / FR")
    check([e["answer"] for e, _ in pairs], [0, 3, 2], "indices de reponse (1..4 -> 0..3)")
    check(len(data.belebele_passages(pairs)), 2, "passages uniques")


def test_belebele_mismatch_is_an_error(tmp_path):
    (tmp_path / "en.jsonl").write_text(json.dumps(_belebele_row("l1", 1, "Q", 1)), encoding="utf-8")
    (tmp_path / "fr.jsonl").write_text(json.dumps(_belebele_row("l9", 1, "Q", 1)), encoding="utf-8")
    with pytest.raises(ValueError):
        data.load_belebele_pair(tmp_path / "en.jsonl", tmp_path / "fr.jsonl")


def test_write_jsonl_is_stable(tmp_path):
    rows = [{"id": "b", "x": "é"}, {"x": 1, "id": "a"}]
    h1 = data.write_jsonl(tmp_path / "1.jsonl", rows)
    h2 = data.write_jsonl(tmp_path / "2.jsonl", [dict(reversed(list(r.items()))) for r in rows])
    check(h1, h2, "empreinte independante de l'ordre des cles")
