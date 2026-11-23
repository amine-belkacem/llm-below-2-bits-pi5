"""Harness logic with a fake server: prompts, option rotation, scoring, resume."""

import json

import pytest

from below2bits import harness
from helpers import check

ITEM = {"id": "mmlu-00001", "question": "2 + 2 = ?", "choices": ["3", "4", "5", "22"],
        "answer": 1}


class FakeClient:
    """Answers like llama-server: canned /completion responses, prompts recorded."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def prompt(self, user_message):
        return f"<user>{user_message}</user>"

    def complete(self, prompt, n_predict, n_probs=0, stop=None):
        self.prompts.append((prompt, n_predict, n_probs))
        return self.responses.pop(0)


def mcq_response(top):
    return {"content": top[0][0], "timings": {"prompt_n": 50, "prompt_ms": 100.0},
            "completion_probabilities": [{"token": top[0][0], "logprob": top[0][1],
                                          "top_logprobs": [{"token": t, "logprob": lp}
                                                           for t, lp in top]}]}


def test_mcq_message_layout():
    msg = harness.mcq_message(ITEM, "en")
    expected = ("Question: 2 + 2 = ?\nA. 3\nB. 4\nC. 5\nD. 22\n\n"
                "Answer with the letter of the correct option only.")
    check(msg, expected, "prompt QCM anglais")


def test_mcq_message_french_with_passage():
    msg = harness.mcq_message(ITEM | {"passage": "Un texte. "}, "fr")
    check(msg.splitlines()[0], "Un texte.", "passage en tete")
    check(msg.splitlines()[-1], "Réponds uniquement par la lettre de la bonne réponse.",
          "consigne en francais")


def test_rotate_choices():
    # shift 1: (3, 4, 5, 22) -> (22, 3, 4, 5); the right answer "4" moves from B to C
    rotated = harness.rotate_choices(ITEM, 1)
    check(rotated["choices"], ["22", "3", "4", "5"], "options decalees")
    check(rotated["answer"], 2, "nouvel indice de la bonne reponse")
    check(rotated["choices"][rotated["answer"]], "4", "meme bonne reponse")
    check(harness.rotate_choices(ITEM, 4), ITEM, "decalage de 4 = identite")


def test_run_mcq_right_and_no_letter():
    client = FakeClient([mcq_response([(" B", -0.1), (" A", -2.5)]),
                         mcq_response([("The", -0.2), (" answer", -1.0)])])
    ok = harness.run_mcq(client, ITEM, "en")
    check((ok["pred"], ok["correct"], ok["no_letter"]), (1, True, False), "QCM juste")
    check(client.prompts[0][1:], (1, harness.TOP_K), "1 token genere, top-k demande")
    check(client.prompts[0][0].endswith("</user>Answer:"), True, "debut de reponse pre-rempli")
    bad = harness.run_mcq(client, ITEM, "en")
    check((bad["pred"], bad["correct"], bad["no_letter"]), (None, False, True), "aucune lettre")


def test_run_arith_and_gsm8k():
    client = FakeClient([{"content": " 1,075\n"},
                         {"content": "5 * 3 = 15\n#### 15", "stop_type": "eos"}])
    arith = harness.run_arith(client, {"expression": "25 * 43", "answer": 1075})
    check((arith["pred"], arith["correct"]), ("1075", True), "calcul juste")
    check(client.prompts[0][0].endswith("25 * 43 ="), True, "reponse pre-remplie par l'operation")
    gsm = harness.run_gsm8k(client, {"question": "How many?", "answer": "16"})
    check((gsm["pred"], gsm["correct"], gsm["truncated"]), ("15", False, False), "GSM8K faux")


def test_missing_probabilities_is_an_error():
    with pytest.raises(harness.ServerError):
        harness.run_mcq(FakeClient([{"content": "B"}]), ITEM, "en")


def test_run_set_resumes(tmp_path):
    items = [ITEM | {"id": f"q{i}"} for i in range(3)]
    out = tmp_path / "out.jsonl"
    runner = harness.task_runner("mmlu", "en")
    first = FakeClient([mcq_response([("B", -0.1)])] * 2)
    check(len(list(harness.run_set(first, items, runner, out, {"config": "x"}, limit=2))), 2,
          "premier passage limite a 2 items")
    # the same limited run again has nothing left to do (bug found by the integration test:
    # the limit used to apply after skipping, so the rerun moved on to item q2)
    again = list(harness.run_set(FakeClient([]), items, runner, out, {"config": "x"}, limit=2))
    check(again, [], "relance limitee deja faite")
    second = FakeClient([mcq_response([("A", -0.1)])])
    rest = list(harness.run_set(second, items, runner, out, {"config": "x"}))
    check([r["id"] for r in rest], ["q2"], "reprise sur l'item manquant seulement")
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    check([r["correct"] for r in lines], [True, True, False], "fichier complet")
