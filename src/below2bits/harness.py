"""Evaluation harness: drives a llama-server and scores every item of a set.

One llama-server process per model configuration. Each item becomes one HTTP request:
- multiple choice: the chat prompt goes through the server's own template
  (/apply-template, thinking disabled), then /completion generates ONE token with the
  top-k log-probabilities; the answer is the most likely letter among them;
- arithmetic and GSM8K: greedy generation, then the number is extracted.

Results are appended to a JSONL file, one line per item, as soon as each item is done, so
a run interrupted at 3 a.m. on the Pi resumes where it stopped instead of starting over.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .scoring import LETTERS, extract_final_number, extract_first_number, score_choice

TOP_K = 20  # log-probs requested per position; enough for 4 letters plus noise tokens

# Instruction and labels in the language of the item: part B compares languages, so the
# French items must be entirely in French, instruction included.
MCQ_TEXT = {
    "en": {"question": "Question", "instruction":
           "Answer with the letter of the correct option only.", "prefix": "Answer:"},
    "fr": {"question": "Question", "instruction":
           "Réponds uniquement par la lettre de la bonne réponse.", "prefix": "Réponse :"},
}
# Why the prefix: without it, Qwen3's first token is "Answer" or "The" (checked on the
# reference model), so position 1 would measure phrasing habits, not the answer. Pre-filling
# the start of the reply makes the next token the letter. Three formats were compared on 50
# dev items per set with the Q8_0 reference before any low-bit run (docs/SPEC.md, §3).
ARITH_INSTRUCTION = "Compute {expression}. Reply with the number only."
GSM8K_INSTRUCTION = ("{question}\nSolve the problem step by step, then write the final "
                     "answer on the last line as '#### <number>'.")


# --- prompts -------------------------------------------------------------------------

def rotate_choices(item: dict, shift: int) -> dict:
    """Cyclic shift of the options, for the position-bias check (spec §10).

    shift = 1 turns (A, B, C, D) into (D, A, B, C): the right answer moves one letter down.
    """
    k = shift % len(item["choices"])
    if k == 0:
        return item
    choices = item["choices"][-k:] + item["choices"][:-k]
    return item | {"choices": choices, "answer": (item["answer"] + k) % len(choices)}


def mcq_message(item: dict, lang: str) -> str:
    text = MCQ_TEXT[lang]
    parts = []
    if "passage" in item:
        parts.append(item["passage"].strip())
        parts.append("")
    parts.append(f"{text['question']}: {item['question'].strip()}")
    parts += [f"{letter}. {choice.strip()}" for letter, choice in zip(LETTERS, item["choices"],
                                                                     strict=True)]
    parts.append("")
    parts.append(text["instruction"])
    return "\n".join(parts)


# --- server --------------------------------------------------------------------------

class ServerError(RuntimeError):
    pass


@dataclass
class LlamaServer:
    """A llama-server child process bound to 127.0.0.1 only."""

    binary: Path
    model: Path
    port: int = 8091
    ctx: int = 4096
    threads: int = 4
    log_path: Path | None = None
    startup_timeout_s: float = 600.0  # an 8B model read from an SD card takes a while
    _proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> LlamaServer:
        cmd = [str(self.binary), "-m", str(self.model), "--host", "127.0.0.1",
               "--port", str(self.port), "-c", str(self.ctx), "-t", str(self.threads),
               "-np", "1", "--no-webui"]
        log = open(self.log_path, "w", encoding="utf-8") if self.log_path else subprocess.DEVNULL
        self._proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise ServerError(f"llama-server exited with code {self._proc.returncode}; "
                                  f"see {self.log_path}")
            try:
                if get_json(self.url + "/health", timeout=2).get("status") == "ok":
                    return self
            except (urllib.error.URLError, ConnectionError, TimeoutError, ServerError):
                pass
            time.sleep(1.0)
        self.__exit__(None, None, None)
        raise ServerError(f"llama-server not ready after {self.startup_timeout_s} s")

    def __exit__(self, *exc) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


def get_json(url: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def post_json(url: str, payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise ServerError(f"{url}: HTTP {exc.code}: {exc.read()[:300]!r}") from None


class Client:
    def __init__(self, url: str, chat: bool = True):
        self.url = url
        self.chat = chat  # False for base models without a chat template (CI test model)

    def prompt(self, user_message: str) -> str:
        if not self.chat:
            return user_message + "\n"
        out = post_json(self.url + "/apply-template", {
            "messages": [{"role": "user", "content": user_message}],
            "chat_template_kwargs": {"enable_thinking": False},
        })
        return out["prompt"]

    def complete(self, prompt: str, n_predict: int, n_probs: int = 0,
                 stop: list[str] | None = None) -> dict:
        return post_json(self.url + "/completion", {
            "prompt": prompt,
            "n_predict": n_predict,
            "stop": stop or [],
            "temperature": 0.0,      # greedy: same weights, same answer, on PC and Pi
            "n_probs": n_probs,
            "post_sampling_probs": False,  # raw softmax log-probs, not the sampler's view
            "cache_prompt": True,
            "seed": 0,
        })


# --- scoring one item ---------------------------------------------------------------

def _timing(resp: dict) -> dict:
    t = resp.get("timings", {})
    return {"prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
            "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms")}


def run_mcq(client: Client, item: dict, lang: str) -> dict:
    prompt = client.prompt(mcq_message(item, lang)) + MCQ_TEXT[lang]["prefix"]
    resp = client.complete(prompt, n_predict=1, n_probs=TOP_K)
    probs = resp.get("completion_probabilities") or []
    if not probs:
        raise ServerError("no completion_probabilities in the response; is n_probs supported?")
    top = [(t["token"], t["logprob"]) for t in probs[0]["top_logprobs"]]
    score = score_choice(top)
    pred = LETTERS.index(score.letter) if score.letter else None
    return {"pred": pred, "answer": item["answer"], "correct": pred == item["answer"],
            "no_letter": score.letter is None, "letter_logprobs": score.logprobs,
            "first_token": probs[0]["token"], **_timing(resp)}


def run_arith(client: Client, item: dict) -> dict:
    # The reply is pre-filled with "a + b =": left free, Qwen3 restates the operation
    # ("23 + 69 = 92") and the first number of the reply is then an operand, not the result.
    prompt = client.prompt(ARITH_INSTRUCTION.format(expression=item["expression"]))
    prompt += f"{item['expression']} ="
    resp = client.complete(prompt, n_predict=16, stop=["\n"])
    pred = extract_first_number(resp["content"])
    return {"pred": pred, "answer": str(item["answer"]), "correct": pred == str(item["answer"]),
            "output": resp["content"], **_timing(resp)}


def run_gsm8k(client: Client, item: dict, n_predict: int = 512) -> dict:
    resp = client.complete(client.prompt(GSM8K_INSTRUCTION.format(question=item["question"])),
                           n_predict=n_predict)
    pred = extract_final_number(resp["content"])
    return {"pred": pred, "answer": item["answer"], "correct": pred == item["answer"],
            "output": resp["content"], "truncated": resp.get("stop_type") == "limit",
            **_timing(resp)}


# --- running a set -----------------------------------------------------------------

def read_items(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    with open(out_path, encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def task_runner(task: str, lang: str, shift: int = 0) -> Callable[[Client, dict], dict]:
    if task in ("mmlu", "belebele", "arc"):
        return lambda c, item: run_mcq(c, rotate_choices(item, shift), lang)
    if task == "arith":
        return run_arith
    if task == "gsm8k":
        return run_gsm8k
    raise ValueError(f"unknown task {task!r}")


def run_set(client: Client, items: list[dict], runner: Callable[[Client, dict], dict],
            out_path: Path, meta: dict, limit: int | None = None) -> Iterator[dict]:
    """Score the items not yet in out_path, appending one JSON line per item.

    limit restricts the run to the FIRST `limit` items of the set, done or not, so that
    re-running a limited smoke run resumes it instead of moving on to further items.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out_path)
    todo = [it for it in items[:limit] if it["id"] not in skip]
    with open(out_path, "a", encoding="utf-8", newline="\n") as out:
        for item in todo:
            t0 = time.perf_counter()
            record = {"id": item["id"], **meta, **runner(client, item),
                      "wall_s": round(time.perf_counter() - t0, 3)}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            yield record
