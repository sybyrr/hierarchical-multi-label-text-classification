"""Calls to the LLM the assignment allows (GPT-4o mini), each one kept in a file.

Rule of this project: at most 1,000 calls whose output enters the final model or its selection (ledger
"pipeline"; an LLM-made validation set counts here), calls that only serve development go to the ledger
"development" and are reported separately; one document per call; every prompt and output is saved. The log is
one jsonl file, a line per call: time, ledger, purpose, item, model, the request, the answer, token usage.
A call that already has an answer in the log (same ledger, purpose, item and request: model, messages and
parameters) is not made again; a changed prompt is a new call. The API key is read from the
environment or the repo's .env and is never printed or logged.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "llm" / "calls.jsonl"
API = "https://api.openai.com/v1/chat/completions"
MODEL = "gpt-4o-mini"
LEDGERS = ("pipeline", "development")
PIPELINE_LIMIT = 1000
USD_PER_TOKEN = {"prompt_tokens": 0.15e-6, "completion_tokens": 0.60e-6}     # list price, an estimate only


def api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("OPENAI_API_KEY"):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set (environment or .env)")
    return key


def read_log(log: Path = LOG) -> list[dict]:
    if not log.exists():
        return []
    with log.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def usage(log: Path = LOG) -> dict:
    """Answered calls by ledger and purpose, tokens, and the cost at list price."""
    out: dict = {"calls": {}, "prompt_tokens": 0, "completion_tokens": 0}
    for row in read_log(log):
        if row["ok"]:
            key = f"{row['ledger']} / {row['purpose']}"
            out["calls"][key] = out["calls"].get(key, 0) + 1
            for k in USD_PER_TOKEN:
                out[k] += row["usage"].get(k, 0)
    out["pipeline_calls"] = sum(n for k, n in out["calls"].items() if k.startswith("pipeline"))
    out["usd_estimate"] = round(sum(out[k] * v for k, v in USD_PER_TOKEN.items()), 4)
    return out


def ask(purpose: str, item: str, messages: list[dict], *, ledger: str, limit: int, log: Path = LOG,
        max_tokens: int = 200, post: Callable | None = None, **params) -> str:
    """The model's answer to `messages`, from the log if this very request was answered before for (ledger, purpose,
    item), else from one API call that is appended to the log. `limit` = the most answered calls this purpose may have; RuntimeError when it or the
    pipeline limit is reached, or when the API does not answer after 3 tries."""
    if ledger not in LEDGERS:
        raise ValueError(f"ledger must be one of {LEDGERS}")
    request = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, **params}
    rows = [r for r in read_log(log) if r["ok"]]
    for r in rows:
        if (r["ledger"], r["purpose"], r["item"], r["request"]) == (ledger, purpose, item, request):
            return r["answer"]
    if sum(r["purpose"] == purpose for r in rows) >= limit:
        raise RuntimeError(f"{purpose}: the limit of {limit} calls is reached")
    if ledger == "pipeline" and sum(r["ledger"] == "pipeline" for r in rows) >= PIPELINE_LIMIT:
        raise RuntimeError(f"the pipeline ledger holds {PIPELINE_LIMIT} calls already")
    if post is None:
        import requests
        post = requests.post
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ledger": ledger, "purpose": purpose, "item": item, "request": request}
    for attempt in range(3):
        response = post(API, headers={"Authorization": f"Bearer {api_key()}"}, json=request, timeout=120)
        if response.status_code == 200:
            body = response.json()
            row.update(ok=True, model=body.get("model"), answer=body["choices"][0]["message"]["content"], usage=body.get("usage", {}))
            break
        row.update(ok=False, status=response.status_code,
                   error=re.sub(r"sk-[A-Za-z0-9_\-\*\.]+", "sk-[hidden]", response.text[:300]))
        if response.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(5 * (attempt + 1))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not row["ok"]:
        raise RuntimeError(f"{purpose} {item}: the API answered {row['status']}: {row['error']}")
    return row["answer"]
