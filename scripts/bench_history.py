#!/usr/bin/env python3
"""Measure chat input processing and one-token replies on an isolated TP2 server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from statistics import median
import threading
import time
import urllib.request

from bench_tp2 import check_usage, counters, require, server_info


CASES = (("short", 1), ("five", 5), ("chat", 45), ("handover", 225), ("calls", 8),
         ("shortagain", 1))
WORK = ("requests", "total_prompt_tokens", "reused_prompt_tokens",
        "computed_prefill_tokens", "scheduler_cancellations", "preemptions")


def prompt(trial, case, size, index, slot):
    start = f"File {trial:03d} {case} {slot}. "
    messages = []
    if case == "calls":
        messages.append(dict(role="user", content=start + "Please check the stock in all sections."))
        calls = [dict(id=f"call_{j}", type="function",
                      function=dict(name="stock", arguments=json.dumps(dict(section=f"section{j}"))))
                 for j in range(size)]
        messages.append(dict(role="assistant", content=None, tool_calls=calls))
        messages.extend(dict(role="tool", tool_call_id=call["id"],
                             content=json.dumps(dict(pieces=10 + j)))
                        for j, call in enumerate(calls))
    else:
        for j in range(size // 2):
            line = f"Log item {1000 + j} in aisle {1 + j % 8}."
            messages.append(dict(role="user", content=line if j else start + line))
            messages.append(dict(role="assistant", content=f"Logged item {1000 + j}."))
    digit = str((trial + index + slot) % 8 + 1)
    query = f"Reference {index:03d}. Reply with only the digit {digit}. No other text."
    messages.append(dict(role="user", content=query if messages else start + query))
    return dict(messages=messages, max_tokens=1, reasoning_effort="off", temperature=0), digit


def verify(reply, model, expected, tokens):
    n, cached, generated, thinking = check_usage(reply["usage"], reply["timings"])
    require(n == tokens and generated == 1 and thinking == 0, "changed prompt or output budget")
    require(reply["model"] == model and len(reply["choices"]) == 1, "wrong model or choice count")
    choice = reply["choices"][0]
    message = choice["message"]
    answer = message["content"]
    require(message["role"] == "assistant" and choice["index"] == 0 and choice["finish_reason"] == "length"
            and not message.get("reasoning_content") and not message.get("tool_calls")
            and isinstance(answer, str) and answer, "expected one visible token")
    return cached, answer, answer == expected


def wave(url, path, model, trial, case, size, index, width):
    starts = []
    gate = threading.Barrier(width, action=lambda: starts.append(time.perf_counter_ns()),
                             timeout=10)

    def fetch(slot):
        body, digit = prompt(trial, case, size, index, slot)
        data = json.dumps(dict(model=model, **body), separators=(",", ":")).encode()
        req = urllib.request.Request(url + path, data=data,
                                     headers={"Content-Type": "application/json"})
        gate.wait()
        with urllib.request.urlopen(req, timeout=120) as response:
            require(response.status == 200 and
                    response.headers.get_content_type() == "application/json", "HTTP error")
            value = json.load(response)
        return time.perf_counter_ns(), body, digit, value

    with ThreadPoolExecutor(max_workers=width) as pool:
        rows = list(pool.map(fetch, range(width)))
    return rows, (max(row[0] for row in rows) - starts[0]) / 1e6


def run(url, model, trial):
    server_info(url, model)
    before = counters(url, WORK)
    inputs, answers = hashlib.sha256(), hashlib.sha256()
    results = []
    total = cached = correct = replies = 0

    for case, size in CASES:
        result = dict(case=case)
        counts = {}
        for path, width, rounds in (("/tokenize", 1, 15), ("/tokenize", 4, 7),
                                     ("/v1/chat/completions", 1, 10)):
            chat = path != "/tokenize"
            if chat and case == "calls":
                continue

            elapsed = []
            for i in range(rounds):
                rows, ms = wave(url, path, model, trial, case, size, i, width)
                if i:
                    elapsed.append(ms)
                for slot, (_, body, digit, value) in enumerate(rows):
                    inputs.update(json.dumps(body, sort_keys=True).encode())
                    if chat:
                        hit, text, ok = verify(value, model, digit, counts[i, slot])
                        require(i != 0 or hit == 0, "start each trial on a fresh pair")
                        if i and size >= 45:
                            require(hit > 0, "long history was not reused")
                        cached += hit
                        total += counts[i, slot]
                        correct += ok
                        replies += 1
                        answers.update(json.dumps(text).encode())
                    else:
                        n = value["count"]
                        require(type(n) is int and n > 0 and value["tokens"] == []
                                and counts.setdefault((i, slot), n) == n, "token count mismatch")
            result["reply_ms" if chat else f"count_{width}_ms"] = median(elapsed)
        results.append(result)

    after = counters(url, WORK)
    delta = {name: after[name] - before[name] for name in WORK}
    require(delta == dict(requests=replies, total_prompt_tokens=total, reused_prompt_tokens=cached,
                          computed_prefill_tokens=total - cached, scheduler_cancellations=0,
                          preemptions=0), "unexpected server work")
    return dict(model=model, trial=trial, cases=results, work=delta, correct=correct,
                inputs_sha256=inputs.hexdigest(), answers_sha256=answers.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTP origin without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trial", type=int, required=True, help="pair number starting at 1")
    args = parser.parse_args()
    if args.trial < 1:
        parser.error("--trial must be positive")
    print(json.dumps(run(args.url, args.model, args.trial), allow_nan=False))
