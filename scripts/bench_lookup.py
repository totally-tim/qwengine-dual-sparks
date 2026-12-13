#!/usr/bin/env python3
"""Measure exact copy and edit requests on an isolated TP2 server."""
import argparse
import hashlib
import json
import random
import time

from bench_tp2 import check_usage, counters, require, server_info
from check_tp2 import post


WORK = ("requests", "total_prompt_tokens", "reused_prompt_tokens", "computed_prefill_tokens",
        "committed_decode_tokens", "decode_steps", "mtp_rounds", "lookup_rounds",
        "mtp_drafted_tokens", "lookup_drafted_tokens", "mtp_accepted_tokens",
        "lookup_accepted_tokens", "preemptions", "scheduler_cancellations")


def files(seed):
    rng = random.Random(935301 + seed)
    keys = ("tau psi epsilon theta iota kappa eta pi sigma mu alpha upsilon omega zeta "
            "delta gamma nu chi rho omicron lambda beta").split()
    rng.shuffle(keys)
    columns = [f"    {k}_code TEXT NOT NULL DEFAULT '{k.upper()}-{rng.randrange(10000, 99999)}' "
               f"CHECK(length({k}_code) > 2)" for k in keys]
    sql = "CREATE TABLE records (\n    id INTEGER PRIMARY KEY,\n" + ",\n".join(columns) + "\n);"
    yield "sql", "Reproduce this SQL migration exactly, preserving whitespace.", sql, sql

    rows = [f"    {k!r}: ('locale_{k}', {10000 + i}, {rng.randrange(1000, 90000)}, 'use {k} variant'),"
            for i, k in enumerate(keys)]
    src = "REGISTRY = {\n" + "\n".join(rows) + "\n}\n\ndef name(key):\n    return REGISTRY[key][0]"
    for kind, indices in (("one", [10]), ("many", [4, 9, 16, 19])):
        target = src
        edits = []
        for j in indices:
            old, new = f"locale_{keys[j]}", f"primary_{keys[j]}"
            target = target.replace(old, new)
            edits.append(f"replace {old} with {new}")
        op = "Edit the Python module, keeping every other character intact. In the quoted values "
        yield kind, op + ", ".join(edits) + ".", src, target

    cities = ["Paris", "Madrid", "Copenhagen", "Berlin"]
    lines = [f"{rng.randrange(10000000, 99999999)},{rng.randrange(4)},"
             f"{rng.choice(cities)},{k},{rng.randrange(200, 7200)}" for k in keys]
    csv = "Key,Priority,City,Group,ElapsedSeconds\n" + "\n".join(lines)
    yield "csv", "Print this CSV verbatim, including the header row.", csv, csv


def cases(trial):
    for temp in (0, 1):
        for kind, op, source, target in files(trial + 1000 * temp):
            prompt = (f"Task {trial}/{temp}/{kind}. {op} Return only the full file contents as plain text "
                      f"with no surrounding tags, no code fences and no explanation.\n<source>\n{source}\n</source>")
            yield kind, temp, prompt, target


def verify_case(answer, model, target, work):
    require(answer["model"] == model and len(answer["choices"]) == 1, "wrong model or choice count")
    choice = answer["choices"][0]
    require(choice["finish_reason"] == "stop" and choice["message"]["content"] == target,
            "output did not match the complete target byte for byte")
    t = answer["timings"]
    prompt, cached, tokens, thinking = check_usage(answer["usage"], t)
    require(not cached and not thinking and 1 < tokens <= 1120, "unexpected cache or generation")
    require(all(type(work[k]) is int and work[k] >= 0 for k in WORK), "invalid counter delta")
    require(work["requests"] == 1 and work["preemptions"] == work["scheduler_cancellations"] == 0,
            "benchmark interrupted or other clients active")
    require(prompt == work["computed_prefill_tokens"] == work["total_prompt_tokens"]
            and work["reused_prompt_tokens"] == 0, "unexpected prefill work")
    for mode in ("mtp", "lookup"):
        require(work[mode + "_accepted_tokens"] <= work[mode + "_drafted_tokens"],
                "accepted more drafts than proposed")
    require(t["draft_n"] == work["lookup_drafted_tokens"] + work["mtp_drafted_tokens"]
            and t["draft_n_accepted"] == work["lookup_accepted_tokens"] + work["mtp_accepted_tokens"]
            and 0 < work["lookup_rounds"] + work["mtp_rounds"] <= work["decode_steps"]
            and tokens - 1 == work["committed_decode_tokens"]
            == work["decode_steps"] + t["draft_n_accepted"], "inconsistent decode work")
    return tokens


def run(url, model, trial):
    server_info(url, model)
    results = []
    for kind, temp, text, target in cases(trial):
        body = dict(model=model, messages=[dict(role="user", content=text)],
                    temperature=float(temp), reasoning_effort="off", max_tokens=1120)
        size = post(url, "/tokenize", body)["count"]
        expected = post(url, "/tokenize", dict(model=model, text=target))["count"]
        before = counters(url, WORK)
        start = time.perf_counter()
        answer = post(url, "/v1/chat/completions", body)
        elapsed = time.perf_counter() - start
        after = counters(url, WORK)
        work = {k: after[k] - before[k] for k in WORK}
        tokens = verify_case(answer, model, target, work)
        require(answer["usage"]["prompt_tokens"] == size and tokens == expected + 1,
                "tokenized prompt or target length changed")
        results.append(dict(kind=kind, temperature=temp, tokens=tokens, seconds=elapsed,
                            prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                            answer_sha256=hashlib.sha256(target.encode()).hexdigest(), work=work))
    elapsed = sum(row["seconds"] for row in results)
    tokens = sum(row["tokens"] for row in results)
    return dict(model=model, trial=trial, cases=results, seconds=elapsed, tokens=tokens,
                tokens_per_second=tokens / elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTP origin without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trial", type=int, required=True, help="pair number starting at 1")
    args = parser.parse_args()
    if args.trial < 1:
        parser.error("--trial must be positive")
    print(json.dumps(run(args.url, args.model, args.trial), allow_nan=False))
