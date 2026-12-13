#!/usr/bin/env python3
"""Compare paired JSONL runs of bench_tp2.py --sessions, starting at trial one."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from bench_tp2 import SESSION_WIDTHS, percentile, require


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def digest(x):
    return isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) is not None


def check_stream(q, tokens, warm):
    t = q["timings"]
    require(isinstance(t, dict) and
            all(type(q[k]) is int for k in ("thinking", "tokens", "prompt", "cached")) and
            all(type(t[k]) is int for k in ("predicted_n", "prompt_n", "cache_n")) and
            0 <= q["thinking"] <= q["tokens"] == t["predicted_n"] == tokens and
            20500 < q["prompt"] < 22000 and 0 <= q["cached"] == t["cache_n"] < q["prompt"] and
            t["prompt_n"] == q["prompt"] - q["cached"], "invalid token counts")
    require(q["cached"] >= 20480 and q["cached"] % 64 == 0 if warm else not q["cached"],
            "unexpected prefix reuse")
    require(digest(q["sha256"]), "missing output fingerprint")
    if "draft_n" in t or "draft_n_accepted" in t:
        require(type(t.get("draft_n")) is int and type(t.get("draft_n_accepted")) is int and
                0 <= t["draft_n_accepted"] <= t["draft_n"] and
                t["draft_n_accepted"] < tokens - 1 and t["draft_n"] > 0, "invalid draft counts")
    answer = q["first_answer"]
    require(all(number(q[k]) and q[k] > 0 for k in ("ttft", "elapsed", "decode_tps", "max_gap"))
            and (answer is None or number(answer) and q["ttft"] <= answer <= q["elapsed"]),
            "invalid stream timing")
    span = (tokens - 1) / q["decode_tps"]
    require(q["max_gap"] <= span + 1e-8 and q["ttft"] + span <= q["elapsed"] + 1e-8,
            "inconsistent stream timing")


def check_run(rows, tokens, trials):
    require(len(rows) == trials * len(SESSION_WIDTHS), "incomplete session trials")
    model = rows[0]["model"]
    require(isinstance(model, str) and model.strip(), "missing served model")
    for pos, r in enumerate(rows):
        trial, wave = divmod(pos, len(SESSION_WIDTHS))
        qs = r["requests"]
        require(isinstance(qs, list) and len(qs) == SESSION_WIDTHS[wave] and
                all(type(r[k]) is int for k in ("trial", "wave", "concurrency")) and
                (r["trial"], r["wave"], r["concurrency"]) == (trial + 1, wave, len(qs)) and
                r["model"] == model and r["effort"] == "low" and
                r["prompt"] == ("code", "json", "prose")[wave % 3] and
                number(r["temperature"]) and r["temperature"] == float(wave % 4 != 0),
                f"unexpected session layout on line {pos + 1}")
        require(digest(r["driver_sha256"]) and r["driver_sha256"] == rows[0]["driver_sha256"] and
                isinstance(r["input_sha256"], list) and len(r["input_sha256"]) == len(qs) and
                all(map(digest, r["input_sha256"])), "invalid session fingerprints")
        for q in qs:
            check_stream(q, tokens, wave > 0)
        elapsed = max(q["elapsed"] for q in qs)
        expected = dict(elapsed=elapsed, aggregate_tps=len(qs) * tokens / elapsed,
                        ttft_p95=percentile([q["ttft"] for q in qs], .95),
                        max_gap=max(q["max_gap"] for q in qs),
                        decode_median=median(q["decode_tps"] for q in qs))
        require(all(number(r[k]) and math.isclose(r[k], v) for k, v in expected.items()) and
                number(r["p95_gap"]) and 0 <= r["p95_gap"] <= r["max_gap"], "wave timing mismatch")
    inputs = [x for r in rows for x in r["input_sha256"]]
    require(len(set(inputs)) == len(inputs), "duplicate prompt across trials")


def summarize(rows):
    reqs = [q for r in rows for q in r["requests"]]
    seconds = sum(r["elapsed"] for r in rows)
    answers = [q["first_answer"] for q in reqs if q["first_answer"] is not None]
    tokens = sum(q["tokens"] for q in reqs)
    return dict(requests=len(reqs), tokens=tokens, seconds=seconds, tokens_per_second=tokens / seconds,
                reuse=sum(q["cached"] for q in reqs) / sum(q["prompt"] for q in reqs),
                ttft_p95_s=percentile([q["ttft"] for q in reqs], .95),
                stream_max_gap_p95_s=percentile([q["max_gap"] for q in reqs], .95),
                answer_starts=len(answers),
                answer_start_p95_s=percentile(answers, .95) if answers else None)


def sign_test(gains):
    """Two-sided exact sign test on restart pairs, excluding ties."""
    wins = sum(d > 0 for d in gains)
    losses = sum(d < 0 for d in gains)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def paired(left, right, trials):
    gains = []
    for trial in range(1, trials + 1):
        a, b = [sum(r["elapsed"] for r in rows if r["trial"] == trial) for rows in (left, right)]
        gains.append(100 * (a / b - 1))
    return dict(baseline=summarize(left), candidate=summarize(right), gains_pct=gains,
                median_gain_pct=median(gains), wins=sum(d > 0 for d in gains),
                sign_test_p=sign_test(gains))


def compare(left, right, tokens, trials):
    require(type(tokens) is int and tokens >= 16 and type(trials) is int and trials > 0,
            "expected >=16 tokens and a positive trial count")
    for rows in (left, right):
        check_run(rows, tokens, trials)
    for r, s in zip(left, right):
        require(r["driver_sha256"] == s["driver_sha256"] and r["input_sha256"] == s["input_sha256"]
                and all(a["prompt"] == b["prompt"] for a, b in zip(r["requests"], s["requests"])),
                "changed benchmark driver, prompts or prompt lengths")
        require(all(a["cached"] == b["cached"] for a, b in zip(r["requests"], s["requests"])),
                "different cache reuse for matched prompts")
    greedy = [(x, y) for r, s in zip(left, right) if not r["temperature"]
              for x, y in zip(r["requests"], s["requests"])]
    result = dict(baseline=left[0]["model"], candidate=right[0]["model"],
                  driver_sha256=left[0]["driver_sha256"], greedy_requests=len(greedy),
                  greedy_hash_matches=sum(x["sha256"] == y["sha256"] for x, y in greedy),
                  all=paired(left, right, trials))
    for key, warm in (("cold", False), ("warm", True)):
        a, b = [[r for r in arm if bool(r["wave"]) == warm] for arm in (left, right)]
        result[key] = paired(a, b, trials)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--trials", required=True, type=int)
    args = parser.parse_args()
    try:
        a, b = [[json.loads(line) for line in p.read_bytes().splitlines()]
                for p in (args.baseline, args.candidate)]
        print(json.dumps(compare(a, b, args.tokens, args.trials), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
