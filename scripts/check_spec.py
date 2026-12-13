#!/usr/bin/env python3
"""Compare greedy TP=2 speculation with one-token decoding on fresh prompts."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from bench_tp2 import counters, require, server_info, wave


TOKENS = 512
COUNTERS = ("requests", "computed_prefill_tokens", "committed_decode_tokens", "decode_steps",
            "mtp_drafted_tokens", "mtp_accepted_tokens", "lookup_drafted_tokens", "lookup_accepted_tokens")
TASKS = (
    "Implement a Rust library for iterating over a sparse spreadsheet, supporting a lazily "
    "computed arithmetic expression graph and cycle detection. Include at least 180 lines of "
    "complete source and tests.",
    "Invent a botanic garden dataset as a valid JSON array of 150 objects in accession order. "
    "Include accession number, common name, Latin name, native habitat, and two care notes. Start "
    "at accession 604 and return just the array.",
    "Write an illustrated field guide of 3,000 words explaining how a printmaker recognizes paper "
    "fibers, inks, binding damage and the traces left by a previous owner. Use concrete "
    "observations and describe each imagined illustration in detail.",
    "Produce a JSON array with 150 entries describing individual switches in a miniature railway "
    "model. Each needs an incrementing integer starting at 75, a route label, two adjacent "
    "stations, a boolean for manual control, and a reason for inclusion. Return JSON only.",
    "Schreibe einen Essay mit 3.000 Wörtern über die Entwicklung der Stadtbibliotheken im "
    "Ruhrgebiet. Verknüpfe die Lebensläufe von vier fiktiven Personen mit der Geschichte ihrer "
    "Bibliotheken.",
    "Write a complete Go command line program to reconcile package manifests, detect duplicate "
    "names, and output a stable diff. Include a table-driven test suite and several examples. "
    "Provide at least 200 lines of code.",
    "Write a story in 3,500 words about a retired cartographer and a ceramicist who exchange jobs "
    "for a winter. Include detailed scenes of each craft and believable dialogue about the trade.",
    "Create a minimal, well-tested SQLite-backed bookmark manager in Python. Implement import and "
    "export, nested tag filtering and rollback on invalid URLs. Write all source files and tests, "
    "at least 175 lines of code.",
    "Generate a valid JSON array covering 160 instrument rentals for a fictional music school, "
    "ordered by an integer rental_id beginning with 934. For each provide the instrument, "
    "student, integer weeks, weekly price, and a short inspection note. Only print JSON.",
    "川沿いの古い駅を地域の図書館に改修する計画について、日本語で六千字の報告書を書いてください。"
    "保存する建具、採光、雨の日の動線、子どもの読書室の設計を具体的に説明してください。",
    "বাংলায় তিন হাজার শব্দের একটি ভ্রমণকাহিনি লেখো। বর্ষার শুরুতে নদীপথে ঢাকা থেকে "
    "বরিশাল যাওয়ার সময় নৌকার মাঝি, একজন শিক্ষক ও একজন ফেরিওয়ালার চোখে দেখা "
    "দৃশ্য আর তাঁদের কথোপকথন তুলে ধরো।",
    "اكتب بالعربية مقالا من ثلاثة آلاف كلمة عن تاريخ صناعة الورق في المدن المطلة "
    "على البحر المتوسط. تتبع مراحل صنع الورق يدويا وقدم أمثلة على الأدوات التي "
    "استخدمها الحرفيون وعلى طرق حفظ المخطوطات.",
)


def prompts(trial):
    require(trial > 0, "use a positive trial number")
    return [f"Assignment {trial * len(TASKS) + i}. {task}" for i, task in enumerate(TASKS)]


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def verify(rows, trial, reference=None):
    if reference is not None:
        verify(reference, trial)
    require(len(rows) == len(TASKS), "incomplete run")
    for i, prompt in enumerate(prompts(trial)):
        row = rows[i]
        req, work = row["request"], row["work"]
        require(row["input_sha256"] == fingerprint(prompt), f"wrong input at task {i}")
        require(re.fullmatch("[0-9a-f]{64}", req["sha256"]), "invalid answer digest")
        require(all(type(work.get(k)) is int and work[k] >= 0 for k in COUNTERS), "bad counters")
        require(all(type(req[k]) is int for k in ("tokens", "thinking", "cached", "prompt")),
                "invalid token counts")
        require(work["requests"] == 1 and req["tokens"] == TOKENS and not req["thinking"]
                and not req["cached"] and req["prompt"] == work["computed_prefill_tokens"] > 0,
                f"expected one cold, full-length answer at task {i}")
        steps = work["decode_steps"]
        for source in ("lookup", "mtp"):
            require(work[source + "_accepted_tokens"] <= work[source + "_drafted_tokens"],
                    "accepted more drafts than verified")
        drafted = work["mtp_drafted_tokens"] + work["lookup_drafted_tokens"]
        accepted = work["mtp_accepted_tokens"] + work["lookup_accepted_tokens"]
        require(steps > 0 and steps + accepted == work["committed_decode_tokens"] == TOKENS - 1,
                f"inconsistent step count at task {i}")
        timing = req["timings"]
        if reference is None:
            require(not drafted and "draft_n" not in timing and "draft_n_accepted" not in timing,
                    "reference must decode one token per step with speculation disabled")
        else:
            require(drafted and type(timing.get("draft_n")) is int
                    and type(timing.get("draft_n_accepted")) is int
                    and drafted == timing["draft_n"] and accepted == timing["draft_n_accepted"],
                    f"missing or inconsistent speculation at task {i}")
            other = reference[i]["request"]
            require(req["prompt"] == other["prompt"] and req["sha256"] == other["sha256"],
                    f"greedy output or prompt length changed at task {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTP origin without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--reference", type=Path, help="JSONL from a run with speculation disabled")
    args = parser.parse_args()
    reference = None
    if args.reference is not None:
        reference = [json.loads(line) for line in args.reference.read_text().splitlines()]
        verify(reference, args.trial)

    tasks = prompts(args.trial)
    server_info(args.url, args.model)
    warm = [f"Warm-up. Write at length about {topic}."
            for topic in ("ant colonies", "violin making", "journal binding")]
    wave(args.url, args.model, warm, "off", 0.0, 80)
    rows = []
    for prompt in tasks:
        before = counters(args.url, COUNTERS)
        result = wave(args.url, args.model, [prompt], "off", 0.0, TOKENS)
        after = counters(args.url, COUNTERS)
        rows.append(dict(model=args.model, trial=args.trial, input_sha256=fingerprint(prompt),
                         request=result["requests"][0], work={k: after[k] - before[k] for k in COUNTERS}))

    verify(rows, args.trial, reference)
    for row in rows:
        print(json.dumps(row))
    elapsed = sum(row["request"]["elapsed"] for row in rows)
    status = "reference answers" if reference is None else "exact greedy matches"
    print(f"{len(rows)} {status}, {len(rows) * TOKENS / elapsed:.2f} tokens/s", file=sys.stderr)


if __name__ == "__main__":
    main()
