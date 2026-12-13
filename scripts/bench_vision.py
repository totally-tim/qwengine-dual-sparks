#!/usr/bin/env python3
"""Time a cold vision request overlapping a code stream on an isolated TP=2 server."""
import argparse
import json
import math
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from bench_tp2 import PROMPTS, chat_request, counters, require, server_info, stream
from check_tp2 import COLORS, ask_grid, grid_prompt


def delay(first, size):
    return .180 if first == "text" else {2048: .270, 4096: .650}[size]


def validate_overlap(first, size, ts, text, vs, image):
    require(not text["cached"] and not image["cached"], "expected two cold requests")
    require(not text["thinking"] and text["first_answer"] == text["ttft"], "expected text only")
    require(0 < text["ttft"] < text["elapsed"] and 0 < image["elapsed"] < math.inf,
            "invalid response timing")
    gaps = text["gaps"]
    require(len(gaps) > 100 and all(math.isfinite(g) and g > 0 for g in gaps)
            and abs(text["ttft"] + sum(gaps) - text["elapsed"]) < .4, "incomplete stream timing")
    require(max(ts, vs) < min(ts + text["elapsed"], vs + image["elapsed"]),
            "requests did not overlap")
    offset = vs - (ts + text["ttft"]) if first == "text" else ts - vs
    require(delay(first, size) <= offset <= delay(first, size) + .05, "missed launch window")


def run(args):
    server_info(args.url, args.model)
    image_first = args.first == "image"
    prefix = f"Panel {args.trial:02d}-{args.size}-{int(image_first)}. "
    colors = list(COLORS)
    shift = (args.trial + (args.size == 4096) + image_first) % len(colors)
    grid = grid_prompt(args.size, colors[shift:] + colors[:shift], prefix=prefix)
    req = chat_request(args.url, args.model, prefix + PROMPTS["code"], 768, "off", 0)
    started = threading.Event()

    def send_text():
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as response:
            return start, stream(response, args.model, start, 768, first_text=started)

    def send_image():
        start = time.perf_counter()
        started.set()
        answer, stats = ask_grid(args, grid)
        return start, dict(answer=answer, **stats)

    keys = ("requests", "total_prompt_tokens", "reused_prompt_tokens", "scheduler_cancellations",
            "preemptions")
    before = counters(args.url, keys)
    with ThreadPoolExecutor(max_workers=2) as pool:
        start = time.perf_counter()
        first = pool.submit(send_image if image_first else send_text)
        if not started.wait(timeout=10):
            if first.done():
                first.result()
            raise ValueError("first request did not start")
        time.sleep(delay(args.first, args.size))
        second = pool.submit(send_text if image_first else send_image)
        text_job, image_job = (second, first) if image_first else (first, second)
        ts, text = text_job.result()
        vs, image = image_job.result()
        wall = time.perf_counter() - start
    validate_overlap(args.first, args.size, ts, text, vs, image)
    after = counters(args.url, keys)
    require([after[k] - before[k] for k in keys] ==
            [2, text["prompt"] + image["prompt"], 0, 0, 0], "unexpected server work")
    return {"model": args.model, "trial": args.trial, "pixels": args.size, "first": args.first,
            "text_start": ts - start, "image_start": vs - start, "text": text, "image": image,
            "max_gap": max(text["gaps"]), "wall": wall}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTP origin without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--size", type=int, choices=(2048, 4096), required=True)
    parser.add_argument("--first", choices=("text", "image"), required=True)
    print(json.dumps(run(parser.parse_args())))
