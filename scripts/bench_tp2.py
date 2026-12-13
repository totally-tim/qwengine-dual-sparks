#!/usr/bin/env python3
"""Measure synchronized SSE waves on an isolated TP=2 server.

Default waves run from release of a client barrier through the last [DONE].
--mixed starts a cold ~128K retrieval first. --burst queues short requests
behind an active decoder. --prefix measures cold and warm shared prompts.
--sessions alternates between three long conversations with one to six
concurrent requests. Use --tokens 672 for the full decode workload.
Gaps are between text-bearing SSE events, including reasoning. One event can
contain several speculative tokens. Per-stream decode rates estimate the
token interval from the first and last text events and the final token count.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import threading
import time
import urllib.request
import uuid


PROMPTS = {
    "code": ("Implement a Python job scheduler with bounded retries, dependency graphs, priorities, "
             "cancellation, persistence and tests. Include at least 200 lines of executable code."),
    "json": ("Write a JSON array with 150 objects in sequence. Each has integer id, city, country, "
             "population and two local attractions. Start with id 1. Only output the JSON."),
    "prose": ("Write a 2500 word field report on how a coastal city adapted to rising tides. Describe "
              "the engineering, politics, financial constraints and five individual residents in detail."),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def server_info(url, model):
    with urllib.request.urlopen(url + "/get_server_info", timeout=10) as response:
        info = json.load(response)
    require(info["tp_size"] == 2 and info["served_model_name"] == model, "wrong TP or model")
    return info


def counters(url, names):
    keys = {f"qwengine_{name}_total": name for name in names}
    values = {}
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        for line in response.read().decode().splitlines():
            fields = line.split()
            if not fields or fields[0] not in keys:
                continue
            key = keys[fields[0]]
            require(len(fields) == 2 and fields[1].isascii() and fields[1].isdigit()
                    and key not in values, f"invalid {key} counter")
            values[key] = int(fields[1])
    require(len(values) == len(keys), "missing counters")
    return values


def check_usage(usage, timings):
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    generated = usage["completion_tokens"]
    thinking = usage["completion_tokens_details"]["reasoning_tokens"]
    counts = (prompt, cached, generated, thinking, usage["total_tokens"],
              timings["cache_n"], timings["prompt_n"], timings["predicted_n"])
    require(all(type(x) is int for x in counts), "expected integer token counts")
    require(0 <= cached < prompt and generated > 0 and 0 <= thinking <= generated,
            "invalid token counts")
    require(prompt + generated == usage["total_tokens"] and generated == timings["predicted_n"],
            "inconsistent token totals")
    require(cached == timings["cache_n"] and prompt - cached == timings["prompt_n"],
            "inconsistent prefill work")
    return prompt, cached, generated, thinking


def read_stream(response, model, on_text=None):
    """Check qwengine's SSE sequence and reconstruct the single chat choice."""
    identity = usage = finish = timings = None
    content, reasoning, calls = [], [], []
    for line in response:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data: "), "bad SSE framing")
        if line == b"data: [DONE]":
            break
        event = json.loads(line[6:])
        require(isinstance(event, dict), "expected a stream object")
        if "error" in event:
            error = event["error"]
            require(isinstance(error, dict), "malformed stream error")
            raise ValueError(f"server ended stream with {error.get('code')}")
        require(event.get("model") == model and event.get("object") == "chat.completion.chunk",
                "wrong stream model or object")
        if identity is None:
            identity = event.get("id")
            require(isinstance(identity, str) and identity and len(event["choices"]) == 1,
                    "missing stream identity")
            first = event["choices"][0]
            require(first["index"] == 0 and first["finish_reason"] is None and
                    first["delta"] == {"role": "assistant", "content": ""} and
                    event.get("usage") is None, "missing initial assistant role")
            continue
        require(event.get("id") == identity, "reply ID changed during stream")
        if event.get("usage") is not None:
            require(finish and event["choices"] == [] and usage is None, "out-of-order usage")
            usage = event["usage"]
            timings = event["timings"]
            continue
        require(finish is None and len(event["choices"]) == 1, "unexpected stream choice")
        choice = event["choices"][0]
        require(choice["index"] == 0, "unexpected choice index")
        delta = choice["delta"]
        finish = choice["finish_reason"]
        if finish is not None:
            require(finish and not delta and (finish == "tool_calls") == bool(calls),
                    "inconsistent stream finish")
            continue
        require(not calls and len(delta) == 1, "unexpected delta after role or calls")
        if "tool_calls" in delta:
            calls = delta["tool_calls"]
            require(isinstance(calls, list) and calls, "empty tool call delta")
            ids = set()
            for i, call in enumerate(calls):
                require(type(call.get("index")) is int and call["index"] == i and
                        isinstance(call.get("id"), str) and call["id"] and call["id"] not in ids,
                        "invalid tool call sequence")
                ids.add(call["id"])
            continue
        thinking = "reasoning_content" in delta
        require(not thinking or not content, "reasoning after answer")
        text = delta.get("reasoning_content" if thinking else "content")
        require(isinstance(text, str) and text, "missing text delta")
        if on_text is not None:
            on_text(thinking)
        (reasoning if thinking else content).append(text)
    else:
        raise ValueError("stream ended before [DONE]")
    require(usage and timings, "missing stream accounting")
    message = dict(role="assistant", content="".join(content), reasoning_content="".join(reasoning),
                   tool_calls=calls)
    return dict(id=identity, model=model, choices=[dict(index=0, finish_reason=finish, message=message)],
                usage=usage, timings=timings)


def stream(response, model, start, limit, needle=None, first_text=None):
    first_answer = None
    stamps = []

    def observe(thinking):
        nonlocal first_answer
        stamps.append(time.perf_counter())
        if not thinking and first_answer is None:
            first_answer = stamps[-1] - start
        if len(stamps) == 1 and first_text is not None:
            first_text.set()

    result = read_stream(response, model, observe)
    end = time.perf_counter()
    choice = result["choices"][0]
    message, finish = choice["message"], choice["finish_reason"]
    require(len(stamps) > 1 and not message["tool_calls"], "expected a text stream")
    timings = result["timings"]
    prompt, cached, n, thinking = check_usage(result["usage"], timings)
    output = message["reasoning_content"] + message["content"]
    require(output.strip() and "\x00" not in output, "empty or corrupt output")
    if needle:
        require(finish == "stop" and not thinking and output.strip() == needle and 0 < n <= limit,
                "failed retrieval")
        require(not cached and prompt >= 128000, "expected cold 128K prefill")
    else:
        require(finish == "length" and n == limit, f"expected {limit} tokens, got {n} ({finish})")
    return dict(tokens=n, prompt=prompt, cached=cached, thinking=thinking,
                first_answer=first_answer,
                sha256=hashlib.sha256(output.encode()).hexdigest(),
                ttft=stamps[0] - start, elapsed=end - start,
                decode_tps=(n - 1) / (stamps[-1] - stamps[0]),
                gaps=[b - a for a, b in zip(stamps, stamps[1:])], timings=timings)


def ledger(seed):
    rng = random.Random(seed)
    code = str(uuid.UUID(int=rng.getrandbits(128), version=4))
    rows = [f"Record {k} products checked in zone {rng.choice('CAJR')} from unit {rng.randint(20, 99)} "
            f"includes {rng.randint(11, 99)} inspected items under account {rng.randint(100, 999)}.\n"
            for k in range(4400)]
    rows[len(rows) // 2] = f"IMPORTANT. The secret authorization code for OSPREY is {code}.\n"
    return (f"Run {seed}. Retrieve the authorization code from this ledger.\n" + "".join(rows)
            + "What is the code for OSPREY? Reply only with the exact UUID."), code


def chat_request(url, model, prompt, tokens, effort, temperature, streaming=True):
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                max_tokens=tokens, temperature=temperature, reasoning_effort=effort, stream=streaming)
    if streaming:
        body["stream_options"] = dict(include_usage=True)
    if temperature > 0:
        body.update(top_p=0.95, top_k=20, min_p=0.0)
    return urllib.request.Request(url + "/v1/chat/completions",
                                  data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"})


def wave(url, model, prompts, effort, temperature, limit, mixed_seed=None):
    start = []
    barrier = threading.Barrier(len(prompts), action=lambda: start.append(time.perf_counter()), timeout=30)

    def send(prompt):
        req = chat_request(url, model, prompt, limit, effort, temperature)
        barrier.wait()
        with urllib.request.urlopen(req, timeout=600) as response:
            return stream(response, model, start[0], limit)

    def prefill(req, needle, t0):
        with urllib.request.urlopen(req, timeout=600) as response:
            return stream(response, model, t0, 100, needle)

    with concurrent.futures.ThreadPoolExecutor(len(prompts) + 1) as pool:
        if mixed_seed is not None:
            query, code = ledger(mixed_seed)
            req = chat_request(url, model, query, 100, "off", 0)
            t0 = time.perf_counter()
            long_request = pool.submit(prefill, req, code, t0)
            time.sleep(0.35)
        results = list(pool.map(send, prompts))
        elapsed = max(r["elapsed"] for r in results)
        gaps = []
        for result in results:
            intervals = result.pop("gaps")
            result["max_gap"] = max(intervals)
            gaps.extend(intervals)
        stats = dict(model=model, concurrency=len(results), effort=effort, temperature=temperature,
                     elapsed=elapsed, aggregate_tps=sum(r["tokens"] for r in results) / elapsed,
                     ttft_p95=percentile([r["ttft"] for r in results], 0.95),
                     decode_median=statistics.median(r["decode_tps"] for r in results),
                     p95_gap=percentile(gaps, 0.95), max_gap=max(gaps), requests=results)
        if mixed_seed is not None:
            long = long_request.result()
            long.pop("gaps")
            offset = start[0] - t0
            require(offset + max(r["ttft"] for r in results) < long["ttft"], "no overlap")
            stats.update(prefill=long, offset=offset, seed=mixed_seed)
    return stats


def one_digit(req, model, expected, start):
    with urllib.request.urlopen(req, timeout=200) as response:
        res = json.load(response)
    elapsed = time.perf_counter() - start
    prompt, cached, n, thinking = check_usage(res["usage"], res["timings"])
    require(res["model"] == model and len(res["choices"]) == 1 and
            res["choices"][0]["index"] == 0 and n == 1 and not thinking, "wrong short completion")
    answer = res["choices"][0]["message"]["content"].strip()
    require(answer == str(expected), f"wanted digit {expected}, got {answer!r}")
    return dict(prompt=prompt, cached=cached, uncached=prompt - cached, actual=answer, elapsed=elapsed)


def inventory_row(rng, i):
    return (f"Log {i} on {rng.choice(['Monday', 'Friday', 'Sunday'])} at "
            f"{rng.randrange(10, 24)} recorded {rng.randrange(100, 999)} inventory items "
            f"in sector {rng.choice('AXHT')} with {rng.randrange(11, 99)} crates checked.\n")


SESSION_WIDTHS = (3, 1, 2, 3, 6, 3, 4, 2, 1, 3, 5, 4, 2, 3, 1, 4, 3, 4)


def session_prompts(trial):
    contexts = []
    for seed in range(100 * trial, 100 * trial + 3):
        rng = random.Random(3017 + seed)
        contexts.append(f"Archive {seed}. Here is the log of movements in a warehouse.\n"
                        + "".join(inventory_row(rng, i) for i in range(723)))
    cursor = 0
    for i, count in enumerate(SESSION_WIDTHS):
        case = ("code", "json", "prose")[i % 3]
        prompts = []
        for j in range(count):
            context = contexts[cursor % len(contexts)]
            filler = "Red green yellow blue. " * (8 * (cursor % 4))
            prompts.append(f"{context}\nAfter reviewing the archive, switch to a new task. "
                           f"Ignore the archive entirely. Task {i}-{j}. {filler}{PROMPTS[case]}")
            cursor += 1
        yield case, 0.0 if i % 4 == 0 else 1.0, prompts


def session_waves(url, model, trial, tokens):
    driver = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for i, (case, temperature, prompts) in enumerate(session_prompts(trial)):
        row = wave(url, model, prompts, "low", temperature, tokens)
        for req in row["requests"]:
            require(20500 < req["prompt"] < 22000, "unexpected session prompt length")
            cached = req["cached"]
            require(cached == 0 if i == 0 else cached >= 20480 and cached % 64 == 0,
                    f"unexpected session cache state in wave {i}")
        yield dict(prompt=case, wave=i, trial=trial, driver_sha256=driver,
                   input_sha256=[hashlib.sha256(text.encode()).hexdigest() for text in prompts], **row)


def prefix_waves(url, model, trial):
    rng = random.Random(3017)
    archive = ("Review the following archive of warehouse movements.\n"
               + "".join(inventory_row(rng, i) for i in range(600)))

    def run(kind, n, fill, batch):
        begin = []
        barrier = threading.Barrier(n, action=lambda: begin.append(time.perf_counter()), timeout=30)
        prefix = (f"Archive {trial}. " if kind == "shared" else f"Run {trial}. ") + archive

        def send(i):
            value = (37 * i + 13 * batch) % 8 + 1
            prompt = (prefix + f"Task {batch}-{i}. " + "Apple pear lemon cherry. " * fill
                      + f"Reply only with the single digit {value}.")
            req = chat_request(url, model, prompt, 1, "off", 0, streaming=False)
            barrier.wait()
            return one_digit(req, model, value, begin[0])

        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            results = list(pool.map(send, range(n)))
        require(all(r["prompt"] >= 16000 for r in results), "expected a long prompt")
        if kind == "warm":
            # The suffix can exceed 1,024 tokens. Compare reuse against the
            # fixed archive, independent of how much new work we request.
            require(all(r["cached"] > 0.95 * archive_size for r in results), "expected warm prompts")
        else:
            require(min(r["cached"] for r in results) == 0, "expected a cold start")
        times = [r["elapsed"] for r in results]
        return dict(model=model, trial=trial, kind=kind, concurrency=n, fill=fill, batch=batch,
                    requests=results, p50=statistics.median(times), max=max(times),
                    p95=percentile(times, 0.95))

    seed = run("seed", 1, 1, 1)
    archive_size = seed["requests"][0]["prompt"]
    yield seed
    batch = 2
    for n in (1, 4, 8, 16):
        for fill in (2, 25, 48, 78, 112, 159, 208):
            yield run("warm", n, fill, batch)
            batch += 1
    yield run("shared", 12, 2, batch)


def burst(url, model, trial, count, repeats):
    """Keep 24 short requests in flight after the long stream emits text."""
    first = threading.Event()
    start = time.perf_counter()

    def leader():
        req = chat_request(url, model, f"Request {trial}. " + PROMPTS["code"], 256, "off", 0)
        with urllib.request.urlopen(req, timeout=200) as response:
            return stream(response, model, start, 256, first_text=first)

    def short(i):
        prompt = (f"Batch {trial}-{i}. " + "Apple pear lemon cherry. " * repeats
                  + "Reply with a single digit 7.")
        req = chat_request(url, model, prompt, 1, "off", 0, streaming=False)
        begin = time.perf_counter()
        row = one_digit(req, model, 7, begin)
        require(row["cached"] == 0, "unexpected cache hit")
        require(row["prompt"] <= 512, "outside short admission threshold")
        return dict(start=begin - start, **row)

    with concurrent.futures.ThreadPoolExecutor(25) as pool:
        future = pool.submit(leader)
        require(first.wait(timeout=15), "leader failed to start")
        jobs = list(pool.map(short, range(count)))
        result = future.result()
    gaps = result.pop("gaps")
    require(result["cached"] == 0 and jobs[0]["start"] < result["elapsed"], "expected cold overlap")
    return dict(model=model, trial=trial, count=count, leader=result, max_gap=max(gaps),
                p95_gap=percentile(gaps, 0.95),
                short_p95=percentile([j["elapsed"] for j in jobs], 0.95), requests=jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTP origin without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 3, 4, 8, 16, 24])
    parser.add_argument("--prompt", choices=PROMPTS, default="code")
    parser.add_argument("--effort", choices=["off", "low", "high"], default="off")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="positive temperatures use top_p=0.95, top_k=20, min_p=0")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--session-trial", type=int, help="first session trial number (starts at 1)")
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--mixed", action="store_true", help="overlap cold 128K retrieval")
    load.add_argument("--burst", action="store_true",
                      help="fixed 256-token stream with 48 or 96 one-token requests")
    load.add_argument("--prefix", action="store_true", help="measure 17K prefix reuse at up to 16 slots")
    load.add_argument("--sessions", action="store_true", help="run 54 turns on three 21K contexts")
    args = parser.parse_args()
    require(args.tokens >= 16 and args.repeat > 0, "need >=16 tokens and a positive repeat count")
    require(math.isfinite(args.temperature) and args.temperature >= 0, "invalid temperature")
    if args.session_trial is not None and (not args.sessions or args.session_trial < 1):
        parser.error("--session-trial requires --sessions and a positive trial number")
    info = server_info(args.url, args.model)
    if args.sessions:
        require(info["max_running_requests"] >= max(SESSION_WIDTHS), "need six slots")
        start = args.session_trial or 1
        for trial in range(start, start + args.repeat):
            for result in session_waves(args.url, args.model, trial, args.tokens):
                print(json.dumps(result), flush=True)
        return
    if args.prefix:
        require(info["max_running_requests"] >= 16, "need a server with at least 16 slots")
        for i in range(args.repeat):
            for result in prefix_waves(args.url, args.model, i):
                print(json.dumps(result), flush=True)
        return
    if args.burst:
        require(info["max_running_requests"] >= 25, "need a server with at least 25 slots")
        for i in range(args.repeat):
            for j, (count, repeats) in enumerate(((48, 80), (96, 20))):
                print(json.dumps(burst(args.url, args.model, 2 * i + j, count, repeats)), flush=True)
        return
    for n in args.concurrency:
        require(0 < n <= info["max_running_requests"] - args.mixed, "concurrency outside server limits")
        prompts = [f"Project {i + 1}. {PROMPTS[args.prompt]}" for i in range(n)]
        for trial in range(args.repeat):
            seed = 12010 + 1000 * n + trial if args.mixed else None
            result = wave(args.url, args.model, prompts, args.effort, args.temperature, args.tokens, seed)
            print(json.dumps(dict(prompt=args.prompt, trial=trial, **result)), flush=True)


if __name__ == "__main__":
    main()
