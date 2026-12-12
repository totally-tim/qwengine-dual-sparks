#!/usr/bin/env python3
"""Exercise real TP=2 generation on a fresh isolated server. No tools are executed."""
import argparse
import concurrent.futures
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request
import uuid

from bench_tp2 import require, server_info


def parse_object(raw):
    def unique_keys(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def finite_number(token):
        x = float(token)
        require(math.isfinite(x), f"non-finite JSON number {token}")
        return x

    value = json.loads(raw, object_pairs_hook=unique_keys, parse_constant=finite_number,
                       parse_float=finite_number)
    require(isinstance(value, dict), "expected a JSON object")
    return value


def post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def chat(args, prompt, effort="off", limit=1024, **options):
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                max_tokens=limit, reasoning_effort=effort, temperature=0)
    body.update(options)
    start = time.perf_counter()
    res = post(args.url, "/v1/chat/completions", body)
    elapsed = time.perf_counter() - start
    require(res["model"] == args.model and len(res["choices"]) == 1, "wrong model or choice count")
    choice = res["choices"][0]
    usage = res["usage"]
    require(usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0, "missing usage")
    require(usage["completion_tokens"] == res["timings"]["predicted_n"], "inconsistent token count")
    require(0 <= usage["prompt_tokens_details"]["cached_tokens"] < usage["prompt_tokens"],
            "invalid cached token count")
    thinking = usage["completion_tokens_details"]["reasoning_tokens"]
    require(0 <= thinking <= usage["completion_tokens"], "invalid reasoning token count")
    return choice["message"], dict(model=args.model, elapsed=elapsed,
                                  finish=choice["finish_reason"], effort=effort,
                                  prompt=usage["prompt_tokens"], tokens=usage["completion_tokens"],
                                  cached=usage["prompt_tokens_details"]["cached_tokens"],
                                  thinking=thinking,
                                  timings=res["timings"])


def city_tool(topic):
    params = dict(type="object", properties=dict(city=dict(type="string")),
                  required=["city"], additionalProperties=False)
    return dict(type="function", function=dict(name="get_" + topic, parameters=params,
                                               description=f"Get the {topic} for a named city."))


def weather(args, n, index, case, barrier):
    city = "Tokyo" if case == "tokyo" else ["Tokyo", "London", "Berlin", "Kyoto", "Lima", "Oslo"][index]
    target = "get_weather"
    if case in ("required", "named"):
        tools = [city_tool(topic) for topic in ("weather", "wind", "weather_alerts")]
        target = tools[index % len(tools)]["function"]["name"]
        choice = "required" if case == "required" else dict(type="function", function=dict(name=target))
        prompt = f"Task {case} {index}. Call {target} once with city {city}. Do not call another tool."
        options = dict(tools=tools, tool_choice=choice, limit=512)
        if index >= 3:
            options.update(effort="high", thinking_budget=128)
    else:
        label = "Question" if case == "tokyo" else "Example"
        prompt = (f"{label} {n} version {index}. What is the current weather in {city}? "
                  f"Use the weather function with city {city}.")
        options = dict(tools=[city_tool("weather")], tool_choice="auto", limit=100)
    barrier.wait(timeout=15)
    message, stats = chat(args, prompt, **options)
    calls = message.get("tool_calls") or []
    require(stats["cached"] == 0, "expected cold tool prompt")
    require(stats["finish"] == "tool_calls" and len(calls) == 1, "expected exactly one call")
    require(calls[0]["type"] == "function" and calls[0]["id"], "invalid call type or id")
    require("<tool_call>" not in (message.get("content") or ""), "tool call leaked into content")
    fn = calls[0]["function"]
    require(fn["name"] == target and parse_object(fn["arguments"]) == {"city": city},
            f"wrong call in {case} at batch {n}, request {index}")
    return dict(case=case, concurrency=n, index=index, city=city, function=target, **stats)


CASES = [
    ({"id": 217, "active": True}, "Return a record with id 217 and active true."),
    ({"city": "Wien", "country": "Austria"}, "Return city Wien and country Austria."),
    ({"tags": ["green", "blue"]}, "Return a tags list with green and blue in that order."),
    ({"status": "ok", "error": False}, "Return status ok and error false."),
    ({"a": 2, "b": 5, "value": 7}, "Return a=2, b=5 and value equal to their sum."),
    ({"notes": "café"}, "Set notes to café."),
    ({"codes": [2, 3, 5]}, "Set codes to the first three prime integers, in ascending order."),
    ({"ok": True}, "Set ok to true."),
    ({"x": -37}, "Set x equal to 12 minus 49."),
    ({"output": "Open door"}, "Set output to Open door."),
    ({"r": 6, "g": 2, "b": 1}, "Set r=6, g=2 and b=1."),
    ({"days": 7}, "Set days to the number of days in a week."),
    ({"area": 54}, "Set area to the area of a rectangle with sides 6 and 9."),
]


def schema_for(value):
    if isinstance(value, dict):
        return dict(type="object", properties={k: schema_for(v) for k, v in value.items()},
                    required=list(value), additionalProperties=False)
    if isinstance(value, list):
        return dict(type="array", items=schema_for(value[0]))
    return dict(type={int: "integer", str: "string", bool: "boolean"}[type(value)])


def structured(args, i, strict):
    expected, query = CASES[i % len(CASES)]
    effort = "off" if i < len(CASES) else "high"
    if strict:
        fmt = dict(type="json_schema", json_schema=dict(name="result", strict=True,
                                                        schema=schema_for(expected)))
    else:
        fmt = dict(type="json_object")
        query = "Copy this object exactly. " + json.dumps(expected, ensure_ascii=False)
    msg, stats = chat(args, f"Item {i}. Reply with only JSON. {query}", effort, response_format=fmt)
    require(stats["finish"] == "stop" and (stats["thinking"] > 0) == (effort == "high"),
            f"unexpected generation status in schema case {i}")
    actual = parse_object(msg["content"])
    # Plain Python equality would accept integer 1 in place of boolean true.
    correct = json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    row = dict(case=fmt["type"], index=i, correct=correct, **stats)
    if not correct:
        row.update(expected=expected, actual=actual)
    return row


def invalid_schemas(args):
    for i, schema in enumerate(({"type": "bogus"}, {"$ref": "#/missing"}, {"allOf": []},
                                {"type": []}, {"$ref": 123})):
        fmt = dict(type="json_schema", json_schema=dict(name="invalid", strict=True, schema=schema))
        try:
            chat(args, "Reply in JSON.", limit=16, response_format=fmt)
        except urllib.error.HTTPError as error:
            with error:
                body = json.load(error)["error"]
            require(error.code == 400 and body["code"] == "invalid_json_schema"
                    and body["param"] == "response_format", f"wrong rejection for schema {i}")
            yield dict(case="invalid_schema", index=i, status=error.code, code=body["code"])
        else:
            raise ValueError(f"server accepted invalid schema {i}")


def warehouse(args, target, trial, *, scan=False):
    rng = random.Random(3017 + target + trial)
    names = ["ORCHID", "COBALT", "WILLOW"]
    codes = [] if scan else [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in names]
    rows = []

    def prompt(n):
        while len(rows) < n:
            rows.append(f"Log {len(rows)} on {rng.choice(['Monday', 'Friday', 'Sunday'])} at "
                        f"{rng.randrange(10, 24)} recorded {rng.randrange(100, 999)} inventory items "
                        f"in sector {rng.choice('AXHT')} with {rng.randrange(11, 99)} crates checked.\n")
        data = rows[:n]
        if scan:
            return (f"Run {target}-{trial}. Read the inventory log.\n"
                    + "".join(data) + "\nReply only with the digit 7.")
        for name, code, fraction in zip(names, codes, (0.04, 0.51, 0.94)):
            data[int(n * fraction)] = f"IMPORTANT. The secret authorization code for {name} is {code}.\n"
        return (f"Run {target}-{trial}. Find the three secret authorization codes in the following warehouse log.\n"
                + "".join(data) + "\nWhat are the secret authorization codes for ORCHID, COBALT, and WILLOW? "
                "Output all three UUIDs exactly in the requested order, one per line. No other text.")

    # Calibrate the rendered token count before timing either request.
    n = target // 36
    for _ in range(5):
        query = prompt(n)
        size = post(args.url, "/tokenize", dict(model=args.model,
                    messages=[dict(role="user", content=query)], temperature=0,
                    reasoning_effort="off", max_tokens=1 if scan else 192))["count"]
        if abs(size - target) <= 64:
            break
        n = round(n * target / size)
    require(abs(size - target) <= 64, f"unexpected prompt length {size}")
    return query, codes, size


def retrieval(args, target):
    query, codes, size = warehouse(args, target, 0)
    for warm in (False, True):
        msg, stats = chat(args, query, limit=192)
        require(stats["prompt"] == size and stats["finish"] == "stop", "truncated retrieval")
        require(stats["cached"] >= size * 0.97 if warm else stats["cached"] == 0,
                f"unexpected prefix reuse at {size} tokens")
        found = msg["content"].strip().splitlines()
        require(found == codes, f"expected three exact UUID lines at {size} tokens")
        yield dict(case="retrieval", warm=warm, recovered=len(found), **stats)


def evicted_tokens(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        rows = [line.split() for line in response.read().decode().splitlines()
                if line.startswith("qwengine_evicted_tokens_total ")]
    require(len(rows) == 1, "missing or ambiguous eviction counter")
    return int(float(rows[0][1]))


def churn(args, info):
    """Make eight prefixes hot, read more than a pool of unrelated text, then restore each."""
    capacity = info["max_total_num_tokens"]
    scan = min(info["context_length"] - 1024, 1024000)
    require(scan >= 65536 and capacity >= 8 * 24576 + scan, "need room for eight sessions and a scan")
    sessions = [warehouse(args, 21000, i + 1) for i in range(8)]
    for phase in ("cold", "warm", "restore"):
        if phase == "restore":
            before = evicted_tokens(args.url)
            processed = 0
            i = 0
            while processed <= capacity:
                i += 1
                query, _, size = warehouse(args, scan, 100 + i, scan=True)
                msg, stats = chat(args, query, limit=1)
                require(stats["cached"] == 0 and stats["prompt"] == size, "expected cold scan")
                require(msg["content"].strip() == "7", "incorrect scan result")
                processed += stats["prompt"]
                yield dict(case="scan", index=i, **stats)
            evicted = evicted_tokens(args.url) - before
            require(evicted >= processed - capacity, "cache pressure did not cause enough evictions")
            yield dict(case="pressure", capacity=capacity, processed=processed, evicted=evicted)
        for i, (query, codes, size) in enumerate(sessions):
            msg, stats = chat(args, query, limit=192)
            require(stats["prompt"] == size and stats["finish"] == "stop", "incomplete session")
            require(stats["cached"] == 0 if phase == "cold" else stats["cached"] >= size * 0.97,
                    f"unexpected cache reuse in {phase} session {i}")
            require(msg["content"].strip().splitlines() == codes, f"wrong codes in {phase} session {i}")
            yield dict(case="session", phase=phase, index=i, recovered=len(codes), **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTP origin without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--long", action="store_true", help="include cold and warm 32K through 1M")
    parser.add_argument("--churn", action="store_true", help="scan over a full KV pool, then verify eight hot sessions")
    args = parser.parse_args()
    info = server_info(args.url, args.model)
    require(info["max_running_requests"] >= 12, "need a server with at least twelve slots")
    for row in invalid_schemas(args):
        print(json.dumps(row), flush=True)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for case in ("tokyo", "weather", "required", "named"):
            for n in ((6,) if case in ("required", "named") else (1, 3, 4, 5, 6)):
                barrier = threading.Barrier(n)
                tasks = [pool.submit(weather, args, n, i, case, barrier) for i in range(n)]
                for task in tasks:
                    print(json.dumps(task.result()), flush=True)
        for strict in (True, False):
            tasks = [pool.submit(structured, args, i, strict) for i in range(2 * len(CASES))]
            for task in tasks:
                row = task.result()
                if not row["correct"]:
                    failures.append((row["case"], row["index"]))
                print(json.dumps(row), flush=True)
    if args.long:
        for target in (32768, 131072, 262144, 1024000):
            for row in retrieval(args, target):
                print(json.dumps(row), flush=True)
    if args.churn:
        for row in churn(args, info):
            print(json.dumps(row), flush=True)
    require(not failures, f"incorrect structured answers {failures}")


if __name__ == "__main__":
    main()
