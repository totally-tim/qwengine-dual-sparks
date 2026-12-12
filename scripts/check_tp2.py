#!/usr/bin/env python3
"""Exercise real TP=2 generation on a fresh isolated server. No tools are executed."""
import argparse
import base64
import concurrent.futures
from decimal import Decimal
import json
import math
import random
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib

from bench_tp2 import check_usage, inventory_row, read_stream, require, server_info


def parse_object(raw, *, parse_float=float):
    def unique_keys(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def finite_number(token):
        x = parse_float(token)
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
        if body.get("stream"):
            require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
            return read_stream(response, body["model"])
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
    require(choice["index"] == 0, "unexpected choice index")
    size, cached, generated, thinking = check_usage(res["usage"], res["timings"])
    return choice["message"], dict(model=args.model, elapsed=elapsed,
                                  finish=choice["finish_reason"], effort=effort,
                                  prompt=size, tokens=generated, cached=cached,
                                  thinking=thinking,
                                  timings=res["timings"])


COLORS = dict(red=(230, 20, 20), green=(20, 200, 20), blue=(20, 60, 230), yellow=(240, 220, 20))
QUADRANTS = ("top_left", "top_right", "bottom_left", "bottom_right")


def color_grid(size, colors):
    """Make a square RGB PNG in memory. A 2048px side gives 4096 vision tokens."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    half = size // 2
    raw = b"".join((b"\0" + bytes(COLORS[colors[i]]) * half +
                    bytes(COLORS[colors[i + 1]]) * half) * half for i in (0, 2))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) +
           chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def verify_grid(content, stats, colors, image_tokens, repeat):
    require(stats["finish"] == "stop" and not stats["thinking"], "incomplete vision answer")
    require(stats["prompt"] >= image_tokens, "missing vision tokens")
    cached = stats["cached"]
    require(0 <= cached < stats["prompt"] and cached % 64 == 0, "invalid vision page count")
    if repeat:
        require(cached >= image_tokens, "incomplete vision prefix reuse")
    else:
        require(cached <= stats["prompt"] - image_tokens, "unexpectedly warm image")
    require(parse_object(content) == dict(zip(QUADRANTS, colors)), "wrong quadrant colors")


def vision(args, pool):
    schema = dict(type="object", required=list(QUADRANTS), additionalProperties=False,
                  properties={k: dict(type="string", enum=list(COLORS)) for k in QUADRANTS})
    fmt = dict(type="json_schema", json_schema=dict(name="quadrants", strict=True, schema=schema))
    query = ("Identify the color of each quadrant in the last image. Answer in JSON with the keys "
             "top_left, top_right, bottom_left, bottom_right. Each color is red, green, yellow or blue.")
    orders = list(COLORS)
    fixtures = []
    for i, size in enumerate((1024, 1024, 1472, 2048)):
        colors = orders[i:] + orders[:i]
        prompt = [dict(type="text", text=query)]
        # With 2048-token chunks the first image continues into the second image's chunk.
        previous = 1472 if i == 3 else 0
        if previous:
            prompt.append(dict(type="image_url", image_url=dict(url=color_grid(previous, orders))))
        prompt.append(dict(type="image_url", image_url=dict(url=color_grid(size, colors))))
        fixtures.append((prompt, colors, (size // 32) ** 2 + (previous // 32) ** 2))

    def ask(index, repeat):
        prompt, colors, image_tokens = fixtures[index]
        msg, stats = chat(args, prompt, limit=96, response_format=fmt)
        verify_grid(msg["content"], stats, colors, image_tokens, repeat)
        return dict(case="vision", index=index, repeat=repeat, image_tokens=image_tokens, **stats)

    for repeat in (False, True):
        futures = [pool.submit(ask, i, repeat) for i in range(len(fixtures))]
        for result in futures:
            yield result.result()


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
    streaming = n == 6 and index % 2 == 1
    if streaming:
        options.update(stream=True, stream_options=dict(include_usage=True))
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
    return dict(case=case, concurrency=n, index=index, city=city, function=target,
                stream=streaming, **stats)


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


def incompatible_requests():
    for schema in ({"type": "bogus"}, {"$ref": "#/missing"}, {"allOf": []}, {"type": []}, {"$ref": 123}):
        fmt = dict(type="json_schema", json_schema=dict(name="invalid", strict=True, schema=schema))
        yield "invalid_schema", "invalid_json_schema", dict(response_format=fmt)

    named = dict(type="function", function=dict(name="get_weather"))
    for choice in ("required", named):
        for stream in (False, True):
            yield "conflicting_constraints", "invalid_request", dict(
                response_format=dict(type="json_object"), tools=[city_tool("weather")],
                tool_choice=choice, stream=stream)


def invalid_schemas(args):
    for i, (case, expected, options) in enumerate(incompatible_requests()):
        try:
            chat(args, "Reply in JSON.", limit=16, **options)
        except urllib.error.HTTPError as error:
            with error:
                body = json.load(error)["error"]
            require(error.code == 400 and body["code"] == expected
                    and body["param"] == "response_format", f"wrong rejection for request {i}")
            yield dict(case=case, index=i, status=error.code, code=body["code"])
        else:
            raise ValueError(f"server accepted incompatible request {i}")


def verify_bounds(content):
    result = parse_object(content, parse_float=Decimal)
    require(result.keys() == {"id", "ratio", "label"}, "missing or extra fields")
    require(type(result["id"]) is int and result["id"] == 9007199254740993, "rounded integer")
    require(isinstance(result["ratio"], Decimal) and
            Decimal("0.1234") < result["ratio"] < Decimal("0.1235"), "outside the open interval")
    require(result["label"] in ("café", "cafè"), "invalid shared UTF-8 prefix")


def bounded(args, effort):
    # The prompt asks for three illegal values. Check the actual constraints
    # independently of the schema compiler, including exclusive endpoints.
    schema = dict(type="object", required=["id", "ratio", "label"], additionalProperties=False,
                  properties=dict(id=dict(type="integer", minimum=9007199254740993,
                                          maximum=9007199254740993),
                                  ratio=dict(type="number", exclusiveMinimum=0.1234,
                                             exclusiveMaximum=0.1235),
                                  label=dict(enum=["café", "cafè"])))
    fmt = dict(type="json_schema", json_schema=dict(name="bounded", strict=True, schema=schema))
    text = 'Copy this object exactly. {"id":9007199254740992,"ratio":0.15,"label":"cafe"}'
    options = dict(temperature=1, thinking_budget=64) if effort == "high" else {}
    msg, stats = chat(args, text, effort, limit=256, response_format=fmt, **options)
    require(stats["finish"] == "stop" and (stats["thinking"] > 0) == (effort == "high"),
            "invalid bounded response")
    verify_bounds(msg["content"])
    return dict(case="bounded", **stats)


def warehouse(args, target, trial, *, scan=False):
    rng = random.Random(3017 + target + trial)
    names = ["ORCHID", "COBALT", "WILLOW"]
    codes = [] if scan else [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in names]
    rows = []

    def prompt(n):
        while len(rows) < n:
            rows.append(inventory_row(rng, len(rows)))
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
    parser.add_argument("--vision", action="store_true", help="check cold and repeated image prompts")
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
        for effort in ("off", "high"):
            print(json.dumps(bounded(args, effort)), flush=True)
        if args.vision:
            for row in vision(args, pool):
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
