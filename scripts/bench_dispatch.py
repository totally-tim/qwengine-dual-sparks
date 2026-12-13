#!/usr/bin/env python3
"""Measure short natural-stop edits on matched 20,480-token archive prefixes.

Only 'run' needs the public bench_tp2 module on PYTHONPATH. The other
commands read private receipts offline and emit aggregate results only.
"""
import argparse
import collections
import concurrent.futures
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time
import urllib.request

D = 20480
PAGE = 64
LIMIT = 96
TAILS = (384, 644, 933, 1745, 2140)
MIXED = ((384, 644, 933), (933, 1745, 2140))
OFFSETS = (0.25, 0.45, 0.65)
WORK = ("requests", "total_prompt_tokens", "reused_prompt_tokens", "computed_prefill_tokens",
        "committed_decode_tokens", "decode_steps", "mtp_rounds", "lookup_rounds",
        "mtp_drafted_tokens", "lookup_drafted_tokens", "mtp_accepted_tokens",
        "lookup_accepted_tokens", "preemptions", "scheduler_cancellations")
INFO = ("tp_size", "context_length", "max_running_requests", "chunked_prefill_size")
ASK = ('\nReturn only a JSON object with exactly three keys. '
       '"depot" is the numeric depot identifier from the archive header. '
       '"route" is the numeric route from the current dispatch. '
       '"loads" is an array of two [package, quantity] integer pairs in displayed order. '
       'Use integers, no markdown or extra text.')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(value):
    return type(value) is int and value >= 0


def seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(_):
    raise ValueError("nonfinite JSON value")


def parse(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid_constant)


def plan(trial):
    require(uint(trial) and trial >= 1, "positive trial required")
    waves = []
    for rev in range(10):
        waves.append([dict(root=k, rev=rev, tail=TAILS[(trial-1+k+rev//2) % 5], offset=0.0)
                      for k in range(3)])
    for index, tails in enumerate(MIXED):
        wave = [dict(root=3+index, rev=0, tail=384, offset=0.0)]
        wave.extend(dict(root=(j+index+trial-1) % 3, rev=10+index, tail=tail, offset=OFFSETS[j])
                    for j, tail in enumerate(tails))
        waves.append(wave)
    return waves


def expected(trial, spec):
    k, rev = spec["root"], spec["rev"]
    depot = 1000 + (5957*trial + 1291*k) % 9000
    route = 100 + (137*trial + 89*k + 137*rev) % 900
    first = 100 + (53*trial + 47*k) % 300
    second = 600 + (83*trial + 19*k) % 300
    loads = [[first, 10 + (17*trial + 11*k) % 40],
             [second, 50 + (11*trial + 7*k + 13*rev) % 50]]
    return dict(depot=depot, route=route, loads=loads)


@functools.lru_cache(maxsize=32)
def ledger(trial, k, secondary, n):
    rng = random.Random((trial*13 + k)*2 + secondary)
    return "".join(f"Log {i} on {rng.choice(['Monday', 'Friday', 'Sunday'])} at "
                   f"{rng.randrange(10, 24)} recorded {rng.randrange(100, 999)} inventory items "
                   f"in sector {rng.choice('AXHT')} with {rng.randrange(11, 99)} crates checked.\n"
                   for i in range(n))


def stem(trial, spec, rows, left):
    depot = expected(trial, spec)["depot"]
    return (f"Depot {depot}. Warehouse archive {trial}. Remember this depot identifier.\n"
            + ledger(trial, spec["root"], 0, rows) + " x"*left
            + "\nCurrent dispatch. Route ")


def render(trial, spec, pads):
    rows, left, right = pads
    values = expected(trial, spec)
    notes = ledger(trial, spec["root"], 1, (spec["tail"]-230)//34)
    return (stem(trial, spec, rows, left) + str(values["route"])
            + ".\nSupplementary inventory notes.\n" + notes + " z"*right
            + "\nShipment manifest.\n"
            + "".join(f"Package {i}, quantity {q}.\n" for i, q in values["loads"]) + ASK)


def chat(model, text):
    return dict(model=model, messages=[dict(role="user", content=text)],
                max_tokens=LIMIT, temperature=0.0, reasoning_effort="off", stream=True,
                return_progress=True, stream_options=dict(include_usage=True))


def shared(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def anchor(client, trial, spec):
    # Estimate rows per archive from this tokenizer. Put the first changed digit
    # a few tokens beyond a full page, leaving room for the wrapper on either side.
    sample = len(client.raw(stem(trial, spec, 760, 0)))
    rows = (D-96)*760//sample
    left = 0
    for _ in range(6):
        base = stem(trial, spec, rows, left)
        n = shared(client.raw(base + "130."), client.raw(base + "987."))
        if n == D+3:
            return rows, left
        left += D+3-n
        if left < 0:
            rows -= 1 + (-left)*760//sample
            left = 0
    raise ValueError("unable to align first route token")


def calibrate(client, trial):
    roots = {}
    pads = {}
    result = []
    for wave in plan(trial):
        items = []
        for spec in wave:
            k, suffix = spec["root"], spec["tail"]
            if k not in roots:
                roots[k] = anchor(client, trial, spec)
            target = D+suffix
            right = pads.get((k, suffix), 0)
            for _ in range(5):
                pad = [*roots[k], right]
                text = render(trial, spec, pad)
                observed = client.count(text)
                require(uint(observed) and observed, "bad chat token count")
                if observed == target:
                    break
                require((k, suffix) not in pads, "matched edit changed token count")
                right += target-observed
                require(0 <= right <= suffix, "invalid suffix pad")
            else:
                raise ValueError("unable to calibrate chat length")
            pads[k, suffix] = right
            ids = client.raw(text)
            require(isinstance(ids, list) and all(map(uint, ids)), "invalid raw tokens")
            items.append(dict(case=spec, pads=pad, input=sha(text), prompt=observed, raw=len(ids),
                              prefix=sha(encode(ids[:D])), head=ids[:8], page=ids[D:D+PAGE],
                              tokens_sha256=sha(encode(ids))))
        result.append(items)
    check_inputs(result, trial)
    return result


def check_inputs(inputs, trial):
    wanted = plan(trial)
    require(len(inputs) == len(wanted), "wrong wave count")
    seen, offsets, heads, root_info, last, fingerprints = {}, set(), {}, {}, {}, set()
    for items, wave in zip(inputs, wanted):
        require(len(items) == len(wave), "wrong request count")
        for item, spec in zip(items, wave):
            k, rev, suffix = (spec[x] for x in ("root", "rev", "tail"))
            require(encode(item["case"]) == encode(spec), "case order or arrival plan changed")
            pad = item["pads"]
            require(type(pad) is list and len(pad) == 3 and all(map(uint, pad))
                    and 200 <= pad[0] <= 1800 and pad[1] < 1024 and pad[2] <= suffix,
                    "invalid padding")
            text = render(trial, spec, pad)
            require(item["input"] == sha(text) and item["input"] not in fingerprints, "input changed")
            fingerprints.add(item["input"])
            require(uint(item["prompt"]) and item["prompt"] == D+suffix and uint(item["raw"]),
                    "wrong token target")
            overhead = item["prompt"]-item["raw"]
            offsets.add(overhead)
            require(0 < overhead < PAGE, "unexpected chat overhead")
            for key, size in (("head", 8), ("page", PAGE)):
                require(type(item[key]) is list and len(item[key]) == size and all(map(uint, item[key])),
                        "invalid raw prefix witness")
            for key in ("prefix", "tokens_sha256"):
                require(re.fullmatch(r"[a-f0-9]{64}", item[key]), "invalid digest")
            require(item["tokens_sha256"] not in fingerprints, "duplicate tokenization")
            fingerprints.add(item["tokens_sha256"])
            if k not in heads:
                for h in heads.values():
                    n = shared(h, item["head"])
                    require(n < 8 and n+overhead+1 < PAGE, "archives share a possible page")
                heads[k] = item["head"]
                root_info[k] = (pad[:2], item["prefix"])
                seen[k] = []
            require((pad[:2], item["prefix"]) == root_info[k] and item["head"] == heads[k],
                    "archive changed")
            for page in seen[k]:
                n = shared(page, item["page"])
                require(1 <= n and n+overhead+1 < PAGE, "ambiguous or wrong shared page")
            seen[k].append(item["page"])
            truth = expected(trial, spec)
            if rev % 2 and rev < 10:
                old_pad, old_text, old = last[k]
                patched = old_text.replace(f'Route {old["route"]}.', f'Route {truth["route"]}.')
                before, after = old["loads"][1], truth["loads"][1]
                updated = patched.replace(f"Package {before[0]}, quantity {before[1]}.",
                                          f"Package {after[0]}, quantity {after[1]}.")
                require(old_pad == pad and old_text != patched != updated and text == updated,
                        "expected exactly two field edits")
            last[k] = pad, text, truth
    require(len(offsets) == 1, "chat wrapper overhead changed")


def request(url, path, body):
    return urllib.request.Request(url + path, data=encode(body).encode(),
                                  headers={"Content-Type": "application/json"})


def read_reply(bench, response, model, clock):
    progress, visible, hidden = [], [], []
    progress_id = set()

    def frames():
        for line in response:
            if b'"prompt_progress"' in line and line.startswith(b"data: "):
                event = parse(line[6:])
                if "prompt_progress" in event:
                    choice, = event["choices"]
                    require(event["object"] == "chat.completion.chunk" and event["model"] == model
                            and event.get("usage") is None and not visible and not hidden
                            and choice["index"] == 0 and choice["delta"] == {}
                            and choice["finish_reason"] is None, "malformed prompt progress")
                    progress_id.add(event["id"])
                    progress.append(dict(event["prompt_progress"], at=clock()))
                    continue
            yield line

    def observe(thinking):
        (hidden if thinking else visible).append(clock())

    reply = bench.read_stream(frames(), model, observe)
    end = clock()
    require(progress_id == {reply["id"]}, "missing or foreign prompt progress")
    choice, = reply["choices"]
    message, t = choice["message"], reply["timings"]
    prompt, cached, tokens, thinking = bench.check_usage(reply["usage"], t)
    require(("draft_n" in t) == ("draft_n_accepted" in t), "incomplete draft timing")
    return dict(response_id=sha(reply["id"]), progress=progress, events=visible, end=end,
                answer=message["content"], calls=bool(message["tool_calls"]), finish=choice["finish_reason"],
                prompt=prompt, cached=cached, tokens=tokens, thinking=thinking, hidden_events=len(hidden),
                cache_n=t["cache_n"], prompt_n=t["prompt_n"], predicted_n=t["predicted_n"],
                drafted=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0))


class Live:
    def __init__(self, url, model):
        import bench_tp2
        self.bench, self.url, self.model = bench_tp2, url.rstrip("/"), model
        info = bench_tp2.server_info(self.url, model)
        self.meta = dict(source="http", model_sha256=sha(model),
                         client_sha256=sha(Path(bench_tp2.__file__).read_bytes()),
                         info={key: info[key] for key in INFO})

    def tokenize(self, body):
        with urllib.request.urlopen(request(self.url, "/tokenize", body), timeout=30) as f:
            return json.load(f)

    def raw(self, text):
        result = self.tokenize(dict(model=self.model, text=text))
        require(uint(result["count"]) and result["count"] == len(result["tokens"]) > 0,
                "bad raw count")
        return result["tokens"]

    def count(self, text):
        result = self.tokenize(chat(self.model, text))
        require(result["tokens"] == [], "expected chat mode")
        return result["count"]

    def counters(self):
        return self.bench.counters(self.url, WORK)

    def prepare(self, text):
        return request(self.url, "/v1/chat/completions", chat(self.model, text))

    def send(self, req, clock):
        with urllib.request.urlopen(req, timeout=120) as response:
            headers = clock()
            row = read_reply(self.bench, response, self.model, clock)
        return dict(row, headers=headers)


def run_wave(client, jobs):
    start = []
    barrier = threading.Barrier(len(jobs), action=lambda: start.append(time.perf_counter()), timeout=20)

    def clock():
        return time.perf_counter()-start[0]

    def submit(job):
        offset, req = job
        barrier.wait()
        while clock() < offset:
            time.sleep(max(0, offset-clock()))
        sent = clock()
        return dict(client.send(req, clock), sent=sent)

    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        return list(pool.map(submit, jobs))


def check_meta(meta):
    info = meta["info"]
    require(meta["source"] in ("http", "fixture") and set(info) == set(INFO)
            and all(map(uint, info.values())) and info["tp_size"] == 2
            and info["max_running_requests"] >= 4 and info["context_length"] >= D+max(TAILS)+LIMIT
            and info["chunked_prefill_size"] > 0, "wrong TP, capacity or server metadata")
    for key in ("model_sha256", "client_sha256"):
        require(re.fullmatch(r"[a-f0-9]{64}", meta[key]), "invalid metadata digest")


def drive(client, trial, emit, execute=run_wave):
    """Client owns calibration, receipt metadata, counters and streaming transport."""
    check_meta(client.meta)
    inputs = calibrate(client, trial)
    header = dict(driver_sha256=sha(Path(__file__).read_bytes()), trial=trial,
                  meta=client.meta, inputs=inputs)
    emit(header)
    for i, items in enumerate(inputs):
        jobs = [(item["case"]["offset"], client.prepare(render(trial, item["case"], item["pads"])))
                for item in items]
        before = client.counters()
        rows = execute(client, jobs)
        emit(dict(wave=i, before=before, rows=rows, after=client.counters()))


def check_row(row, item):
    spec = item["case"]
    counts = ("prompt", "cached", "tokens", "thinking", "hidden_events", "cache_n", "prompt_n",
              "predicted_n", "drafted", "accepted")
    require(all(uint(row[k]) for k in counts), "expected nonnegative integer counts")
    p, c, n = row["prompt"], row["cached"], row["tokens"]
    require(p == item["prompt"] and c == (D if spec["rev"] else 0), "unmatched work or cache hit")
    require((c, p-c, n) == (row["cache_n"], row["prompt_n"], row["predicted_n"]),
            "usage disagrees with timing counts")
    require(0 < n <= LIMIT and row["thinking"] <= n and row["accepted"] <= row["drafted"],
            "invalid generation counts")
    require(type(row["answer"]) is str and type(row["calls"]) is bool
            and row["finish"] in ("stop", "length", "tool_calls")
            and row["calls"] == (row["finish"] == "tool_calls")
            and (row["finish"] != "length" or n == LIMIT), "finish or channel mismatch")
    require(re.fullmatch(r"[0-9a-f]{64}", row["response_id"]), "invalid stream id")
    sent, headers, end = row["sent"], row["headers"], row["end"]
    require(all(map(seconds, [sent, headers, end])) and spec["offset"] <= sent < spec["offset"]+.075
            and sent < headers < end, "missed offer clock or invalid response time")
    prev, processed, ms = headers, c, 0
    progress = row["progress"]
    require(type(progress) is list and len(progress) >= 2 and progress[0]["processed"] == c
            and progress[0]["time_ms"] == 0 and progress[-1]["processed"] == p, "missing prefill boundaries")
    for event in progress:
        require(all(uint(event[x]) for x in ("total", "cache", "processed", "time_ms"))
                and (event["total"], event["cache"]) == (p, c)
                and seconds(event["at"]) and prev <= event["at"] <= end
                and processed <= event["processed"] <= p and ms <= event["time_ms"]
                and event["time_ms"] <= 1000*(event["at"]-sent)+2, "invalid prefill progress")
        prev, processed, ms = event["at"], event["processed"], event["time_ms"]
    require(type(row["events"]) is list and bool(row["answer"]) == bool(row["events"]),
            "visible answer and event count disagree")
    for event in row["events"]:
        require(seconds(event) and prev <= event <= end, "invalid answer event time")
        prev = event


def check_work(before, after, rows):
    for sample in (before, after):
        require(set(sample) == set(WORK) and all(map(uint, sample.values())), "invalid counter snapshot")
    w = {k: after[k]-before[k] for k in WORK}
    width = len(rows)
    require(min(w.values()) >= 0 and w["requests"] == width
            and w["preemptions"] == w["scheduler_cancellations"] == 0, "counter reset or interruption")
    require(w["total_prompt_tokens"] == sum(r["prompt"] for r in rows)
            and w["reused_prompt_tokens"] == sum(r["cached"] for r in rows)
            and w["computed_prefill_tokens"] == sum(r["prompt"]-r["cached"] for r in rows),
            "counter and wire prefill mismatch")
    rounds = drafts = accepted = 0
    for mode in ("mtp_", "lookup_"):
        v, a, n = (w[mode+part] for part in ("drafted_tokens", "accepted_tokens", "rounds"))
        require(a <= v and n <= v <= 15*n, "invalid speculative counters")
        rounds += n
        drafts += v
        accepted += a
    require(drafts == sum(r["drafted"] for r in rows) and accepted == sum(r["accepted"] for r in rows),
            "draft timings and counters disagree")
    # Counters count speculative commits before EOS trimming. Each step commits
    # one root and up to 15 accepted drafts. The first token came from prefill.
    commits, steps = w["committed_decode_tokens"], w["decode_steps"]
    entries = commits-accepted
    lower = upper = 0
    for r in rows:
        n, a = r["tokens"], r["accepted"]
        trim = min(15, a, LIMIT-n) if r["finish"] != "length" and n > 1 else 0
        lo = max(n-1-a, math.ceil(r["drafted"]/15), int(n > 1))
        hi = min(steps, n-1-a+trim)
        require(lo <= hi and (n > 1 or not r["drafted"]), "infeasible per-request decode work")
        lower += lo
        upper += hi
    require(max(lower, rounds, steps) <= entries <= upper, "invalid decode plan or stop trim")
    return w


def check_overlap(rows):
    if len(rows) == 3:
        require(max(r["headers"] for r in rows) < min(r["end"] for r in rows),
                "C3 requests did not overlap")
        return
    cold, *edits = rows
    progress = cold["progress"]
    require(progress[0]["at"] < min(r["sent"] for r in edits), "cold scan had not started")
    require(any(0 < e["processed"] < cold["prompt"] and e["at"] > max(r["headers"] for r in edits)
                for e in progress), "no incomplete cold chunk observed after final warm admission")


def mistakes(row, truth, previous):
    errors = []
    if row["finish"] != "stop":
        errors.append(row["finish"])
    if row["thinking"] or row["hidden_events"]:
        errors.append("reasoning")
    if not row["answer"].strip():
        return errors + ["empty"]
    try:
        answer = parse(row["answer"])
    except (ValueError, RecursionError):
        return errors + ["malformed"]
    if (type(answer) is not dict or set(answer) != {"depot", "route", "loads"}
            or any(type(answer[k]) is not int for k in ("depot", "route"))
            or type(answer["loads"]) is not list or len(answer["loads"]) != 2
            or not all(type(pair) is list and len(pair) == 2 and all(type(x) is int for x in pair)
                       for pair in answer["loads"])):
        return errors + ["schema"]
    if answer["depot"] != truth["depot"]:
        errors.append("wrong_depot")
    if answer["route"] != truth["route"]:
        stale = previous and answer["route"] == previous["route"]
        errors.append("prior_route" if stale else "wrong_route")
    loads = answer["loads"]
    if loads != truth["loads"]:
        if loads == truth["loads"][::-1]:
            errors.append("reversed")
        elif previous and loads == previous["loads"]:
            errors.append("prior_quantity")
        else:
            errors.append("wrong_loads")
    return errors


def verify(records):
    head, *waves = records
    check_meta(head["meta"])
    require(head["driver_sha256"] == sha(Path(__file__).read_bytes()), "driver digest changed")
    check_inputs(head["inputs"], head["trial"])
    require(len(waves) == len(head["inputs"]), "incomplete run")
    prior = {}
    seen = set()
    observed = []
    for i, (wave, items) in enumerate(zip(waves, head["inputs"])):
        try:
            rows = wave["rows"]
            require(uint(wave["wave"]) and wave["wave"] == i and len(rows) == len(items),
                    "wrong wave or stream count")
            require(not i or wave["before"] == waves[i-1]["after"], "unaccounted inter-wave work")
            for row, item in zip(rows, items):
                check_row(row, item)
                require(row["response_id"] not in seen, "duplicate response")
                seen.add(row["response_id"])
                spec = item["case"]
                root = spec["root"]
                truth = expected(head["trial"], spec)
                errors = mistakes(row, truth, prior.get(root))
                prior[root] = truth
                observed.append(dict(row, wave=i, case=spec, key=f"w{i:02d}r{root}", errors=errors))
            check_overlap(rows)
            check_work(wave["before"], wave["after"], rows)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"wave {i} failed validation ({error})") from error
    return observed


def p95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1] if xs else None


def ms(x):
    return round(1000*x, 3) if x is not None else None


def quality(rows):
    counts = collections.Counter(e for r in rows for e in r["errors"])
    return dict(correct=sum(not r["errors"] for r in rows), n=len(rows),
                natural_stop=sum(r["finish"] == "stop" for r in rows), errors=dict(counts))


def latency(rows):
    ttft = [r["events"][0]-r["sent"] for r in rows if r["events"]]
    gaps = [b-a for r in rows for a, b in zip(r["events"], r["events"][1:])]
    return dict(**quality(rows), started=len(ttft), ttft_p95_ms=ms(p95(ttft)),
                ttft_max_ms=ms(max(ttft, default=None)), gap_p95_ms=ms(p95(gaps)),
                gap_max_ms=ms(max(gaps, default=None)),
                done_p95_ms=ms(p95([r["end"]-r["sent"] for r in rows])))


def rates(rows):
    # Only for disjoint complete waves. Include startup, partial outputs and [DONE].
    elapsed = sum(max(r["end"] for r in rows if r["wave"] == i) for i in {r["wave"] for r in rows})
    tokens = sum(r["tokens"] for r in rows)
    good = sum(not r["errors"] for r in rows)
    return dict(**latency(rows), seconds=round(elapsed, 6), tokens=tokens,
                output_tps=round(tokens/elapsed, 3), correct_per_min=round(60*good/elapsed, 3))


def summary(records, rows):
    head = records[0]
    work = {k: records[-1]["after"][k]-records[1]["before"][k] for k in WORK}
    work["stop_trim"] = work["committed_decode_tokens"] - sum(r["tokens"]-1 for r in rows)
    warm = [r for r in rows if r["cached"]]
    edits = [r for r in rows if r["wave"] < 10 and r["wave"] % 2]
    cold = [r for r in rows if not r["cached"]]
    scans = {r["wave"]: r for r in cold if r["wave"] >= 10}
    overlap = []
    for r in warm:
        if r["wave"] in scans:
            scan = scans[r["wave"]]
            boundary = scan["progress"][-1]["at"]
            overlap.append(dict(case=r["key"], tail=r["case"]["tail"],
                                scan_ms=ms(boundary-scan["sent"]),
                                submitted_ms=ms(r["headers"]-scan["sent"]),
                                prefill_started_during_scan=r["progress"][0]["at"] < boundary,
                                visible_during_scan=bool(r["events"] and r["events"][0] < boundary),
                                done_during_scan=r["end"] < boundary,
                                ttft_ms=ms(r["events"][0]-r["sent"]) if r["events"] else None,
                                correct=not r["errors"]))
    return dict(source=head["meta"]["source"], trial=head["trial"], input_sha256=sha(encode(head["inputs"])),
                work=work, all=rates(rows), c3_warm=rates([r for r in rows if 0 < r["wave"] < 10]),
                mixed=rates([r for r in rows if r["wave"] >= 10]), cold=latency(cold), warm=latency(warm),
                second_edit=latency(edits), mixed_warm=latency([r for r in warm if r["wave"] >= 10]),
                by_warm_tail={str(t): latency([r for r in warm if r["case"]["tail"] == t]) for t in TAILS},
                overlap=overlap, failures={r["key"]: r["errors"] for r in rows if r["errors"]})


def compare(a, b):
    left, right = verify(a), verify(b)
    require(a[0]["trial"] == b[0]["trial"] and encode(a[0]["inputs"]) == encode(b[0]["inputs"]),
            "arms used different trials or tokenizations")
    ma, mb = a[0]["meta"], b[0]["meta"]
    require(all(ma[k] == mb[k] for k in ("source", "client_sha256", "info")), "client or capacity changed")
    require({r["response_id"] for r in left}.isdisjoint(r["response_id"] for r in right),
            "reused a stream across arms")
    results = dict(both_correct=0, baseline_only=[], candidate_only=[], both_wrong=[],
                   same_errors=[], identical_wrong_visible=[], identical_visible=0)
    for x, y in zip(left, right):
        matching = x["answer"] == y["answer"]
        results["identical_visible"] += matching
        key = x["key"]
        if x["errors"] and y["errors"]:
            results["both_wrong"].append(key)
            if x["errors"] == y["errors"]:
                results["same_errors"].append(key)
            if matching:
                results["identical_wrong_visible"].append(key)
        elif x["errors"] or y["errors"]:
            results["candidate_only" if x["errors"] else "baseline_only"].append(key)
        else:
            results["both_correct"] += 1
    base, candidate = summary(a, left), summary(b, right)
    return dict(same_model_label=ma["model_sha256"] == mb["model_sha256"], quality=results,
                baseline=base, candidate=candidate)


def load(path):
    with open(path, "rb") as f:
        return [parse(line) for line in f]


def capture(client, trial, path, execute=run_wave):
    def private(name, flags):
        return os.open(name, flags, 0o600)
    with open(path, "x", opener=private, encoding="utf-8") as f:
        def emit(record):
            f.write(encode(record) + "\n")
            f.flush()
        drive(client, trial, emit, execute)
    return load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--trial", type=int, required=True)
    run.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("check")
    check.add_argument("receipt", type=Path)
    pair = sub.add_parser("compare")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        result = compare(load(args.baseline), load(args.candidate))
    else:
        if args.action == "run":
            records = capture(Live(args.url, args.model), args.trial, args.out)
        else:
            records = load(args.receipt)
        result = summary(records, verify(records))
    print(encode(result))


if __name__ == "__main__":
    main()
