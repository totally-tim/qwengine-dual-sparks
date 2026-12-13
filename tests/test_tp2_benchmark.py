"""Offline corruption controls for the two-node serving checks."""

import base64
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import time
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_spec import prompts, verify
from bench_tp2 import counters, read_stream, session_prompts, session_waves, stream
from bench_vision import validate_overlap
from check_tp2 import color_grid, grid_prompt, parse_object, verify_bounds, verify_grid


def event(**fields):
    return dict(model="test", id="reply-1", object="chat.completion.chunk", **fields)


def choice(text, finish=None):
    return event(choices=[dict(index=0, finish_reason=finish,
                               delta={} if finish else dict(content=text))])


def frames(events, done=True):
    first = event(choices=[dict(index=0, finish_reason=None, delta=dict(role="assistant", content=""))])
    data = [b"data: " + json.dumps(row).encode() for row in [first, *events]]
    if done:
        data.append(b"data: [DONE]")
    return data


def read(events, done=True, needle=None):
    return stream(frames(events, done), "test", time.perf_counter(), 16, needle)


class ServingChecks(unittest.TestCase):
    def test_isolated_counters(self):
        def read(raw):
            with patch("bench_tp2.urllib.request.urlopen", return_value=BytesIO(raw)):
                return counters("http://server", ("requests",))
        self.assertEqual(read(b"# HELP\nqwengine_requests_total 2\n"), {"requests": 2})
        for raw in (b"", b"qwengine_requests_total 1\nqwengine_requests_total 2\n",
                    b"qwengine_requests_total 1.5\n", b"qwengine_requests_total -1\n",
                    b"qwengine_requests_total NaN\n", b"qwengine_requests_total 1 extra\n"):
            with self.assertRaises(ValueError):
                read(raw)

    def test_greedy_parity(self):
        def sample(spec):
            rows = []
            for prompt in prompts(1):
                req = dict(prompt=78, tokens=512, cached=0, thinking=0, sha256="d" * 64,
                           elapsed=3.0, timings={})
                stats = dict(requests=1, computed_prefill_tokens=78, committed_decode_tokens=511,
                             decode_steps=511, lookup_drafted_tokens=0, lookup_accepted_tokens=0,
                             mtp_drafted_tokens=0, mtp_accepted_tokens=0)
                if spec:
                    stats.update(decode_steps=180, mtp_drafted_tokens=920, mtp_accepted_tokens=331)
                    req["timings"] = dict(draft_n=920, draft_n_accepted=331)
                rows.append(dict(input_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                 request=req, work=stats))
            return rows

        ref, run = sample(False), sample(True)
        self.assertEqual(len(set(prompts(1) + prompts(2))), 24)
        verify(ref, 1)
        verify(run, 1, ref)
        with self.assertRaises(ValueError):
            verify(ref, 2)
        for actual, expected in ((ref, ref), (run, run), (ref[:-1], None), (run, []), (run, ref[::-1])):
            with self.assertRaises(ValueError):
                verify(actual, 1, expected)
        for key, value in (("sha256", "a" * 64), ("cached", 1), ("tokens", 511),
                           ("thinking", 1), ("timings", {"draft_n": 920})):
            bad = copy.deepcopy(run)
            bad[0]["request"][key] = value
            with self.assertRaises(ValueError):
                verify(bad, 1, ref)
        for key, value in (("requests", 2), ("decode_steps", 181), ("lookup_drafted_tokens", 1),
                           ("mtp_accepted_tokens", 330), ("committed_decode_tokens", 512)):
            bad = copy.deepcopy(run)
            bad[0]["work"][key] = value
            with self.assertRaises(ValueError):
                verify(bad, 1, ref)
        for key, value in (("mtp_drafted_tokens", 10), ("requests", True)):
            bad = copy.deepcopy(ref)
            bad[0]["work"][key] = value
            with self.assertRaises(ValueError):
                verify(run, 1, bad)


    def setUp(self):
        usage = dict(prompt_tokens=132000, prompt_tokens_details=dict(cached_tokens=0),
                     completion_tokens=16, completion_tokens_details=dict(reasoning_tokens=0),
                     total_tokens=132016)
        summary = event(choices=[], usage=usage,
                        timings=dict(predicted_n=16, prompt_n=132000, cache_n=0))
        self.rows = [choice("id"), choice("value"), choice("", "length"), summary]

    def test_text_and_retrieval(self):
        result = read(self.rows)
        self.assertEqual(result["tokens"], 16)
        self.assertEqual(result["sha256"], hashlib.sha256(b"idvalue").hexdigest())
        self.rows[2] = choice("", "stop")
        read(self.rows, needle="idvalue")
        with self.assertRaises(ValueError):
            read(self.rows, needle="wrong")

    def test_grid_pixels_and_answers(self):
        colors = ("yellow", "blue", "red", "green")
        raw = base64.b64decode(color_grid(256, colors).split(",", 1)[1], validate=True)
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        chunks = {}
        offset = 8
        while offset < len(raw):
            size, tag = struct.unpack_from(">I4s", raw, offset)
            end = offset + 8 + size
            chunks[tag] = raw[offset + 8:end]
            self.assertEqual(zlib.crc32(raw[offset + 4:end]), struct.unpack_from(">I", raw, end)[0])
            offset = end + 4
        self.assertEqual(struct.unpack_from(">II", chunks[b"IHDR"]), (256, 256))
        pixels = zlib.decompress(chunks[b"IDAT"])
        self.assertEqual(len(pixels), 256 * 769)
        for i, rgb in enumerate(((240, 220, 20), (20, 60, 230), (230, 20, 20), (20, 200, 20))):
            start = (i // 2 * 128) * 769 + 1 + (i % 2 * 128) * 3
            self.assertEqual(pixels[start:start + 3], bytes(rgb))

        answer = dict(top_left="yellow", top_right="blue", bottom_left="red", bottom_right="green")
        stats = dict(prompt=4172, cached=0, finish="stop", thinking=0)
        verify_grid(json.dumps(answer), stats, colors, 4096, False)
        verify_grid(json.dumps(answer), dict(stats, cached=4096), colors, 4096, True)
        for bad in (dict(answer, top_left="red"), {}, dict(answer, extra="blue")):
            with self.assertRaises(ValueError):
                verify_grid(json.dumps(bad), stats, colors, 4096, False)
        for bad in (dict(cached=128), dict(prompt=2047), dict(finish="length"), dict(thinking=2)):
            with self.assertRaises(ValueError):
                verify_grid(json.dumps(answer), dict(stats, **bad), colors, 4096, False)
        for cached in (0, 128, 4095, 4097, 4224):
            with self.assertRaises(ValueError):
                verify_grid(json.dumps(answer), dict(stats, cached=cached), colors, 4096, True)

    def test_vision_overlap(self):
        prompt, _, tokens = grid_prompt(2048, ["blue", "red", "green", "yellow"],
                                        prefix="Panel 1. ", previous=1472)
        self.assertEqual(tokens, 4096 + 46 ** 2)
        self.assertTrue(prompt[0]["text"].startswith("Panel 1. Identify"))
        self.assertEqual([x["type"] for x in prompt], ["text", "image_url", "image_url"])
        text = {"ttft": .05, "first_answer": .05, "cached": 0, "thinking": 0,
                "elapsed": 2.06, "gaps": [.01] * 200}
        image = {"cached": 0, "elapsed": 3.0}
        validate_overlap("text", 2048, 0, text, .231, image)
        validate_overlap("image", 2048, .271, text, 0, image)
        validate_overlap("image", 4096, .651, text, 0, image)
        for bad in ({"gaps": []}, {"gaps": [1.0] * 200}, {"first_answer": None},
                    {"cached": 64}, {"thinking": 2}, {"elapsed": float("nan")}):
            with self.assertRaises(ValueError):
                validate_overlap("image", 2048, .271, dict(text, **bad), 0, image)
        for bad in ({"cached": 64}, {"elapsed": .25}):
            with self.assertRaises(ValueError):
                validate_overlap("image", 2048, .271, text, 0, dict(image, **bad))
        for offset in (-.05, .01, .65, 2.5):
            with self.assertRaises(ValueError):
                validate_overlap("text", 2048, 0, text, offset, image)

    def test_lookup_copy(self):
        from bench_lookup import cases, verify_case
        rows = list(cases(1))
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(set(prompt for _, _, prompt, _ in rows)), 8)
        self.assertNotEqual(rows, list(cases(2)))
        self.assertEqual([x[0] for x in rows], ["sql", "one", "many", "csv"] * 2)
        for kind, _, prompt, target in rows:
            text = prompt.split("<source>\n")[1].removesuffix("\n</source>")
            self.assertEqual(text == target, kind in ("sql", "csv"))
            self.assertEqual(target.count("primary_"), {"one": 1, "many": 4}.get(kind, 0))

        work = dict(requests=1, total_prompt_tokens=720, reused_prompt_tokens=0,
                    computed_prefill_tokens=720, committed_decode_tokens=480, decode_steps=65,
                    mtp_rounds=5, lookup_rounds=60, mtp_drafted_tokens=30, lookup_drafted_tokens=482,
                    mtp_accepted_tokens=25, lookup_accepted_tokens=390,
                    preemptions=0, scheduler_cancellations=0)
        usage = dict(prompt_tokens=720, completion_tokens=481, total_tokens=1201,
                     prompt_tokens_details=dict(cached_tokens=0),
                     completion_tokens_details=dict(reasoning_tokens=0))
        timings = dict(cache_n=0, predicted_n=481, prompt_n=720, draft_n=512, draft_n_accepted=415)
        item = dict(content=rows[0][-1])
        answer = dict(model="test", choices=[dict(message=item, finish_reason="stop")],
                      usage=usage, timings=timings)
        self.assertEqual(verify_case(answer, "test", item["content"], work), 481)
        for key in work:
            for bad in (dict(work, **{key: work[key] + 1}),
                        {k: v for k, v in work.items() if k != key}):
                with self.assertRaises((ValueError, KeyError)):
                    verify_case(answer, "test", item["content"], bad)
        for k, v in (("model", "other"), ("choices", []),
                     ("choices", [dict(message=item, finish_reason="length")]),
                     ("choices", [dict(message=dict(content=item["content"] + "\n"), finish_reason="stop")])):
            with self.assertRaises(ValueError):
                verify_case(dict(answer, **{k: v}), "test", item["content"], work)

    def test_session_cache(self):
        waves = list(session_prompts(1))
        turns = [prompt for _, _, prompts in waves for prompt in prompts]
        self.assertEqual(len(waves), 18)
        self.assertEqual(len(set(turns)), 54)
        self.assertEqual(len({t.split("\nAfter reviewing")[0] for t in turns}), 3)
        self.assertNotEqual(waves[0][2], next(session_prompts(2))[2])

        def replay(first, later, prompt=21020):
            def send(url, model, prompts, effort, temperature, limit):
                cached = first if prompts == waves[0][2] else later
                return dict(requests=[dict(prompt=prompt, cached=cached) for _ in prompts])

            with patch("bench_tp2.wave", send):
                return list(session_waves("test", "test", 1, 672))

        self.assertEqual(len(replay(0, 20480)), 18)
        for inputs in ((64, 20480), (0, 0), (0, 20481), (0, 20480, 32000)):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                replay(*inputs)

    def test_paired_sessions(self):
        def generate(speed):
            def send(url, model, prompts, effort, temperature, limit):
                n = len(prompts)
                cached = 0 if not sent else 20480
                sent.append(n)
                timing = dict(predicted_n=limit, prompt_n=21024 - cached, cache_n=cached)
                r = dict(tokens=limit, thinking=limit // 2, timings=timing, ttft=1 / speed,
                         elapsed=5 / speed, first_answer=None, max_gap=0.1 / speed,
                         prompt=21024, cached=cached, decode_tps=(limit - 1) * speed / 3,
                         sha256="d" * 64)
                return dict(concurrency=n, effort=effort, temperature=temperature, model=model,
                            elapsed=r["elapsed"], aggregate_tps=n * limit / r["elapsed"],
                            ttft_p95=r["ttft"], max_gap=r["max_gap"], p95_gap=r["max_gap"],
                            decode_median=r["decode_tps"], requests=[dict(r) for _ in prompts])

            sent = []
            with patch("bench_tp2.wave", send):
                return list(session_waves("test", "test", 1, 672))

        left = generate(1)
        right = generate(2)
        self.assertEqual(len(left[0]["input_sha256"]), 3)
        self.assertEqual(len(left[0]["driver_sha256"]), 64)
        self.assertEqual(left[0]["driver_sha256"], right[0]["driver_sha256"])
        from compare_sessions import compare
        summary = compare(left, right, 672, 1)
        self.assertEqual(summary["all"]["median_gain_pct"], 100)
        self.assertEqual(summary["all"]["wins"], 1)
        self.assertEqual(summary["warm"]["baseline"]["requests"], 51)
        self.assertIsNone(summary["all"]["candidate"]["answer_start_p95_s"])
        self.assertEqual(summary["all"]["candidate"]["answer_starts"], 0)

        shifted = copy.deepcopy(right)
        q = shifted[1]["requests"][0]
        q["cached"] += 64
        q["timings"].update(cache_n=q["cached"], prompt_n=q["prompt"] - q["cached"])
        with self.assertRaisesRegex(ValueError, "cache"):
            compare(left, shifted, 672, 1)

        bad_cases = (("elapsed", 1), ("aggregate_tps", 0), ("ttft_p95", 99),
                     ("model", ""), ("input_sha256", ["b" * 64] * 3),
                     ("driver_sha256", "a" * 64), ("trial", 0), ("wave", 1),
                     ("concurrency", True), ("max_gap", float("inf")), ("p95_gap", -1))
        for key, value in bad_cases:
            bad = [dict(right[0], **{key: value}), *right[1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(left, bad, 672, 1)
        for key, value in (("ttft", -1), ("tokens", 16), ("thinking", -1), ("first_answer", 3),
                           ("sha256", "." * 64), ("prompt", 22001), ("cached", 1),
                           ("decode_tps", 1), ("max_gap", 5), ("timings", None)):
            broken = copy.deepcopy(right)
            broken[1]["requests"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(left, broken, 672, 1)
        for missing in (right[1:], right + [right[0]], right[::-1]):
            with self.assertRaises(ValueError):
                compare(left, missing, 672, 1)
        with self.assertRaises(ValueError):
            compare(left, right, 672, 2)
        with self.assertRaises(ValueError):
            compare(left, right, 512, 1)

    def test_paired_sign_test_counts_restarts_and_drops_ties(self):
        from compare_sessions import sign_test
        self.assertEqual(sign_test([0, 0, 0]), 1)
        self.assertEqual(sign_test([2, 1, -3, -4]), 1)
        self.assertEqual(sign_test([.1] * 8 + [0]), 2 / 256)
        self.assertEqual(sign_test([-2] * 7 + [300, 0]), 18 / 256)

    def test_require_complete_ordered_stream(self):
        x, y, end, summary = self.rows
        for rows in ([x, y, end], [x, end, y, summary], [x, y, end, end, summary],
                     [x, y, summary, end], [x, y, end, summary, summary]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read(rows)
        with self.assertRaises(ValueError):
            read(self.rows, done=False)

    def test_require_one_reply(self):
        x, y, end, summary = self.rows
        reasoning = choice("")
        reasoning["choices"][0]["delta"] = dict(reasoning_content="why")
        for bad in (dict(y, id="reply-2"), dict(y, object="chat.completion"), reasoning,
                    {"error": {"code": "incomplete_tool_call"}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read([x, bad, end, summary])
        for data in (frames(self.rows)[1:], frames([])[:1] + frames(self.rows)):
            with self.assertRaises(ValueError):
                stream(data, "test", time.perf_counter(), 16)

    def test_streamed_tool_calls(self):
        def chunk(**delta):
            return event(choices=[dict(index=0, finish_reason=None, delta=delta)])

        calls = [dict(index=i, id=f"call-{i}", type="function",
                      function=dict(name="weather", arguments=json.dumps(dict(city=city))))
                 for i, city in enumerate(("Tokyo", "Oslo"))]
        group = chunk(tool_calls=calls)
        end = choice("", "tool_calls")
        summary = self.rows[-1]
        rows = [chunk(reasoning_content="a"), chunk(reasoning_content="b"), group, end, summary]
        reply = read_stream(frames(rows), "test")
        message = reply["choices"][0]["message"]
        self.assertEqual(message["tool_calls"], calls)
        self.assertEqual(message["reasoning_content"], "ab")
        self.assertEqual(message["content"], "")
        for bad in ([group, self.rows[0], end], [group, group, end], [group, choice("", "stop")],
                    [chunk(tool_calls=[]), end], [end], [chunk(tool_calls=calls[::-1]), end],
                    [chunk(tool_calls=[dict(calls[0], id=42)]), end],
                    [chunk(tool_calls=[dict(calls[0], index=False)]), end],
                    [chunk(tool_calls=[calls[0], dict(calls[1], id="call-0")]), end]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_stream(frames([*bad, summary]), "test")

    def test_reject_inconsistent_work(self):
        changes = [
            (0, (), "model", "other"),
            (1, ("choices", 0), "index", 1),
            (2, ("choices", 0), "finish_reason", "stop"),
            (3, ("usage",), "total_tokens", 132000),
            (3, ("usage", "prompt_tokens_details"), "cached_tokens", 1),
            (3, ("usage", "completion_tokens_details"), "reasoning_tokens", 17),
            (3, ("usage",), "completion_tokens", 16.0),
            (3, ("timings",), "predicted_n", 17),
            (3, ("timings",), "prompt_n", 0),
            (3, ("timings",), "cache_n", 1),
        ]
        for i, path, key, value in changes:
            rows = copy.deepcopy(self.rows)
            obj = rows[i]
            for part in path:
                obj = obj[part]
            obj[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                read(rows)

    def test_bounds(self):
        value = '{"id":9007199254740993,"ratio":0.12340000000000000001,"label":"café"}'
        verify_bounds(value)
        verify_bounds(value.replace("0.12340000000000000001", "12344e-5"))
        for bad in ("0.1234", "0.1235", "0.12350000000000000001", "true", '"0.12345"', "null"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_bounds(value.replace("0.12340000000000000001", bad))
        for bad in (value.replace("993", "992"), value.replace("993", "993.0"),
                    value.replace("café", "cafe"), value.replace(',"label":"café"', ''),
                    value.replace("}", ',"ok":true}')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_bounds(bad)

    def test_strict_objects(self):
        self.assertEqual(parse_object('{"city":"Tokyo"}'), {"city": "Tokyo"})
        for raw in ('[]', '{"a":1,"a":2}', '{"a":{"x":1,"x":1}}', '{"a":NaN}', '{"a":1e400}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_object(raw)


if __name__ == "__main__":
    unittest.main()
