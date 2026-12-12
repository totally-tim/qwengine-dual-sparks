"""Offline corruption controls for the two-node serving checks."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_tp2 import stream
from check_tp2 import parse_object


def choice(text, finish=None):
    return dict(model="test", choices=[dict(index=0, finish_reason=finish, delta=dict(content=text))])


def read(events, done=True, needle=None):
    data = [b"data: " + json.dumps(row).encode() for row in events]
    if done:
        data.append(b"data: [DONE]")
    return stream(data, "test", time.perf_counter(), 16, needle)


class ServingChecks(unittest.TestCase):
    def setUp(self):
        usage = dict(prompt_tokens=132000, prompt_tokens_details=dict(cached_tokens=0),
                     completion_tokens=16, completion_tokens_details=dict(reasoning_tokens=0),
                     total_tokens=132016)
        summary = dict(model="test", choices=[], usage=usage,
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

    def test_require_complete_ordered_stream(self):
        x, y, end, summary = self.rows
        for rows in ([x, y, end], [x, end, y, summary], [x, y, end, end, summary],
                     [x, y, summary, end], [x, y, end, summary, summary]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read(rows)
        with self.assertRaises(ValueError):
            read(self.rows, done=False)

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

    def test_strict_objects(self):
        self.assertEqual(parse_object('{"city":"Tokyo"}'), {"city": "Tokyo"})
        for raw in ('[]', '{"a":1,"a":2}', '{"a":{"x":1,"x":1}}', '{"a":NaN}', '{"a":1e400}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_object(raw)


if __name__ == "__main__":
    unittest.main()
