"""Offline checks for the chat history benchmark."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_history as history


def reply(text, tokens, cached):
    return dict(model="test", choices=[dict(index=0, finish_reason="length",
                                             message=dict(role="assistant", content=text))],
                usage=dict(prompt_tokens=tokens, completion_tokens=1, total_tokens=tokens + 1,
                           prompt_tokens_details=dict(cached_tokens=cached),
                           completion_tokens_details=dict(reasoning_tokens=0)),
                timings=dict(cache_n=cached, prompt_n=tokens - cached, predicted_n=1))


class HistoryTest(unittest.TestCase):
    def test_histories(self):
        for case, n in history.CASES:
            a, target = history.prompt(1, case, n, 0, 0)
            b, other = history.prompt(1, case, n, 1, 0)
            self.assertEqual(a["messages"][:-1], b["messages"][:-1])
            self.assertNotEqual(target, other)
            if case == "calls":
                calls = a["messages"][1]["tool_calls"]
                self.assertEqual(len(calls), 8)
                self.assertEqual([x["id"] for x in calls],
                                 [x["tool_call_id"] for x in a["messages"][2:-1]])
            else:
                self.assertEqual(len(a["messages"]), n)

    def test_wrong_digit_is_counted_but_invalid_work_fails(self):
        result = reply(" 3", 99, 64)
        self.assertEqual(history.verify(result, "test", "3", 99), (64, " 3", False))
        for change in (dict(model="other"), dict(choices=[]),
                       dict(timings=dict(cache_n=0, prompt_n=99, predicted_n=1))):
            with self.assertRaises(ValueError):
                history.verify({**result, **change}, "test", "3", 99)
        with self.assertRaises(ValueError):
            history.verify(result, "test", "3", 100)
        with self.assertRaises(ValueError):
            history.verify(reply("", 99, 0), "test", "3", 99)

    def test_warmups_and_accounting(self):
        zero = dict.fromkeys(history.WORK, 0)
        work = dict(zero)

        def wave(url, path, model, trial, case, size, index, width):
            batch = []
            for slot in range(width):
                body, digit = history.prompt(trial, case, size, index, slot)
                n = size + 100
                if path == "/tokenize":
                    value = dict(tokens=[], count=n)
                else:
                    cached = 64 if index and size >= 45 else 0
                    value = reply(digit, n, cached)
                    work["requests"] += 1
                    work["total_prompt_tokens"] += n
                    work["reused_prompt_tokens"] += cached
                    work["computed_prefill_tokens"] += n - cached
                batch.append((0, body, digit, value))
            return batch, index or 1000

        with patch.object(history, "wave", wave), patch.object(history, "server_info"), \
                patch.object(history, "counters", side_effect=[zero, work, zero, zero]):
            result = history.run("unused", "test", 2)
            self.assertEqual(result["correct"], 50)
            self.assertEqual(result["work"]["reused_prompt_tokens"], 18 * 64)
            for case in result["cases"]:
                self.assertEqual(case["count_1_ms"], 7.5)
                self.assertEqual(case["count_4_ms"], 3.5)
                if case["case"] != "calls":
                    self.assertEqual(case["reply_ms"], 5)
            with self.assertRaisesRegex(ValueError, "unexpected server work"):
                history.run("unused", "test", 2)
