"""Offline controls for the dispatch benchmark and its public streaming client."""
import copy
import functools
import io
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zlib

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import bench_dispatch as b
import bench_tp2

LEX = re.compile(r"[A-Za-z]+|[0-9]{1,3}|[^A-Za-z0-9\s]|\n")


@functools.lru_cache(maxsize=4096)
def symbol(x):
    return zlib.crc32(x.encode())


def answer(text):
    # Derive the target independently from the user's text, never from expected().
    depot = int(re.match(r"Depot (\d+)\.", text)[1])
    route = int(re.search(r"Current dispatch\. Route (\d+)\.", text)[1])
    loads = [[int(a), int(q)] for a, q in re.findall(r"Package (\d+), quantity (\d+)\.", text)]
    assert len(loads) == 2
    return json.dumps(dict(route=route, loads=loads, depot=depot))


class Fixture:
    def __init__(self, label, speed=1):
        self.label = label
        self.meta = dict(source="fixture", model_sha256=b.sha(label), client_sha256=b.sha("test"),
                         info=dict(tp_size=2, context_length=32768, max_running_requests=6,
                                   chunked_prefill_size=2048))
        self.counts = dict.fromkeys(b.WORK, 0)
        self.roots = set()
        self.speed = speed

    def raw(self, text):
        return list(map(symbol, LEX.findall(text)))

    def count(self, text):
        return len(LEX.findall(text))+23

    def counters(self):
        return self.counts.copy()

    def prepare(self, text):
        return text

    def play(self, jobs):
        rows = []
        for j, (offset, text) in enumerate(jobs):
            depot = text.split(".")[0]
            p, c, n = self.count(text), b.D if depot in self.roots else 0, 30
            self.roots.add(depot)
            sent = offset+.001
            start = sent+.020
            done = start + (2.1 if not c else .13)*self.speed
            progress = [dict(total=p, cache=c, processed=c, at=start, time_ms=0)]
            if not c:
                progress.append(dict(total=p, cache=c, processed=10240, at=start+.9, time_ms=899))
            progress.append(dict(total=p, cache=c, processed=p, at=done, time_ms=int(1000*(done-start))))
            rows.append(dict(response_id=b.sha(self.label+text), sent=sent, headers=sent+.01,
                             events=[done+.002, done+.020, done+.04], end=done+.13,
                             progress=progress, answer=answer(text), prompt=p, cached=c, tokens=n,
                             thinking=0, hidden_events=0, calls=False, finish="stop",
                             prompt_n=p-c, cache_n=c, predicted_n=n, drafted=28, accepted=20))
            self.counts["requests"] += 1
            self.counts["total_prompt_tokens"] += p
            self.counts["reused_prompt_tokens"] += c
            self.counts["computed_prefill_tokens"] += p-c
            self.counts["committed_decode_tokens"] += n-1+int(j == 0)
            for key, amount in (("rounds", 7), ("drafted_tokens", 28), ("accepted_tokens", 20)):
                self.counts["mtp_"+key] += amount
        self.counts["decode_steps"] += 13
        return rows


def sample(label, trial=1):
    records = []
    b.drive(Fixture(label), trial, records.append, execute=Fixture.play)
    return records


def sse(model="fake", broken=False):
    usage = dict(prompt_tokens=21000, prompt_tokens_details=dict(cached_tokens=20480),
                 completion_tokens=30, completion_tokens_details=dict(reasoning_tokens=0),
                 total_tokens=21030)
    timing = dict(cache_n=20480, prompt_n=520, predicted_n=30, draft_n=31, draft_n_accepted=19)

    def chunk(delta, finish=None, **extra):
        event = dict(id="fixture-id", model=model, object="chat.completion.chunk",
                     choices=[dict(index=0, delta=delta, finish_reason=finish)], usage=None)
        return ("data: " + json.dumps(dict(event, **extra)) + "\n\n").encode()

    data = chunk(dict(role="assistant", content=""))
    for n in (20480, 20480, 21000):
        data += chunk({}, id="mixed-id" if broken and n == 21000 else "fixture-id",
                      prompt_progress=dict(total=21000, cache=20480, processed=n, time_ms=0))
    data += chunk(dict(content="{}"))
    data += chunk({}, finish="stop")
    data += chunk({}, choices=[], usage=usage, timings=timing)
    return data+b"data: [DONE]\n\n"


class DispatchChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = sample("A")
        # Timings and IDs change between arms, prompts stay fixed.
        cls.z = copy.deepcopy(cls.a)
        cls.z[0]["meta"]["model_sha256"] = b.sha("B")
        for wave in cls.z[1:]:
            for r in wave["rows"]:
                r["response_id"] = b.sha("B"+r["response_id"])
                r["end"] -= .05

    def test_quality_and_shape(self):
        result = b.compare(self.a, self.z)
        self.assertEqual(result["quality"]["both_correct"], 38)
        self.assertEqual(result["quality"]["identical_visible"], 38)
        base = result["baseline"]
        self.assertEqual((base["work"]["total_prompt_tokens"], base["work"]["computed_prefill_tokens"],
                          base["work"]["reused_prompt_tokens"]), (820863, 145023, 675840))
        self.assertEqual(base["work"]["stop_trim"], 12)
        self.assertEqual(base["cold"]["n"], 5)
        self.assertEqual(base["warm"]["n"], 33)
        self.assertEqual(base["second_edit"]["n"], 15)
        self.assertEqual(len(base["overlap"]), 6)
        self.assertGreater(result["candidate"]["all"]["correct_per_min"], base["all"]["correct_per_min"])
        self.assertNotIn("answer", b.encode(result))
        self.assertNotIn("Depot ", b.encode(result))
        self.assertEqual(b.p95(list(range(20))), 18)
        self.assertEqual(b.p95(list(range(6))), 5)

    def test_matching_mistakes_are_not_success(self):
        a, z = copy.deepcopy(self.a), copy.deepcopy(self.z)
        for data in (a, z):
            data[2]["rows"][1]["answer"] = data[1]["rows"][1]["answer"]
        a[1]["rows"][0]["answer"] = "Bad"
        z[3]["rows"][1]["answer"] = "[]"
        result = b.compare(a, z)
        self.assertEqual(result["baseline"]["failures"]["w01r1"], ["prior_route", "prior_quantity"])
        self.assertEqual(result["candidate"]["all"]["correct"], 36)
        self.assertEqual(result["quality"]["both_correct"], 35)
        self.assertEqual(result["quality"]["baseline_only"], ["w02r1"])
        self.assertEqual(result["quality"]["candidate_only"], ["w00r0"])
        for key in ("both_wrong", "same_errors", "identical_wrong_visible"):
            self.assertEqual(result["quality"][key], ["w01r1"])

    def test_json_type_and_natural_stop(self):
        row = self.a[2]["rows"][0]
        truth = b.parse(row["answer"])
        examples = {"[]": "schema", "{}": "schema", "": "empty", "markdown": "malformed",
                    '{"route":2,"route":3}': "malformed", '{"n":NaN}': "malformed",
                    b.encode(dict(truth, extra=5)): "schema",
                    b.encode(dict(truth, route=True)): "schema",
                    b.encode(dict(truth, route=2.0)): "schema",
                    b.encode(dict(truth, depot=456789)): "wrong_depot",
                    b.encode(dict(truth, route=99101)): "wrong_route",
                    b.encode(dict(truth, loads=truth["loads"][::-1])): "reversed",
                    b.encode(dict(truth, loads=[[1, 2], [3, 4]])): "wrong_loads",
                    b.encode(dict(truth, loads=[[1, 2], [3, False]])): "schema"}
        for text, cause in examples.items():
            self.assertEqual(b.mistakes(dict(row, answer=text), truth, None), [cause])
        self.assertEqual(b.mistakes(dict(row, finish="length"), truth, None), ["length"])
        self.assertEqual(b.mistakes(dict(row, thinking=1), truth, None), ["reasoning"])
        self.assertEqual(b.mistakes(dict(row, answer="\n "+b.encode(truth)), truth, None), [])

    def test_missing_answer_counted(self):
        raw = copy.deepcopy(self.a)
        raw[-1]["rows"][0].update(events=[], answer="")
        result = b.summary(raw, b.verify(raw))
        self.assertEqual(result["all"]["correct"], 37)
        self.assertEqual(result["cold"]["started"], 4)
        self.assertEqual(result["cold"]["errors"], {"empty": 1})

    def test_blocked_overlap_is_rejected(self):
        raw = copy.deepcopy(self.a)
        cold = raw[-1]["rows"][0]
        cold["progress"][1].update(at=.5, time_ms=400)
        with self.assertRaisesRegex(ValueError, "incomplete cold chunk"):
            b.verify(raw)
        cold["progress"][1].update(at=.88, time_ms=800)
        cold["progress"][0]["at"] = .29
        with self.assertRaisesRegex(ValueError, "cold scan had not started"):
            b.verify(raw)

    def test_untrimmed_cap_and_plain_limits(self):
        before = dict.fromkeys(b.WORK, 0)
        for tokens, reason, accepted, drafted, rounds, steps in (
                (96, "length", 80, 98, 14, 15), (30, "stop", 0, 0, 0, 29),
                (1, "stop", 0, 0, 0, 0)):
            after = dict(before, requests=1, total_prompt_tokens=21000, reused_prompt_tokens=20480,
                         computed_prefill_tokens=520, committed_decode_tokens=tokens-1,
                         mtp_accepted_tokens=accepted, mtp_drafted_tokens=drafted,
                         mtp_rounds=rounds, decode_steps=steps)
            rows = [dict(tokens=tokens, finish=reason, prompt=21000, cached=20480,
                         accepted=accepted, drafted=drafted)]
            self.assertEqual(b.check_work(before, after, rows), after)
            extra = dict(after, committed_decode_tokens=tokens, decode_steps=steps+1)
            with self.assertRaises(ValueError):
                b.check_work(before, extra, rows)

    def test_single_digit_tokenization(self):
        split = re.compile(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]|\n")
        class Single(Fixture):
            def raw(self, text):
                return list(map(symbol, split.findall(text)))
            def count(self, text):
                return len(split.findall(text))+40
        records = []
        b.drive(Single("digits"), 2, records.append, execute=Fixture.play)
        self.assertEqual(len(b.verify(records)), 38)
        with self.assertRaisesRegex(ValueError, "different trials"):
            b.compare(records, self.a)

    def test_tampered_calibration_and_metadata(self):
        class Broken(Fixture):
            def count(self, text):
                self.i = getattr(self, "i", 0) + 1
                return super().count(text)+int(self.i > 6)
        with self.assertRaisesRegex(ValueError, "matched edit changed token count"):
            b.calibrate(Broken("X"), 1)
        fake = Fixture("X")
        fake.meta["info"]["max_running_requests"] = 3
        with self.assertRaisesRegex(ValueError, "capacity"):
            b.drive(fake, 1, None)

    def test_all_warm_queued_is_valid(self):
        raw = copy.deepcopy(self.a)
        for r in raw[-1]["rows"][1:]:
            for e in r["progress"]:
                e["at"] += 3
            r["events"] = [t+3 for t in r["events"]]
            r["end"] += 3
        verdict = b.summary(raw, b.verify(raw))
        self.assertFalse(any(o["prefill_started_during_scan"] for o in verdict["overlap"][3:]))
        self.assertFalse(any(o["visible_during_scan"] for o in verdict["overlap"][3:]))

    def test_strict_pair_provenance(self):
        with self.assertRaisesRegex(ValueError, "reused a stream"):
            b.compare(self.a, self.a)
        for key in ("source", "client_sha256", "info"):
            other = copy.deepcopy(self.z)
            if key == "info":
                other[0]["meta"][key]["chunked_prefill_size"] = 1024
            else:
                other[0]["meta"][key] = "http" if key == "source" else b.sha("changed")
            with self.assertRaisesRegex(ValueError, "client or capacity"):
                b.compare(self.a, other)
        other = copy.deepcopy(self.z)
        other[0]["inputs"][0][0]["tokens_sha256"] = b.sha("changed")
        with self.assertRaisesRegex(ValueError, "tokenizations"):
            b.compare(self.a, other)

    def test_shapes_and_telemetry(self):
        def change_path(raw, path, value):
            for index in path[:-1]:
                raw = raw[index]
            raw[path[-1]] = value

        case = (0, "inputs", 1, 0)
        r = (1, "rows", 0)
        mixed = (11, "rows")
        end = (12, "after")
        changes = {
            (0, "driver_sha256"): b.sha("modified"),
            (0, "trial"): 2,
            (1, "wave"): True,
            (2, "before", "requests"): 9,
            case+("case", "root"): 1,
            case+("pads", 2): 0,
            case+("prompt",): 20865,
            case+("prefix",): b.sha("other"),
            case+("raw",): 20902,
            case+("input",): b.sha("other"),
            case+("page",): self.a[0]["inputs"][0][0]["page"],
            case+("head",): self.a[0]["inputs"][0][1]["head"],
            r+("thinking",): False,
            r+("drafted",): 12,
            r+("accepted",): 25,
            r+("cached",): 2,
            r+("cache_n",): 20480,
            r+("tokens",): 0,
            r+("finish",): "length",
            r+("answer",): "",
            r+("events", 1): -1,
            r+("events", 2): float("nan"),
            r+("end",): 0,
            r+("sent",): .080,
            r+("headers",): .201,
            r+("response_id",): self.a[1]["rows"][1]["response_id"],
            r+("progress", 0, "processed"): 100,
            r+("progress", -1, "total"): 2,
            r+("progress", -1, "time_ms"): 5000,
            mixed+(0, "progress", 1, "at"): .50,
            mixed+(0, "progress", 0, "at"): .30,
            mixed+(2, "sent"): .25,
            mixed+(3, "headers"): 2,
        }
        for key in ("total_prompt_tokens", "reused_prompt_tokens", "computed_prefill_tokens",
                    "requests", "scheduler_cancellations", "preemptions", "mtp_drafted_tokens",
                    "lookup_accepted_tokens"):
            changes[end+(key,)] = self.a[12]["after"][key]+1
        for key in ("decode_steps", "mtp_rounds", "committed_decode_tokens"):
            changes[end+(key,)] = self.a[12]["after"][key]+200
        for path, value in changes.items():
            raw = copy.deepcopy(self.a)
            change_path(raw, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                b.verify(raw)
        for path in [(), (2, "rows"), (0, "inputs", 0), (12, "rows", 1, "progress")]:
            raw = copy.deepcopy(self.a)
            target = raw
            for index in path:
                target = target[index]
            target.pop()
            with self.assertRaises(ValueError):
                b.verify(raw)

    def test_live_wire_offline(self):
        body = b.chat("fake", "demo")
        self.assertEqual((body["temperature"], body["reasoning_effort"], body["max_tokens"]), (0, "off", 96))
        self.assertNotIn("response_format", body)
        self.assertTrue(body["return_progress"])
        row = b.read_reply(bench_tp2, io.BytesIO(sse()), "fake", time.perf_counter)
        self.assertEqual(len(row["progress"]), 3)
        self.assertEqual(row["answer"], "{}")
        self.assertEqual(row["finish"], "stop")
        self.assertNotIn("reasoning_content", row)
        self.assertEqual((row["accepted"], row["drafted"]), (19, 31))
        for bad in (sse(broken=True), sse()[:-14], sse().replace(b"prompt_progress", b"bad_progress"),
                    sse().replace(b'"prompt_n": 520', b'"prompt_n": 521')):
            with self.assertRaises(ValueError):
                b.read_reply(bench_tp2, io.BytesIO(bad), "fake", time.perf_counter)
        client = b.Live.__new__(b.Live)
        client.model, client.bench, client.url = "fake", bench_tp2, "http://offline.invalid"
        jobs = [(off, client.prepare("demo")) for off in (0., .01, .02)]
        with patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(sse())):
            rows = b.run_wave(client, jobs)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(off <= row["sent"] < row["headers"] <= row["events"][0] <= row["end"]
                            for (off, _), row in zip(jobs, rows)))

    def test_public_client_with_injected_http(self):
        model = "offline"
        origin = "http://offline.invalid"
        seen = []

        def fake(req, **kw):
            url = req if isinstance(req, str) else req.full_url
            seen.append(url[len(origin):])
            if url == origin + "/get_server_info":
                data = dict(Fixture("offline").meta["info"], served_model_name=model)
            elif url == origin + "/tokenize":
                body = b.parse(req.data)
                self.assertEqual(body["model"], model)
                if "messages" in body:
                    self.assertEqual(body, b.chat(model, "demo"))
                    data = dict(count=2, tokens=[])
                else:
                    data = dict(count=1, tokens=[17])
            elif url == origin + "/metrics":
                return io.BytesIO("".join(f"qwengine_{key}_total 0\n" for key in b.WORK).encode())
            elif url == origin + "/v1/chat/completions":
                self.assertEqual(b.parse(req.data), b.chat(model, "demo"))
                return io.BytesIO(sse(model))
            else:
                raise AssertionError("unexpected URL")
            return io.BytesIO(b.encode(data).encode())

        with patch("urllib.request.urlopen", side_effect=fake):
            client = b.Live(origin, model)
            b.check_meta(client.meta)
            self.assertEqual(client.raw("demo"), [17])
            self.assertEqual(client.count("demo"), 2)
            self.assertEqual(client.counters(), dict.fromkeys(b.WORK, 0))
            reply = client.send(client.prepare("demo"), time.perf_counter)
            self.assertEqual(reply["tokens"], 30)
        self.assertEqual(seen, ["/get_server_info", "/tokenize", "/tokenize", "/metrics",
                                "/v1/chat/completions"])

    def test_cli_and_private_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder)/"A.jsonl"
            z = Path(folder)/"B.jsonl"
            raw = b.capture(Fixture("A"), 1, a, Fixture.play)
            self.assertEqual(stat.S_IMODE(a.stat().st_mode), 0o600)
            self.assertEqual(raw, self.a)
            with self.assertRaises(FileExistsError):
                b.capture(Fixture("A"), 1, a, Fixture.play)
            z.write_text("".join(b.encode(q)+"\n" for q in self.z))
            def cli(*args):
                return subprocess.run([sys.executable, "-B", str(SCRIPTS / "bench_dispatch.py"), *args],
                                      capture_output=True, check=False)
            check = cli("check", a)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(b.parse(check.stdout)["all"]["correct"], 38)
            pair = cli("compare", a, z)
            self.assertEqual(pair.returncode, 0, pair.stderr)
            self.assertEqual(b.parse(pair.stdout)["quality"]["both_correct"], 38)
            self.assertNotIn(b"Depot ", pair.stdout)
            self.assertNotIn(b"loads", pair.stdout)
            z.write_bytes(z.read_bytes()[:350])
            self.assertNotEqual(cli("compare", a, z).returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
