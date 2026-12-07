"""Tests of the Qwen4-35B-A3B acceptance run (`scripts/release/qwen4_acceptance.py`, SW-7385)."""

from __future__ import annotations

import contextlib
import copy
import json
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import qwen4_acceptance as acceptance  # noqa: E402

GIB = acceptance.GIB
WEIGHTS, TABLE = 68 * GIB, 38 * GIB
SHARDS = WEIGHTS + TABLE
RUN = {"shard_bytes": SHARDS, "weight_bytes": WEIGHTS}


def plan(request=None, **environ):
    environ = {"MODEL_PROOF_HUB_ROOT": "/models/hub", **environ}
    if request is not None:
        environ[acceptance.REQUEST_ENV] = request if isinstance(request, str) else json.dumps(request)
    return acceptance.plan(environ)


def reply(turn, round_, text, *, prompt, thinking=None, calls=(), generated=100, finish="stop"):
    return {
        "turn": turn, "round": round_, "prompt_tokens": prompt, "finish_reason": finish,
        "text": text, "thinking": thinking, "tool_calls": list(calls), "token_ids": [1] * generated,
        "sample": {"generated_tokens": generated, "prefix_hit_tokens": 0, "prefill_ms": 2000.0,
                   "decode_tok_s": 50.0, "memory_before_bytes": 3 * GIB + WEIGHTS + GIB,
                   "peak_memory_bytes": 3 * GIB + WEIGHTS + 5 * GIB},
        "decode": {"proposer": "mtp", "proposed_tokens": 90, "accepted_tokens": 60, "speculative_demoted_at": None,
                   "fallbacks": [], "adaptive_speculative": {"events": [{"kind": "selected"}], "plain_reason": None}},
    }


def good_record():
    call = {"name": "get_part_price", "arguments": {"part_number": "KX-4417"}}
    return {
        "load": None, "load_seconds": 60.0, "proposers": ["mtp", "prompt_lookup"],
        "device_bytes_before_load": 3 * GIB, "device_bytes_after_load": 3 * GIB + WEIGHTS + GIB,
        "device_bytes_load_peak": 3 * GIB + WEIGHTS + 2 * GIB,
        "conversations": [
            {"id": "describe", "speculative": "auto", "error": None,
             "replies": [reply(0, 0, "A red fox sits in snow.", prompt=2900, generated=256)]},
            {"id": "chat", "speculative": "auto", "error": None, "replies": [
                reply(0, 0, "", prompt=24000, thinking="look it up", calls=[call]),
                reply(0, 1, "KX-4417 costs EUR 83.15.", prompt=24100),
                reply(1, 0, "EUR 249.45; it broke on day 283.", prompt=24200, thinking="3 x"),
            ]},
        ],
    }


class PlanTests(unittest.TestCase):
    def test_an_empty_request_is_the_official_checkpoint_and_both_conversations(self):
        for request in (None, "", "{}"):
            document, scenario = plan(request)
            self.assertEqual(document["hub_snapshots"], {"QWEN4_SNAPSHOT": {
                "repository": "Qwen/Qwen4-35B-A3B",
                "revision": "849378c8db0d4537b7c6731738147378729d8920", "subfolder": ""}})
            self.assertTrue(document["snapshot"].endswith(
                "models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"))
            self.assertEqual([c["id"] for c in scenario["conversations"]], ["describe", "chat"])

    def test_another_pin_or_a_prepared_directory_runs_the_same_conversations(self):
        document, _ = plan({"model": f"hub:a/b@{'0' * 40}/q4"})
        self.assertEqual(document["hub_snapshots"]["QWEN4_SNAPSHOT"]["subfolder"], "q4")
        for path in (r"E:\tiers\q4", "/tiers/q4"):
            document, scenario = plan({"model": path, "conversations": ["chat"]})
            self.assertEqual(document, {"model": path, "snapshot": path})
            self.assertEqual(len(scenario["conversations"]), 1)

    def test_a_tier_is_prepared_from_a_whole_repository_only(self):
        pin = f"hub:a/b@{'0' * 40}"
        self.assertEqual(plan({"model": pin, "prepare": "q4", "mac_runner": "cv-validation"})[0]["prepare"], "q4")
        with self.assertRaisesRegex(acceptance.RequestError, "mac_runner"):
            plan({"mac_runner": "cv-validaton"})
        self.assertEqual(plan({"prepare": "q8"})[0]["model"], acceptance.OFFICIAL)
        for request in ({"prepare": "bf16"}, {"prepare": "q4", "model": "/tiers"},
                        {"prepare": "q4", "model": pin + "/q4"}, {"prepare": "q4", "reference_run": 1}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_a_scenario_file_is_played_after_the_chosen_conversations(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            (root / "pic.png").write_bytes(b"")
            (root / "mine.json").write_text(json.dumps({"conversations": [
                {"id": "mine", "turns": [{"text": "x", "images": ["pic.png"]}]}]}), encoding="utf-8")
            with mock.patch.object(acceptance, "REPOSITORY", root):
                _, scenario = plan({"conversations": [], "scenario_file": "mine.json"})
                self.assertEqual(scenario["conversations"][0]["turns"][0]["images"], [str(root / "pic.png")])
                with self.assertRaises(acceptance.RequestError):
                    plan({"scenario_file": "../mine.json"})

    def test_the_conversations_ask_for_auto_unless_told_otherwise(self):
        def asked(request):
            return [c.get("speculative") for c in plan(request)[1]["conversations"]]
        self.assertEqual(asked({}), ["auto", "auto"])
        head = {"proposer": "mtp", "depth": "recommended"}
        self.assertEqual(asked({"speculative": head}), [head, head])
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            (root / "mine.json").write_text(json.dumps({"conversations": [
                {"id": "mine", "speculative": "off", "turns": [{"text": "x"}]}]}), encoding="utf-8")
            mine = {"conversations": [], "scenario_file": "mine.json"}
            with mock.patch.object(acceptance, "REPOSITORY", root):
                self.assertEqual(asked(mine), ["off"])
                self.assertEqual(asked({**mine, "speculative": "auto"}), ["auto"])
        # The comparison with transformers is of plain greedy decoding.
        self.assertEqual(asked({"reference_run": 1}), [None, None])
        for request in ({"speculative": "dflash"}, {"speculative": None}, {"speculative": {"proposer": "mtp"}},
                        {"speculative": "off", "reference_run": 1}, {"speculative": "off", "profile": True}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_an_mlx_run_may_load_a_draft_and_set_switches(self):
        switches = {"MLX_LLM_KERNEL_TRACE": "1", "MLX_LLM_GDN_KERNEL": "0"}
        document, _ = plan({"draft": f"hub:a/d@{'1' * 40}", "env": switches})
        self.assertEqual(document["hub_snapshots"]["QWEN4_DRAFT_SNAPSHOT"],
                         {"repository": "a/d", "revision": "1" * 40, "subfolder": ""})
        self.assertIn("QWEN4_SNAPSHOT", document["hub_snapshots"])
        self.assertTrue(document["draft"].endswith(f"models--a--d/snapshots/{'1' * 40}"))
        self.assertEqual(document["env"], switches)
        document, _ = plan({"model": "/tiers/q4", "draft": "/drafts/dflash2"})
        self.assertEqual(document, {"model": "/tiers/q4", "snapshot": "/tiers/q4", "draft": "/drafts/dflash2"})
        for request in ({"draft": "a/d"}, {"draft": 3}, {"draft": "hub:a/d@main"}, {"env": {"PATH": "1"}},
                        {"env": {"MLX_LLM_GDN_KERNEL": 0}}, {"env": []}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_a_profile_plays_no_conversation(self):
        document, _ = plan({"model": "/tiers/q4", "profile": True})
        self.assertIs(document["profile"], True)
        self.assertNotIn("profile", plan({"profile": False})[0])
        for request in ({"profile": 1}, {"profile": True, "conversations": ["chat"]}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_a_table_read_failure_runs_on_a_copy_the_run_owns_and_stages_the_second_model(self):
        document, _ = plan({"table_read_failure": True, "prepare": "q4"})
        self.assertIs(document["table_read_failure"], True)
        self.assertTrue(document["second_model"].endswith(
            "models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"))
        self.assertEqual(document["hub_snapshots"][acceptance.SECOND_SNAPSHOT_ENV],
                         {"repository": "Qwen/Qwen3-VL-4B-Instruct",
                          "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17", "subfolder": ""})
        document, _ = plan({"model": "/tiers/q4", "local_copy": True, "table_read_failure": True,
                            "second_model": "/models/small"})
        self.assertEqual(document["second_model"], "/models/small")
        self.assertNotIn("hub_snapshots", document)
        self.assertNotIn("table_read_failure", plan({"table_read_failure": False})[0])
        for request in ({"table_read_failure": True}, {"model": "/tiers/q4", "table_read_failure": True},
                        {"table_read_failure": 1, "prepare": "q4"}, {"second_model": "/models/small"},
                        {"table_read_failure": True, "prepare": "q4", "profile": True},
                        {"table_read_failure": True, "prepare": "q4", "conversations": ["chat"]},
                        {"table_read_failure": True, "prepare": "q4", "mac_memory_gib": 32},
                        {"table_read_failure": True, "prepare": "q4", "second_model": "a/b"}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_a_bad_request_is_refused_before_anything_is_downloaded(self):
        for request in ("not json", "[]", {"modle": "x"}, {"model": "Qwen/Qwen4-35B-A3B"},
                        {"model": "hub:a/b@main"}, {"model": "/a\nb"}, {"model": 3},
                        {"conversations": ["chat", "x"]}, {"conversations": []},
                        {"scenario_file": "absent.json"}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_the_prompts_are_long_enough_and_hold_their_answers_once(self):
        """The word count is a lower bound of the token count."""
        describe, chat = (c() for c in acceptance.CONVERSATIONS.values())
        text = describe["turns"][0]["text"]
        self.assertGreater(len(text.split()) + 1344 * 768 // 32**2, 2048)
        self.assertNotIn("fox", text)
        text = chat["turns"][0]["text"]
        self.assertGreater(len(text.split()), 16_000)
        self.assertEqual(text.count(acceptance.PART), 1)
        self.assertRegex(text, rf"\nDay 283\. [^\n]*{acceptance.PART}")
        self.assertNotIn(acceptance.PRICE, text)
        self.assertEqual(f"{3 * float(acceptance.PRICE):.2f}", acceptance.TOTAL)


ESTIMATE = {"required_bytes": 22 * GIB, "without_mtp_head_bytes": 21 * GIB, "working_room_bytes": 4 * GIB}


def mac_record(active=22 * GIB):
    """`describe` alone on a Mac, whose second request failed."""
    def held(footprint, arrays, freed):
        return {"footprint_bytes": int(footprint * GIB), "mlx_active_bytes": int(arrays * GIB),
                "mlx_cache_bytes": int(freed * GIB)}

    def peak(part):
        return {"part": part, "footprint_peak_bytes": 25 * GIB, "mlx_active_peak_bytes": active,
                "mlx_cache_peak_bytes": 4 * GIB, "highest_sample": held(24, 20, 3)}
    loaded = held(21, 20, 0.5)
    request = {"before": loaded, "parts": [peak("image"), peak("decode")], "after": loaded, "error": None,
               "admission_told_bytes": 19 * GIB}
    record = good_record()
    del record["conversations"][1]
    return record | {
        "load_estimate": ESTIMATE, "memory_before_load": held(0.1, 0, 0), "memory_load": [peak("load")],
        "memory_after_load": loaded, "memory_requests": [request, request | {"error": "no"}]}


class CheckTests(unittest.TestCase):
    def failed(self, record):
        return [c["check"] for c in acceptance.check(record, RUN)["checks"] if not c["passed"]]

    def test_a_good_record_passes_and_reports_memory_and_speed(self):
        summary = acceptance.check(good_record(), RUN)
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual(summary["memory"]["table_bytes"], TABLE)
        self.assertEqual(summary["memory"]["resident_bytes"], WEIGHTS + GIB)
        self.assertEqual(summary["memory"]["peak_bytes"], WEIGHTS + 5 * GIB)
        self.assertEqual(summary["speed"][0]["prefill_tok_s"], 1450)
        # What is there right after the load says nothing: weights may arrive when they are first used.
        for after_load in (WEIGHTS // 2, SHARDS):
            self.assertEqual(self.failed({**good_record(), "device_bytes_after_load": after_load}), [])
        self.assertIn("PASS", acceptance.markdown({"model": "m", "load_seconds": 1.0, **summary}))

    def test_each_way_a_run_can_be_wrong_fails_its_own_check(self):
        def change(path, value):
            record = copy.deepcopy(good_record())
            target = record
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return record

        chat = ("conversations", 1, "replies")
        describe = ("conversations", 0, "replies", 0)
        wrong_call = [{"name": "get_part_price", "arguments": {"part_number": "KX-3051"}}]
        for path, value, expected in (
            ((*describe, "text"), "A lighthouse.", "names the fox"),
            ((*describe, "prompt_tokens"), 2000, "over 2,048"),
            ((*describe, "thinking"), "hm", "no thinking"),
            ((*chat, 0, "tool_calls"), wrong_call, "calls the tool"),
            ((*chat, 0, "thinking"), None, "turn 0 thinks"),
            ((*chat, 0, "prompt_tokens"), 15_999, "over 16,000"),
            ((*chat, 1, "text"), "It costs EUR 80.", "tool's price"),
            ((*chat, 2, "text"), "EUR 249.45 on day 2830", "finds the day"),
            ((*chat, 2, "text"), "EUR 250, day 283", "computes"),
            ((*chat, 2, "finish_reason"), "length", "ends by itself"),
            (("conversations", 0, "error"), "generate failed", "describe: finished"),
            ((*chat, 0, "sample", "memory_before_bytes"), 3 * GIB + SHARDS, "not the n-gram table"),
            ((*chat, 0, "sample", "memory_before_bytes"), 3 * GIB + WEIGHTS // 2, "holds its weights"),
            (("device_bytes_load_peak",), 3 * GIB + SHARDS, "the peak is below"),
        ):
            with self.subTest(check=expected):
                failed = self.failed(change(path, value))
                self.assertEqual(len(failed), 1, failed)
                self.assertIn(expected, failed[0])

    def test_a_reply_under_auto_has_the_head_or_auto_s_decision(self):
        def failed(change):
            record = good_record()
            change(record, record["conversations"][0]["replies"][0]["decode"])
            return [(c["check"].split(":")[0], c["observed"]["replies without"])
                    for c in acceptance.check(record, RUN)["checks"] if not c["passed"]]

        def plainly(event, *fallbacks):
            return lambda _, decode: decode.update(
                proposer="none", fallbacks=list(fallbacks), adaptive_speculative={"events": [{"kind": event}]})
        left_out = f"speculative: {acceptance.HEAD_LEFT_OUT} this request's memory"
        without = [("auto", ["describe 0.0"])]
        self.assertEqual(failed(plainly("fallback_to_plain")), [])
        self.assertEqual(failed(plainly("stayed_plain")), without)
        self.assertEqual(failed(plainly("selected", left_out)), without)
        self.assertEqual(failed(lambda record, _: record["conversations"][0]["replies"][0].update(decode=None)), without)
        self.assertEqual(failed(lambda record, _: record.update(proposers=["prompt_lookup"])), [("auto", [])])

        def off(record, decode):
            record["conversations"][0]["speculative"] = "off"
            plainly("stayed_plain")(record, decode)
        self.assertEqual(failed(off), [])

    def test_the_summary_says_what_each_reply_drafted_with(self):
        record = good_record()
        replies = record["conversations"][1]["replies"]
        replies[1]["decode"].update(speculative_demoted_at=48)
        replies[1]["decode"]["adaptive_speculative"]["plain_reason"] = "mtp gains 0.91"
        text = acceptance.markdown({"model": "m", "load_seconds": 1, "load": {"fallbacks": ["cuda_graphs: no"]},
                                    **acceptance.check(record, RUN)})
        self.assertIn("| 50.0 | auto | mtp | 60 of 90 | - |\n", text)
        self.assertIn("| 50.0 | auto | mtp | 60 of 90 | 48 |\n", text)
        self.assertTrue(text.endswith("\n\n- load: cuda_graphs: no\n- chat 0.1: mtp gains 0.91\n"), text)

    def test_a_refused_request_is_quoted_and_leaves_no_peak(self):
        record = good_record()
        for conversation in record["conversations"]:
            conversation.update(error="generate failed: needs 144 bytes of workspace", replies=[])
        record["driver_used_bytes_after_load"] = 3 * GIB + WEIGHTS + 26 * GIB
        summary = acceptance.check(record, RUN)
        self.assertFalse(summary["passed"])
        self.assertIsNone(summary["memory"]["peak_bytes"])
        self.assertIsNone(summary["memory"]["resident_bytes"])
        text = acceptance.markdown({"model": "m", "load_seconds": 1, **summary})
        self.assertIn("finished\n  - observed: generate failed: needs 144 bytes of workspace", text)
        self.assertIn("| peak | not measured: too few requests ran |", text)
        # What the driver keeps for reuse is shown, and is not taken for the table.
        self.assertIn("| reported by the driver after load | 94.00 |", text)
        self.assertEqual([c["check"] for c in summary["checks"] if not c["passed"]], [
            "describe: finished", "chat: finished",
            "memory: the peak is below the weights plus the n-gram table"])

    def test_a_cpu_record_has_no_memory_and_the_summary_is_written(self):
        record = good_record()
        for key in ("device_bytes_before_load", "device_bytes_after_load", "device_bytes_load_peak"):
            record[key] = None
        with tempfile.TemporaryDirectory() as output, mock.patch.dict("os.environ", clear=True), \
                mock.patch("sys.stdout"):
            output = Path(output)
            acceptance.write_json(output / "plan.json", {"model": "m"})
            acceptance.write_json(output / "record.json", record)
            acceptance.write_json(output / "run.json", RUN)
            self.assertTrue(acceptance.summarize(output))
            self.assertIsNone(acceptance.read_json(output / "summary.json")["memory"])
            self.assertIn("PASS", (output / "summary.md").read_text(encoding="utf-8"))

    def test_a_missing_reading_fails_a_run_on_a_device(self):
        runs = {"device": {**RUN, "device": {"index": 0}},
                "guard": {**RUN, "guard": {"max_process_lifetime_max_bytes": 90}}}
        for name, run in runs.items():
            self.assertTrue(acceptance.check(good_record(), run)["passed"], name)
            for key in ("device_bytes_before_load", "device_bytes_after_load", "device_bytes_load_peak",
                        "memory_before_bytes", "peak_memory_bytes"):
                record = good_record()
                where = record if key in record else record["conversations"][1]["replies"][1]["sample"]
                where[key] = None
                with self.subTest(run=name, reading=key):
                    failed = [c for c in acceptance.check(record, run)["checks"] if not c["passed"]]
                    self.assertEqual([c["check"] for c in failed], ["memory: every reading was taken"])
                    self.assertIn(key, failed[0]["observed"][0])
        failed = [c for c in acceptance.check(good_record(), {**RUN, "guard": None})["checks"] if not c["passed"]]
        self.assertEqual([c["observed"] for c in failed], [["guard"]])
        unread = {**RUN, "device": {"index": 0}, "windows_memory": {"samples": 1, "dedicated_peak_bytes": 9}}
        failed = [c for c in acceptance.check(good_record(), unread)["checks"] if not c["passed"]]
        self.assertEqual([c["observed"] for c in failed], [["shared_peak_bytes"]])


class MlxTests(unittest.TestCase):
    """`run-mlx` with a stand-in for the Rust binary and the guard it runs under."""

    def run_mlx(self, request, summary="GUARD_SUMMARY exit=0 max_process_lifetime_max_bytes=90"):
        document, scenario = plan(request)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "config.json").write_text("{}", encoding="utf-8")
            acceptance.write_json(output / "plan.json", {**document, "snapshot": folder})
            commands = []

            def guarded(command, stdout, stderr, env):
                commands.append(command)
                self.env = env
                stdout.write((summary + "\n").encode())
                acceptance.write_json(output / "record.json", good_record())
                return mock.Mock(returncode=0)
            with mock.patch.object(acceptance.subprocess, "run", guarded), \
                    mock.patch.object(acceptance, "snapshot_bytes", return_value=RUN), \
                    mock.patch.dict("os.environ", clear=True), mock.patch("sys.stdout"):
                passed = acceptance.run_mlx(output, output, Path("binary"), 90)
            summary = output / "summary.json"
            return passed, commands[0], acceptance.read_json(summary) if summary.is_file() else None

    def test_the_run_is_guarded_at_the_weights_plus_twenty_gib_or_the_requested_cap(self):
        passed, command, summary = self.run_mlx({})
        self.assertTrue(passed)
        self.assertTrue(command[2].endswith("mlx_tree_guard.py"))
        self.assertEqual(command[3:7], ["88", "5400", "--", "binary"])
        self.assertEqual(summary["memory"]["process_footprint_peak_bytes"], 90)
        self.assertEqual(self.run_mlx({"memory_cap_gib": 100})[1][3], "100")
        for cap in (True, "80", 4, 200):
            with self.assertRaises(acceptance.RequestError):
                plan({"memory_cap_gib": cap})

    def test_a_profile_is_guarded_and_has_no_conversations_to_judge(self):
        passed, command, summary = self.run_mlx({"profile": True})
        self.assertTrue(passed)
        self.assertEqual(command[6:8], ["binary", "profile"])
        self.assertTrue(command[9].endswith("profile.json"))
        self.assertIsNone(summary)

    def test_a_table_read_failure_passes_only_with_the_record_s_verdict(self):
        request = {"model": "/tiers/q4", "local_copy": True, "table_read_failure": True,
                   "second_model": "/models/small"}
        for verdict in (True, False):
            document, _ = plan(request)
            with tempfile.TemporaryDirectory() as folder:
                output = Path(folder)
                acceptance.write_json(output / "plan.json", {**document, "snapshot": folder})
                commands = []

                def guarded(command, stdout, stderr, env):
                    commands.append(command)
                    stdout.write(b"GUARD_SUMMARY exit=0 max_process_lifetime_max_bytes=90\n")
                    acceptance.write_json(output / acceptance.TABLE_FAILURE_RECORD, {
                        "passed": verdict, "failures": [] if verdict else ["truncate: the reply succeeded"],
                        "before_cut": {"decode_tok_s": 50.0},
                        "breaks": [{"break": "remove", "streamed_tokens": 11, "tokens_after_break": 3, "reply": {
                            "error": "model file unreadable: cannot read /t/ngram-table-00001.safetensors: "
                                     "the file was removed or replaced after the model loaded"}},
                                   {"break": "truncate", "streamed_tokens": 8, "tokens_after_break": 0, "reply": {
                                       "error": "model file unreadable: cannot read /t/ngram-table-00002.safetensors"}}],
                        "after_put_back": {"text": "Blue."},
                        "second_model": "/models/small", "second_reply": {"text": "Blue."}})
                    return mock.Mock(returncode=0 if verdict else 1)
                with mock.patch.object(acceptance.subprocess, "run", guarded), \
                        mock.patch.object(acceptance, "snapshot_bytes", return_value=RUN), \
                        mock.patch.dict("os.environ", clear=True), mock.patch("sys.stdout"):
                    passed = acceptance.run_mlx(output, output, Path("binary"), 90)
                self.assertIs(passed, verdict)
                self.assertEqual(commands[0][6:9], ["binary", "table-failure", folder])
                self.assertEqual(commands[0][9:], ["/models/small", str(output / acceptance.TABLE_FAILURE_RECORD)])
                summary = (output / "summary.md").read_text(encoding="utf-8")
                self.assertIn("remove after 11 tokens (3 past the break): model file unreadable: cannot read /t/ngram-table-00001", summary)
                self.assertIn("truncate after 8 tokens (0 past the break): model file unreadable: cannot read /t/ngram-table-00002",
                              summary)
                self.assertIn("put back: 'Blue.'", summary)

    def test_two_profiles_give_the_decode_speed_change_of_each_pass_and_table_read(self):
        def profile(seconds, cold_ms):
            return {"passes": [{"speculative": "Off", "pass": "as served", "generated_tokens": 101,
                                "decode_seconds": seconds},
                               {"speculative": "Off", "pass": "new text", "generated_tokens": 51,
                                "decode_seconds": seconds}],
                    "table": {"rows_per_token": 40, "one_token": {"cold_ms": cold_ms, "warm_ms": 0.5}}}
        comparison = acceptance.compare_profiles(profile(2.0, 4.0), profile(2.5, 3.0))
        self.assertEqual([(p["pass"], p["rows"], p["base_tok_s"], p["task_tok_s"], p["change_percent"])
                          for p in comparison["passes"]],
                         [("as served", "warm", 50.0, 40.0, -20.0), ("new text", "cold", 25.0, 20.0, -20.0)])
        self.assertEqual([(r["rows"], r["change_percent"]) for r in comparison["table_reads"]],
                         [("cold", -25.0), ("warm", 0.0)])
        self.assertIn("| Off | as served | warm | 50.00 | 40.00 | -20.00 | - | - |",
                      acceptance.comparison_markdown(comparison))
        # A candle profile has no table reads; a pass only one side ran is left out.
        candle = acceptance.compare_profiles({"passes": profile(2.0, 1)["passes"]},
                                             {"passes": profile(2.0, 1)["passes"][:1]})
        self.assertEqual([p["change_percent"] for p in candle["passes"]], [0.0])
        timed = acceptance.compare_profiles(
            {"passes": [{**profile(2.0, 1)["passes"][0], "table_read_ms": 40.0}]},
            {"passes": [{**profile(2.0, 1)["passes"][0], "table_read_ms": 30.0}]})["passes"][0]
        self.assertEqual((timed["base_table_read_ms"], timed["task_table_read_ms"],
                          timed["table_read_change_percent"]), (40.0, 30.0, -25.0))
        self.assertEqual(candle["table_reads"], [])

    def test_a_downloaded_reference_is_passed_to_the_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            acceptance.write_json(output / "plan.json", {})
            self.assertEqual(len(acceptance.run_command(output, Path("binary"), output)), 5)
            (output / "reference").mkdir()
            command = acceptance.run_command(output, Path("binary"), output)
            self.assertEqual(command[5:], [str(output / "reference"), str(output / "trace")])
            self.assertTrue((output / "trace").is_dir())

    def test_a_draft_and_the_switches_reach_the_binary(self):
        self.run_mlx({"model": "/tiers/q4", "draft": "/drafts/dflash2", "env": {"MLX_LLM_GDN_KERNEL": "0"}})
        self.assertEqual(self.env[acceptance.DRAFT_ENV], "/drafts/dflash2")
        self.assertEqual(self.env["MLX_LLM_GDN_KERNEL"], "0")
        self.run_mlx({"model": "/tiers/q4"})
        self.assertNotIn(acceptance.DRAFT_ENV, self.env)
        self.assertNotIn("MLX_LLM_GDN_KERNEL", self.env)

    def test_a_process_that_held_the_table_fails(self):
        passed, _, _ = self.run_mlx({}, f"GUARD_SUMMARY exit=0 max_process_lifetime_max_bytes={SHARDS}")
        self.assertFalse(passed)


    def test_the_summary_says_what_the_process_held_part_by_part(self):
        summary = acceptance.check(mac_record(), RUN)
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual([row["when"] for row in summary["memory_parts"]], [
            "before the load", "load", "after the load",
            "describe 0.0: before", "describe 0.0: image", "describe 0.0: decode", "describe 0.0: after",
            "a failed request: before", "a failed request: image", "a failed request: decode",
            "a failed request: after"])
        text = acceptance.markdown({"model": "m", "load_seconds": 1, "load_estimate": ESTIMATE, **summary})
        # The sample has 24 GiB, of them 20 in MLX's arrays and 3 in its freed buffers.
        self.assertIn("| describe 0.0: image | 25.00 | 22.00 | 4.00 | 3.00 | 1.00 |\n", text)
        self.assertIn("| after the load | 21.00 | 20.00 | 0.50 | 0.50 | 0.50 |\n", text)
        self.assertIn("admitted at 22.00 GiB, or without the MTP head at 21.00. With the head it has to leave 4.00", text)
        # A CUDA record has none of it.
        self.assertNotIn("What the process held", acceptance.markdown(
            {"model": "m", "load_seconds": 1, **acceptance.check(good_record(), RUN)}))

    def small(self, sizes, use, footprint=24 * GIB):
        """`run-mlx` as Macs of `sizes` GiB. `use` writes the record of each run, or its refusal, and returns its
        exit code."""
        document, scenario = plan({"model": "/tiers/q4", "conversations": ["describe"], "mac_memory_gib": sizes})
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            acceptance.write_json(output / "plan.json", document)
            acceptance.write_json(output / "scenario.json", scenario)
            told = []

            def guarded(command, stdout, stderr, env):
                told.append(tuple(int(env[key]) for key in (acceptance.ADMISSION_ENV, acceptance.MLX_LIMIT_ENV)))
                returncode = use(Path(command[9]).parent, stdout) or 0
                stdout.write(f"GUARD_SUMMARY exit={returncode} max_process_lifetime_max_bytes={footprint}\n".encode())
                return mock.Mock(returncode=returncode)
            with mock.patch.object(acceptance.subprocess, "run", guarded), \
                    mock.patch.object(acceptance, "snapshot_bytes", side_effect=lambda _: dict(RUN)), \
                    mock.patch.dict("os.environ", clear=True), mock.patch("sys.stdout"):
                passed = acceptance.run_mlx(output, output, Path("binary"), 90)
                self.assertEqual(dict(acceptance.os.environ), {})
            folders = [output / f"mac-{gib}-gib" for gib in document["mac_memory_gib"]]
            return passed, told, [(acceptance.read_json(f / "summary.json"), (f / "summary.md").read_text(
                encoding="utf-8")) if (f / "summary.json").is_file() else None for f in folders]

    def test_a_smaller_mac_is_one_run_per_size_with_less_memory(self):
        def use(folder, log):
            record = mac_record()
            del record["memory_requests"][1]
            if folder.name == "mac-32-gib":
                log.write(("Error: " + json.dumps(SmallCardTests.LOAD) + "\n").encode())
                return 1
            record["proposers"] = [] if folder.name == "mac-36-gib" else record["proposers"]
            acceptance.write_json(folder / "record.json", record)
        passed, told, runs = self.small([32, 36, 48], use)
        self.assertFalse(passed)
        self.assertEqual([available for available, _ in told], [24 * GIB, 28 * GIB, 40 * GIB])
        self.assertEqual([limit for _, limit in told], [25_769_800_000, 30_150_670_000, 40_200_900_000])
        (refused, text), (plain, plain_text), (full, _) = runs
        self.assertIn("## Qwen4 acceptance: FAIL as a Mac with 32 GiB: REFUSED", text)
        self.assertIn("| the model loads | no |", text)
        self.assertIn("loading this model requires an estimated 9 bytes", refused["mac"]["refused"]["load"])
        # The head may be left out on a small Mac, and the run still passes.
        self.assertTrue(plain["passed"], plain["checks"])
        self.assertIn("| the MTP head is loaded | no |", plain_text)
        self.assertIn("| highest active memory of MLX, GiB | 22.00 |", plain_text)
        self.assertTrue(full["mac"]["mtp_head_loaded"] and full["mac"]["description_correct"])
        self.assertEqual(full["mac"]["admission_told_bytes"], [40 * GIB, 19 * GIB])

    def test_a_run_that_took_more_than_such_a_mac_has_fails(self):
        def use(folder, _):
            record = mac_record(active=29 * GIB)
            del record["memory_requests"][1]
            acceptance.write_json(folder / "record.json", record)
        passed, _, [(summary, _)] = self.small(36, use, footprint=28 * GIB + 1)
        self.assertFalse(passed)
        self.assertEqual([c["check"] for c in summary["checks"] if not c["passed"]], [
            "mac: the process stayed within the memory such a Mac has for it",
            "mac: MLX's arrays stayed within the GPU's working set on such a Mac, so the run was never held back"])

    def test_arrays_over_the_working_set_fail(self):
        """Past it the GPU of such a Mac is slow, and MLX here waits for running work."""
        limit = 25_769_800_000
        for active in (limit, limit + 1):
            def use(folder, _):
                record = mac_record(active)
                del record["memory_requests"][1]
                acceptance.write_json(folder / "record.json", record)
            passed, told, [(_, text)] = self.small(32, use)
            self.assertEqual((passed, told[0][1]), (active == limit, limit))
            # A speed is named as the runner's, and the table of the smaller Mac has none.
            table, speeds = text.split("The speeds are those of the Mac that ran this")
            self.assertNotIn("tok/s", table)
            self.assertIn("| decode tok/s |", speeds)

    def test_a_crash_of_a_smaller_mac_is_not_an_answer(self):
        passed, _, runs = self.small(36, lambda folder, log: 1)
        self.assertEqual((passed, runs), (False, [None]))

    def test_the_variable_is_the_one_the_example_reads(self):
        source = (REPOSITORY / "crates/llm/mlx-llm/examples/run_conversations.rs").read_text(encoding="utf-8")
        self.assertIn(f'MLX_LIMIT: &str = "{acceptance.MLX_LIMIT_ENV}"', source)

    def test_a_small_table_is_not_judged_by_the_process_footprint(self):
        """A q4 table is smaller than the buffers MLX keeps, so only what MLX holds can show it."""
        record = good_record()
        run = {"weight_bytes": WEIGHTS, "shard_bytes": WEIGHTS + 11 * GIB,
               "guard": {"max_process_lifetime_max_bytes": WEIGHTS + 16 * GIB}}
        self.assertTrue(acceptance.check(record, run)["passed"])
        for conversation in record["conversations"]:
            for entry in conversation["replies"]:
                entry["sample"]["memory_before_bytes"] += 11 * GIB
        failed = [c["check"] for c in acceptance.check(record, run)["checks"] if not c["passed"]]
        self.assertEqual(failed, ["memory: after a request, the model holds its weights and not the n-gram table"])


#: `cuda_card_holder.py` on a card of 96 GiB whose other users' memory is in a file.
FAKE_HOLDER = """
import contextlib, ctypes, sys
from pathlib import Path
sys.path.insert(0, {repository!r})
from scripts.release import cuda_card_holder as holder

others, log = Path({others!r}), Path({log!r})
held = 2 << 28  # its context


def amount():
    while not (text := others.read_text()):  # the test is writing it
        pass
    return text


class Cuda:
    def __getattr__(self, name):
        def call(*args):
            global held
            if name == "cuMemGetInfo_v2":
                args[0]._obj.value = (96 << 30) - held - int(amount())
                args[1]._obj.value = 96 << 30
            elif name == "cuMemAlloc_v2":
                held += args[1].value
            return {fails!r} == name and 2
        return call


@contextlib.contextmanager
def on_card(adapter, pid):
    assert adapter == "adapter of GPU-1"
    yield lambda: (1, held - {moved_out})


ctypes.WinDLL = lambda name, winmode: Cuda()
holder.wddm._adapter = "adapter of {{}}".format
holder.wddm._query = on_card
holder.SETTLE_SECONDS = 0.2
holder.main(sys.argv[1], int(sys.argv[2]))
log.write_text("ended")
"""


class FakeJob:
    def assign_and_resume(self, child):
        pass


class SmallCardTests(unittest.TestCase):
    """`run` with `card_free_gib`, with the real holder on a stand-in for the CUDA driver."""

    ESTIMATE = {"device_required_bytes": 20 * GIB}
    LOAD = ("load: invalid request: load admission: loading this model requires an estimated 9 bytes of resident "
            "weights and load-time conversions but only 8 bytes are available")
    REQUEST = ("turn 0 round 0: generate failed: invalid request: request requires an estimated 9 bytes of native "
               "workspace but only 8 bytes are available")

    def play(self, free, use, others=5 * GIB, moved_out=0, fails="", dedicated=66 * GIB, shared=GIB // 4):
        """`use` is called for each run with its folder and the file of what others than the holder use. Returns
        whether it passed, and each folder's summary and text. Windows says the run had `dedicated` and `shared`."""
        document, scenario = plan({"model": "/tiers/q4", "conversations": ["describe"], "card_free_gib": free})
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            output, used, script = root / "output", root / "used", root / "holder.py"
            output.mkdir()
            script.write_text(FAKE_HOLDER.format(
                repository=str(REPOSITORY), others=str(used), log=str(root / "log"), moved_out=moved_out, fails=fails),
                encoding="utf-8")
            acceptance.write_json(output / "plan.json", document)
            acceptance.write_json(output / "scenario.json", scenario)
            used.write_text(str(others), encoding="utf-8")
            self.claims, self.holders, self.told = [], [], []
            looked = threading.Event()

            @contextlib.contextmanager
            def counter(adapter, pid, usage="Dedicated Usage"):
                self.assertEqual((adapter, pid), (self.ESTIMATE, 17))
                values = iter([shared if usage == "Shared Usage" else dedicated, 5])

                def read():
                    value = next(values, None)
                    if value is None:
                        looked.set()
                        raise OSError("it ended")
                    return [1, value]
                yield read

            def claim(folder, required, wait):
                self.claims.append(required)
                return {"index": 1, "uuid": "GPU-1", "free_mib": 91 * 1024}, mock.MagicMock(), {}

            def execute(name, command, folder, deadline, job):
                self.assertEqual(command[1:3], ["run", str(output / "tier")])
                (folder / "run.stderr.log").write_text("", encoding="utf-8")
                self.told.append(int(acceptance.os.environ[acceptance.ADMISSION_ENV]))
                looked.clear()
                job().assign_and_resume(mock.Mock(pid=17))
                self.assertTrue(looked.wait(30))
                return {"returncode": use(folder, used) or 0}

            popen = acceptance.subprocess.Popen

            def start(*args, **kwargs):
                self.holders.append(popen(*args, **kwargs))
                return self.holders[-1]
            estimate = mock.Mock(stdout=json.dumps(self.ESTIMATE))
            with mock.patch.object(acceptance.speculative_bench_campaign, "claim_card", claim), \
                    mock.patch.object(acceptance.veda_cuda_guard, "execute_owned", execute), \
                    mock.patch.object(acceptance.subprocess, "run", return_value=estimate), \
                    mock.patch.object(acceptance.subprocess, "Popen", start), \
                    mock.patch.object(acceptance, "HOLDER", script), \
                    mock.patch.object(acceptance.wddm, "_query", counter), \
                    mock.patch("scripts.media_campaign_windows.WindowsJob", FakeJob), \
                    mock.patch.object(acceptance, "RELEASE_SECONDS", 0), \
                    mock.patch.object(acceptance, "snapshot_bytes", return_value=RUN), \
                    mock.patch.dict("os.environ"), mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                acceptance.os.environ.pop("GITHUB_STEP_SUMMARY", None)
                passed = acceptance.run(output, output / "tier", Path("binary"), 1, 1)
                self.assertNotIn(acceptance.ADMISSION_ENV, acceptance.os.environ)
            folders = [output / f"card-{gib}-gib" for gib in document["card_free_gib"]]
            return passed, [(acceptance.read_json(f / "summary.json"), (f / "summary.md").read_text(encoding="utf-8"))
                            for f in folders if (f / "summary.json").is_file()]

    def record(self):
        """The record of a run whose driver told it of twice what it held."""
        record = good_record()
        del record["conversations"][1]
        return record | {"load": {"fallbacks": ["cuda_graphs: no"]}, "token_embedding_on_host": True,
                         "vision_encoder_loaded_at_the_end": False,
                         "driver_used_bytes_before_load": 2 * GIB, "driver_used_bytes_peak": 2 * GIB + 2 * WEIGHTS,
                         "admission_told_bytes": [self.told[-1], self.told[-1] - 19 * GIB]}

    def test_a_list_is_played_on_one_tier_and_says_what_each_card_does(self):
        def use(folder, used):
            gib = float(folder.name.split("-")[1])
            if gib == 21.5:
                (folder / "run.stderr.log").write_text(f'Error: "{self.LOAD}"\n', encoding="utf-8")
                return 1
            record = self.record()
            if gib == 22.5:
                record["load"]["fallbacks"].append("mtp: no room for the head (x)")
                record["proposers"].remove("mtp")
                record["conversations"][0].update(error=self.REQUEST, replies=[])
            else:
                record["conversations"][0]["replies"][0]["decode"].update(proposer="none", fallbacks=[
                    "speculative: drafting with the MTP head did not fit this request's memory; resolved without it"])
                held, _ = used.read_text(encoding="utf-8"), used.write_text(str(20 * GIB), encoding="utf-8")
                time.sleep(0.3)  # the holder looks every 0.05 s
                used.write_text(held, encoding="utf-8")
            acceptance.write_json(folder / "record.json", record)

        passed, results = self.play([23.5, 22.5, 21.5], use)
        self.assertFalse(passed)
        self.assertEqual(self.claims, [int((gib + 1) * GIB) for gib in (23.5, 22.5, 21.5)])
        (plays, text), (request, request_text), (load, load_text) = results

        self.assertTrue(plays["passed"], plays["checks"])
        self.assertTrue(text.startswith("## Qwen4 acceptance: PASS with 23.5 GiB of the card free\n"))
        card = plays["card"]
        free = card["free_bytes"]
        self.assertEqual(free["asked for"], 23.5 * GIB)
        self.assertEqual(free["before the holder took its part"], 91 * GIB)
        self.assertEqual(free["left by the holder"], 23.5 * GIB)
        self.assertEqual(free["at the lowest during the run"], 8.5 * GIB)  # 15 GiB more in use
        self.assertEqual(free["after the run"], 23.5 * GIB)
        self.assertEqual((card["loaded"], card["refused"], card["mtp_head_loaded"]), (True, {}, True))
        self.assertEqual(card["replies_without_the_loaded_mtp_head"], ["describe 0.0"])
        self.assertEqual(card["replies_drafted_with_the_mtp_head"], [])
        self.assertIs(card["description_correct"], True)
        # The holder's CUDA context of 0.5 GiB is what the run's takes.
        self.assertEqual(self.told, [int((gib - 0.5) * GIB) for gib in (23.5, 22.5, 21.5)])
        self.assertEqual(card["admission_told_bytes"], [23 * GIB, 4 * GIB])
        self.assertEqual(load["card"]["admission_told_bytes"], [21 * GIB])
        self.assertEqual((card["dedicated_peak_bytes"], card["shared_peak_bytes"]), (66 * GIB, GIB // 4))
        self.assertEqual(plays["memory"]["reported_by_windows_dedicated_peak_bytes"], 66 * GIB)
        self.assertEqual(plays["memory"]["reported_by_the_driver_peak_bytes"], 2 * WEIGHTS)
        for line in ("| the description is correct | yes |", "| peak on the card, GiB | 66.00 |",
                     "| peak in system memory for the card, GiB | 0.25 |", "| describe 0.0: decode tok/s | 50.0 |",
                     "at the load and at each request, GiB | 23.00, 4.00 |"):
            self.assertIn(line, text)
        self.assertIs(card["token_embedding_in_system_ram"], True)
        self.assertIs(card["vision_encoder_freed"], True)
        self.assertEqual(plays["memory"]["peak_bytes"], WEIGHTS + 5 * GIB)
        self.assertEqual(plays["speed"][0]["decode_tok_s"], 50)

        self.assertIn("22.5 GiB of the card free: REFUSED", request_text)
        self.assertEqual(request["card"]["refused"], {"describe": self.REQUEST})
        self.assertEqual((request["passed"], request["card"]["run_again"]), (False, False))
        self.assertEqual((request["card"]["loaded"], request["card"]["mtp_head_loaded"]), (True, False))
        self.assertIsNone(request["card"]["vision_encoder_freed"])  # it never ran

        self.assertIn("21.5 GiB of the card free: REFUSED", load_text)
        self.assertIn("not loaded.", load_text)
        self.assertIn(self.LOAD, load["card"]["refused"]["load"])
        self.assertEqual((load["passed"], load["card"]["loaded"], load["card"]["run_again"]), (False, False, False))

    def test_a_run_of_a_card_whose_free_memory_changed_is_one_to_repeat(self):
        def uses(change):
            def use(folder, used):
                acceptance.write_json(folder / "record.json", self.record())
                used.write_text(str(int(5 * GIB + change * GIB)), encoding="utf-8")
            return use
        for use, options, expected in (
            (uses(0), {}, None),
            (uses(-0.4), {}, None),
            (uses(-1), {}, "23.50 GiB were free after the run"),
            (uses(1), {}, None),  # it worked in less
            (uses(0), {"moved_out": 2 * GIB}, "Windows had only 66.50 of the holder's 68.00 GiB on the card"),
            (uses(0), {"moved_out": GIB // 2}, "Windows did not show the holder's CUDA context"),
        ):
            with self.subTest(expected=expected, options=options):
                passed, [(summary, text)] = self.play(22.5, use, **options)
                self.assertEqual(passed, expected is None, summary["checks"])
                failed = [c for c in summary["checks"] if not c["passed"]]
                if expected:
                    self.assertEqual(len(failed), 1)
                    self.assertIn("run this again", failed[0]["check"])
                    self.assertIn(expected, failed[0]["observed"])
                    self.assertIn(": RUN THIS AGAIN", text)

        def refused_beside_another_job(folder, used):
            (folder / "run.stderr.log").write_text(f'Error: "{self.LOAD}"\n', encoding="utf-8")
            used.write_text(str(6 * GIB), encoding="utf-8")
            return 1
        _, [(summary, text)] = self.play(22.5, refused_beside_another_job)
        self.assertIn("only 21.50 GiB were free after the run", summary["checks"][-1]["observed"])
        self.assertIn(": RUN THIS AGAIN", text)

    def test_a_model_that_is_partly_in_system_memory_does_not_fit(self):
        def use(folder, used):
            acceptance.write_json(folder / "record.json", self.record())
        passed, [(summary, text)] = self.play(22.5, use, shared=3 * GIB)
        self.assertFalse(passed)
        self.assertEqual([(c["check"], c["observed"]) for c in summary["checks"] if not c["passed"]],
                         [("card: Windows kept the model on the card", 3 * GIB)])
        self.assertTrue(text.startswith("## Qwen4 acceptance: FAIL with 22.5 GiB of the card free\n"))
        self.assertEqual(summary["card"]["replies_drafted_with_the_mtp_head"], ["describe 0.0"])

        # Another process took part of the card.
        def beside_another(folder, used):
            use(folder, used)
            used.write_text(str(6 * GIB), encoding="utf-8")
        _, [(summary, text)] = self.play(22.5, beside_another, shared=3 * GIB)
        self.assertIn("only 21.50 GiB were free after the run", summary["checks"][-1]["observed"])
        self.assertIn(": RUN THIS AGAIN", text)

        # Windows' counters failed after a first reading.
        _, [(summary, text)] = self.play(22.5, use, dedicated=GIB, shared=0)
        self.assertEqual([c["observed"] for c in summary["checks"] if not c["passed"]],
                         ["not measured", "Windows' counters showed only 1.00 GiB of the model"])
        self.assertIn(": RUN THIS AGAIN", text)

    def test_a_run_that_dies_after_the_load_is_summarized_and_the_next_size_still_runs(self):
        def use(folder, used):
            record = self.record()
            if folder.name == "card-23.5-gib":
                record["conversations"] = []
                for key in ("admission_told_bytes", "token_embedding_on_host", "vision_encoder_loaded_at_the_end",
                            "driver_used_bytes_peak"):  # written at the end
                    del record[key]
            acceptance.write_json(folder / "record.json", record)
            return int(folder.name == "card-23.5-gib")
        passed, [(died, text), (played, _)] = self.play([23.5, 22.5], use)
        self.assertEqual((passed, died["passed"], played["passed"]), (False, False, True))
        self.assertEqual(died["card"]["admission_told_bytes"], [23 * GIB])
        self.assertIn("**FAIL**: the run ended without an error\n  - observed: exit code 1\n", text)

    def test_a_crash_is_not_an_answer(self):
        def crash(folder, used):
            (folder / "run.stderr.log").write_text("Error: DriverError(CUDA_ERROR_OUT_OF_MEMORY)", encoding="utf-8")
            return 1
        self.assertEqual(self.play(22.5, crash), (False, []))

    def test_the_holder_ends_whatever_happens(self):
        for error in (ZeroDivisionError, KeyboardInterrupt):
            def use(folder, used):
                self.assertIsNone(self.holders[0].poll())
                raise error
            with self.assertRaises(error):
                self.play(22.5, use)
            self.assertIsNotNone(self.holders[0].returncode)
        with self.assertRaisesRegex(RuntimeError, "cuMemAlloc_v2 returned CUDA error 2"):
            self.play(22.5, lambda folder, used: self.fail("the card is not held"), fails="cuMemAlloc_v2")

    def test_the_holder_ends_with_its_standard_input(self):
        """So it also ends when the process that started it is killed."""
        with tempfile.TemporaryDirectory() as root:
            used, log, script = (Path(root, name) for name in ("used", "log", "holder.py"))
            used.write_text("0", encoding="utf-8")
            script.write_text(FAKE_HOLDER.format(
                repository=str(REPOSITORY), others=str(used), log=str(log), moved_out=0, fails=""), encoding="utf-8")
            done = subprocess.run([sys.executable, "-I", str(script), "GPU-1", str(90 * GIB)], input=b"\n",
                                  stdout=subprocess.PIPE, check=True, timeout=60)
            self.assertEqual([json.loads(line)["free_bytes"] for line in done.stdout.splitlines()], [90 * GIB] * 2)
            self.assertEqual(log.read_text(encoding="utf-8"), "ended")

    def test_the_refusals_are_worded_as_core_llm_words_them(self):
        source = REPOSITORY / "crates/contracts/core-llm/src"
        for path, pattern in (("resource.rs", "loading this model requires an estimated"),
                              ("error.rs", "request requires an estimated"),
                              ("resource.rs", f'AVAILABLE_MEMORY_OVERRIDE: &str = "{acceptance.ADMISSION_ENV}"'),
                              ("speculative/adaptive.rs", acceptance.HEAD_LEFT_OUT)):
            self.assertIn(pattern, (source / path).read_text(encoding="utf-8"))
        self.assertTrue(acceptance.REFUSAL.search(self.LOAD) and acceptance.REFUSAL.search(self.REQUEST))

    def test_the_request_is_one_number_or_several(self):
        for key in ("card_free_gib", "mac_memory_gib"):
            self.assertEqual(plan({key: 22.5})[0][key], [22.5])
            for value in ([], "22", True, 2, 130, [22, 22], [22, None], [[22]], {}):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(acceptance.RequestError, key):
                    plan({key: value})
            for other in ({"profile": True}, {"reference_run": 1}):
                with self.assertRaisesRegex(acceptance.RequestError, f"{key} plays"):
                    plan({key: 22, **other})
        with self.assertRaisesRegex(acceptance.RequestError, "a request has one"):
            plan({"card_free_gib": 22, "mac_memory_gib": 32})


class PreparedTierTests(unittest.TestCase):
    def test_the_tier_is_what_runs_and_is_deleted_whatever_happens(self):
        with tempfile.TemporaryDirectory() as folder:
            output, scratch = Path(folder, "output"), Path(folder, "scratch")
            output.mkdir()
            (output / "config.json").write_text("{}", encoding="utf-8")
            document = {"snapshot": str(output), "prepare": "q4"}
            acceptance.write_json(output / "plan.json", document)
            commands = []

            def prepare(command, check):
                commands.append(command)
                Path(command[-2]).mkdir()
            with mock.patch.object(acceptance.subprocess, "run", prepare), mock.patch("sys.stdout"), \
                    mock.patch.object(acceptance.sys, "platform", "win32"), \
                    mock.patch.object(acceptance, "headroom") as headroom:
                with self.assertRaises(ZeroDivisionError):
                    with acceptance.snapshot_to_run(output, Path("preparer"), scratch) as snapshot:
                        self.assertTrue(snapshot.is_dir())
                        self.assertEqual(commands, [["preparer", str(output), str(snapshot), "q4"]])
                        raise ZeroDivisionError
                self.assertFalse(snapshot.exists())
                headroom.assert_called_once_with(scratch, 34)
                del document["prepare"]
                acceptance.write_json(output / "plan.json", document)
                with acceptance.snapshot_to_run(output, Path("preparer"), scratch) as snapshot:
                    self.assertEqual(snapshot, output)
            self.assertEqual(len(commands), 1)


class LocalCopyTests(unittest.TestCase):
    def test_a_request_asks_for_a_copy_of_the_model_itself(self):
        self.assertIs(plan({"local_copy": True, "reference_run": 1})[0]["local_copy"], True)
        self.assertNotIn("local_copy", plan({"local_copy": False})[0])
        for request in ({"local_copy": 1}, {"local_copy": "true"}, {"local_copy": True, "prepare": "q4"}):
            with self.subTest(request), self.assertRaisesRegex(acceptance.RequestError, "local_copy must"):
                plan(request)

    def test_the_copy_is_what_runs_and_the_summary_names_its_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            output, scratch = Path(folder, "output"), Path(folder, "scratch")
            output.mkdir()
            (output / "config.json").write_text("{}", encoding="utf-8")
            acceptance.write_json(output / "plan.json", {"snapshot": str(output), "local_copy": True})
            with mock.patch("sys.stdout"), \
                    acceptance.snapshot_to_run(output, Path("preparer"), scratch) as snapshot:
                self.assertEqual(snapshot, scratch / "output")
                self.assertTrue((snapshot / "config.json").is_file())
                self.assertIn("kind", acceptance.snapshot_bytes(snapshot)["storage"])
            self.assertFalse(snapshot.exists())
            acceptance.write_json(output / "plan.json", {"model": acceptance.OFFICIAL, "local_copy": True})
            acceptance.write_json(output / "scenario.json", {"conversations": [{"id": "describe"}]})
            with self.assertRaisesRegex(acceptance.RequestError, "local_copy is of a run of the engine"):
                acceptance.run_reference(output, 1, 1)
        text = acceptance.markdown({"model": "m", "load_seconds": 3.0, **acceptance.check(good_record(), RUN),
                                    "storage": {"kind": "internal SSD", "mount": "/data"}})
        self.assertIn("loaded in 3 s. Its storage: internal SSD (/data).", text)


class ReferenceTests(unittest.TestCase):
    """Six prompt tokens, two of them the image, and a reply of three."""

    def compare(self, change=lambda reference, ours: None, tokens=(7, 8, 9), pixels=(0.5, -0.5)):
        ids = [1, 2, 5, 5, 3, 4, 7, 8, 9]
        top_ids = [[token, 30, 31, 32, 33] for token in [2, 5, 5, 3, 4, 7, 8, 9, 6]]
        rows = [[20.0, 19.0, 10.0, 9.0, 8.0] for _ in ids]
        reference = {
            "conversation": "describe", "ids": ids, "positions": [list(range(9))] * 3, "image": [2, 4],
            "greedy": [7, 8, 9], "greedy_gaps": [1.0] * 3, "top_ids": top_ids, "top": rows,
            "eager": [[value + 0.125 for value in row] for row in rows], "cached": rows[5:8],
            "bf16_feature_error": 0.01,
        }
        ours = {"ids": ids, "positions": reference["positions"], "best": [row[0] for row in top_ids],
                "best_logit": [20.0] * 9, "at_top": rows}
        reference, ours = copy.deepcopy(reference), copy.deepcopy(ours)
        change(reference, ours)
        checks = {}
        with tempfile.TemporaryDirectory() as folder:
            folders = Path(folder, "reference"), Path(folder, "trace")
            for path, values in zip(folders, ((0.5, -0.5), pixels)):
                path.mkdir()
                for name in ("pixels.f32", "features.f32"):
                    data = values if name == "pixels.f32" else (0.5, -0.5)
                    (path / name).write_bytes(struct.pack("<2f", *data))
            result = acceptance.compare_reference(
                reference, ours, list(tokens), folders,
                lambda name, passed, observed: checks.update({name: bool(passed)}))
        return result, [name for name, passed in checks.items() if not passed]

    def test_the_same_run_passes_every_stage(self):
        result, failed = self.compare(tokens=(7, 8, 9, 10, 11))
        self.assertEqual(failed, [])
        self.assertTrue(result["same_tokens"])
        self.assertEqual([row["positions"] for row in result["regions"].values()], [2, 2, 1, 4])
        text = "\n".join(acceptance.reference_markdown(result))
        self.assertIn("all 3 greedy tokens", text)
        self.assertIn("Allowed: 0.5000", text)  # the reference's eager logits are 0.125 higher

    def test_a_failure_names_the_first_stage_that_differs(self):
        _, failed = self.compare(pixels=(0.5, -0.4))
        self.assertEqual(failed, ["reference: the same pixels"])

        def other_id(_, ours):
            ours["ids"][1] = 99
        result, failed = self.compare(other_id)
        self.assertEqual(failed, ["reference: the same token ids"])
        self.assertIn("Not comparable", "\n".join(acceptance.reference_markdown(result)))

        def other_logits(_, ours):
            ours["at_top"] = [[value + 2 for value in row] for row in ours["at_top"]]
        _, failed = self.compare(other_logits)
        self.assertEqual(failed, ["reference: logits within four times transformers' own rounding"])

    def test_a_different_token_is_reported_with_its_gap_and_passes_only_within_rounding(self):
        result, failed = self.compare(tokens=(7, 30, 9))
        self.assertEqual(len(failed), 1)
        self.assertIn("greedy tokens", failed[0])
        difference = result["difference"]
        self.assertEqual((difference["step"], difference["position"]), (1, 6))
        self.assertEqual(difference["gap_in_transformers"], 1.0)

        def close_call(reference, _):
            reference["top"][6][1] = 19.9
            reference["eager"][6][1] = 20.025
        result, failed = self.compare(close_call, tokens=(7, 30, 9))
        self.assertEqual(failed, [])
        self.assertFalse(result["same_tokens"])
        self.assertIn("first differ at token 1", "\n".join(acceptance.reference_markdown(result)))

        _, failed = self.compare(close_call, tokens=(7, 29, 9))  # not among transformers' five best
        self.assertEqual(len(failed), 1)
        _, failed = self.compare(tokens=(7, 8))  # a reply that stopped early
        self.assertEqual(len(failed), 1)

    def test_only_the_official_describe_request_has_a_reference(self):
        document, _ = plan({"reference_run": 123})
        self.assertEqual(document["reference_run"], "123")
        for request in ({"reference_run": "1; x"}, {"reference_run": 1, "conversations": ["chat"]},
                        {"reference_run": 1, "model": f"hub:a/b@{'0' * 40}"}):
            with self.assertRaises(acceptance.RequestError):
                plan(request)

    def test_a_reference_is_recorded_of_the_official_describe_request_only(self):
        def record(request):
            with tempfile.TemporaryDirectory() as folder:
                output = Path(folder)
                document, scenario = plan(request)
                acceptance.write_json(output / "plan.json", document)
                acceptance.write_json(output / "scenario.json", scenario)
                return acceptance.run_reference(output, 1, 1)
        with mock.patch.object(acceptance, "snapshot_of", side_effect=InterruptedError):
            for request in ({"model": f"hub:a/b@{'0' * 40}"}, {"prepare": "q4"}, {"conversations": ["chat"]}):
                with self.subTest(request=request), self.assertRaisesRegex(acceptance.RequestError, "official bf16"):
                    record(request)
            with self.assertRaises(InterruptedError):  # goes on to the snapshot
                record({"conversations": ["describe"]})

    def test_the_device_needs_room_for_the_weights_without_the_table_and_the_mtp_head(self):
        header = {"__metadata__": {}, "a": {"data_offsets": [0, 10]}, "mtp.b": {"data_offsets": [10, 30]},
                  "x.ngram_embedding.shard_0.weight": {"data_offsets": [30, 70]}}
        text = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text)
            self.assertEqual(acceptance.weight_bytes(Path(folder)), 10)


if __name__ == "__main__":
    unittest.main()
