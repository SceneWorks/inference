"""The committed list, its order of work and the one confirmation, on synthetic numbers. No model runs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_grade as grader, glimmer_pass_rules_native as native
from scripts.ci import glimmer_second_inputs as inputs
from scripts.tests.test_glimmer_native import COORD, SOURCE, request as native_request
from scripts.tests.test_glimmer_pass_rules import frozen, measured
from scripts.tests.test_glimmer_pass_rules_native import field, training_request

SEALED, STARTED = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"


def entry(run_id):
    return dict(retained=dict(COORD, run_id=run_id), executable_sha256="e" * 64, outputs={"plan.json": "1" * 64}, limits=dict(draft=COORD))


def native_list(*runs, confirmations=(), **changes):
    return dict(dict(schema=grader.SCHEMA, source_sha=SOURCE, second_inputs=grader.SECOND_INPUTS, runs=[entry(run) for run in runs],
                     incomplete={}, confirmations=[entry(run) for run in confirmations]), **changes)


def result(worst=1., component="draft", old=False, others=None):
    """worst is the score of unit b under limits of 5."""
    comparison = rules.grade("draft", frozen(), dict(a=measured(1.), b=measured(worst)))
    refused = comparison["refused"] or any((others or {}).values())
    return dict(kind=component, refused=refused, comparison=comparison, others=others or {},
                status="refused" if refused else native.ONLY_NEW if old else "accepted")


def run(run_id, graded=None, *, request=None, binary="e" * 64, accepted=False, **changes):
    request = request or native_request("draft", "candle-cuda", "int4", "w4a16-bf16kv", with_adapter=False)
    graded = graded or result()
    if "comparison" in graded:
        graded = dict(draft=graded)
    return dict(dict(run_id=run_id, request=request, binary=binary, was_accepted=accepted, started_at=STARTED,
                     graded=graded, sealed_at=dict(draft=SEALED, adapter=SEALED)), **changes)


class CommittedList(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = self.root / "list.json"
        self.git("init", "-q")
        self.save(native_list(1, 2))

    def git(self, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                        "-c", "core.hooksPath=/dev/null", *args], cwd=self.root, check=True, capture_output=True)

    def save(self, value, commit=False):
        self.path.write_text(json.dumps(value), encoding="utf-8")
        if commit:
            self.git("add", "-A")
            self.git("commit", "-qm", "x")

    def read(self):
        return grader.committed(self.path, self.root)

    def test_nothing_is_graded_before_the_commit(self):
        self.save(native_list(9), commit=True)
        other = self.root / "other.json"
        other.write_text(json.dumps(native_list(1)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "commit the list"):
            grader.committed(other, self.root)
        self.read()
        self.save(native_list(1))
        with self.assertRaisesRegex(ValueError, "commit the list"):
            self.read()

    def test_only_a_confirmation_may_be_added(self):
        self.save(native_list(1, 2), commit=True)
        _, first = self.read()
        self.save(native_list(1, 2, confirmations=[3]), commit=True)
        value, still = self.read()
        self.assertEqual((still, len(value["confirmations"])), (first, 1))
        for changed in (native_list(1), native_list(1, 2, 3), native_list(1, 2, incomplete={"4": "later"})):
            self.save(changed, commit=True)
            with self.assertRaisesRegex(ValueError, "changed after its commit"):
                self.read()

    def test_a_malformed_list_is_refused(self):
        for changed in (native_list(), native_list(1, 1), native_list(1, second_inputs={}), native_list(1, extra=1),
                        native_list(1, confirmations=[2]), native_list(1, runs=[dict(entry(1), note="x")])):
            with tempfile.TemporaryDirectory() as temporary:
                self.root = Path(temporary).resolve()
                self.path = self.root / "list.json"
                self.git("init", "-q")
                self.save(changed, commit=True)
                with self.assertRaises(ValueError):
                    self.read()

    def test_the_permission_must_not_postdate_the_list(self):
        self.save(native_list(1), commit=True)
        _, first = self.read()
        self.assertFalse(grader.permission_recorded(first, self.root))
        record = dict(schema=inputs.PERMISSION_SCHEMA, granted_by="synthetic test owner", granted_on="2000-01-01",
                      token_ids_sha256=inputs.TRAINING_SHA256, purpose=inputs.PURPOSE, statement="synthetic")
        path = self.root / inputs.PERMISSION
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-qm", "late")
        self.assertFalse(grader.permission_recorded(first, self.root))
        head = grader.git(self.root, "rev-parse", "HEAD")
        self.assertTrue(grader.permission_recorded(head, self.root))

    def test_every_run_at_the_commit_is_listed(self):
        grader.require_complete(native_list(1, 2), {1, 2})
        grader.require_complete(native_list(1, incomplete={"2": "the job was cancelled"}), {1, 2})
        with self.assertRaisesRegex(ValueError, r"\[3\]"):
            grader.require_complete(native_list(1, 2), {1, 2, 3})
        for bad in (dict(incomplete={"2": " "}), dict(incomplete={"1": "graded anyway"})):
            with self.assertRaises(ValueError):
                grader.require_complete(native_list(1, **bad), {1, 2})

    def test_runs_are_found_by_their_artifacts(self):
        pages = {1: [dict(id=run, status="completed") for run in range(1, 21)], 2: [dict(id=21, status="completed"), dict(id=22, status="queued")]}
        names = {3: f"glimmer-draft-native-diagnostic-{SOURCE}-3-1", 21: f"glimmer-adapter-{SOURCE}-21-1", 22: f"glimmer-draft-{SOURCE}-22-1"}

        def api(path):
            if path.startswith("workflows/"):
                return dict(workflow_runs=pages[int(path.rsplit("=", 1)[1])])
            run_id = int(path.split("/")[1])
            return dict(artifacts=[dict(name=names.get(run_id, "logs"))])

        with patch.object(grader.bf16, "api", api):
            self.assertEqual(grader.native_runs(SOURCE), {3, 21})


class OpenRun(unittest.TestCase):
    def listed(self, **changes):
        listed = dict(entry(1), **changes)
        record = dict(kind="glimmer-draft-native", files={"plan.json": "1" * 64}, executable_sha256="e" * 64)
        with patch.object(grader.misses, "download"), patch.object(grader.misses, "verify_retained", return_value=(record, {}, {})):
            return grader.open_run(listed, Path("x"))

    def test_only_the_listed_bytes_and_binary_are_graded(self):
        self.listed()
        for changes in (dict(outputs={"plan.json": "2" * 64}), dict(executable_sha256=None)):
            with self.assertRaisesRegex(ValueError, "committed output or binary"):
                self.listed(**changes)

    def test_an_entry_names_no_verdict(self):
        request = native_request("draft", "mlx", "bf16", "native-bf16kv", with_adapter=False)
        record = dict(kind="glimmer-draft-native", files={}, executable_sha256="e" * 64, accepted=False, misses=[1], failure="secret")
        with patch.object(grader.misses, "download"), \
                patch.object(grader.misses, "verify_retained", return_value=(record, dict(request=request), {})):
            value = grader.describe(COORD, dict(draft=COORD), Path("x"))
            with self.assertRaises(ValueError):
                grader.describe(COORD, {}, Path("x"))
        self.assertEqual(set(value), grader.ENTRY)

    def test_an_old_training_run_must_be_repeated(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / "retained/rows").mkdir(parents=True)
            for name in ("native.f32le", "receipt.json"):
                (work / "retained/rows" / name).write_text("{}", encoding="utf-8")
            opened = (dict(kind=native.TRAINING, accepted=False), dict(request=training_request()), {})
            with patch.object(grader, "open_run", return_value=opened), self.assertRaisesRegex(ValueError, "must be repeated"):
                grader.grade_run(dict(entry(1), limits=dict(training=COORD)), work, SOURCE, "first")

    def test_the_two_inputs_never_mix(self):
        second = training_request(pass_rules=field("second", training=COORD))
        for request, which in ((training_request(), "second"), (second, "first")):
            with patch.object(grader, "open_run", return_value=(dict(kind=native.TRAINING), dict(request=request), {})), \
                    self.assertRaisesRegex(ValueError, "first runs use the first input"):
                grader.grade_run(entry(1), Path("x"), SOURCE, which)


class Outcome(unittest.TestCase):
    GROUP = "candle-cuda draft int4 w4a16"

    def status(self, first, second=(), permission=False):
        return grader.decide(first, list(second), permission)

    def test_one_refused_run_refuses_the_build(self):
        value = self.status([run(1), run(2, result(8.)), run(3)])
        self.assertEqual(value[self.GROUP]["status"], "refused")
        self.assertEqual([item["status"] for item in value[self.GROUP]["runs"]], ["accepted", "refused", "accepted"])

    def test_builds_and_backends_are_separate(self):
        other = native_request("draft", "candle-cuda", "int4", "w4a8-bf16kv", with_adapter=False)
        mlx = native_request("draft", "mlx", "int4", "w4a16-q4kv", with_adapter=False)
        value = self.status([run(1), run(2, result(8.), request=other), run(3, request=mlx)])
        self.assertEqual({group: item["status"] for group, item in value.items()},
                         {self.GROUP: "accepted", "candle-cuda draft int4 w4a8": "refused", "mlx draft int4 w4a16": "accepted"})

    def test_earlier_verdicts_are_named(self):
        value = self.status([run(1, result(8.), accepted=True)])
        self.assertEqual(value[self.GROUP]["earlier_passes_now_refused"], [1])
        self.assertEqual(self.status([run(1, result(old=True)), run(2)])[self.GROUP]["status"], native.ONLY_NEW)

    def test_one_confirmation_can_close_a_refusal(self):
        first = [run(1, result(6.)), run(2)]
        self.assertEqual(self.status(first)[self.GROUP]["status"], "refused, may be confirmed once")
        self.assertEqual(self.status(first, [run(9)])[self.GROUP]["status"], "refused, then confirmed")

    def test_every_condition_of_the_confirmation_counts(self):
        near = [run(1, result(6.))]
        self.assertEqual(self.status([run(1, result(7.6))], [run(9)])[self.GROUP]["status"], "refused")
        self.assertEqual(self.status([run(1, result(6., others=dict(check="bad")))], [run(9)])[self.GROUP]["status"], "refused")
        # One of two refusals beyond the factor keeps the build refused.
        self.assertEqual(self.status([*near, run(2, result(7.6))], [run(9)])[self.GROUP]["status"], "refused")
        for second in ([run(9, result(5.1))], [run(9, binary="f" * 64)], [run(9), run(10)], [run(9, started_at=SEALED)],
                       [dict(run(9), graded=None, sealed_at=None)],
                       [run(9, dict(draft=result(), adapter=result(8., "adapter")))]):
            self.assertEqual(self.status(near, second)[self.GROUP]["status"], "refused", second)
        unknown = [run(1, result(6.), binary=None)]
        self.assertEqual(self.status(unknown, [run(9, binary=None)])[self.GROUP]["status"], "refused")

    def test_a_confirmation_needs_a_refused_build(self):
        for second in (run(9), run(9, request=native_request("draft", "mlx", "bf16", "native-bf16kv", with_adapter=False))):
            with self.assertRaisesRegex(ValueError, "was refused"):
                self.status([run(1)], [second])

    def test_training_also_needs_the_permission(self):
        request = training_request()
        first = run(1, request=request, graded=dict(training=result(6., "training")))
        second = run(9, request=request, graded=dict(training=result(1., "training")), sealed_at=dict(training=SEALED))
        group = "candle-cuda training bf16"
        self.assertEqual(self.status([first], [second])[group]["status"], "refused")
        self.assertIn("permission", self.status([first], [second])[group]["confirmation"]["reasons"][0])
        self.assertEqual(self.status([first], [second], True)[group]["status"], "refused, then confirmed")


if __name__ == "__main__":
    unittest.main()
