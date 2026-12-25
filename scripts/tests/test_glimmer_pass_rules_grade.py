"""The committed list, its order of work and the one confirmation, on synthetic numbers. No model runs."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_app_build as app_build
from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_build as build, glimmer_pass_rules_grade as grader
from scripts.ci import glimmer_pass_rules_native as native
from scripts.ci import glimmer_pass_rules_outcomes as outcomes, glimmer_second_inputs as inputs
from scripts.tests.test_glimmer_native import COORD, SOURCE, request as native_request
from scripts.tests.test_glimmer_pass_rules import frozen, info, measured
from scripts.tests.test_glimmer_pass_rules_native import field, training_request

SEALED, STARTED = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"


def entry(run_id):
    return dict(retained=dict(COORD, run_id=run_id), executable_sha256="e" * 64, outputs={"plan.json": "1" * 64}, limits=dict(draft=COORD))


def native_list(*runs, confirmations=(), **changes):
    return dict(dict(schema=grader.SCHEMA, source_sha=SOURCE, second_inputs=grader.SECOND_INPUTS, runs=[entry(run) for run in runs],
                     incomplete={}, confirmations=[entry(run) for run in confirmations]), **changes)


def inputs_of_build(**changes):
    empty = dict(toolchain={}, environment={}, prebuilt={}, reused=[])
    return {**{key: empty.get(key, "same") for key in build.KEYS}, **changes}


EXCUSED = dict(retained=dict(COORD, run_id=4), reason="the job was cancelled")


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
    return dict(dict(run_id=run_id, request=request, binary=binary, build_inputs=inputs_of_build(), was_accepted=accepted, started_at=STARTED,
                     graded=graded, sealed_at=dict(draft=SEALED, adapter=SEALED)), **changes)


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                    "-c", "core.hooksPath=/dev/null", *args], cwd=root, check=True, capture_output=True)


def repository(root):
    git(root, "init", "-q")


def save(root):
    git(root, "add", "-A")
    git(root, "commit", "-qm", "x")
    return grader.git(root, "rev-parse", "HEAD")


class CommittedList(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        repository(self.root)
        self.save(native_list(1, 2))

    def save(self, value, commit=False):
        self.path = self.root / outcomes.LIST
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(value), encoding="utf-8")
        return save(self.root) if commit else None

    def read(self):
        return grader.committed(self.root)

    def test_nothing_is_graded_before_the_commit(self):
        with self.assertRaises((ValueError, subprocess.CalledProcessError)):
            self.read()
        self.save(native_list(9), commit=True)
        self.read()
        self.save(native_list(1))
        with self.assertRaisesRegex(ValueError, "commit the list"):
            self.read()

    def test_only_a_confirmation_may_be_added(self):
        self.save(native_list(1, 2), commit=True)
        _, first, _ = self.read()
        self.save(native_list(1, 2, confirmations=[3]), commit=True)
        value, still, _ = self.read()
        self.assertEqual((still, len(value["confirmations"])), (first, 1))
        for changed in (native_list(1), native_list(1, 2, 3), native_list(1, 2, incomplete=[EXCUSED])):
            self.save(changed, commit=True)
            with self.assertRaisesRegex(ValueError, "changed after its commit"):
                self.read()

    def test_a_malformed_list_is_refused(self):
        for changed in (native_list(), native_list(1, 1), native_list(1, second_inputs={}), native_list(1, extra=1),
                        native_list(1, confirmations=[2]), native_list(1, runs=[dict(entry(1), note="x")]),
                        native_list(1, incomplete={"4": "later"}), native_list(1, incomplete=[dict(EXCUSED, reason=" ")]),
                        native_list(4, incomplete=[EXCUSED])):
            with tempfile.TemporaryDirectory() as temporary:
                self.root = Path(temporary).resolve()
                repository(self.root)
                self.save(changed, commit=True)
                with self.assertRaises(ValueError):
                    self.read()

    def test_the_permission_must_not_postdate_the_list(self):
        self.save(native_list(1), commit=True)
        _, first, _ = self.read()
        self.assertFalse(grader.permission_recorded(first, self.root))
        record = dict(schema=inputs.PERMISSION_SCHEMA, granted_by="synthetic test owner", granted_on="2000-01-01",
                      token_ids_sha256=inputs.TRAINING_SHA256, limit_seeds=list(range(1, 9)), purpose=inputs.PURPOSE, statement="synthetic")
        path = self.root / inputs.PERMISSION
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        save(self.root)
        self.assertFalse(grader.permission_recorded(first, self.root))
        head = grader.git(self.root, "rev-parse", "HEAD")
        self.assertTrue(grader.permission_recorded(head, self.root))

    def test_every_run_at_the_commit_is_listed(self):
        grader.require_complete(native_list(1, 2), {(1, 1), (2, 1)})
        grader.require_complete(native_list(1, incomplete=[EXCUSED]), {(1, 1), (4, 1)})
        # A second attempt of a listed run is a run of its own.
        for other in ((3, 1), (1, 2)):
            with self.assertRaisesRegex(ValueError, "omits native runs"):
                grader.require_complete(native_list(1, 2), {(1, 1), (2, 1), other})

    def test_a_new_list_follows_a_fix(self):
        source = self.save(native_list(1), commit=True)
        self.save(native_list(1, source_sha=source), commit=True)
        with self.assertRaises(ValueError):
            self.read()  # SOURCE is no ancestor of the new commit.
        with patch.object(outcomes, "ancestor", return_value=True):
            self.assertEqual(self.read()[2], [SOURCE])

    def test_a_deleted_list_is_noticed(self):
        self.save(native_list(1), commit=True)
        self.path.unlink()
        save(self.root)
        self.save(native_list(2), commit=True)
        with self.assertRaisesRegex(ValueError, "deleted the list"):
            self.read()

    def test_runs_are_found_by_their_artifacts(self):
        pages = {1: [dict(id=run, status="completed") for run in range(1, 21)], 2: [dict(id=21, status="completed"), dict(id=22, status="queued")]}
        names = {3: f"glimmer-draft-native-diagnostic-{SOURCE}-3-1", 21: f"glimmer-adapter-{SOURCE}-21-1", 22: f"glimmer-draft-{SOURCE}-22-1"}

        def api(path):
            if path.startswith("workflows/"):
                return dict(workflow_runs=pages[int(path.rsplit("=", 1)[1])])
            run_id = int(path.split("/")[1])
            return dict(artifacts=[dict(name=names.get(run_id, "logs")), dict(name="x" + names.get(run_id, ""))])

        with patch.object(grader.bf16, "api", api):
            self.assertEqual(grader.native_runs(SOURCE), {(3, 1), (21, 1)})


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


    def test_a_graded_run_carries_its_build_inputs(self):
        opened = (dict(kind=native.TRAINING, accepted=False, build_inputs=inputs_of_build()), dict(request=training_request()), {})
        with tempfile.TemporaryDirectory() as temporary:
            rows = Path(temporary) / "retained/rows"
            rows.mkdir(parents=True)
            for name in native.TRAINING_FILES:
                (rows / name).touch()
            with patch.object(grader, "open_run", return_value=opened), patch.object(grader.subprocess, "run"), \
                    patch.object(native, "bind_or_name", return_value={}), patch.object(native, "invalid", return_value=True), \
                    patch.object(native, "not_graded", return_value={}), patch.object(native, "recheck"):
                value = grader.grade_run(dict(entry(1), limits=dict(training=COORD)), Path(temporary), SOURCE, "first")
        self.assertEqual(value["build_inputs"], inputs_of_build())


class Confirmation(unittest.TestCase):
    def result(self, value=6., others=None, **changes):
        comparison = rules.grade("draft", frozen(), dict(a=measured(1.), b=measured(value)), **changes)
        return dict(comparison=comparison, others=others or dict(candidates=False))

    def confirm(self, first=None, second=None, **changes):
        value = dict(first_build=inputs_of_build(), second_build=inputs_of_build(), campaign_valid=True, sealed_before_run=True)
        return grader.confirmation(first or self.result(), second or self.result(1.), **{**value, **changes})["status"]

    def test_one_clean_confirmation(self):
        self.assertEqual(self.confirm(), "refused, then confirmed")
        self.assertEqual(grader.confirmation(self.result(), first_build=None)["status"], "refused, may be confirmed once")

    def test_the_factor_is_inclusive(self):
        self.assertEqual(grader.may_confirm(self.result(7.5)), [])
        self.assertTrue(grader.may_confirm(self.result(math.nextafter(7.5, 8.))))

    def test_only_scores_with_a_limit_can_be_confirmed(self):
        self.assertTrue(grader.may_confirm(self.result(others=dict(verify_witnesses=True))))
        self.assertTrue(grader.may_confirm(self.result(refusals=["missing file"])))
        self.assertTrue(grader.may_confirm(self.result(1.)))
        value = frozen(table=dict(a=info(), b=info()))
        value["scales"]["a"]["exact"] = True
        changed = rules.grade("draft", value, dict(a=measured(0., False), b=measured(1.)))
        self.assertTrue(any("exact unit" in reason for reason in grader.may_confirm(dict(comparison=changed, others={}))))

    def test_every_other_condition_is_needed(self):
        for changes in (dict(second_build=inputs_of_build(sources="other")), dict(second_build=None), dict(first_build=None), dict(campaign_valid=False), dict(sealed_before_run=False),
                        dict(attempts=2), dict(permission=False), dict(second=self.result(5.1)),
                        dict(second=self.result(1., dict(candidates=True)))):
            self.assertEqual(self.confirm(**changes), "refused", changes)


class Standing(unittest.TestCase):
    """A refusal stands until a fix or a confirmation closes it."""
    GROUP = "candle-cuda draft int4 w4a16"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        repository(self.root)
        self.base = self.commit("crates/x.rs", "broken")
        self.docs = self.commit("docs/x.md", "text")
        self.fix = self.commit("crates/x.rs", "fixed")
        git(self.root, "checkout", "-q", "-b", "side", self.base)
        self.side = self.commit("crates/y.rs", "other")
        self.refusal = dict(group=self.GROUP, source_sha=self.base, code_sha256=outcomes.code(self.base, self.root), run_id=7, run_attempt=1)

    def commit(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return save(self.root)

    def standing(self, source, refusal=None, **known):
        value = dict(dict(refused=[], fixed=[], confirmed=[]), **known)
        return outcomes.standing([self.GROUP], source, [refusal or self.refusal], value, self.root)

    def test_it_reaches_the_same_code_and_every_descendant(self):
        for source in (self.base, self.docs, self.fix, self.side):
            with self.assertRaisesRegex(outcomes.Stands, "run 7, and that refusal stands"):
                self.standing(source)
        aside = dict(self.refusal, source_sha=self.side, code_sha256=outcomes.code(self.side, self.root))
        self.standing(self.fix, aside)
        self.standing(self.base, dict(aside, source_sha="9" * 40))
        with self.assertRaises(outcomes.Stands):
            # An unknown commit with the same native code counts too.
            self.standing(self.fix, dict(aside, source_sha="9" * 40, code_sha256=outcomes.code(self.fix, self.root)))
        self.standing(self.fix, dict(self.refusal, group="mlx draft int4 w4a16"))

    def test_only_a_named_code_change_fixes_it(self):
        fixed = dict(group=self.GROUP, runs=[7], commit=self.fix, defect="synthetic")
        self.standing(self.fix, fixed=[fixed])
        for source, entry in ((self.docs, fixed), (self.side, fixed), (self.fix, dict(fixed, runs=[8])), (self.fix, dict(fixed, commit=self.docs)),
                              (self.fix, dict(fixed, commit=self.base)), (self.fix, dict(fixed, group="other"))):
            with self.assertRaises(outcomes.Stands, msg=str(entry)):
                self.standing(source, fixed=[entry])

    def test_a_confirmation_closes_it_visibly(self):
        entry = dict(group=self.GROUP, runs=[7], confirmation_runs=[9])
        self.assertEqual(self.standing(self.base, confirmed=[entry]), {self.GROUP: [entry]})
        with self.assertRaises(outcomes.Stands):
            self.standing(self.base, confirmed=[dict(entry, runs=[8])])

    def test_a_job_reads_published_and_committed_refusals(self):
        with patch.object(outcomes, "published", return_value=[self.refusal]), self.assertRaises(outcomes.Stands):
            outcomes.require_open([self.GROUP], self.base, self.root)
        with patch.object(outcomes, "published", return_value=[]):
            self.assertEqual(outcomes.require_open([self.GROUP], self.base, self.root), {self.GROUP: []})
            (self.root / outcomes.LIST).parent.mkdir(parents=True)
            (self.root / outcomes.LIST).write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(outcomes.Stands, "Grade the list and commit both"):
                outcomes.require_open([self.GROUP], self.base, self.root)
            value = dict(schema=outcomes.SCHEMA, list_sha256=grader.quant.file_digest(self.root / outcomes.LIST), refused=[], fixed=[], confirmed=[])
            path = self.root / outcomes.OUTCOMES
            path.write_text(json.dumps(value), encoding="utf-8")
            outcomes.require_open([self.GROUP], self.base, self.root)
            path.write_text(json.dumps(dict(value, refused=[self.refusal])), encoding="utf-8")
            with self.assertRaises(outcomes.Stands):
                outcomes.require_open([self.GROUP], self.base, self.root)

    def test_the_artifact_of_a_refusal_is_read_back(self):
        environ = dict(RUNNER_TEMP=str(self.root), GITHUB_RUN_ID="7", GITHUB_RUN_ATTEMPT="1")
        document = dict(request=dict(source_sha=self.base))
        with patch.dict(outcomes.os.environ, environ), patch.object(outcomes, "code", return_value="d" * 64):
            outcomes.record(document, dict(draft=self.GROUP), [])
            self.assertFalse((self.root / "glimmer-pass-rules-refusal-7-1").exists())
            outcomes.record(document, dict(draft=self.GROUP), ["draft"])
        item = dict(id=3, name=outcomes.ARTIFACT, expired=False, workflow_run=dict(id=7, head_sha=self.base))

        def download(_, path, __):
            with zipfile.ZipFile(path, "w") as archive:
                archive.write(self.root / "glimmer-pass-rules-refusal-7-1" / outcomes.FILE, outcomes.FILE)
            item["digest"] = "sha256:" + grader.quant.file_digest(path)
            return grader.quant.file_digest(path)

        with patch.object(outcomes.bf16, "api", return_value=dict(artifacts=[item])), patch.object(outcomes.variants, "download", side_effect=download):
            self.assertEqual(outcomes.published(), [dict(self.refusal, code_sha256="d" * 64)])
            item["workflow_run"] = dict(id=8, head_sha=self.base)
            with self.assertRaisesRegex(ValueError, "another run"):
                outcomes.published()
            item["expired"] = True
            with self.assertRaisesRegex(outcomes.Stands, "expired"):
                outcomes.published()
            self.assertEqual(outcomes.published({8}), [])

    def test_the_list_keeps_a_refusal_from_elsewhere_and_writes_the_next_outcomes(self):
        value = dict(native_list(1, 2), source_sha=self.base)
        builds = grader.decide([run(1), run(2, result(6.))], [], False)
        with patch.object(outcomes, "published", return_value=[self.refusal]):
            previous, other = grader.honor(builds, value, self.root)
            self.assertEqual(builds[self.GROUP]["status"], "refused")
            self.assertIn("run 7", builds[self.GROUP]["earlier_refusal"])
        text = grader.next_outcomes(builds, value, "0" * 64, previous, other, self.root)
        self.assertEqual([(entry["run_id"], entry["source_sha"]) for entry in text["refused"]], [(7, self.base), (2, self.base)])
        # One of its own runs is regraded here, so its published refusal does not count twice.
        builds = grader.decide([run(1), run(2, result(6.))], [run(9)], False)
        with patch.object(outcomes, "published", return_value=[dict(self.refusal, run_id=2)]):
            previous, other = grader.honor(builds, value, self.root)
        self.assertEqual((builds[self.GROUP]["status"], other), (native.CONFIRMED, []))
        text = grader.next_outcomes(builds, value, "0" * 64, previous, other, self.root)
        self.assertEqual(text["confirmed"], [dict(group=self.GROUP, runs=[2], confirmation_runs=[9])])
        path = self.root / outcomes.OUTCOMES
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(text, list_sha256=None)), encoding="utf-8")
        with patch.object(outcomes, "published", return_value=[]):
            self.assertEqual(outcomes.require_open([self.GROUP], self.base, self.root), {self.GROUP: text["confirmed"]})


class Excuses(unittest.TestCase):
    def check(self, kind="glimmer-draft-native", files=(), **changes):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)

            def download(_, root):
                (root / "rows").mkdir(parents=True)
                for name in files:
                    (root / "rows" / name).touch()
                return kind, False, []

            options = dict(dict(download=download, verify_retained=lambda *_: None), **changes)
            with patch.multiple(grader.misses, **options):
                return grader.excuse(dict(retained=COORD, reason="cancelled"), COORD["source_sha"], work)

    def broken(self, *_):
        raise ValueError("retained row bytes changed")

    def test_only_rows_that_fail_their_verification_excuse_a_run(self):
        value = self.check(verify_retained=self.broken)
        self.assertEqual((value["reason"], value["observed_failure"]), ("cancelled", "ValueError: retained row bytes changed"))
        with self.assertRaisesRegex(ValueError, "must be graded"):
            self.check()
        with self.assertRaisesRegex(ValueError, "retained row bytes changed"):
            # The same words from the transfer prove nothing about the rows.
            self.check(download=self.broken)

    def test_an_old_training_run_lacks_the_fp32_half(self):
        self.assertEqual(self.check(native.TRAINING, ("native.f32le", "receipt.json"))["observed_failure"], grader.REPEAT)
        with self.assertRaisesRegex(ValueError, "must be graded"):
            self.check(native.TRAINING, native.TRAINING_FILES)

    def test_another_source_is_no_excuse(self):
        with self.assertRaises(ValueError):
            grader.excuse(dict(retained=COORD, reason="x"), "0" * 40, Path("x"))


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

    def test_a_component_without_valid_limits_is_not_graded(self):
        both = native_request("draft", "candle-cuda", "int4", "w4a16-bf16kv")
        skipped = dict(status=native.NOT_GRADED, refused=None)
        value = self.status([run(1, dict(draft=result(6.), adapter=skipped), request=both)])
        self.assertEqual({item["component"]: item["status"] for item in value.values()},
                         dict(draft="refused, may be confirmed once", adapter=native.NOT_GRADED))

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
        for second in ([run(9, result(5.1))], [run(9, build_inputs=inputs_of_build(units="other"))], [run(9), run(10)], [run(9, started_at=SEALED)],
                       [dict(run(9), graded=None, sealed_at=None)],
                       [run(9, dict(draft=result(), adapter=result(8., "adapter")))]):
            self.assertEqual(self.status(near, second)[self.GROUP]["status"], "refused", second)
        unknown = [run(1, result(6.), build_inputs=None)]
        self.assertEqual(self.status(unknown, [run(9, build_inputs=None)])[self.GROUP]["status"], "refused")

    def test_another_binary_from_the_same_inputs_can_confirm(self):
        first, second = [run(1, result(6.))], [run(9, binary="f" * 64)]
        self.assertEqual(self.status(first, second)[self.GROUP]["status"], "refused, then confirmed")

    def test_a_confirmation_runs_the_kernels_of_the_refused_run(self):
        own = native_request("adapter", "mlx", "mlx_q8", "native-bf16kv", with_draft=False)
        older = dict(own, policy=app_build.OLDER_ADAPTER_POLICY)
        self.assertEqual(native.groups(own), native.groups(older))
        group = native.groups(own)["adapter"]

        def status(refused, second):
            first = [run(1, dict(adapter=result(6., "adapter")), request=refused)]
            return self.status(first, [run(9, dict(adapter=result(1., "adapter")), request=second)])[group]

        for request in (own, older):
            self.assertEqual(status(request, request)["status"], "refused, then confirmed")
        for refused, second in ((own, older), (older, own)):
            value = status(refused, second)
            self.assertEqual(value["status"], "refused")
            self.assertEqual(value["confirmation"]["reasons"], [grader.OTHER_KERNELS])
        # Both kinds share the refusal, and an accepted run of the other kind does not change that.
        accepted = run(2, dict(adapter=result(1., "adapter")), request=own)
        value = self.status([run(1, dict(adapter=result(6., "adapter")), request=older), accepted])[group]
        self.assertEqual(value["status"], "refused, may be confirmed once")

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
