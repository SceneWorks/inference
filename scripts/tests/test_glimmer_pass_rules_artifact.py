"""The v3 campaign controller, report, sealed limits and readback, on synthetic toy outputs. No model runs."""
import contextlib
import copy
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_adapter_reference_formats as adapter_fmt, glimmer_pass_rules as rules
from scripts.ci import glimmer_draft_reference_formats as draft_fmt
from scripts.ci import glimmer_pass_rules_artifact as art, glimmer_pass_rules_reference as ctrl, glimmer_pass_rules_units as units
from scripts.ci import glimmer_pass_rules_rehearsal as rehearsal, glimmer_pass_rules_rows as custody
from scripts.ci import glimmer_pass_rules_verify as verifier, glimmer_second_inputs as inputs

SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, encoding="utf-8").strip()
COORDINATE = dict(source_sha="b" * 40, run_id=5, run_attempt=1, artifact_id=6, artifact_sha256="c" * 64)
WIDTH = 64
# Two body rows and one head row for each toy head.
TOY = {"short.layer0_residual[0]": units.Unit("body.f32le", 0, WIDTH, "worst", level=True),
       "short.layer0_residual[1]": units.Unit("body.f32le", WIDTH, WIDTH, "worst", level=True),
       "short.raw_logits[0]": units.Unit("short.raw_logits.f32le", 0, WIDTH, "worst", level=True)}
FILES = {"body.f32le": 8 * WIDTH, "short.raw_logits.f32le": 4 * WIDTH, "short.actual_selector_axes.json": None}


def request(kind="draft", build="int4", mode="all", which="first"):
    names = ctrl.reference_names(kind, build, which)
    references = {name: dict(COORDINATE, **(dict(gpu=1) if name == "training" else {})) for name in names}
    return dict(selection=ctrl.SELECTION, source_sha=SHA, gpu=1, download_missing=True, kind=kind, build=build, mode=mode,
                input=which, references=references)


class Requests(unittest.TestCase):
    def test_every_campaign_has_a_request(self):
        found = 0
        for kind in rules.KINDS:
            for build, modes in ctrl.modes(kind).items():
                for mode in modes:
                    policy = ctrl.exact_request(request(kind, build, mode), SHA)
                    self.assertEqual(policy["deadlineSeconds"], 14400)
                    found += 1
        self.assertEqual(found, 1 + 4 + 9)

    def test_wrong_requests_are_refused(self):
        good = request()
        for change in (dict(source_sha="0" * 40), dict(gpu=True), dict(gpu=2), dict(download_missing=False), dict(kind="bf16"),
                       dict(build="candle_q8"), dict(mode="w4a8-bf16kv"), dict(input="third"), dict(references={}), dict(extra=1),
                       dict(references=dict(good["references"], w4a8=dict(COORDINATE, run_id=0)))):
            with self.assertRaises((ValueError, KeyError)):
                ctrl.exact_request({**good, **change}, SHA)

    def test_a_second_training_campaign_needs_the_recorded_permission(self):
        with self.assertRaises(inputs.PermissionMissing):
            ctrl.exact_request(request("training", "bf16", "native-bf16kv", "second"), SHA)
        with patch.object(inputs, "permission"):
            ctrl.exact_request(request("training", "bf16", "native-bf16kv", "second"), SHA)
        with self.assertRaises(inputs.PermissionMissing):
            ctrl.exact_request(dict(request("training", "bf16", "native-bf16kv", "second"), rehearsal=True), SHA)

    def test_the_second_training_input_makes_its_own_old_limits(self):
        self.assertEqual(set(ctrl.reference_names("training", "bf16")), {"training", "limits_v2"})
        self.assertEqual(set(ctrl.reference_names("training", "bf16", "second")), {"training"})
        first, second = (request("training", "bf16", "native-bf16kv", which) for which in rules.INPUTS)
        # Eight more outputs with three passes each, then the reproduction of the first input and the four sampled IDs.
        self.assertEqual(ctrl.passes(second) - ctrl.passes(first), 3 * 8 + 10)

    def test_optional_fields_are_exact(self):
        resume = dict(run_id=4, run_attempt=1, manifest_sha256="a" * 64)
        for extra in (dict(rehearsal=True), dict(report_only=resume), dict(rehearsal=True, report_only=resume),
                      dict(upload_only=dict(run_id=4, run_attempt=1, receipt_sha256="a" * 64))):
            self.assertEqual(ctrl.exact_request(dict(request(), **extra), SHA)["deadlineSeconds"], 14400)
        for extra in (dict(rehearsal=False), dict(rehearsal=1), dict(report_only=None), dict(report_only=dict(resume, run_id=True)),
                      dict(report_only=dict(resume, manifest_sha256="A" * 64)), dict(report_only=dict(resume, extra=1)), dict(upload_only=resume), dict(upload_only=None)):
            with self.assertRaises(ValueError, msg=str(extra)):
                ctrl.exact_request(dict(request(), **extra), SHA)

    def test_every_draft_build_maps_to_one_head(self):
        self.assertEqual({mode: ctrl.draft_head("int4", mode) for mode in ("w4a16-q4kv", "w4a8-bf16kv")},
                         {"w4a16-q4kv": ("int4", "w4a16"), "w4a8-bf16kv": ("int4", "w4a8")})
        self.assertEqual([ctrl.draft_head(*item) for item in (("bf16", "native-bf16kv"), ("candle_q8", "w8a16-bf16kv"), ("nvfp4", "mixed-nvfp4kv"),
                                                              ("mlx_q8", "native-bf16kv"))],
                         [("bf16", "bf16"), ("bf16", "bf16"), ("nvfp4", "nvfp4"), ("mlx_q8", "mlx_q8")])

    def test_the_caller_is_registered_exactly_once(self):
        text = (ROOT / ctrl.CALLER).read_text(encoding="utf-8")
        ctrl.caller_route(text)
        for old, new in (("  glimmer-pass-rules:\n    needs: validate-selection", "  glimmer-pass-rules:\n    needs: []"),
                         ("glimmer-pass-rules, ", ""), ("cancel-in-progress: false", "cancel-in-progress: true")):
            self.assertIn(old, text)
            with self.assertRaises(ValueError):
                ctrl.caller_route(text.replace(old, new))


class Witnesses(unittest.TestCase):
    def test_a_control_that_breaks_the_lora_arithmetic_fails_the_unchanged_check(self):
        from scripts.ci import glimmer_adapter_reference_artifact as adapter
        manifest = json.loads((ROOT / ctrl.bf16.MODEL_FILES).read_bytes())
        found = adapter_fmt.binding("bf16", "bf16", adapter_fmt.FIXTURE_DIGESTS["bf16"], manifest)
        factors = adapter_fmt.factor_payloads(adapter_fmt.DATA / "peft/bf16/adapter_model.safetensors")
        with tempfile.TemporaryDirectory() as temporary:
            root, rng = Path(temporary) / "raw" / "d1-3001", random.Random(3)
            root.mkdir(parents=True)
            for target, slot in found["targets"].items():
                x = [adapter.round_bf16(rng.uniform(-1, 1)) for _ in range(slot["in_features"])]
                a, b, rank = factors[slot["a_key"]], factors[slot["b_key"]], slot["rank"]
                middle = [sum(p * q for p, q in zip(a[i * len(x):(i + 1) * len(x)], x)) for i in range(rank)]
                base = [adapter.round_bf16(rng.uniform(-1, 1)) for _ in range(slot["out_features"])]
                residual = [adapter.f32(sum(p * q for p, q in zip(b[j * rank:(j + 1) * rank], middle)) * slot["scale"]) for j in range(len(base))]
                rows = dict(input=x, base=base, residual=residual,
                            adapted=[adapter.round_bf16(adapter.f32(p + q)) for p, q in zip(base, residual)])
                for plane, values in rows.items():
                    (root / adapter.witness_file(target, plane)).write_bytes(rules.pack(values))
            paths = {name: str(root / name) for name in art.output_files("adapter")}
            self.assertIsNone(art.check_witnesses(paths, found))
            self.assertIsNone(art.old_adapter(paths, paths, found))
            path = root / adapter.witness_file("model.language_model.layers.51.mlp.down_proj", "residual")
            path.write_bytes(rules.pack([-v for v in struct.unpack(f"<{path.stat().st_size // 4}f", path.read_bytes())]))
            self.assertIn("wrong actual original-input residual", art.check_witnesses(paths, found))
            self.assertEqual([p.name for p in root.parent.iterdir()], [root.name])


class Campaign(unittest.TestCase):
    """run(): the GPU child and the supervisor are replaced by synthetic files and records."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name).resolve()
        self.request = request()
        self.stack = self.enterContext(contextlib.ExitStack())
        self.wild, self.device = {}, dict(passes=1, tensor_count=2, peak_allocated_bytes=3, peak_reserved_bytes=4)
        self.old = lambda head, roles: dict.fromkeys(roles)
        tree = subprocess.check_output(["git", "rev-parse", SHA + "^{tree}"], cwd=ROOT, text=True, encoding="utf-8").strip()
        self.document = dict(request=self.request, source=dict(revision=SHA, tree=tree), policy={}, model={}, draft=None, adapter=None, files=dict(code="1"))
        self.host = self.temp / "dev-host"
        self.host.mkdir()
        self.folder = custody.parent(dict(DEV_HOST_ROOT=str(self.host)))
        custody.passed(self.folder, self.request, self.document["files"], {})
        sealed = self.temp / "sealed"
        sealed.mkdir()
        (sealed / "receipt.json").write_text("{}", encoding="utf-8")
        original = art.main_names
        for change in (patch.dict(units._cache, draft=TOY), patch.object(art, "output_files", return_value=FILES),
                       patch.object(art, "HEAD_KEYS", ("raw_logits",)),
                       patch.object(art.Head, "old_rule", autospec=True, side_effect=lambda head, roles: self.old(head, roles)),
                       patch.object(ctrl, "document", side_effect=lambda value, _: dict(self.document, request=value)), patch.object(ctrl, "require_caller"),
                       patch.object(units, "reach", side_effect=lambda *_: dict(short=list(TOY.values()))),
                       patch.object(ctrl, "plan", side_effect=lambda *_: self.document), patch.object(ctrl, "checkout", return_value=(1, 1)),
                       patch.object(ctrl, "fetch_references", return_value=({name: (sealed, "e" * 64) for name in ("w4a16", "w4a8")}, None)),
                       patch.object(ctrl.quant, "stage", return_value=self.temp / "snapshot"), patch.object(ctrl.quant, "verify_source_bytes"),
                       patch.object(ctrl, "verify_execution"), patch.object(ctrl, "guarded", side_effect=self.child),
                       patch.object(ctrl, "load_policy"), patch.object(ctrl, "runner_hub_cache", return_value=self.temp)):
            self.stack.enter_context(change)
        self.assertIs(original, art.main_names)

    def child(self, argv, *_, **__):
        out = Path(argv[-1])
        names = tuple(ctrl.BODIES["int4"])
        for role in rules.child_roles("draft", "all", "first", "rehearsal" in self.request):
            rng = random.Random(role)
            size = 0. if role == "s" else self.wild.get(role, 0 if role == "missing" else 40. if role.startswith("control-") else 1.)
            for name in FILES:
                for head in names if art.belongs_to_head(name) else (names[0],):
                    path = art.locate(out / "raw", "draft", role, head)(name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if FILES[name] is None:
                        path.write_text("{}", encoding="utf-8")
                        continue
                    shadow = random.Random(name + (head if art.belongs_to_head(name) else ""))
                    path.write_bytes(rules.pack([shadow.uniform(-4, 4) + size * rng.gauss(0, .05) for _ in range(FILES[name] // 4)]))
        ctrl.write(out / "child.json", dict(schema=ctrl.SCHEMA, request=self.request, incomplete={}))
        ctrl.write(out / "device.json", dict(self.device, seconds=dict.fromkeys(self.request.get("rehearsal") and rules.child_roles(
            "draft", "all", "first", True) or (), 2.)))
        return dict(process=dict(peak_host_bytes=1))

    def run_campaign(self):
        env = dict(DEV_HOST_ROOT=str(self.host), RUNNER_TEMP=str(self.temp), GITHUB_STEP_SUMMARY=str(self.temp / "summary.md"), GITHUB_OUTPUT=str(self.temp / "output"),
                   GLIMMER_PASS_RULES_PLAN_SHA256=ctrl.quant.plan_sha256(self.document))
        with patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)):
            ctrl.run(self.document)

    @property
    def out(self):
        return self.temp / f"{ctrl.SELECTION}-1-1"

    def verify(self, **options):
        return art.verify_directory(self.out, dict(source_sha=SHA, run_id=1, run_attempt=1), **options)

    def test_a_valid_campaign_seals_consumable_limits(self):
        self.run_campaign()
        bound = self.verify(require_valid="w4a16")
        self.assertEqual(set(bound["heads"]), {"w4a16", "w4a8"})
        self.assertNotEqual(bound["heads"]["w4a16"]["limits"], bound["heads"]["w4a8"]["limits"])
        self.assertIn("complete=true", (self.temp / "output").read_text(encoding="utf-8"))
        rows = self.temp / f"{ctrl.SELECTION}-rows-1-1"
        self.assertEqual({path.name for path in rows.iterdir()} | {"s", "v0"}, set(rules.published("draft")))
        self.assertEqual({path.name for path in (self.out / "raw").iterdir()}, {"s", "v0"})
        records = [json.loads(line) for line in (self.out / "errors.w4a16.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 288)
        self.assertTrue(all(len(record["sha256"]) == 3 and len(record["errors"]) == 3 for record in records))
        art.recheck(bound)
        (self.out / "child.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            art.recheck(bound)
        with self.assertRaises(ValueError):
            self.verify()

    def test_a_forged_limit_or_verdict_is_refused(self):
        self.run_campaign()
        for name in ("limits.w4a16.json", "report.json", "errors.w4a16.jsonl", "raw/s/body.f32le"):
            path = self.out / name
            original, receipt = path.read_bytes(), (self.out / "receipt.json").read_bytes()
            if name.startswith("raw"):
                path.write_bytes(original[4:] + original[:4])
            elif name.startswith("limits"):
                value = json.loads(original)
                value["limits"]["worst"] *= 2
                path.write_text(json.dumps(value), encoding="utf-8")
            elif name.startswith("report"):
                value = json.loads(original)
                value["heads"]["w4a16"]["verdict"]["conditions"]["false_refusals"]["count"] += 1
                path.write_text(json.dumps(value), encoding="utf-8")
            else:
                lines = original.decode().splitlines()
                value = json.loads(lines[40])
                value["errors"]["short.raw_logits[0]"][0][0] *= 9
                lines[40] = json.dumps(value)
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # Even a receipt that was resealed over the forged file does not help.
            sealed = json.loads(receipt)
            sealed["files"][name] = art.quant.file_digest(path)
            (self.out / "receipt.json").write_text(json.dumps(sealed), encoding="utf-8")
            with self.assertRaises(ValueError, msg=name):
                self.verify()
            path.write_bytes(original)
            (self.out / "receipt.json").write_bytes(receipt)
        self.verify()

    def test_a_failed_rule_publishes_everything_and_is_never_consumable(self):
        self.wild = {f"d2-{seed}": 40. for seed in range(3101, 3105)}
        with self.assertRaisesRegex(ValueError, "RULE FAILED for draft int4 w4a16: false_refusals. The old rule stays in force"):
            self.run_campaign()
        self.assertTrue((self.temp / "summary.md").read_text(encoding="utf-8").startswith("## RULE FAILED"))
        self.assertIn("complete=true", (self.temp / "output").read_text(encoding="utf-8"))
        self.assertIs(self.verify()["report"]["valid"], False)
        with self.assertRaisesRegex(ValueError, "old rule stays in force"):
            self.verify(require_valid="w4a16")
        diagnostic = self.temp / "glimmer-pass-rules-diagnostic-1-1"
        self.assertTrue(json.loads((diagnostic / "scores.json").read_text(encoding="utf-8"))["scores_exist"])

    def test_an_unusable_variant_in_a_fails_the_rule_with_a_report(self):
        self.wild = {"a-1005": float("nan")}
        with self.assertRaisesRegex(ValueError, "RULE FAILED.*limits"):
            self.run_campaign()
        report = self.verify()["report"]
        self.assertIn("a-1005", report["heads"]["w4a16"]["verdict"]["conditions"]["limits"]["failures"][0])
        with self.assertRaises(custody.SeedsUsed):
            custody.refuse(self.store.parent, self.request)

    def test_missing_old_limits_fail_an_otherwise_valid_rule(self):
        with patch.object(art, "verdict", wraps=art.verdict) as called:
            self.run_campaign()
        arguments = called.call_args_list[0].args
        self.assertIs(art.verdict(*arguments[:4])["valid"], True)
        value = art.verdict(*arguments[:4], ["v-3 is refused"])
        self.assertEqual((value["valid"], value["conditions"]["limits"]["failures"]), (False, ["v-3 is refused"]))

    def test_the_old_rule_can_fail_condition_3(self):
        self.wild = {"control-window": 0.}
        self.old = lambda head, roles: {role: "over" if role == "control-window" else None for role in roles}
        with self.assertRaisesRegex(ValueError, "RULE FAILED.*old_rule"):
            self.run_campaign()

    def test_a_crash_before_any_score_says_so(self):
        with patch.object(ctrl, "guarded", side_effect=ValueError("lost lease")), self.assertRaisesRegex(ValueError, "lost lease"):
            self.run_campaign()
        self.assertFalse((self.temp / "output").exists())
        diagnostic = self.temp / "glimmer-pass-rules-diagnostic-1-1"
        self.assertFalse(json.loads((diagnostic / "scores.json").read_text(encoding="utf-8"))["scores_exist"])


    @property
    def store(self):
        return self.host / "campaigns/inference/sw-f411/glimmer-pass-rules-1-1"

    def scores(self):
        return json.loads((self.temp / "glimmer-pass-rules-diagnostic-1-1/scores.json").read_text(encoding="utf-8"))

    def clear(self):
        """The next run gets another runner temp folder."""
        for path in self.temp.iterdir():
            if path != self.host and path.name != "sealed":
                shutil.rmtree(path) if path.is_dir() else path.unlink()

    def test_a_crash_in_the_report_keeps_the_rows_and_only_the_report_runs_again(self):
        with patch.object(art.Head, "grade", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.run_campaign()
        scores = self.scores()
        self.assertEqual((scores["scores_exist"], scores["may_repeat_seeds"], scores["report_complete"]), (True, False, False))
        self.assertEqual(scores["raw_rows"], dict(run_id=1, run_attempt=1, manifest_sha256=art.quant.file_digest(self.store / "manifest.json")))
        repeat = json.loads((self.temp / "summary.md").read_text(encoding="utf-8").split("```")[1].removeprefix("json"))
        self.assertEqual(repeat, dict(self.request, report_only=scores["raw_rows"]))
        self.clear()
        # A crash can leave a folder of links behind.
        (self.store / "raw/links-x").mkdir()
        # Its rehearsal passed before the child started, so a newer one does not matter.
        custody.rehearsed(self.folder, self.request, self.document["files"]).unlink()
        self.document = dict(self.document, request=dict(self.request, report_only=scores["raw_rows"]))
        with patch.object(ctrl, "guarded", side_effect=AssertionError("the child ran again")):
            self.run_campaign()
            self.verify(require_valid="w4a16")
            self.assertEqual(json.loads((self.out / "receipt.json").read_bytes())["execution"], scores["raw_rows"])

    def test_only_the_named_rows_of_the_same_source_are_reported(self):
        self.run_campaign()
        folder, plan = self.store.parent, json.loads((self.store / "plan.json").read_bytes()) if (self.store / "plan.json").exists() else self.document
        coordinate = dict(run_id=1, run_attempt=1, manifest_sha256=art.quant.file_digest(self.store / "manifest.json"))
        custody.reopen(folder, coordinate, plan)
        for wrong, other in ((dict(coordinate, run_id=2), plan), (dict(coordinate, manifest_sha256="0" * 64), plan),
                             (coordinate, dict(plan, source=dict(revision="0" * 40)))):
            with self.assertRaises(ValueError):
                custody.reopen(folder, wrong, other)
        path = self.store / "raw/b-2001/body.f32le"
        data = path.read_bytes()
        path.write_bytes(data[4:] + data[:4])
        with self.assertRaisesRegex(ValueError, "changed after the child"):
            custody.reopen(folder, coordinate, plan)

    def test_a_crash_before_the_first_score_may_repeat_the_seeds(self):
        with patch.object(rules.Campaign, "limit", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.run_campaign()
        scores = self.scores()
        self.assertEqual((scores["scores_exist"], scores["may_repeat_seeds"]), (False, True))
        self.assertTrue(self.store.exists())

    def test_the_rows_leave_the_runner_only_after_both_verified_uploads(self):
        self.run_campaign()
        env = dict(DEV_HOST_ROOT=str(self.host), RUNNER_TEMP=str(self.temp), GITHUB_STEP_SUMMARY=str(self.temp / "summary.md"), MAIN_ID="11", MAIN_SHA256="a" * 64, ROWS_ID="12", ROWS_SHA256="b" * 64)
        items = {id: dict(name=f"glimmer-pass-rules{suffix}-{SHA}-1-1", expired=False, digest="sha256:" + sha * 64, workflow_run=dict(id=1))
                 for id, suffix, sha in ((11, "", "a"), (12, "-rows", "b"))}
        with patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), \
                patch.object(custody.bf16, "api", side_effect=lambda path: items[int(path.split("/")[1])]):
            for id, change in ((11, dict(digest="sha256:" + "c" * 64)), (12, dict(expired=True)), (12, dict(name="other"))):
                good = items[id]
                items[id] = dict(good, **change)
                with self.assertRaisesRegex(ValueError, "stay on the runner"):
                    ctrl.release(self.request, SHA)
                self.assertTrue(self.store.exists())
                items[id] = good
            ctrl.release(self.request, SHA)
        self.assertFalse(self.store.exists())

    def test_a_failed_child_leaves_no_rows(self):
        with patch.object(ctrl, "verify_execution", side_effect=ValueError("passes")), self.assertRaises(ValueError):
            self.run_campaign()
        self.assertFalse(self.store.exists())
        self.assertIsNone(self.scores()["raw_rows"])

    def test_old_rows_are_removed_but_never_reserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, now = Path(temporary), 100 * custody.DAY
            for run, days in ((1, 20), (2, 9), (3, 5), (4, 4), (5, 3), (6, 2), (7, .5)):
                (folder / f"glimmer-pass-rules-{run}-1").mkdir()
                os.utime(folder / f"glimmer-pass-rules-{run}-1", (now - days * custody.DAY,) * 2)
            (folder / "glimmer-native-training-1-1").mkdir()
            os.utime(folder / "glimmer-native-training-1-1", (0, 0))
            self.assertEqual(sorted(custody.prune(folder, now)), [f"glimmer-pass-rules-{run}-1" for run in (1, 2, 3)])
            self.assertEqual(len(list(folder.iterdir())), 5)
            # Rows with a score cannot be made again, so they stay the full time.
            for run, days in ((8, 13), (9, 15)):
                store = folder / f"glimmer-pass-rules-{run}-1"
                store.mkdir()
                (store / custody.SCORED).touch()
                os.utime(store, (now - days * custody.DAY,) * 2)
            self.assertEqual(custody.prune(folder, now), ["glimmer-pass-rules-9-1"])

    def test_another_host_recomputes_every_bit(self):
        """A host whose pow rounds the other way must not get into any sealed number."""
        source = inspect.getsource(rules.derive_scales)
        self.assertIn("row[0][m] * row[0][m]", source)
        self.assertNotIn("**", source + inspect.getsource(rules.distances) + inspect.getsource(rules.scores))
        namespace = dict(vars(rules), other_pow=lambda x: math.nextafter(x * x, math.inf))
        exec(source.replace("row[0][m] * row[0][m]", "other_pow(row[0][m])"), namespace)
        with patch.object(rules, "derive_scales", namespace["derive_scales"]), contextlib.suppress(ValueError):
            self.run_campaign()
        with self.assertRaises(ValueError):
            self.verify()

    def rows(self):
        return self.temp / f"{ctrl.SELECTION}-rows-1-1"

    def test_published_rows_are_recomputed(self):
        self.old = lambda head, roles: {role: "over" if role.startswith("control-") else None for role in roles}
        self.run_campaign()
        bound, context = self.verify(), dict(v2=None, adapter=None, draft_snapshot=None, receipts={})
        counts = art.verify_rows(bound, self.rows(), context)["w4a16"]
        published = len(rules.published("draft")) - 1
        self.assertEqual((counts["recomputed"], counts["only_in_report"]), (published, 288 - published))
        self.assertGreater(counts["old_rule_recomputed"], 0)
        # The published rows contradict an old verdict that only the report states.
        self.old = lambda head, roles: dict.fromkeys(roles)
        with self.assertRaisesRegex(ValueError, "the old rule decides otherwise"):
            art.verify_rows(bound, self.rows(), context)

    def test_a_forged_error_log_is_found_in_the_rows(self):
        self.run_campaign()
        bound = self.verify()
        path = self.out / "errors.w4a16.jsonl"
        text = path.read_text(encoding="utf-8")
        for change in (lambda record: record["errors"]["short.raw_logits[0]"][0].__setitem__(0, 9.), lambda record: record.update(refused="bad"),
                       lambda record: record["sha256"].update({"body.f32le": "0" * 64})):
            lines = text.splitlines()
            index = next(i for i, line in enumerate(lines) if json.loads(line)["role"] == "d1-3001")
            record = json.loads(lines[index])
            change(record)
            lines[index] = json.dumps(record)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "d1-3001"):
                art.verify_rows(bound, self.rows(), dict(v2=None, adapter=None, draft_snapshot=None, receipts={}))
        path.write_text(text, encoding="utf-8")
        target = self.rows() / "d1-3001/body.f32le"
        target.write_bytes(target.read_bytes()[::-1])
        with self.assertRaisesRegex(ValueError, "campaign receipt"):
            art.verify_rows(bound, self.rows(), dict(v2=None, adapter=None, draft_snapshot=None, receipts={}))

    def test_the_command_line_verifies_a_download(self):
        self.run_campaign()
        for path in (self.out / "receipt.json",):
            self.assertIsNone(json.loads(path.read_bytes())["plan"]["draft"])
        with patch.object(ctrl, "fetch_references", return_value=({}, None)):
            value = verifier.verify(self.out, dict(source_sha=SHA, run_id=1, run_attempt=1), self.rows())
        self.assertEqual((value["verified"], value["rehearsal"], sorted(value["valid_heads"])), (True, False, ["w4a16", "w4a8"]))
        self.assertTrue(value["recomputed_from_rows"]["w4a8"]["recomputed"])

    def rehearse(self):
        self.request = dict(self.request, rehearsal=True)
        self.document = dict(self.document, request=self.request, policy=dict(childGpuCapBytes=9, deadlineSeconds=14400))
        self.run_campaign()

    def test_a_rehearsal_checks_outputs_and_computes_no_score_of_them(self):
        seen, measure = set(), units.load

        def load(kind, lookup):
            seen.add(lookup("body.f32le").parts[-3 if lookup("body.f32le").parent.name in ("w4a16", "w4a8") else -2])
            # Neither the report nor the verification reads an output of the child.
            self.assertTrue(lookup("body.f32le").is_relative_to(self.store / "toy") or not lookup("body.f32le").is_relative_to(self.store))
            return measure(kind, lookup)

        with patch.object(units, "load", side_effect=load):
            self.rehearse()
        self.assertTrue(seen)
        value = json.loads((self.out / "rehearsal.json").read_text(encoding="utf-8"))
        self.assertEqual(value["roles"], list(rules.child_roles("draft", "all", "first", True)))
        self.assertEqual((value["campaign_outputs"], value["projected_campaign_seconds"]), (289, 578))
        # The uploads hold as many files as those of the campaign, each with its real size.
        campaign, trial = ({path.split("-")[0] for path in rules.published("draft", "all", which)} for which in ("first", rules.REHEARSAL))
        self.assertEqual(campaign, trial)
        published = rules.published("draft", "all", "first")
        self.assertEqual(len(list(self.rows().iterdir())), len(published) - 2)
        self.assertEqual(sum(path.stat().st_size for path in self.rows().rglob("*") if path.is_file()), 40 * (8 + 2 * 4) * WIDTH + 40 * 2 * 2)
        self.assertEqual(len((self.out / "errors.w4a16.jsonl").read_text(encoding="utf-8").splitlines()), 288)
        self.assertEqual(set(value["controls_differ"]), {"w4a16", "w4a8"})
        self.assertEqual(value["controls_differ"]["w4a8"], {"control-" + name: True for name in rules.controls("draft")})
        self.assertEqual((value["equal_required_controls"], value["equal_report_only_controls"], value["stopped_controls"]), ([], [], []))
        report = self.verify()["report"]
        self.assertIs(report["rehearsal"], True)
        self.assertTrue(report["outcome"].startswith("RULE FAILED"))
        self.assertFalse((self.store / custody.SCORED).exists())
        self.assertFalse((self.store.parent / custody.LEDGER).exists())
        summary = (self.temp / "summary.md").read_text(encoding="utf-8")
        self.assertIn("No score was computed", summary)
        self.assertNotIn("worst", summary)
        with self.assertRaisesRegex(ValueError, "never limits"):
            self.verify(require_valid="w4a16")

    def copy_v0(self, *names):
        self.stack.enter_context(patch.object(ctrl, "guarded", side_effect=self.copying(*names)))

    def copying(self, *names):
        """A child that writes these controls as copies of V0."""
        plain = self.child

        def child(argv, *args, **kwargs):
            result = plain(argv, *args, **kwargs)
            for name in names:
                shutil.rmtree(Path(argv[-1]) / "raw" / name)
                shutil.copytree(Path(argv[-1]) / "raw/v0", Path(argv[-1]) / "raw" / name)
            return result

        return child

    def released(self, run_id=1):
        """The step after both uploads."""
        env = dict(DEV_HOST_ROOT=str(self.host), RUNNER_TEMP=str(self.temp), GITHUB_STEP_SUMMARY=str(self.temp / "summary.md"), MAIN_ID="11", MAIN_SHA256="", ROWS_ID="12", ROWS_SHA256="")
        with patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), patch.object(ctrl, "checkout", return_value=(run_id, 1)), \
                patch.object(custody, "release") as release:
            ctrl.release(self.document["request"], SHA)
        release.assert_called_once()

    def test_a_campaign_needs_a_passed_rehearsal_of_the_same_code(self):
        plain, trial = self.request, dict(self.request, rehearsal=True)
        self.document["files"] = dict(code="2")
        with patch.object(ctrl, "guarded", side_effect=AssertionError("the child ran")), \
                patch.object(ctrl, "fetch_references", side_effect=AssertionError("inputs were read")):
            with self.assertRaisesRegex(ValueError, "passed rehearsal.*none on this host"):
                self.run_campaign()
            self.assertTrue(self.scores()["may_repeat_seeds"])
            self.clear()
            for change in (dict(build="bf16"), dict(mode="x"), dict(kind="adapter")):
                with self.assertRaisesRegex(ValueError, "none on this host"):
                    custody.require_rehearsal(self.folder, dict(self.request, **change), self.document["files"])
        self.rehearse()
        # The uploads belong to the rehearsal, so it has not passed before them.
        self.assertFalse(custody.rehearsed(self.folder, trial, self.document["files"]).exists())
        self.released()
        self.clear()
        shutil.rmtree(self.store)
        self.request, self.document = plain, dict(self.document, request=plain, policy={})
        self.run_campaign()
        self.released()
        custody.require_rehearsal(self.folder, dict(plain, input="second"), self.document["files"])
        custody.rehearsed(self.folder, plain, self.document["files"]).write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "none on this host"):
            custody.require_rehearsal(self.folder, plain, self.document["files"])

    def test_a_late_rehearsal_of_other_code_replaces_no_pass(self):
        older, files = dict(code="0"), self.document["files"]
        custody.passed(self.folder, self.request, older, {})
        for known in (older, files):
            custody.require_rehearsal(self.folder, self.request, known)
            for change in (dict(build="bf16"), dict(mode="x"), dict(kind="adapter")):
                with self.assertRaisesRegex(ValueError, "none on this host"):
                    custody.require_rehearsal(self.folder, dict(self.request, **change), known)
        self.document["files"] = older
        with patch.object(rehearsal, "project", return_value=14401), self.assertRaisesRegex(ValueError, "more than its deadline"):
            self.rehearse()
        custody.require_rehearsal(self.folder, self.request, files)
        with self.assertRaisesRegex(ValueError, "none on this host"):
            custody.require_rehearsal(self.folder, self.request, older)
        # The name alone proves nothing.
        custody.rehearsed(self.folder, self.request, files).rename(custody.rehearsed(self.folder, self.request, older))
        with self.assertRaisesRegex(ValueError, "none on this host"):
            custody.require_rehearsal(self.folder, self.request, older)

    def test_a_failed_rehearsal_stays_failed_when_its_upload_is_repeated(self):
        for name, change, reason in (("equal", None, "required controls that equal"), ("slow", 14401, "more than its deadline")):
            with self.subTest(name), contextlib.ExitStack() as stack:
                custody.passed(self.folder, self.request, self.document["files"], {})
                if change:
                    stack.enter_context(patch.object(rehearsal, "project", return_value=change))
                else:
                    stack.enter_context(patch.object(ctrl, "guarded", side_effect=self.copying("control-one-head")))
                with self.assertRaisesRegex(ValueError, reason):
                    self.rehearse()
                with self.assertRaisesRegex(ValueError, reason):
                    self.released()
                repeat = ctrl.upload_request(self.request, json.loads((self.out / "receipt.json").read_bytes()))
                with self.assertRaisesRegex(ValueError, reason):
                    self.upload_again(repeat)
                self.assertIn("complete=true", (self.temp / "output").read_text(encoding="utf-8"))
                with self.assertRaisesRegex(ValueError, reason):
                    self.released(2)
                self.assertFalse(custody.rehearsed(self.folder, self.request, self.document["files"]).exists())
            shutil.rmtree(self.store)
            self.clear()

    def test_a_repeated_upload_completes_a_passed_rehearsal(self):
        self.rehearse()
        self.upload_again(ctrl.upload_request(self.request, json.loads((self.out / "receipt.json").read_bytes())))
        self.released(2)
        custody.require_rehearsal(self.folder, self.request, self.document["files"])

    def test_a_required_control_that_equals_v0_fails_the_rehearsal_after_its_uploads_are_ready(self):
        self.copy_v0("control-one-head", "control-window")
        with self.assertRaisesRegex(ValueError, "required controls that equal V0 or S where they should differ: control-one-head$"):
            self.rehearse()
        value = json.loads((self.out / "rehearsal.json").read_text(encoding="utf-8"))
        self.assertEqual((value["equal_required_controls"], value["equal_report_only_controls"]), (["control-one-head"], ["control-window"]))
        self.assertIn("complete=true", (self.temp / "output").read_text(encoding="utf-8"))
        summary = (self.temp / "summary.md").read_text(encoding="utf-8")
        self.assertTrue(summary.startswith("## REHEARSAL FAILED: these required controls equal V0 or S where they should differ: control-one-head"))
        self.assertIn("## FINDING: these report-only controls equal V0 or S where they should differ: control-window", summary)

    def test_an_equal_report_only_control_is_named_and_does_not_fail_the_rehearsal(self):
        self.copy_v0("control-conv-group")
        self.rehearse()
        self.assertTrue((self.temp / "summary.md").read_text(encoding="utf-8").startswith("## FINDING: these report-only controls equal V0 or S where they should differ: control-conv-group"))

    def test_the_campaign_records_the_flag_and_no_condition_reads_it(self):
        self.copy_v0("control-window")
        self.run_campaign()
        report = self.verify(require_valid="w4a16")["report"]
        flags = report["heads"]["w4a8"]["controls_differ"]
        self.assertEqual({name for name, changed in flags.items() if not changed}, {"control-window"})
        self.assertEqual(len(flags), 8)
        self.assertEqual(sum("control-window left a place unchanged" in note for note in report["notes"]), 2)
        self.assertTrue(report["valid"])
        records = art.read_records(self.out, "w4a8")
        shadow = {name: art.quant.file_digest(art.locate(self.out / "raw", "draft", "s", "w4a8")(name)) for name in FILES}
        art.verify_flags("draft", flags, records, shadow)
        for change in ({"control-window": True}, {"control-one-head": False}, {"control-one-head": 1}, {"control-extra": True}):
            with self.assertRaises(ValueError, msg=str(change)):
                art.verify_flags("draft", {**flags, **change}, records, shadow)
        result, receipt = report["heads"]["w4a8"], json.loads((self.out / "receipt.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "misstates whether control-window"):
            art.verify_head(self.request, self.out, "w4a8", dict(result, controls_differ={**flags, "control-window": True}), receipt["rows"], {}, None)
        bound = self.verify()
        bound["report"]["heads"]["w4a8"]["controls_differ"]["control-window"] = True
        with self.assertRaisesRegex(ValueError, "misstates whether a control"):
            art.verify_rows(bound, self.rows(), dict(v2=None, adapter=None, draft_snapshot=None, receipts={}))

    def test_seeds_that_gave_a_score_never_run_again(self):
        self.run_campaign()
        ledger = self.store.parent / custody.LEDGER / "draft-int4-all-first.json"
        self.assertEqual(json.loads(ledger.read_bytes())["execution"], json.loads((self.out / "receipt.json").read_bytes())["execution"])
        self.assertEqual([path.name for path in ledger.parent.iterdir()], [ledger.name])
        # Neither the upload nor the cleanup frees the seeds.
        shutil.rmtree(self.store)
        custody.prune(self.store.parent, 1e12)
        self.clear()
        with patch.object(ctrl, "guarded", side_effect=AssertionError("the child ran")), \
                patch.object(ctrl, "fetch_references", side_effect=AssertionError("inputs were read")), self.assertRaisesRegex(custody.SeedsUsed, "already gave a score"):
            self.run_campaign()
        scores = self.scores()
        self.assertEqual((scores["scores_exist"], scores["may_repeat_seeds"], scores["raw_rows"]), (True, False, None))
        self.assertFalse((self.temp / "output").exists())
        # Another card, commit or reference changes no seed. Another build, mode, kind or input has its own outputs.
        folder = self.store.parent
        for same in (dict(gpu=0), dict(source_sha="0" * 40), dict(references={})):
            with self.assertRaises(custody.SeedsUsed):
                custody.refuse(folder, dict(self.request, **same))
        for other in (dict(build="bf16"), dict(input="second"), dict(mode="x"), dict(kind="adapter")):
            custody.refuse(folder, dict(self.request, **other))
        ledger.write_text("", encoding="utf-8")
        with self.assertRaises(custody.SeedsUsed):
            custody.refuse(folder, self.request)
        self.clear()
        self.rehearse()

    def test_lost_rows_never_say_that_the_seeds_are_free(self):
        self.document = dict(self.document, request=dict(self.request, report_only=dict(run_id=7, run_attempt=1, manifest_sha256="a" * 64)))
        with self.assertRaisesRegex(ValueError, "no longer holds"):
            self.run_campaign()
        self.assertFalse(self.scores()["may_repeat_seeds"])

    def test_a_rehearsal_proves_that_the_ledger_refuses(self):
        with patch.object(custody, "refuse"), self.assertRaisesRegex(ValueError, "would let used seeds run again"):
            self.rehearse()

    def test_a_campaign_that_loses_the_race_computes_no_score_file(self):
        folder, other = custody.parent(dict(DEV_HOST_ROOT=str(self.host))), dict(run_id=9, run_attempt=1, manifest_sha256="a" * 64)
        store = folder / "glimmer-pass-rules-9-1"
        store.mkdir()
        limit = rules.Campaign.limit

        def late(campaign, errors):
            custody.Scored(folder, store, self.request, SHA, other).touch()
            return limit(campaign, errors)

        with patch.object(rules.Campaign, "limit", late), self.assertRaises(custody.SeedsUsed):
            self.run_campaign()
        self.assertFalse(list(self.out.glob("limits.*")))
        self.assertNotIn("report crashed", (self.temp / "summary.md").read_text(encoding="utf-8") if (self.temp / "summary.md").exists() else "")
        self.assertFalse(self.scores()["may_repeat_seeds"])

    def test_a_crash_before_any_score_leaves_the_seeds_free(self):
        with patch.object(rules.Campaign, "limit", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.run_campaign()
        self.assertFalse((self.store.parent / custody.LEDGER).exists())
        shutil.rmtree(self.store)
        self.clear()
        self.run_campaign()

    def upload_again(self, request, run_id=2):
        self.clear()
        self.document = dict(self.document, request=request)
        with patch.object(ctrl, "checkout", return_value=(run_id, 1)), patch.object(ctrl, "guarded", side_effect=AssertionError("the child ran again")), \
                patch.object(art, "compute_report", side_effect=AssertionError("the report ran again")), \
                patch.object(ctrl, "fetch_references", side_effect=AssertionError("inputs were read")):
            self.run_campaign()

    def test_a_failed_upload_is_repeated_without_computing(self):
        self.run_campaign()
        before = {path.relative_to(self.out).as_posix(): path.read_bytes() for path in self.out.rglob("*") if path.is_file()}
        rows = {path.relative_to(self.rows()).as_posix(): path.read_bytes() for path in self.rows().rglob("*") if path.is_file()}
        env = dict(DEV_HOST_ROOT=str(self.host), RUNNER_TEMP=str(self.temp), GITHUB_STEP_SUMMARY=str(self.temp / "summary.md"), MAIN_ID="", MAIN_SHA256="", ROWS_ID="", ROWS_SHA256="")
        with patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), self.assertRaises(ValueError):
            ctrl.release(self.request, SHA)
        repeat = json.loads((self.temp / "summary.md").read_text(encoding="utf-8").split("```json")[-1].split("```")[0])
        self.assertEqual({key: value for key, value in repeat.items() if key != "upload_only"}, self.request)
        ctrl_request = ctrl.exact_request(repeat, SHA)
        self.assertEqual(ctrl_request["deadlineSeconds"], 14400)
        for run_id in (2, 3):  # The repeated upload may fail too.
            self.upload_again(repeat, run_id)
            self.assertIn("complete=true", (self.temp / "output").read_text(encoding="utf-8"))
            out, sent = (self.temp / f"{ctrl.SELECTION}{part}-{run_id}-1" for part in ("", "-rows"))
            after = {path.relative_to(out).as_posix(): path.read_bytes() for path in out.rglob("*") if path.is_file()}
            self.assertEqual({name for name in before if before[name] != after.get(name)} | set(after) - set(before), {"receipt.json"})
            self.assertEqual({path.relative_to(sent).as_posix(): path.read_bytes() for path in sent.rglob("*") if path.is_file()}, rows)
            coordinate = dict(source_sha=SHA, run_id=run_id, run_attempt=1)
            art.verify_directory(out, coordinate, require_valid="w4a16")
            with self.assertRaises(ValueError):
                art.verify_directory(out, dict(coordinate, run_id=1))
        # A receipt cannot claim another origin.
        receipt = json.loads((out / "receipt.json").read_bytes())
        receipt["references"]["w4a8"] = "f" * 64
        (out / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "other results than the run it names"):
            art.verify_directory(out, coordinate)

    def test_only_unchanged_finished_files_are_sent_again(self):
        self.run_campaign()
        repeat = ctrl.upload_request(self.request, json.loads((self.out / "receipt.json").read_bytes()))
        named = repeat["upload_only"]
        for wrong in (dict(named, run_id=4), dict(named, receipt_sha256="0" * 64)):
            with self.assertRaisesRegex(ValueError, "does not hold the named finished artifacts"):
                self.upload_again(dict(repeat, upload_only=wrong))
            self.assertFalse(self.scores_of(2)["may_repeat_seeds"])
        path = self.store / "finished/rows/b-2001/body.f32le"
        data = path.read_bytes()
        path.write_bytes(data[::-1])
        with self.assertRaisesRegex(ValueError, "changed after the report"):
            self.upload_again(repeat)
        path.write_bytes(data)
        path = self.store / "finished/main/errors.w4a16.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            self.upload_again(repeat)
        self.assertTrue(self.store.exists())

    def scores_of(self, run_id):
        return json.loads((self.temp / f"glimmer-pass-rules-diagnostic-{run_id}-1/scores.json").read_text(encoding="utf-8"))

    def test_a_rehearsal_finds_bad_outputs(self):
        self.wild = {"control-window": float("nan")}
        with self.assertRaisesRegex(ValueError, "nonfinite output control-window"):
            self.rehearse()

    def test_a_rehearsal_predicts_a_campaign_beyond_its_deadline(self):
        self.document["policy"] = {}
        with patch.object(rehearsal, "project", return_value=14401), self.assertRaisesRegex(ValueError, "more than its deadline"):
            self.rehearse()
        # The small artifacts are still complete, so their upload is rehearsed too.
        self.assertIn("complete=true", (self.temp / "output").read_text(encoding="utf-8"))


class SecondLimits(unittest.TestCase):
    """V1..V8 of the second training input, with the real layout and synthetic numbers."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.request = dict(kind="training", build="bf16", mode="native-bf16kv", input="second")
        self.roles = rules.limit_roles("training", "second")
        rng, count = random.Random(1), art.training.WIDTH // 4
        base = [rng.uniform(-1, 1) for _ in range(4096)] * (count // 4096 + 1)
        for index, role in enumerate(("s", "v0", *self.roles)):
            path = self.root / "raw" / role / units.TRAINING_FILE
            path.parent.mkdir(parents=True)
            path.write_bytes(rules.pack([value * (1 + index * 1e-3) for value in base[:count]]))

    def head(self, child=None, reasons=None):
        head = object.__new__(art.Head)
        head.kind, head.request, head.raw, head.head = "training", self.request, self.root / "raw", "training"
        head.child, head.failures = child or dict(incomplete={}, contract={}, actions=[]), []
        head.context = dict(out=self.root, v2=None)
        head.pool = SimpleNamespace(submit=lambda *_: SimpleNamespace(result=lambda: reasons))
        head.second_limits()
        return head

    def digests(self):
        return {f"{role}/{units.TRAINING_FILE}": art.quant.file_digest(self.root / "raw" / role / units.TRAINING_FILE) for role in self.roles}

    def test_the_unchanged_v2_code_makes_them(self):
        head = self.head()
        primary, shadow, *rows = (art.training.decode((self.root / "raw" / role / units.TRAINING_FILE).read_bytes()) for role in ("v0", "s", *self.roles))
        self.assertEqual(head.context["v2"], art.variants.measure_training(primary, shadow, dict(zip(self.roles, rows))))
        art.verify_second_limits(self.root, self.digests())
        document = json.loads((self.root / art.SECOND_LIMITS).read_text(encoding="utf-8"))
        name = next(iter(document["units"]))
        document["units"][name]["limits"]["v2"][0] *= 2
        (self.root / art.SECOND_LIMITS).write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "do not follow from their errors"):
            art.verify_second_limits(self.root, self.digests())
        with self.assertRaisesRegex(ValueError, "bind other rows"):
            art.verify_second_limits(self.root, dict(self.digests(), **{f"v-1/{units.TRAINING_FILE}": "0" * 64}))

    def test_a_refused_limit_run_fails_the_rule_with_its_reason(self):
        head = self.head(reasons="wrong update")
        self.assertEqual(len(head.failures), 8)
        self.assertIsNone(head.context["v2"])
        self.assertIn("wrong update", art.Head.old_rule(head, ["d1-5301"])["d1-5301"])
        art.verify_second_limits(self.root, self.digests())
        (self.root / art.SECOND_LIMITS).unlink()
        stopped = self.head(dict(incomplete={"v-3": dict(grpo="left support")}, contract={}, actions=[]))
        self.assertEqual(stopped.failures, ["v-3 of the v2 limits is refused outright (left support)"])


class Reach(unittest.TestCase):
    """What the difference flag looks at, on files of zeros in the real layout."""

    def files(self, root, kind):
        for role in ("base", "control"):
            (root / role).mkdir()
            for name, count in units.extents(kind).items():
                with (root / role / name).open("wb") as stream:
                    stream.truncate(4 * count)
        if kind == "adapter":
            for role in ("base", "control"):
                for name, size in art.output_files(kind).items():
                    (root / role / name).write_bytes(bytes(size))
        return (lambda name: root / "control" / name), (lambda name: root / "base" / name)

    def put(self, path, offset, data):
        with path.open("r+b") as stream:
            stream.seek(offset)
            stream.write(data)

    def test_one_value_in_every_place_and_nowhere_else(self):
        one, places = struct.pack("<f", 1.), {}
        for kind in rules.KINDS:
            with tempfile.TemporaryDirectory() as folder:
                files, base = self.files(Path(folder), kind)
                for name in rules.CONTROLS[kind]:
                    role, found = f"control-{name}", units.reach(kind, name)
                    places[kind, name] = tuple(found)
                    self.assertTrue(all(found.values()), role)
                    self.assertFalse(units.differs(kind, role, files, base), role)
                    last = [(files(members[-1].file), 4 * (members[-1].offset + members[-1].count) - 4) for members in found.values()]
                    for path, offset in last:
                        self.put(path, offset, one)
                    self.assertTrue(units.differs(kind, role, files, base), role)
                    # Minus zero is no other value.
                    self.put(*last[0], struct.pack("<f", -0.))
                    self.assertFalse(units.differs(kind, role, files, base), role)
                    self.assertTrue(units.differs(kind, role, files, base, stopped=(next(iter(found)).split(".")[0],)), role)
                    for path, offset in last:
                        self.put(path, offset, bytes(4))
        cases = tuple(case["name"] for case in draft_fmt.CASES)
        factors = tuple(f"{objective}.{side}" for objective in ("sft", "grpo") for side in ("lora_A", "lora_B"))
        self.assertEqual({name: value for (kind, name), value in places.items() if kind == "training" and value != ("sft", "grpo")},
                         {"gradient-negated": factors})
        self.assertEqual({name: value for (kind, name), value in places.items() if kind == "draft" and value != cases}, {"window": ("window",)})
        self.assertEqual(places["adapter", "lora-skip"], (units.DOWN_51,))
        self.assertEqual(places["adapter", "lora-scale"], (units.GATE_0, "layer 51"))
        self.assertEqual(places["adapter", "lora-negated"], (*art.adapter_fmt.witness_shapes(), "layer 51"))
        self.assertEqual(places["adapter", "one-channel"], ("base", "adapted"))
        self.assertEqual(len(places["adapter", "wrong-row"]), 8)
        with self.assertRaises(KeyError):
            units.reach("training", "unknown")

    def test_a_control_that_edits_only_some_of_its_places_is_flagged(self):
        one = struct.pack("<f", 1.)
        with tempfile.TemporaryDirectory() as folder:
            files, base = self.files(Path(folder), "adapter")
            found = units.reach("adapter", "lora-negated")
            for left in found:
                for place, members in found.items():
                    self.put(files(members[0].file), 0, bytes(4) if place == left else one)
                self.assertFalse(units.differs("adapter", "control-lora-negated", files, base), left)
        with tempfile.TemporaryDirectory() as folder:
            files, base = self.files(Path(folder), "training")
            table = units.table("training")
            for name, unit in table.items():
                if ".k_proj.lora_A." in name and "layers.0." in name:
                    self.put(files(unit.file), 4 * unit.offset, one)
            self.assertFalse(units.differs("training", "control-gradient-negated", files, base))

    def names(self, kind, control):
        found = {unit: name for name, unit in units.table(kind).items()}
        return {found[unit].split("[")[0].split(".", 1)[1] for members in units.reach(kind, control).values() for unit in members}

    def test_only_values_behind_the_edit_count(self):
        for control, inside, outside in (
                ("projection-skip", "layer2_mlp_post", "layer2_mlp_pre"), ("one-head", "layer2_attn_post", "layer2_q_rope"),
                ("no-previous-row", "layer3_mlp_pre", "layer3_attn_post"), ("conv-group", "layer4_attn_pre", "layer4_context_v"),
                ("block-position", "layer0_q_rope", "layer0_q_norm"), ("context-row", "context_fc", "raw_embeddings"),
                ("window", "layer0_attn_post", "layer0_attn_pre"), ("rope-bf16", "layer0_context_k_rope", "layer0_context_k_norm")):
            names = self.names("draft", control)
            self.assertIn(inside, names)
            self.assertNotIn(outside, names)
        self.assertEqual({name.split(".")[0] for name in self.names("training", "gradient-negated")}, {"gradient", "m", "updated"})
        self.assertFalse({"base", "reference"} & self.names("training", "lora-scale"))
        self.assertIn("base", self.names("training", "projection-skip"))

    def test_the_published_errors_check_the_flag_of_a_control_that_stopped_once(self):
        table, role = units.table("training"), "control-gradient-negated"
        files = {unit.file for unit in table.values()}

        def record(value, sha, names):
            return dict(errors={name: [[value]] for name in names}, sha256=dict.fromkeys(files, sha), missing=[])

        grpo = [name for name in table if name.startswith("grpo.")]
        records = {"v0": record(1., "a", table), role: dict(record(2., "b", grpo), missing=["sft"])}
        art.verify_flags("training", {role: True}, records, {})
        with self.assertRaisesRegex(ValueError, "misstates"):
            art.verify_flags("training", {role: False}, records, {})

    def test_each_half_has_its_own_baseline(self):
        self.assertEqual([units.baseline(role) for role in ("control-one-head", "control-one-head-fp32")], ["v0", "s"])


class StoppedControl(unittest.TestCase):
    def test_a_control_that_stops_both_objectives_is_refused_with_its_reason(self):
        frozen = dict(units={}, scales={}, limits=dict(rows=5., factors=5., scalars=5., level=5.))
        for role in ("control-gate-detached", "control-gate-detached-fp32", "d1-3001"):
            record = dict(role=role, refused="objective missing: sft; grpo", missing=["sft", "grpo"], errors={})
            graded = art.grade_record("training", frozen, record)
            half = graded["fp32" if role.endswith("-fp32") else "bf16"]
            self.assertTrue(half["refused"], role)
            self.assertEqual(half["reasons"], ["objective missing: sft; grpo"], role)

    def test_a_stopped_objective_is_judged_on_the_other_one(self):
        info = dict(score="rows", field=None, level=True, peak=1., rms=1., v0_same=False)
        entry = dict(score="rows", level=True, exact=False, floor=[.001] * 3, scale=[1.] * 3)
        frozen = dict(units={name: info for name in ("sft.x", "grpo.x")}, scales={name: entry for name in ("sft.x", "grpo.x")},
                      limits=dict(rows=5., factors=5., scalars=5., level=5.))
        record = dict(role="control-one-head", refused="objective missing: grpo", missing=["grpo"], errors={"sft.x": [[1.] * 3, False, False]})
        self.assertFalse(art.grade_record("training", frozen, record)["bf16"]["refused"])
        record["errors"]["sft.x"][0][0] = 6.
        self.assertTrue(art.grade_record("training", frozen, record)["bf16"]["refused"])
        self.assertTrue(art.grade_record("training", frozen, dict(record, role="d1-3001"))["bf16"]["reasons"])
        self.assertIn("fp32", art.grade_record("training", frozen, dict(record, role="control-one-head-fp32")))


if __name__ == "__main__":
    unittest.main()
