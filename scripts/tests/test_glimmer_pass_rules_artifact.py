"""The v3 campaign controller, report, sealed limits and readback, on synthetic toy outputs. No model runs."""
import contextlib
import copy
import json
from pathlib import Path
import random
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
from scripts.ci import glimmer_second_inputs as inputs

SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, encoding="utf-8").strip()
COORDINATE = dict(source_sha="b" * 40, run_id=5, run_attempt=1, artifact_id=6, artifact_sha256="c" * 64)
WIDTH = 64
# Two body rows and one head row for each toy head.
TOY = {"short.layer0_residual[0]": units.Unit("body.f32le", 0, WIDTH, "worst", level=True),
       "short.layer0_residual[1]": units.Unit("body.f32le", WIDTH, WIDTH, "worst", level=True),
       "short.raw_logits[0]": units.Unit("short.raw_logits.f32le", 0, WIDTH, "worst", level=True)}
FILES = {"body.f32le": 8 * WIDTH, "short.raw_logits.f32le": 4 * WIDTH, "short.actual_selector_axes.json": None}


def request(kind="draft", build="int4", mode="all", which="first"):
    names = ctrl.reference_names(kind, build)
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
        with patch.object(inputs, "permission"), self.assertRaisesRegex(ValueError, "no v2 limits exist"):
            ctrl.exact_request(request("training", "bf16", "native-bf16kv", "second"), SHA)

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
        self.wild = {}
        self.old = lambda head, roles: dict.fromkeys(roles)
        tree = subprocess.check_output(["git", "rev-parse", SHA + "^{tree}"], cwd=ROOT, text=True, encoding="utf-8").strip()
        self.document = dict(request=self.request, source=dict(revision=SHA, tree=tree), policy={}, model={}, draft=None, adapter=None)
        sealed = self.temp / "sealed"
        sealed.mkdir()
        (sealed / "receipt.json").write_text("{}", encoding="utf-8")
        original = art.main_names
        for change in (patch.dict(units._cache, draft=TOY), patch.object(art, "output_files", return_value=FILES),
                       patch.object(art, "HEAD_KEYS", ("raw_logits",)),
                       patch.object(art.Head, "old_rule", autospec=True, side_effect=lambda head, roles: self.old(head, roles)),
                       patch.object(ctrl, "document", side_effect=lambda *_: self.document), patch.object(ctrl, "require_caller"),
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
        for role in rules.roles("draft"):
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
        ctrl.write(out / "device.json", {})
        return {}

    def run_campaign(self):
        env = dict(RUNNER_TEMP=str(self.temp), GITHUB_STEP_SUMMARY=str(self.temp / "summary.md"), GITHUB_OUTPUT=str(self.temp / "output"),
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
        self.assertTrue(json.loads((diagnostic / "scores.json").read_text(encoding="utf-8"))["scores_may_exist"])

    def test_an_unusable_variant_in_a_fails_the_rule_with_a_report(self):
        self.wild = {"a-1005": float("nan")}
        with self.assertRaisesRegex(ValueError, "RULE FAILED.*limits"):
            self.run_campaign()
        report = self.verify()["report"]
        self.assertIn("a-1005", report["heads"]["w4a16"]["verdict"]["conditions"]["limits"]["failures"][0])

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
        self.assertFalse(json.loads((diagnostic / "scores.json").read_text(encoding="utf-8"))["scores_may_exist"])


class StoppedControl(unittest.TestCase):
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
