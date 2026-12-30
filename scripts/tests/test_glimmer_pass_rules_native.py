"""Native grading under the v3 pass rules, on synthetic numbers. No model, no torch and no GPU."""
from array import array
import copy
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_native as controller, glimmer_native_misses as misses, glimmer_native_training as trainer
from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_native as native, glimmer_second_inputs as inputs
from scripts.tests.test_glimmer_native import COORD, SOURCE, request as native_request
from scripts.tests.test_glimmer_pass_rules import frozen, info, measured

SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, encoding="utf-8").strip()


def training_request(**changes):
    return dict(dict(selection=native.TRAINING, source_sha=SOURCE, training_reference=dict(COORD, gpu=1), policy="gpu1",
                     backend="candle-cuda", mode="numerical", download_missing=True), **changes)


def field(which="first", **limits):
    return dict(input=which, limits=limits or None)


def math_record(rope, activations="bf16", **changes):
    entries = [dict(site=site, kernel=None, dtype="f32", count=count) for site, count in native.SITES.items()]
    return dict(dict(schema=native.RECORD_SCHEMA, activations=activations, rope_sha256=native.quant.file_digest(rope), records=entries),
                **changes)


class Requests(unittest.TestCase):
    def test_without_the_field_the_current_limits_stay_in_force(self):
        for value in (native_request("draft", "candle-cuda", "bf16", "native-bf16kv"), training_request()):
            self.assertIsNone(native.requested(value))
            self.assertIsNone(native.mode(value))
            self.assertEqual(native.plan_sources(value, SHA), ())
            self.assertIsNone(native.fetch_limits(value, None, SHA))
            self.assertEqual(native.native_environment(value, None), {})
            native.require_bound(value, None)

    def test_only_sealed_limits_let_v3_decide(self):
        value = native_request("draft", "candle-cuda", "int4", "w4a16-q4kv")
        self.assertEqual(native.components(value), ("draft", "adapter"))
        self.assertEqual(native.mode(dict(value, pass_rules=field())), "record")
        both = field(draft=COORD, adapter=COORD)
        self.assertEqual(native.mode(dict(value, pass_rules=both)), "grade")
        self.assertEqual(native.mode(dict(value, pass_rules=field("second", draft=COORD, adapter=COORD))), "record")
        for bad in (field("second"), field("third"), field(draft=COORD), field(draft=COORD, adapter=COORD, training=COORD),
                    dict(input="first"), dict(both, extra=1), field(draft=COORD, adapter=dict(COORD, run_id=0)), []):
            with self.assertRaises((ValueError, KeyError, TypeError)):
                native.requested(dict(value, pass_rules=bad))
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            native.requested(dict(value, pass_rules=field()), "image")
        with self.assertRaises(ValueError):
            native.require_bound(dict(value, pass_rules=both), None)
        with self.assertRaises(ValueError):
            native.require_bound(value, {})

    def test_the_controllers_accept_the_field(self):
        value = native_request("adapter", "candle-cuda", "bf16", "native-bf16kv")
        for rule in (field(), field(draft=COORD, adapter=COORD)):
            self.assertEqual(controller.exact_request("adapter", dict(value, pass_rules=rule), SOURCE),
                             controller.exact_request("adapter", value, SOURCE))
        trainer.exact_request(training_request(pass_rules=field()), SOURCE)
        with self.assertRaises(ValueError):
            controller.exact_request("adapter", dict(value, pass_rules=field(draft=COORD)), SOURCE)

    def test_training_needs_the_numerical_case_and_no_other_limits(self):
        for bad in (dict(mode="supervised"), dict(policy="gpu0-unknown"), {trainer.variants.FIELD: COORD}):
            with self.assertRaises(ValueError):
                native.requested(training_request(pass_rules=field(), **bad))

    def test_a_second_training_run_needs_the_recorded_permission(self):
        value = training_request(pass_rules=field("second", training=COORD))
        trainer.exact_request(value, SOURCE)
        with patch.object(inputs, "PERMISSION", "not-recorded.json"):
            with self.assertRaises(inputs.PermissionMissing):
                trainer.exact_request(value, SOURCE)
            with self.assertRaises(inputs.PermissionMissing), patch.object(native, "requested", return_value=value["pass_rules"]):
                native.training_context(value, None)

    def test_every_run_names_the_limits_of_its_own_head(self):
        for backend, build, mode, expected in (
                ("candle-cuda", "bf16", "native-bf16kv", ("bf16", "bf16")), ("mlx", "bf16", "native-bf16kv", ("bf16", "bf16")),
                ("candle-cuda", "int4", "w4a16-q4kv", ("int4", "w4a16")), ("mlx", "int4", "w4a8-bf16kv", ("int4", "w4a8")),
                ("candle-cuda", "nvfp4", "mixed-nvfp4kv", ("nvfp4", "nvfp4"))):
            value = dict(native_request("draft", backend, build, mode), pass_rules=field())
            fields, head = native.campaign("draft", value)
            self.assertEqual((fields["build"], head), expected)
            self.assertEqual(native.campaign("adapter", value)[0]["mode"], mode)


class Results(unittest.TestCase):
    bound = dict(request=dict(kind="draft", input="first"), head="bf16", receipt_sha256="r", coordinate=COORD)

    def finish(self, value, others=None, old=None):
        comparison = rules.grade("draft", frozen(), dict(a=measured(1.), b=measured(value)))
        return native.finish("draft", self.bound, comparison, others or {}, old)

    def test_the_old_verdict_stands_beside_the_new_one(self):
        refused = dict(refused=True, reason="old", units=[dict(unit="b")])
        accepted = dict(refused=False, reason=None, units=[])
        self.assertEqual(self.finish(1., old=accepted)["status"], "accepted")
        result = self.finish(1., old=refused)
        self.assertEqual((result["status"], result["old_rule"]), (native.ONLY_NEW, refused))
        self.assertEqual(self.finish(6., old=accepted)["status"], "refused")
        # A pass publishes its scores and limits too.
        self.assertEqual(result["comparison"]["scores"]["worst"]["value"], 1.)
        self.assertEqual(result["comparison"]["limits"], dict(worst=5., level=5.))

    def test_a_confirmed_refusal_is_never_a_plain_pass(self):
        with patch.object(Results, "bound", dict(self.bound, confirmed=[dict(runs=[1])])):
            self.assertEqual(self.finish(1.)["status"], native.CONFIRMED)
            self.assertEqual(self.finish(6.)["status"], "refused")

    def test_a_check_without_a_limit_refuses_alone(self):
        result = self.finish(1., others={"selector check": "wrong table", "candidate check": None})
        self.assertTrue(result["refused"])
        with self.assertRaisesRegex(ValueError, "draft"):
            native.require_accepted(dict(draft=result))
        native.require_accepted(dict(draft=self.finish(1.)))

    def test_a_recorded_run_has_no_verdict(self):
        error = native.Recorded()
        self.assertEqual((error.limit_misses, error.recorded_only), ([], True))
        self.assertFalse(hasattr(error, "pass_rules"))


class PartlyValid(unittest.TestCase):
    """The draft rule is valid and the adapter rule is not, or the reverse."""

    def bound(self, which="first", broken=("adapter",)):
        value = dict(native_request("draft", "candle-cuda", "int4", "w4a16-bf16kv"), pass_rules=field(which, draft=COORD, adapter=COORD))

        def bind(name, *_):
            if name in broken:
                raise native.sealed.InvalidRule(f"RULE FAILED for {name}")
            return dict(Results.bound, coordinate=COORD)

        with tempfile.TemporaryDirectory() as temporary, patch.object(native, "bind", side_effect=bind), \
                patch.object(native.outcomes, "require_open", side_effect=lambda groups, _: dict.fromkeys(groups, [])) as opened:
            return native.fetch_limits(value, Path(temporary) / "limits", SHA), value, opened

    def test_the_valid_part_is_reported_and_the_run_is_not_accepted(self):
        bound, value, opened = self.bound()
        native.require_bound(value, bound)
        opened.assert_called_once_with(["candle-cuda draft int4 w4a16"], SHA)
        native.check_coverage("adapter", bound["adapter"], None)
        native.recheck(dict(adapter=bound["adapter"]))
        old = dict(refused=False, reason=None, units=[])
        with patch.object(native, "old_adapter", return_value=old), patch.object(native, "attempted", return_value=None):
            adapter = native.grade_adapter(bound["adapter"], Path("x"), Path("x"), dict(origin="bf16"))
        self.assertEqual((adapter["status"], adapter["refused"], adapter["old_rule"]), (native.NOT_GRADED, None, old))
        self.assertIn("RULE FAILED for adapter", adapter["campaign_invalid"])
        graded = dict(draft=Results().finish(1.), adapter=adapter)
        with patch("builtins.print") as printed:
            native.report(graded)
        self.assertIn(native.NOT_GRADED, printed.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "no valid v3 limits exist for adapter, so this run is not accepted"):
            native.require_accepted(graded)
        with self.assertRaisesRegex(ValueError, "refused under the v3 pass rules: draft"):
            native.require_accepted(dict(graded, draft=Results().finish(9.)))

    def test_nothing_valid_or_a_second_input_stops_before_the_model(self):
        for options in (dict(broken=("draft", "adapter")), dict(which="second")):
            with self.assertRaises(native.sealed.InvalidRule):
                self.bound(**options)

    def test_a_refusal_is_published_by_the_proof_job_only(self):
        document = dict(request=native_request("draft", "candle-cuda", "int4", "w4a16-bf16kv"))
        graded = dict(draft=Results().finish(9.))
        with patch("builtins.print"), patch.object(native.outcomes, "record") as record:
            native.report(graded)
            record.assert_not_called()
            native.report(graded, document)
        self.assertEqual((record.call_args.args[1]["draft"], record.call_args.args[2]), ("candle-cuda draft int4 w4a16", ["draft"]))


class Coverage(unittest.TestCase):
    def test_limits_must_come_from_the_named_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            v0, reference = root / "raw/v0", root / "reference"
            v0.mkdir(parents=True), reference.mkdir()
            (v0 / native.units.TRAINING_FILE).write_bytes(b"same")
            (reference / "bf16.f32le").write_bytes(b"same")
            bound = dict(root=root, head="training", request=dict(kind="training", input="first"))
            native.check_coverage("training", bound, reference)
            (reference / "bf16.f32le").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "not made from the reference"):
                native.check_coverage("training", bound, reference)


class Candidates(unittest.TestCase):
    """Section 5.2 on a small synthetic vocabulary."""
    WIDTH, TOPK = 12, 3
    case = dict(name="toy")

    def check(self, sealed_logits, native_logits, native_ids=None):
        def top(values):
            return sorted(sorted(range(self.WIDTH), key=lambda i: -values[i])[:self.TOPK])
        shapes = dict(raw_logits=[1, self.WIDTH], candidate_ids=[1, self.TOPK])
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(native.draft_fmt, "matrix_shapes", return_value=shapes), patch.object(native.draft_fmt, "TOPK", self.TOPK), \
                patch.object(native.draft, "matrix_file", side_effect=lambda case, key: key):
            root = Path(temporary)
            for folder, values, ids in (("a", sealed_logits, None), ("b", native_logits, native_ids)):
                (root / folder).mkdir()
                (root / folder / "raw_logits").write_bytes(struct.pack(f"<{self.WIDTH}f", *values))
                (root / folder / "candidate_ids").write_bytes(array("i", ids or top(values)).tobytes())
            return native.check_candidates(lambda name: root / "b" / name, lambda name: root / "a" / name, self.case)

    def test_membership_and_the_ambiguous_cutoff(self):
        base = [float(i) for i in range(self.WIDTH)]
        self.assertEqual(self.check(base, base), 0)
        # IDs 8 and 9 trade places at the cutoff within the error of this row.
        swapped = [*base[:8], 9.25, 8.75, 10., 11.]
        self.assertEqual(self.check(base, swapped), 1)
        with self.assertRaisesRegex(ValueError, "not the top"):
            self.check(base, base, [8, 10, 11])
        with self.assertRaisesRegex(ValueError, "not the top"):
            self.check(base, base, [0, 10, 11])
        # Any true native top set stays within twice its own largest error, so a real jump also counts as ambiguous.
        self.assertEqual(self.check(base, [9.5, *base[1:]]), 1)


class TrainingRecord(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        (self.folder / native.ROPE).write_bytes(struct.pack("<2f", 1., 0.))

    def reason(self, **changes):
        value = math_record(self.folder / native.ROPE, **changes)
        (self.folder / native.RECORD).write_text(json.dumps(value), encoding="utf-8")
        return native.check_record(self.folder, "", "bf16")

    def test_every_site_must_run_in_fp32(self):
        self.assertIsNone(self.reason())
        good = math_record(self.folder / native.ROPE)["records"]
        for index, entry in enumerate(good):
            records = copy.deepcopy(good)
            records[index]["dtype"] = "bf16"
            self.assertIn("not FP32", self.reason(records=records), entry["site"])
            self.assertIn("missing records", self.reason(records=good[:index] + good[index + 1:]), entry["site"])
            records[index].update(dtype="f32", count=entry["count"] - 1 or 1)
            if entry["count"] > 1:
                self.assertIn("missing records", self.reason(records=records), entry["site"])

    def test_a_foreign_or_missing_record_refuses(self):
        for changes in (dict(activations="fp32"), dict(rope_sha256="0" * 64), dict(schema="other"), dict(extra=1),
                        dict(records=[dict(site="other", kernel=None, dtype="f32", count=1)])):
            self.assertIsNotNone(self.reason(**changes), changes)
        (self.folder / native.RECORD).unlink()
        self.assertIn("missing", native.check_record(self.folder, "", "bf16"))


class Training(unittest.TestCase):
    """Both halves. Only the statistic is replaced by given distances."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rows = self.root / "rows"
        self.rows.mkdir()
        for prefix, activations in (("", "bf16"), ("fp32.", "fp32")):
            rope = self.rows / (prefix + native.ROPE)
            rope.write_bytes(b"\0" * 8)
            (self.rows / (prefix + native.RECORD)).write_text(json.dumps(math_record(rope, activations)), encoding="utf-8")
            (self.rows / (prefix + "native.f32le")).write_bytes(b"")
        (self.rows / "fp32.json").write_text(json.dumps(native.fp32.WITNESS["mlx"]), encoding="utf-8")
        self.reference = self.root / "reference"
        self.reference.mkdir()
        (self.reference / "bf16.f32le").write_bytes(b"")
        table = dict(a=info("rows"), b=info("rows"))
        limits = {name: 5. for name in rules.CEILINGS["training"]}
        self.bound = dict(request=dict(kind="training", input="first"), head="training", receipt_sha256="r", coordinate=COORD,
                          child=dict(actions=[], contract=inputs.training_contract("first")),
                          frozen=frozen("training", limits=limits, table=table))

    def grade(self, bf16=1., fp32=0., old=True, math=None, decoded_by_half=None):
        distances = {"native.f32le": bf16, "fp32.native.f32le": fp32}

        def measure(bound, lookup, output):
            value = distances[output("x").name]
            return dict(a=measured(value), b=measured(0.)), []

        calls = iter(math or [None, None])

        def check(*_):
            reason = next(calls)
            if reason:
                raise ValueError(reason)

        default_decoded = {
            "grpo.surrogate": [0.1, -0.2, 0.05, -0.15],
            "grpo.kl": [1e-5, 2e-5, 1e-5, 0.0],
            "grpo.loss": [struct.unpack("<f", struct.pack("<f", 0.05 + 0.1 * 1e-5))[0]],
        }
        decode_iter = iter(decoded_by_half or [default_decoded, default_decoded, default_decoded])

        with patch.object(native, "measure", measure), \
                patch.object(native.training, "decode", side_effect=lambda _: next(decode_iter, default_decoded)), \
                patch.object(native.training, "check_math", check), \
                patch.object(native.variants, "grade_training", return_value=dict(a=dict(v2=dict(accepted=old)))), \
                patch.object(native.misses, "training_rows", return_value=[dict(unit="a", rejected_by=["v2"]), dict(unit="b", rejected_by=["v1"])]):
            return native.grade_training(self.bound, self.rows, "mlx", self.reference, dict(report=dict(units={})))

    def test_release_grader_rejects_loss_only_kl_omission_and_doubling_at_both_precisions(self):
        # KL term = 0.1 * 5e-6 = 5e-7, well below the 32-ulp fp32_floor (~3.81e-6).
        surrogate = [0.1, -0.2, 0.05, -0.15]
        kl = [5e-6, 5e-6, 5e-6, 5e-6]
        policy_loss = sum(-s for s in surrogate) / len(surrogate)
        kl_term = 0.1 * (sum(kl) / len(kl))
        self.assertLess(kl_term, native.training.spec.CALIBRATION["fp32_floor"])

        def pack_f32(val):
            return struct.unpack("<f", struct.pack("<f", val))[0]

        healthy = {"grpo.surrogate": surrogate, "grpo.kl": kl, "grpo.loss": [pack_f32(policy_loss + kl_term)]}
        omitted = {"grpo.surrogate": surrogate, "grpo.kl": kl, "grpo.loss": [pack_f32(policy_loss)]}
        doubled = {"grpo.surrogate": surrogate, "grpo.kl": kl, "grpo.loss": [pack_f32(policy_loss + 2.0 * kl_term)]}
        reversed_kl = {"grpo.surrogate": surrogate, "grpo.kl": kl, "grpo.loss": [pack_f32(policy_loss - kl_term)]}

        # Healthy control passes at both archived precisions.
        self.assertFalse(self.grade(decoded_by_half=[healthy, healthy, healthy])["refused"])

        # Loss-only omission, doubling, and reversal fail at BF16 precision.
        for label, bad, expected_msg in (
            ("bf16-omitted", omitted, "omitted KL"),
            ("bf16-doubled", doubled, "doubled KL"),
            ("bf16-reversed", reversed_kl, "reversed KL"),
        ):
            res = self.grade(decoded_by_half=[bad, healthy, bad])
            self.assertTrue(res["refused"], label)
            self.assertIn(expected_msg, res["others"]["check_math"], label)
            self.assertIsNone(res["others"]["FP32 check_math"], label)

        # Loss-only omission, doubling, and reversal fail at FP32 precision.
        for label, bad, expected_msg in (
            ("fp32-omitted", omitted, "omitted KL"),
            ("fp32-doubled", doubled, "doubled KL"),
            ("fp32-reversed", reversed_kl, "reversed KL"),
        ):
            res = self.grade(decoded_by_half=[healthy, bad, healthy])
            self.assertTrue(res["refused"], label)
            self.assertIsNone(res["others"]["check_math"], label)
            self.assertIn(expected_msg, res["others"]["FP32 check_math"], label)

    def test_both_halves_must_pass(self):
        good = self.grade()
        self.assertEqual((good["status"], good["refused"], len(good["others"])), ("accepted", False, native.TRAINING_CHECKS))
        self.assertTrue(self.grade(bf16=6.)["refused"])
        half = self.grade(fp32=1.)
        self.assertTrue(half["refused"])
        self.assertFalse(half["comparison"]["refused"])
        self.assertIsNotNone(half["others"]["FP32 half"])

    def test_the_old_rule_is_published_with_its_units(self):
        result = self.grade(old=False)
        self.assertEqual(result["status"], native.ONLY_NEW)
        self.assertEqual([row["unit"] for row in result["old_rule"]["units"]], ["a"])

    def test_every_other_check_refuses_alone(self):
        self.assertEqual(self.grade(math=["x", None])["others"]["check_math"], "ValueError: x")
        self.assertIsNotNone(self.grade(math=[None, "x"])["others"]["FP32 check_math"])
        (self.rows / "fp32.json").write_text("{}", encoding="utf-8")
        self.assertTrue(self.grade()["refused"])

    def test_the_rope_tables_of_both_halves_are_one(self):
        rope = self.rows / ("fp32." + native.ROPE)
        rope.write_bytes(b"\1" + b"\0" * 7)
        (self.rows / ("fp32." + native.RECORD)).write_text(json.dumps(math_record(rope, "fp32")), encoding="utf-8")
        result = self.grade()
        self.assertEqual([name for name, reason in result["others"].items() if reason], ["RoPE table"])
        self.assertTrue(result["refused"])

    def test_another_job_is_refused(self):
        self.bound["child"]["contract"] = dict(self.bound["child"]["contract"], token_ids=[1])
        with self.assertRaisesRegex(ValueError, "another job"):
            self.grade()


class Retention(unittest.TestCase):
    def test_a_recorded_training_run_keeps_both_halves_without_a_verdict(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(native.training, "WIDTH", 4):
            root, folders = Path(temporary), []
            for prefix in ("", "fp32"):
                folder = root / ("child" + prefix)
                folder.mkdir()
                (folder / "native.f32le").write_bytes(b"\0" * 4)
                (folder / native.ROPE).write_bytes(b"\0" * 8)
                (folder / native.RECORD).write_text("{}", encoding="utf-8")
                (folder / "receipt.json").write_text(json.dumps(dict(
                    schema="native-glimmer-training-v1", source=SOURCE, mode="numerical", manifest="m",
                    details=dict(native=native.quant.file_digest(folder / "native.f32le")))), encoding="utf-8")
                folders.append(folder)
            (folders[1] / "fp32.json").write_text("{}", encoding="utf-8")
            rows = native.assemble_training(root / "rows", *folders)
            native.check_training_rows(rows, SOURCE)
            document = dict(request=training_request(pass_rules=field()), source=dict(revision=SOURCE))
            out = root / "out"
            misses.retain(native.Recorded(), out, rows, document, COORD["run_id"], COORD["run_attempt"], executable_sha256="e" * 64)
            record, _, _ = misses.verify_retained(out, COORD)
            self.assertEqual((record["recorded_only"], record["misses"], record["executable_sha256"]), (True, [], "e" * 64))
            self.assertNotIn("pass_rules", record)
            self.assertEqual({name[5:] for name in record["files"] if name.startswith("rows/")}, native.TRAINING_FILES)
            (out / "rows/fp32.json").write_text("{ }", encoding="utf-8")
            with self.assertRaises(ValueError):
                misses.verify_retained(out, COORD)
            (folders[1] / "receipt.json").write_text((folders[1] / "receipt.json").read_text(encoding="utf-8").replace(SOURCE, "f" * 40), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different runs"):
                native.check_training_rows(native.assemble_training(root / "mixed", *folders), SOURCE)


class SecondDraftInput(unittest.TestCase):
    def test_the_binary_reads_the_second_campaigns_candidates(self):
        value = dict(native_request("draft", "candle-cuda", "bf16", "native-bf16kv", with_adapter=False),
                     pass_rules=field("second", draft=COORD))
        bound = dict(draft=dict(root=Path("/limits"), head="bf16", request=dict(kind="draft", input="second")))
        self.assertEqual(native.native_environment(value, bound), dict(GLIMMER_NATIVE_PASS_RULES="/limits/raw/v0/bf16"))


if __name__ == "__main__":
    unittest.main()
