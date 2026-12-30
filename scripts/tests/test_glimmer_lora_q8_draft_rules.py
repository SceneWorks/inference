"""The two rules of lora_q8_draft_rules_v1.md in the native controller, on synthetic rows. No model, no torch and no GPU."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_adapted_q8 as q8, glimmer_native as controller, glimmer_pass_rules_native as native
from scripts.tests.test_glimmer_native import COORD, SOURCE, request
from scripts.tests.test_glimmer_pass_rules_native import Results, field

SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=controller.ROOT, text=True, encoding="utf-8").strip()
COMBINED = {("candle-cuda", "int4", "w4a8-q4kv"), ("mlx", "int4", "w4a8-q4kv"), ("candle-cuda", "nvfp4", "mixed-bf16kv")}
MODES = [(backend, build, mode) for build, backends in controller.draft_fmt.PAIRINGS.items() for backend in backends
         for mode in controller.draft_fmt.TARGET_MODES[build]]
CASE = dict(name="long", input_ids=[1], forced_ids=[1], media=[])
SHAPES = dict(tap49=[1, 2], projection=[1, 2], logits=[1, 2])
COMPLETED = dict(actual_devices=["mlx-metal"], body_completed=1)


class Drift(unittest.TestCase):
    """The tap and the projection are [10, y] against BF16 [10, 0], so y/10 is their relative RMSE."""

    def compare(self, native_y, shadow_y, primary_y=1.1, *, vision=(.8, .8, .8), backend="mlx", versions=None, with_draft=False):
        build, mode = ("mlx_q8", "native-bf16kv") if backend == "mlx" else ("candle_q8", "w8a16-bf16kv")
        value = request("adapter", backend, build, mode, with_draft=with_draft)
        document = dict(request=value, draft={} if with_draft else None,
                        adapter=dict(origin="bf16", bf16_origin_transfer="reference-fidelity-required"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            oracle, bf16, base, output = (root / name for name in ("oracle", "bf16", "base", "output"))
            for path in (oracle, bf16, base, output):
                path.mkdir()

            def vec(entry):
                return list(entry) if isinstance(entry, (tuple, list)) else [10., entry]

            def save(path, y, projection, logits):
                for key, row in dict(tap49=vec(y), projection=vec(projection), logits=logits).items():
                    Path(str(path).replace("KEY", key)).write_bytes(struct.pack("<2f", *row))
            save(oracle / "long.KEY.primary.f32le", primary_y, vision[2], [2., 1.])
            save(oracle / "long.KEY.shadow.f32le", shadow_y, vision[1], [2., 1.001])
            save(bf16 / "long.KEY.primary.f32le", 0., 0., [2., 1.])
            save(base / "long.KEY.primary.f32le", 0., 0., [2., 1.1])
            save(output / "target.long.KEY.native.f32le", native_y, vision[0], [2., 1.])
            (oracle / "manifest.json").write_text(json.dumps(dict(request=value)), encoding="utf-8")
            (oracle / "receipt.json").write_text(json.dumps(dict(request=value)), encoding="utf-8")
            roots = dict(adapter_reference=oracle, adapted_bf16_reference=bf16, base_reference=base)

            def versioned(_, path, roots, case, key, limits):
                return dict(controller.adapter_art.verify_native_rows(path, oracle, value, case, key, SHAPES[key], base, None), versions=versions,
                            adapted_bf16_fidelity=q8.drift(path, oracle, bf16, case, key, SHAPES[key]))
            with (mock.patch.multiple(controller.quant_art, cases=lambda: [CASE], matrix_shapes=lambda _: SHAPES),
                  mock.patch.multiple(controller.adapter_art, cases=lambda: [CASE], matrix_shapes=lambda _: SHAPES),
                  mock.patch.object(controller.adapter_art, "verify_witnesses", return_value={}),
                  mock.patch.object(controller.adapter_fmt, "witness_shapes", return_value={}),
                  mock.patch.object(controller.variants, "require_bound"),
                  mock.patch.object(controller, "versioned_rows", side_effect=versioned), mock.patch("builtins.print") as printed):
                result = controller.target_comparison(document, output, roots, limits=None if versions is None else {})
                return document, result, printed

    def test_the_fp32_reference_is_limited_and_the_native_drift_is_recorded(self):
        for with_draft in (False, True):
            document, result, printed = self.compare(1.2, .8, with_draft=with_draft)
            decision = result["adapter_decisions"]["adapted_bf16_fidelity"]
            self.assertEqual({key: decision[key] for key in q8.LIMITED}, q8.LIMITED)
            self.assertEqual(q8.LIMITED["limits"], dict(max_relative_rmse=.1, max_cosine_distance=.005))
            self.assertEqual(q8.LIMITED["limited"], dict(logits=q8.FP32, taps=q8.FP32, projections=q8.NATIVE))
            self.assertEqual(decision["reference_over_limit"], [])
            self.assertAlmostEqual(decision["reference_drift"]["long.tap49"]["max_relative_rmse"], .08)
            self.assertAlmostEqual(decision["native_drift"]["long.tap49"]["max_relative_rmse"], .12)
            self.assertEqual([(entry["matrix"], entry["metric"], entry["limit"]) for entry in decision["native_over_limit"]],
                             [("long.tap49", "max_relative_rmse", .1), ("long.tap49", "max_cosine_distance", .005)])
            logged = json.loads(printed.call_args.args[0])
            self.assertEqual(logged["native_over_limit"], decision["native_over_limit"])
            self.assertIs(logged["reference_parity_passed"], True)
            self.assertIs(logged["native_fidelity_passed"], False)
            self.assertEqual(logged["fidelity_status"], q8.REFERENCE_PARITY_ONLY)
            # A passing FP32 Q8 reference alone cannot grant native fidelity.
            self.assertIs(decision["reference_parity"]["passed"], True)
            self.assertIs(decision["native_fidelity"]["passed"], False)
            self.assertIs(decision["native_fidelity"]["logits_and_taps_passed"], False)
            self.assertIs(decision["native_fidelity"]["projections_passed"], True)
            self.assertEqual(decision["fidelity_status"], q8.REFERENCE_PARITY_ONLY)
            self.assertIs(decision["passed"], False)
            self.assertIs(result["reference_parity"], True)
            self.assertIs(result["native_fidelity"], False)
            self.assertEqual(result["fidelity_status"], q8.REFERENCE_PARITY_ONLY)
            self.assertIs(result["transfer_parity"], False)
            # The published records keep the native values too.
            self.assertAlmostEqual(result["cases"][0]["tap49"]["adapted_bf16_fidelity"]["max_relative_rmse"], .12)
            self.assertEqual(json.loads(json.dumps(decision)), decision)

    def test_all_four_long_tap49_payloads_reproduce_same_native_over_limit_verdict(self):
        """Both rejected (52016278338, 52029214729) and both accepted (52212561690, 52216190905)
        long.tap49 payloads reproduce ~0.120015 relative RMSE and ~0.007211 cosine distance."""
        native_tap49 = (9.913846, 1.197074)
        shadow_tap49 = (9.9676, 0.80433)
        payloads = [
            ("rejected-52016278338-plain", False, None),
            ("rejected-52029214729-drafted", True, None),
            ("accepted-52212561690-plain", False, dict(v1=dict(accepted=False), v2=dict(accepted=True))),
            ("accepted-52216190905-drafted", True, dict(v1=dict(accepted=False), v2=dict(accepted=True))),
        ]
        verdicts = []
        for label, with_draft, versions in payloads:
            with self.subTest(payload=label):
                document, result, _ = self.compare(
                    native_tap49, shadow_tap49, primary_y=(9.92, 1.15),
                    vision=(.801, 1.223, .95), versions=versions, with_draft=with_draft)
                decision = result["adapter_decisions"]["adapted_bf16_fidelity"]
                observed = decision["native_drift"]["long.tap49"]
                self.assertAlmostEqual(observed["max_relative_rmse"], 0.120015, places=5)
                self.assertAlmostEqual(observed["max_cosine_distance"], 0.007211, places=5)
                self.assertIs(decision["reference_parity"]["passed"], True)
                self.assertIs(decision["native_fidelity"]["passed"], False)
                self.assertIs(decision["native_fidelity"]["logits_and_taps_passed"], False)
                self.assertIs(decision["native_fidelity"]["projections_passed"], True)
                self.assertIs(decision["passed"], False)
                self.assertEqual(decision["fidelity_status"], q8.REFERENCE_PARITY_ONLY)
                self.assertIs(result["reference_parity"], True)
                self.assertIs(result["native_fidelity"], False)
                self.assertIs(result["transfer_parity"], False)
                receipt = controller.acceptance(
                    "adapter",
                    document | dict(model=dict(revision="c"*40, sha256={"config.json": "d"*64}),
                                    draft=dict(revision="e"*40) if with_draft else None,
                                    source=dict(revision=SOURCE)),
                    dict(target=result, draft={} if with_draft else None, generation=dict(rollback={})),
                    7, 1, COMPLETED)
                self.assertIs(receipt["reference_parity"], True)
                self.assertIs(receipt["native_fidelity"], False)
                self.assertEqual(receipt["fidelity_status"], q8.REFERENCE_PARITY_ONLY)
                self.assertIs(receipt["transfer_parity"], False)
                verdicts.append((
                    decision["passed"],
                    decision["fidelity_status"],
                    decision["reference_parity"]["passed"],
                    decision["native_fidelity"]["passed"],
                    [(e["matrix"], e["metric"], e["limit"]) for e in decision["native_over_limit"]],
                ))
        self.assertEqual(len(set(tuple((a, b, c, d, tuple(e)) for a, b, c, d, e in verdicts))), 1)

    def test_native_fidelity_passes_only_when_native_and_reference_both_pass(self):
        for with_draft in (False, True):
            document, result, printed = self.compare(.8, .8, primary_y=.8, with_draft=with_draft)
            decision = result["adapter_decisions"]["adapted_bf16_fidelity"]
            self.assertEqual(decision["native_over_limit"], [])
            self.assertIs(decision["reference_parity"]["passed"], True)
            self.assertIs(decision["native_fidelity"]["passed"], True)
            self.assertEqual(decision["fidelity_status"], q8.NATIVE_FIDELITY)
            self.assertIs(decision["passed"], True)
            self.assertIs(result["reference_parity"], True)
            self.assertIs(result["native_fidelity"], True)
            self.assertIs(result["transfer_parity"], True)
            logged = json.loads(printed.call_args.args[0])
            self.assertIs(logged["native_fidelity_passed"], True)
            self.assertEqual(logged["fidelity_status"], q8.NATIVE_FIDELITY)
            receipt = controller.acceptance(
                "adapter",
                document | dict(model=dict(revision="c"*40, sha256={"config.json": "d"*64}),
                                draft=dict(revision="e"*40) if with_draft else None,
                                source=dict(revision=SOURCE)),
                dict(target=result, draft={} if with_draft else None, generation=dict(rollback={})),
                7, 1, COMPLETED)
            self.assertIs(receipt["reference_parity"], True)
            self.assertIs(receipt["native_fidelity"], True)
            self.assertEqual(receipt["fidelity_status"], q8.NATIVE_FIDELITY)
            self.assertIs(receipt["transfer_parity"], True)

    def test_an_fp32_reference_beyond_the_limit_refuses_whatever_the_native_run_does(self):
        for native_y in (1.2, .9):
            with self.assertRaisesRegex(ValueError, "FP32 output of the adapted Q8 reference drifts"):
                self.compare(native_y, 1.01, 1.2)

    def test_a_projection_keeps_the_limits_on_the_native_output(self):
        accepted = dict(v1=dict(accepted=False), v2=dict(accepted=True))
        for versions in (None, accepted):
            for with_draft in (False, True):
                # The FP32 value is published and never refuses.
                _, result, printed = self.compare(1.2, .8, vision=(.8, 1.2, 1.), versions=versions, with_draft=with_draft)
                decision = result["adapter_decisions"]["adapted_bf16_fidelity"]
                self.assertAlmostEqual(decision["reference_drift"]["long.projection"]["max_relative_rmse"], .12)
                self.assertAlmostEqual(decision["native_drift"]["long.projection"]["max_relative_rmse"], .08)
                self.assertEqual([(entry["matrix"], entry["metric"]) for entry in decision["reference_over_limit"]],
                                 [("long.projection", "max_relative_rmse"), ("long.projection", "max_cosine_distance")])
                line = json.loads(printed.call_args.args[0])
                self.assertEqual(line["reference_over_limit"], decision["reference_over_limit"])
                self.assertAlmostEqual(line["reference"]["projections"]["max_relative_rmse"], .12)
                self.assertAlmostEqual(line["native"]["logits_and_taps"]["max_relative_rmse"], .12)
                self.assertEqual({entry["matrix"] for entry in decision["native_over_limit"]}, {"long.tap49"})
                with self.assertRaisesRegex(ValueError, r"adapted Q8 fidelity.*long\.projection.*max_relative_rmse"):
                    self.compare(.8, .8, vision=(1.2, .8, 1.), versions=versions, with_draft=with_draft)

    def test_a_native_output_that_fails_its_q8_reference_refuses(self):
        # v1: twice the distance of 0.3 between the two reference outputs.
        with self.assertRaisesRegex(ValueError, "exceeds independent bound"):
            self.compare(1.8, .8)
        accepted, refused = (dict(v1=dict(accepted=True), v2=dict(accepted=value)) for value in (True, False))
        self.compare(1.2, .8, versions=accepted)
        with self.assertRaisesRegex(ValueError, "v2 limits"):
            self.compare(1.2, .8, versions=refused)

    def test_the_other_fidelity_metrics_still_refuse_the_native_output(self):
        with self.assertRaisesRegex(ValueError, "adapted Q8 fidelity.*max_relative_abs"):
            self.compare(2.1, .8, 1.6)

    def test_cuda_q8_keeps_its_rule(self):
        self.compare(.9, .8, backend="candle-cuda")
        with self.assertRaisesRegex(ValueError, "native adapted Q8 fidelity"):
            self.compare(1.2, .8, backend="candle-cuda")

    def test_only_mlx_q8_with_an_adapter_takes_the_rule_and_names_it_in_its_receipt(self):
        for backend, build, mode in MODES:
            for with_draft, with_adapter in ((False, True), (True, True), (True, False)):
                value = request("adapter" if with_adapter else "draft", backend, build, mode, with_draft, with_adapter)
                chosen = build == "mlx_q8" and with_adapter
                self.assertIs(q8.selected(value), chosen)
                document = dict(request=value, model=dict(revision="c"*40, sha256={"config.json": "d"*64}), draft=None,
                                adapter={} if with_adapter else None, source=dict(revision=SOURCE))
                receipt = controller.acceptance("adapter", document, dict(target=dict(bf16_transfer="qualified", transfer_parity=True)), 7, 1, COMPLETED)
                self.assertEqual(receipt.get("q8_drift_limit"), q8.LIMITED if chosen else None)


RECORDED = dict(case="short", matrix="tap37", row=0, metric="max_abs", value=9.)


class DraftLimitsOnly(unittest.TestCase):
    def test_exactly_the_three_combined_modes_bind_draft_limits_alone(self):
        self.assertEqual(native.DRAFT_ONLY, COMBINED)
        for identity in MODES:
            value = dict(request("adapter", *identity), limits_reference=COORD)
            alone, both = (dict(value, pass_rules=rule) for rule in (field(draft=COORD), field(draft=COORD, adapter=COORD)))
            right, wrong = (alone, both) if identity in COMBINED else (both, alone)
            with self.subTest(identity):
                controller.exact_request("adapter", right, SOURCE)
                self.assertEqual(native.mode(right), "grade")
                for bad in (wrong, dict(value, pass_rules=field(adapter=COORD))):
                    with self.assertRaisesRegex(ValueError, "need limits for exactly"):
                        controller.exact_request("adapter", bad, SOURCE)
        for identity in COMBINED:
            # Without the other component the request names its own limits, as before.
            self.assertEqual(native.components(request("adapter", *identity, with_draft=False)), ("adapter",))
            self.assertEqual(native.components(request("draft", *identity, with_adapter=False)), ("draft",))

    def test_nvfp4_needs_the_v3_draft_limits_before_the_layer_check_replaces_anything(self):
        value = dict(request("adapter", "candle-cuda", "nvfp4", "mixed-bf16kv"), limits_reference=COORD)
        graded = dict(value, pass_rules=field(draft=COORD))
        self.assertTrue(controller.layer_checked(graded))
        for other in (value, dict(value, pass_rules=field()), dict(value, pass_rules=field("second", draft=COORD)), dict(graded, adapter_origin=None)):
            self.assertFalse(controller.layer_checked(other))
        self.assertFalse(controller.layer_checked(dict(request("adapter", "candle-cuda", "int4", "w4a8-q4kv"), pass_rules=field(draft=COORD))))
        # MLX W4A8 has a layer check of its own. Neither check names the other.
        packed = dict(request("adapter", "mlx", "int4", "w4a8-q4kv"), pass_rules=field(draft=COORD))
        self.assertTrue(controller.layer_checked(packed))
        self.assertEqual([controller.whole_model(item)["requires"] for item in (graded, packed)],
                         ["glimmer-nvfp4-lora-layers-v1", "glimmer-lora-layers-v1"])
        with self.assertRaisesRegex(ValueError, "v2 limits"):
            controller.exact_request("adapter", {key: item for key, item in graded.items() if key != "limits_reference"}, SOURCE)

        def receipt(item):
            document = dict(request=item, model=dict(revision="c"*40, sha256={"config.json": "d"*64}), draft=dict(revision="e"*40), adapter={},
                            source=dict(revision=SOURCE))
            result = dict(target=dict(bf16_transfer="refused", transfer_parity=False), draft=["accepted"], generation=dict(rollback={}))
            return controller.acceptance("adapter", document, result, 7, 1, COMPLETED)
        found = receipt(graded)
        self.assertEqual((found["accepted"], found["target_parity"], found["whole_model_limits"]), (False, False, controller.WHOLE_MODEL))
        self.assertEqual(found["whole_model_limits"]["requires"], "glimmer-nvfp4-lora-layers-v1")
        self.assertIs(found["draft_parity"], True)
        self.assertIs(receipt(value)["accepted"], True)  # Its old limits decided, so nothing was replaced.
        packed = receipt(dict(request("adapter", "candle-cuda", "int4", "w4a8-q4kv"), pass_rules=field(draft=COORD)))
        self.assertEqual((packed["accepted"], "whole_model_limits" in packed), (True, False))

    def witnesses(self, identity, graded, refuse=None, v2=True):
        """The number of planes compared with the adapter reference."""
        value = dict(request("adapter", *identity), limits_reference=COORD, pass_rules=field(**dict.fromkeys(graded, COORD)))
        if not v2:
            del value["limits_reference"]
        document = dict(request=value, adapter=dict(origin=value["adapter_origin"], bf16_origin_transfer="refused"), draft={})
        passed = dict(accepted=True, rejected_by=[])
        shapes = controller.adapter_fmt.witness_shapes()
        with (mock.patch.object(controller.variants, "require_bound"), mock.patch.object(controller, "limit_misses", return_value=[RECORDED]),
              mock.patch.object(controller, "versioned_rows", side_effect=lambda *_: dict(versions=dict(v1=passed, v2=passed))),
              mock.patch.object(controller.adapter_art, "verify_witnesses", return_value={name: {} for name in shapes}),
              mock.patch.object(controller.adapter_art, "decisions", return_value=dict(adapted_bf16_fidelity=dict(passed=None))),
              mock.patch.object(controller.draft_art, "compare_native_matrix", side_effect=refuse) as planes, mock.patch("builtins.print")):
            result = controller.target_comparison(document, Path("/x"), dict(adapter_reference=Path("/r"), base_reference=Path("/b")), limits={} if v2 else None, graded=graded)
            return planes.call_count, result

    def test_the_layer_check_of_mlx_w4a8_replaces_the_adapter_comparison(self):
        read = controller.quant_art.read_json
        with (mock.patch.object(controller.quant_art, "read_json", side_effect=lambda path: dict(request={}) if path.name == "receipt.json" else read(path)),
              mock.patch.object(controller.lora_layers, "recorded_rows", return_value={}),
              mock.patch.object(controller.lora_layers, "require_vision") as vision):
            count, result = self.witnesses(("mlx", "int4", "w4a8-q4kv"), dict(draft={}), ValueError("wrong residual"), v2=False)
        self.assertEqual((count, result["whole_model_misses"]), (0, [RECORDED]))
        vision.assert_called_once_with([RECORDED], 'v1')

    def test_draft_limits_do_not_excuse_the_adapter_comparison(self):
        every = sum(len(planes) for planes in controller.adapter_fmt.witness_shapes().values())
        for backend in ("candle-cuda", "mlx"):
            identity = (backend, "int4", "w4a8-q4kv")
            self.assertEqual(self.witnesses(identity, dict(draft={}))[0], every)
            with self.assertRaisesRegex(ValueError, "wrong residual"):
                self.witnesses(identity, dict(draft={}), ValueError("wrong residual"))
        # v3 adapter limits replace it elsewhere, and the layer check replaces it on NVFP4, where every miss stays listed.
        self.assertEqual(self.witnesses(("candle-cuda", "int4", "w4a16-q4kv"), dict(draft={}, adapter={}))[0], 0)
        count, result = self.witnesses(("candle-cuda", "nvfp4", "mixed-bf16kv"), dict(draft={}))
        self.assertEqual((count, result["whole_model_misses"]), (0, [RECORDED]))

    def bound(self, identity, refusals=(), broken=False):
        value = dict(request("adapter", *identity), pass_rules=field(draft=COORD))
        committed = dict(refused=list(refusals), fixed=[], confirmed=[], list_sha256=None)
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.object(native, "bind", return_value=dict(Results.bound, coordinate=COORD),
                                side_effect=native.sealed.InvalidRule("RULE FAILED") if broken else None) as bind,
              mock.patch.object(native.outcomes, "committed", return_value=(committed, None)),
              mock.patch.object(native.outcomes, "published", return_value=[])):
            result = native.fetch_limits(value, Path(folder) / "limits", SHA)
        self.assertEqual([call.args[0] for call in bind.call_args_list], ["draft"])
        native.require_bound(value, result)
        return value, result

    def test_a_standing_draft_refusal_stops_the_combined_run_and_an_adapter_one_does_not(self):
        code = native.outcomes.code(SHA)
        for identity, group in ((("candle-cuda", "int4", "w4a8-q4kv"), "candle-cuda draft int4 w4a8"),
                                (("mlx", "int4", "w4a8-q4kv"), "mlx draft int4 w4a8"),
                                (("candle-cuda", "nvfp4", "mixed-bf16kv"), "candle-cuda draft nvfp4 nvfp4")):
            refusal = dict(group=group, source_sha=SHA, code_sha256=code, run_id=5, run_attempt=1)
            value, bound = self.bound(identity, [dict(refusal, group="another build")])
            self.assertEqual((set(bound), bound["draft"]["confirmed"]), ({"draft"}, []))
            self.assertEqual(native.groups(value), dict(draft=group))
            with self.assertRaisesRegex(native.outcomes.Stands, group):
                self.bound(identity, [refusal])
            with self.assertRaises(native.sealed.InvalidRule):
                self.bound(identity, broken=True)

    def test_a_v3_draft_refusal_refuses_the_run_and_is_published_for_its_group(self):
        document = dict(request=dict(request("adapter", "candle-cuda", "nvfp4", "mixed-bf16kv"), pass_rules=field(draft=COORD)), adapter={})
        old = dict(refused=True, reason="old", units=[dict(matrix="draft.block_hidden")])
        for score, refused in ((1., []), (9., ["draft"])):
            with (mock.patch.object(controller, "with_books", side_effect=lambda *args: args[-1](None)),
                  mock.patch.object(native, "grade_draft", return_value=Results().finish(score, old=old)),
                  mock.patch.object(native, "grade_adapter") as adapter,
                  mock.patch.object(native.outcomes, "record") as record, mock.patch("builtins.print")):
                graded = controller.grade_pass_rules(document, None, dict(draft_reference=None), None, None, None, dict(draft={}))
                native.report(graded, document)
            adapter.assert_not_called()
            self.assertEqual(record.call_args.args[1:], (dict(draft="candle-cuda draft nvfp4 nvfp4"), refused))
            self.assertEqual(graded["draft"]["old_rule"], old)
            if refused:
                with self.assertRaisesRegex(ValueError, "refused under the v3 pass rules: draft"):
                    native.require_accepted(graded)
            else:
                native.require_accepted(graded)


if __name__ == "__main__":
    unittest.main()
