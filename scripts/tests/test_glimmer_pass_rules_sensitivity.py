"""Sensitivity, historical replay, and anti-post-hoc tests for revised Glimmer pass rules (SW-7710).

CPU-only unit tests (no torch, no numpy, no GPU, no learned model/layer/training forward/backward compute).
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapted_q8 as adapted_q8
from scripts.ci import glimmer_lora_layers as lora_layers
from scripts.ci import glimmer_pass_rules as pass_rules
from scripts.ci import glimmer_pass_rules_sensitivity as sens
from scripts.tests import test_glimmer_lora_layers as lora_test_helpers
from scripts.tests import test_glimmer_pass_rules as pass_rules_test_helpers

CUDA_W4A16 = lora_layers.COMPONENTS[("candle-cuda", "int4", "w4a16-q4kv")]
MLX_W4A8 = lora_layers.COMPONENTS[("mlx", "int4", "w4a8-q4kv")]


class HistoricalReplayTests(unittest.TestCase):
    """AC1: Replay available historical evidence under both grading rules."""

    def test_replays_all_seven_required_areas_and_preserves_original_verdicts(self) -> None:
        summary = sens.replay_historical_evidence()
        self.assertEqual(summary["areas_covered"], sorted(sens.REQUIRED_AREAS))
        self.assertGreaterEqual(summary["total_cases"], 23)
        self.assertGreater(summary["unverified_missing_tensors_count"], 0)
        self.assertGreater(summary["preserved_refusals_count"], 0)
        # Arithmetic bounds and calibrated limits are explicitly distinguished.
        for basis in sens.LIMIT_BASES:
            self.assertGreater(summary["by_limit_basis"][basis], 0, basis)

        by_id = {row["id"]: row for row in summary["cases"]}
        # Missing old tensors stay explicitly unverified, and original refusals are preserved.
        for case_id in (
            "training-cuda-51353110466",
            "whole-model-cuda-w4a16-51380485257",
            "step-cuda-w4a8-51697350084",
            "layer-cuda-bf16-lora-52010906059",
            "draft-nvfp4-51350585999",
            "attention-rounding-mlx-51785482814",
            "lora-coverage-cuda-w4a16-52125771618",
        ):
            self.assertEqual(by_id[case_id]["new_rule_verdict"], sens.UNVERIFIED_MISSING_TENSORS, case_id)

        # Historical refusals caught by BOTH old and new rules stay refused under both.
        for case_id in ("step-mlx-w4a8-51770804616", "step-mlx-w4a8-51770808387"):
            self.assertEqual(by_id[case_id]["original_verdict"], "refused")
            self.assertEqual(by_id[case_id]["old_rule_verdict"], "refused")
            self.assertEqual(by_id[case_id]["new_rule_verdict"], "refused")

        # Recorded v3 refusals (RoPE mismatch & TF32 selector) stay refused under new rule.
        for case_id in ("training-cuda-52146748293", "draft-mlx-w4a16-52008581978"):
            self.assertEqual(by_id[case_id]["original_verdict"], "refused")
            self.assertEqual(by_id[case_id]["new_rule_verdict"], "refused")

        # Recorded passing runs that still miss old rules show old=refused, new=accepted.
        for case_id in (
            "training-mlx-52024330722",
            "training-cuda-52211577505",
            "whole-model-cuda-w4a16-52260357059",
            "layer-cuda-nvfp4-lora-52206897637",
            "draft-mlx-bf16-52219163336",
            "draft-cuda-bf16-52274450168",
        ):
            self.assertEqual(by_id[case_id]["old_rule_verdict"], "refused", case_id)
            self.assertEqual(by_id[case_id]["new_rule_verdict"], "accepted", case_id)

        # Verify MLX BF16 52219163336 and CUDA BF16 52274450168 carry their distinct v3 metrics.
        fixture_by_id = {case["id"]: case for case in sens.load_sensitivity_fixture()["historical_cases"]}
        self.assertEqual(
            fixture_by_id["draft-mlx-bf16-52219163336"]["new_rule_checks"],
            [{"metric": "v3.worst_row", "measured": 3.5560, "limit": 3.6464}],
        )
        self.assertEqual(
            fixture_by_id["draft-cuda-bf16-52274450168"]["new_rule_checks"],
            [{"metric": "v3.level", "measured": 1.0213, "limit": 1.0406}],
        )

    def test_aligns_with_committed_outcomes_and_preserves_locked_files(self) -> None:
        alignment = sens.verify_outcomes_alignment(ROOT)
        self.assertEqual(alignment["outcomes_refused_verified"], [52008581978, 52146748293])
        # Verify pass_rules_v3.md was not modified.
        doc_sha = hashlib.sha256((ROOT / pass_rules.METHOD).read_bytes()).hexdigest()
        self.assertEqual(doc_sha, pass_rules_test_helpers.DOCUMENT_SHA256)

    def test_missing_tensors_cannot_be_marked_accepted(self) -> None:
        fixture = sens.load_sensitivity_fixture()
        tampered = json.loads(json.dumps(fixture))
        tampered["historical_cases"][0]["tensors_available"] = False
        tampered["historical_cases"][0]["new_rule_checks"] = [{"metric": "x", "measured": 0.1, "limit": 1.0}]
        with self.assertRaisesRegex(ValueError, "must stay unverified"):
            sens.replay_historical_evidence(tampered)


class DefectSensitivityAndBoundaryTests(unittest.TestCase):
    """AC2: Finite results, biased accumulation, wrong projection scale, skipped layers, missing controls, boundaries, exemptions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cuda_report = lora_test_helpers.passing(CUDA_W4A16)
        cls.mlx_report = lora_test_helpers.passing(MLX_W4A8)

    def _clone_report(self, base: dict) -> dict:
        return json.loads(json.dumps(base))

    def test_requires_finite_results_everywhere(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(pass_rules.Refused):
                pass_rules.distances([1.0, bad], [1.0, 2.0])
            with self.assertRaises(sens.NonFiniteValueError):
                sens.check_nvfp4_accumulation(1.0, bad, norm=1.0, abs_sum=4.0, k=4096, chains=sens.NVFP4_W4A16_CHAINS)
            with self.assertRaises(sens.NonFiniteValueError):
                sens.check_projection_scale([1.0, 2.0], [1.0, bad], bound=0.01)

        # Non-finite values in glimmer_lora_layers.verdict are rejected.
        place = "short 30 156-161"
        report = self._clone_report(self.cuda_report)
        report["full"][place]["rounding"]["up"]["expected"] = math.nan
        with self.assertRaisesRegex(ValueError, "wrong count"):
            lora_layers.verdict(CUDA_W4A16, report)

        # Non-finite values in pinned spec evaluation are rejected.
        spec = sens.pin_rule_spec(
            rule_id="finite-check",
            limit_basis="arithmetic_bound",
            measured_quantity="fp64_error",
            thresholds={"max_error": 0.01},
            controls=("scale-check",),
        )
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(sens.NonFiniteValueError):
                sens.evaluate_pinned(
                    spec,
                    {
                        "measured_quantity": "fp64_error",
                        "scores": {"max_error": bad},
                        "controls": {"scale-check": True},
                    },
                )

    def test_nvfp4_biased_accumulation_within_and_beyond_justified_rounding(self) -> None:
        # K = 19968 W4A4 (64 products, 1 chain), exact = norm = 1.0, abs_sum = sqrt(K).
        k = 19968
        exact, norm, abs_sum = 1.0, 1.0, math.sqrt(k)
        reach_old = sens.nvfp4_reach(exact, norm, k, sens.NVFP4_W4A4_CHAINS, include_lean=False)
        reach_new = sens.nvfp4_reach(exact, norm, k, sens.NVFP4_W4A4_CHAINS, include_lean=True)
        self.assertGreater(reach_new, reach_old)

        # 1. Justified one-sided 2u truncation: between old unbiased reach and revised lean reach.
        justified = exact - 0.5 * (reach_old + reach_new)
        res_justified = sens.check_nvfp4_accumulation(
            exact, justified, norm=norm, abs_sum=abs_sum, k=k, chains=sens.NVFP4_W4A4_CHAINS
        )
        self.assertFalse(res_justified["passes_old_reach"])
        self.assertTrue(res_justified["passes_new_reach"])
        self.assertTrue(res_justified["passes_new_bound_b"])

        # 2. Biased accumulation just beyond justified rounding reach -> rejected.
        over_reach = exact - 1.05 * reach_new
        res_over = sens.check_nvfp4_accumulation(
            exact, over_reach, norm=norm, abs_sum=abs_sum, k=k, chains=sens.NVFP4_W4A4_CHAINS
        )
        self.assertFalse(res_over["passes_new_reach"])

        # 3. Single-step BF16 partial sum drift (2^-7 = 0.0078125) stays inside loose worst-case B
        # at K=19968 (as documented in nvfp4_lora_layers_v1.md section 3) and is caught by reach.
        bf16_bias = exact - 0.0078125
        res_bf16 = sens.check_nvfp4_accumulation(
            exact, bf16_bias, norm=norm, abs_sum=abs_sum, k=k, chains=sens.NVFP4_W4A4_CHAINS
        )
        self.assertFalse(res_bf16["passes_new_reach"])
        self.assertTrue(res_bf16["passes_new_bound_b"])

        # 4. Bias exceeding worst-case B (e.g. skipped projection -> 0.0 where exact=1.0 > B) is rejected by BOTH.
        res_skip = sens.check_nvfp4_accumulation(
            exact, 0.0, norm=norm, abs_sum=abs_sum, k=k, chains=sens.NVFP4_W4A4_CHAINS
        )
        self.assertFalse(res_skip["passes_new_reach"])
        self.assertFalse(res_skip["passes_new_bound_b"])

    def test_attention_rounding_6_sigma_accepts_fp32_and_rejects_bf16_partial_sums(self) -> None:
        rng = random.Random(20261230)
        dim = 16
        keys = 256
        scale = 1.0 / math.sqrt(dim)
        q = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        k_rows = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(keys)]
        v_rows = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(keys)]

        ref = sens.attention_step_reference_and_limits(q, k_rows, v_rows, scale)

        # Known-correct FP32 accumulation passes 6*sigma.
        scores = [math.fsum(a * b for a, b in zip(q, k_vec, strict=True)) * scale for k_vec in k_rows]
        top = max(scores)
        weights = [math.exp(s - top) for s in scores]
        total_w = sum(weights)
        fp32_out = [sum(w * v_vec[j] for w, v_vec in zip(weights, v_rows, strict=True)) / total_w for j in range(dim)]
        ok = sens.check_attention_rounding(q, k_rows, v_rows, scale, fp32_out)
        self.assertTrue(ok["passes_new"])

        # Numerical boundary: 0.99 * 6*sigma passes, 1.05 * 6*sigma refuses.
        just_in = [y + 0.99 * lim for y, lim in zip(ref["exact"], ref["new_limits"], strict=True)]
        just_out = [y + 1.05 * lim for y, lim in zip(ref["exact"], ref["new_limits"], strict=True)]
        self.assertTrue(sens.check_attention_rounding(q, k_rows, v_rows, scale, just_in)["passes_new"])
        self.assertFalse(sens.check_attention_rounding(q, k_rows, v_rows, scale, just_out)["passes_new"])

        # Isolated defect: rounding partial sums to BF16 (as in refused MLX W4A8 runs 51770804616/51770808387) is rejected.
        bf16_partial = [0.0] * dim
        bf16_mass = 0.0
        for w, v_vec in zip(weights, v_rows, strict=True):
            bf16_mass = sens.round_bf16(bf16_mass + w)
            for j in range(dim):
                bf16_partial[j] = sens.round_bf16(bf16_partial[j] + w * v_vec[j])
        bf16_out = [s_j / bf16_mass for s_j in bf16_partial]
        bad = sens.check_attention_rounding(q, k_rows, v_rows, scale, bf16_out)
        self.assertFalse(bad["passes_new"])

    def test_attention_lane_reduction_matches_step_limit_strided_order(self) -> None:
        # With 64 keys, parts 0..63 are populated and 64..127 are empty.
        # step_limit.rs reduces `parts.iter().skip(lane).step_by(32)` (so lane l gets parts l and l+32),
        # unlike contiguous `lane * 4 + slot` (which puts 4 populated parts in lanes 0..15 and 0 in 16..31).
        dim = 4
        keys = 64
        scale = 0.5
        q = [1.0, 0.0, 0.0, 0.0]
        # Distinct scores and values so lane partial-sum squaring distinguishes strided vs contiguous order.
        k_rows = [[float(i % 7) * 0.25, 0.0, 0.0, 0.0] for i in range(keys)]
        v_rows = [[float((i + 1) * (j + 1)) for j in range(dim)] for i in range(keys)]

        ref = sens.attention_step_reference_and_limits(q, k_rows, v_rows, scale)

        # Independently compute step_limit.rs strided lane reduction (lane, lane+32, lane+64, lane+96)
        # and contiguous lane reduction (lane*4 + slot) to verify exact match with strided and divergence from contiguous.
        scores = [math.fsum(a * b for a, b in zip(q, k_vec, strict=True)) * scale for k_vec in k_rows]
        top = max(scores)
        parts_peak = [-math.inf] * sens.ATTENTION_PARTS
        parts_mass = [0.0] * sens.ATTENTION_PARTS
        parts_sum = [[0.0] * dim for _ in range(sens.ATTENTION_PARTS)]
        errors = 0.0
        base_masses = 0.0
        linear = [0.0] * dim
        square = [0.0] * dim
        base_sums_sq = [0.0] * dim
        base_rescaled: list[tuple[float, float, list[float]]] = []
        for i, (s, k_vec, v_vec) in enumerate(zip(scores, k_rows, v_rows, strict=True)):
            p = i % sens.ATTENTION_PARTS
            parts_peak[p] = s
            w = math.exp(s - top)
            e = w * w * (sens._attention_score_variance(q, k_vec, s, scale) + sens.EXP_VAR)
            errors += e
            parts_mass[p] += w
            base_masses += parts_mass[p] * parts_mass[p]
            for j in range(dim):
                parts_sum[p][j] += w * v_vec[j]
                base_sums_sq[j] += parts_sum[p][j] * parts_sum[p][j]
                linear[j] += e * v_vec[j]
                square[j] += e * v_vec[j] * v_vec[j]

        def reduce_sigmas(strided: bool) -> list[float]:
            masses = base_masses
            sums_sq = list(base_sums_sq)
            rescaled = list(base_rescaled)
            total_mass = 0.0
            total_sum = [0.0] * dim
            for lane in range(sens.ATTENTION_LANES):
                lane_mass = 0.0
                lane_sum = [0.0] * dim
                indices = (
                    range(lane, sens.ATTENTION_PARTS, sens.ATTENTION_LANES)
                    if strided
                    else range(lane * 4, lane * 4 + 4)
                )
                for p in indices:
                    if parts_mass[p] > 0.0:
                        change = top - parts_peak[p]
                        rescaled.append((sens.EXP_VAR + sens.THIRD * change * change, parts_mass[p], list(parts_sum[p])))
                        lane_mass += parts_mass[p]
                        masses += lane_mass * lane_mass
                        for j in range(dim):
                            lane_sum[j] += parts_sum[p][j]
                            sums_sq[j] += lane_sum[j] * lane_sum[j]
                total_mass += lane_mass
                masses += total_mass * total_mass
                for j in range(dim):
                    total_sum[j] += lane_sum[j]
                    sums_sq[j] += total_sum[j] * total_sum[j]
            exact = [s_j / total_mass for s_j in total_sum]
            inv_mass_sq = 1.0 / (total_mass * total_mass)
            out = []
            for j in range(dim):
                y = exact[j]
                w_var = (square[j] - 2.0 * y * linear[j] + y * y * errors) * inv_mass_sq
                r_var = math.fsum(
                    var * (p_sum[j] - y * p_mass) * (p_sum[j] - y * p_mass) for var, p_mass, p_sum in rescaled
                ) * inv_mass_sq
                rd_var = sens.THIRD * ((sums_sq[j] + y * y * masses) * inv_mass_sq + y * y)
                out.append(math.sqrt(max(0.0, w_var + r_var + rd_var)))
            return out

        expected_strided = reduce_sigmas(strided=True)
        wrong_contiguous = reduce_sigmas(strided=False)
        for got, exp, wrong in zip(ref["sigmas"], expected_strided, wrong_contiguous, strict=True):
            self.assertAlmostEqual(got, exp, places=15)
            self.assertNotAlmostEqual(got, wrong, places=12)

    def test_rejects_wrong_projection_scale(self) -> None:
        exact = [1.5, -2.25, 3.0, -0.75]
        wrong_scale = [1.1 * v for v in exact]
        res = sens.check_projection_scale(exact, wrong_scale, bound=1e-3)
        self.assertTrue(res["refused"])
        # d_dir is 0 for pure scale error, but d_max and d_rmse catch it.
        self.assertAlmostEqual(res["d_dir"], 0.0, places=15)
        self.assertGreater(res["d_max"], res["bound"])
        self.assertGreater(res["d_rmse"], 0.0)

        # In glimmer_pass_rules.grade, a pure scale error is refused by d_max/d_rmse.
        frozen = pass_rules_test_helpers.frozen("adapter", scale=0.01, limits={"worst": 5.0})
        scaled_dist = pass_rules.distances(wrong_scale, exact)
        graded = pass_rules.grade(
            "adapter",
            frozen,
            {"a": [scaled_dist, False, False], "b": [[0.0, 0.0, 0.0], False, False]},
        )
        self.assertTrue(graded["refused"])
        self.assertIn("worst", graded["exceeded"])

        # In glimmer_lora_layers.verdict, accepting scale-bf16 or scale-alpha-over-r fails.
        place = "short 30 156-161"
        report = self._clone_report(self.cuda_report)
        report["full"][place]["rounding"]["up"]["controls"]["scale-bf16"] = report["full"][place]["rounding"]["up"]["permitted"]
        found, _, _ = lora_layers.verdict(CUDA_W4A16, report)
        self.assertTrue(any("scale-bf16" in line for line in found))

    def test_rejects_skipped_layers(self) -> None:
        # 1. Dropping a layer place from glimmer_lora_layers.verdict raises incomplete report.
        report = self._clone_report(self.cuda_report)
        skipped_place = "short 30 156-161"
        del report["full"][skipped_place]
        with self.assertRaisesRegex(ValueError, "incomplete report"):
            lora_layers.verdict(CUDA_W4A16, report)

        # 2. All-zero layer output (skipped projection) in glimmer_pass_rules.grade and grade_fp32 is refused.
        frozen = pass_rules_test_helpers.frozen("draft", scale=1.0, limits={"worst": 10.0, "level": 10.0})
        zero_err = {"a": [[0.0, 0.0, 0.0], False, True], "b": [[0.0, 0.0, 0.0], False, False]}
        self.assertTrue(pass_rules.grade("draft", frozen, zero_err)["refused"])
        self.assertTrue(pass_rules.grade_fp32(frozen, zero_err)["refused"])

        # 3. Skipped layer in pinned evaluation is refused.
        spec = sens.pin_rule_spec(
            rule_id="layer-coverage",
            limit_basis="arithmetic_bound",
            measured_quantity="layer_fp64_error",
            thresholds={"max_error": 0.01},
            controls=("projection-skip",),
            expected_layers=(0, 1, 2, 3),
        )
        verdict = sens.evaluate_pinned(
            spec,
            {
                "measured_quantity": "layer_fp64_error",
                "scores": {"max_error": 0.001},
                "layers": [0, 1, 3],
                "controls": {"projection-skip": True},
            },
        )
        self.assertTrue(verdict["refused"])
        self.assertTrue(any("skipped layers: [2]" in r for r in verdict["reasons"]))

    def test_rejects_missing_adapter_specific_control_and_checks_elsewhere_boundary(self) -> None:
        # 1. Missing adapter-specific control in glimmer_lora_layers.verdict raises incomplete report.
        place = "short 30 156-161"
        report = self._clone_report(self.cuda_report)
        del report["full"][place]["controls"]["scale-alpha-over-r.q"]
        with self.assertRaisesRegex(ValueError, "incomplete report"):
            lora_layers.verdict(CUDA_W4A16, report)

        # 2. Historical boundary from run 52125771618: predicted 0.0538 vs 2*permitted/total = 0.0566.
        total = 10000
        permitted = 283  # 2 * 283 / 10000 = 0.0566
        self.assertFalse(lora_layers.required({"permitted": permitted, "predicted": {"c": 0.0538}}, total, "c"))
        self.assertFalse(lora_layers.required({"permitted": permitted, "predicted": {"c": 0.0566}}, total, "c"))
        self.assertTrue(lora_layers.required({"permitted": permitted, "predicted": {"c": 0.0567}}, total, "c"))

        # 3. elsewhere() cross-adapter exemption: passes ONLY if refused everywhere on this adapter AND required on the other.
        report_ok = self._clone_report(self.cuda_report)
        for p, row in report_ok["fixture"].items():
            if "up" in row["rounding"] and p.startswith("short "):
                row["rounding"]["up"]["predicted"]["scale-bf16"] = 0.01  # Not required on fixture
                row["rounding"]["up"]["controls"]["scale-bf16"] = row["rounding"]["up"]["permitted"] + 5  # Refused anyway
        # Make fixture have no required place for scale-bf16 on up across one-token rows, while full still requires it.
        prompts = {name: lora_layers.nvfp4.prompt(case) for name, case in lora_layers.steps.frozen().items()}
        for p, row in report_ok["fixture"].items():
            if "up" in row["rounding"] and not p.endswith(" pack") and lora_layers.row_group(p, prompts) == "one-token rows":
                row["rounding"]["up"]["predicted"]["scale-bf16"] = 0.01
                row["rounding"]["up"]["controls"]["scale-bf16"] = row["rounding"]["up"]["permitted"] + 5
        found, _, covered = lora_layers.verdict(CUDA_W4A16, report_ok)
        self.assertEqual(found, [])
        self.assertTrue(any("fixture scale-bf16 up one-token rows" in c for c in covered))

        # Now accept scale-bf16 at ONE exempt place on fixture -> must fail with UNMET!
        report_bad = self._clone_report(report_ok)
        one_token_place = next(
            p for p, row in report_bad["fixture"].items()
            if "up" in row["rounding"] and not p.endswith(" pack") and lora_layers.row_group(p, prompts) == "one-token rows"
        )
        report_bad["fixture"][one_token_place]["rounding"]["up"]["controls"]["scale-bf16"] = (
            report_bad["fixture"][one_token_place]["rounding"]["up"]["permitted"]
        )
        found_bad, _, _ = lora_layers.verdict(CUDA_W4A16, report_bad)
        self.assertTrue(any("fixture scale-bf16 up one-token rows" in line for line in found_bad))

    def test_preserves_numerical_boundary_examples_and_documents_exemptions(self) -> None:
        # v3 grade exact boundary: equality passes, +1e-12 fails.
        frozen = pass_rules_test_helpers.frozen("draft", scale=1.0, limits={"worst": 3.6464, "level": 1.0406})
        at_limit = pass_rules.grade("draft", frozen, {"a": [[1.0406, 1.0406, 1.0406], False, False], "b": [[3.6464, 1.0, 1.0], False, False]})
        over_limit = pass_rules.grade("draft", frozen, {"a": [[1.0406, 1.0406, 1.0406], False, False], "b": [[3.6464 + 1e-12, 1.0, 1.0], False, False]})
        self.assertFalse(at_limit["refused"])
        self.assertTrue(over_limit["refused"])

        # Training FP32 boundary between FP32_LIMIT_PRINTED and FP32_LIMIT.
        between_val = 0.5 * (pass_rules.FP32_LIMIT_PRINTED + pass_rules.FP32_LIMIT)
        fp32_ok = pass_rules.grade_fp32(frozen, {"a": [[between_val, 0.0, 0.0], False, False], "b": [[0.0, 0.0, 0.0], False, False]})
        fp32_bad = pass_rules.grade_fp32(frozen, {"a": [[pass_rules.FP32_LIMIT + 1e-9, 0.0, 0.0], False, False], "b": [[0.0, 0.0, 0.0], False, False]})
        self.assertFalse(fp32_ok["refused"])
        self.assertEqual(len(fp32_ok["between_constants"]), 1)
        self.assertTrue(fp32_bad["refused"])

        # Q8 Rule A boundary: native text over limit recorded, FP32 text within limit passes, native projection over limit refused.
        self.assertTrue(adapted_q8.moved("tap49"))
        self.assertFalse(adapted_q8.moved("projection"))
        self.assertEqual(adapted_q8.over({"long.tap49": {"max_relative_rmse": 0.0805, "max_cosine_distance": 0.00324}}), [])
        self.assertEqual(len(adapted_q8.over({"long.tap49": {"max_relative_rmse": 0.1200, "max_cosine_distance": 0.00721}})), 2)

        # Every remaining exemption documents scope, condition, actual_rejected_defect, and enforcement_mechanism.
        fixture = sens.load_sensitivity_fixture()
        self.assertGreaterEqual(len(fixture["remaining_exemptions"]), 6)
        for ex in fixture["remaining_exemptions"]:
            for key in ("id", "rule", "scope", "condition", "actual_rejected_defect", "enforcement_mechanism"):
                self.assertTrue(str(ex.get(key, "")).strip(), f"{ex.get('id')} missing {key}")


class PreEvaluationPinningAndAntiPostHocTests(unittest.TestCase):
    """AC3: Pin thresholds and controls before seeing candidate scores; reject post hoc hiding or quantity substitution; correct control passes."""

    def setUp(self) -> None:
        self.spec = sens.pin_rule_spec(
            rule_id="glimmer-v3-draft-pinned",
            limit_basis="hybrid_calibrated_and_arithmetic",
            measured_quantity="native_output_vs_S_d_rmse",
            thresholds={"worst_row": 3.6464, "level": 1.0406},
            controls=("rope-bf16", "projection-skip", "one-head"),
            expected_layers=(0, 1, 2, 3),
        )
        self.good_candidate = {
            "measured_quantity": "native_output_vs_S_d_rmse",
            "scores": {"worst_row": 3.5560, "level": 1.0213},
            "layers": [0, 1, 2, 3],
            "controls": {"rope-bf16": True, "projection-skip": True, "one-head": True},
        }
        self.refused_candidate = {
            "measured_quantity": "native_output_vs_S_d_rmse",
            "scores": {"worst_row": 4.2000, "level": 1.0213},
            "layers": [0, 1, 2, 3],
            "controls": {"rope-bf16": True, "projection-skip": True, "one-head": True},
        }

    def test_pin_rule_spec_preserves_tuple_immutability(self) -> None:
        spec = sens.pin_rule_spec(
            rule_id="immutability-check",
            limit_basis="arithmetic_bound",
            measured_quantity="fp64_error",
            thresholds={"max_error": 0.01},
            controls=["b-ctrl", "a-ctrl"],
            expected_layers=[3, 1, 2],
            exemptions=["ex-2", "ex-1"],
        )
        self.assertIsInstance(spec.controls, tuple)
        self.assertIsInstance(spec.expected_layers, tuple)
        self.assertIsInstance(spec.exemptions, tuple)
        self.assertEqual(spec.controls, ("a-ctrl", "b-ctrl"))
        self.assertEqual(spec.expected_layers, (1, 2, 3))
        self.assertEqual(spec.exemptions, ("ex-1", "ex-2"))
        self.assertEqual(spec.pinned_digest, spec.compute_digest())
        with self.assertRaises(FrozenInstanceError):
            spec.controls = ("tampered",)  # type: ignore[misc]

    def test_correct_control_passes(self) -> None:
        result = sens.evaluate_pinned(self.spec, self.good_candidate)
        self.assertFalse(result["refused"])
        self.assertEqual(result["verdict"], "accepted")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["pinned_digest"], self.spec.pinned_digest)

    def test_rejects_post_hoc_threshold_widening_that_hides_refusal(self) -> None:
        widened = sens.pin_rule_spec(
            rule_id="glimmer-v3-draft-pinned",
            limit_basis="hybrid_calibrated_and_arithmetic",
            measured_quantity="native_output_vs_S_d_rmse",
            thresholds={"worst_row": 4.5000, "level": 1.0406},
            controls=("rope-bf16", "projection-skip", "one-head"),
            expected_layers=(0, 1, 2, 3),
        )
        with self.assertRaisesRegex(sens.PostHocChangeError, "silently hid refusals"):
            sens.verify_no_post_hoc_hiding(self.spec, widened, [self.good_candidate, self.refused_candidate])

    def test_rejects_post_hoc_control_removal_or_exemption_addition(self) -> None:
        dropped_control = sens.pin_rule_spec(
            rule_id="glimmer-v3-draft-pinned",
            limit_basis="hybrid_calibrated_and_arithmetic",
            measured_quantity="native_output_vs_S_d_rmse",
            thresholds={"worst_row": 3.6464, "level": 1.0406},
            controls=("rope-bf16", "projection-skip"),
            expected_layers=(0, 1, 2, 3),
        )
        with self.assertRaisesRegex(sens.PostHocChangeError, "dropped required controls"):
            sens.verify_no_post_hoc_hiding(self.spec, dropped_control, [self.refused_candidate])

        added_exemption = sens.pin_rule_spec(
            rule_id="glimmer-v3-draft-pinned",
            limit_basis="hybrid_calibrated_and_arithmetic",
            measured_quantity="native_output_vs_S_d_rmse",
            thresholds={"worst_row": 3.6464, "level": 1.0406},
            controls=("rope-bf16", "projection-skip", "one-head"),
            expected_layers=(0, 1, 2, 3),
            exemptions=("waive-worst-row",),
        )
        with self.assertRaisesRegex(sens.PostHocChangeError, "added post hoc exemptions"):
            sens.verify_no_post_hoc_hiding(self.spec, added_exemption, [self.refused_candidate])

    def test_rejects_substituting_different_measured_quantity(self) -> None:
        # Substituting a different measured quantity at evaluation time is rejected.
        substituted_candidate = dict(self.good_candidate, measured_quantity="fp32_reference_vs_adapted_bf16")
        with self.assertRaisesRegex(sens.MeasuredQuantityMismatchError, "measured quantity substituted"):
            sens.evaluate_pinned(self.spec, substituted_candidate)

        # Substituting a different measured quantity in a revised spec is rejected.
        substituted_spec = sens.pin_rule_spec(
            rule_id="glimmer-v3-draft-pinned",
            limit_basis="hybrid_calibrated_and_arithmetic",
            measured_quantity="native_output_vs_S_d_dir",
            thresholds={"worst_row": 3.6464, "level": 1.0406},
            controls=("rope-bf16", "projection-skip", "one-head"),
            expected_layers=(0, 1, 2, 3),
        )
        with self.assertRaisesRegex(sens.MeasuredQuantityMismatchError, "substituted measured_quantity"):
            sens.verify_no_post_hoc_hiding(self.spec, substituted_spec, [self.refused_candidate])

    def test_unchanged_or_strictly_tighter_spec_preserves_refusals(self) -> None:
        tighter = sens.pin_rule_spec(
            rule_id="glimmer-v3-draft-pinned",
            limit_basis="hybrid_calibrated_and_arithmetic",
            measured_quantity="native_output_vs_S_d_rmse",
            thresholds={"worst_row": 3.6000, "level": 1.0406},
            controls=("rope-bf16", "projection-skip", "one-head"),
            expected_layers=(0, 1, 2, 3),
        )
        res = sens.verify_no_post_hoc_hiding(self.spec, tighter, [self.good_candidate, self.refused_candidate])
        self.assertTrue(res["ok"])
        self.assertEqual(res["prior_refusals"], 1)

    def test_pass_rules_campaign_enforces_pre_evaluation_sealing_order(self) -> None:
        units = {"u": pass_rules_test_helpers.info()}
        campaign = pass_rules.Campaign("draft", units)
        with self.assertRaises(pass_rules.CampaignInvalid):
            campaign.admit("b-2001")
        with self.assertRaises(pass_rules.CampaignInvalid):
            campaign.admit("d1-3001")
        with self.assertRaises(pass_rules.CampaignInvalid):
            campaign.admit("control-rope-bf16")


if __name__ == "__main__":
    unittest.main()
