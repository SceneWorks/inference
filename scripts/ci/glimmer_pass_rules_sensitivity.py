#!/usr/bin/env python3
"""Sensitivity, historical replay, and anti-post-hoc checks for revised Glimmer pass rules (SW-7710).

CPU-only, pure Python (no torch/numpy, no learned model/layer/training compute). Preserves every
locked rule file (`glimmer_pass_rules.py`, `glimmer_lora_layers.py`, `lora_layers_v1.lock.json`,
`pass_rules_v3.md`) untouched while directly exercising them alongside arithmetic sensitivity models
for NVFP4 one-sided lean and MLX attention 6-sigma rounding.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_lora_layers as lora_layers
from scripts.ci import glimmer_pass_rules as pass_rules
from scripts.ci import glimmer_w4a8_steps as w4a8_steps

SCHEMA = "glimmer-pass-rules-sensitivity-v1"
FIXTURE = ROOT / "crates/llm/testdata/glimmer/pass_rules_sensitivity_v1.json"
OUTCOMES = ROOT / "docs/evidence/glimmer/pass_rules_native_outcomes.json"
REPLACED_LIMITS = ROOT / "docs/evidence/glimmer/replaced_limits.md"

LIMIT_BASES = (
    "arithmetic_bound",
    "calibrated_limit",
    "hybrid_calibrated_and_arithmetic",
)
REQUIRED_AREAS = (
    "training_bf16_and_fp32",
    "whole_models",
    "layer_and_step_replacements",
    "drafts",
    "nvfp4_bias",
    "attention_rounding",
    "per_adapter_lora_coverage",
)
UNVERIFIED_MISSING_TENSORS = "unverified_missing_tensors"

# IEEE 754 constants matching glimmer_w4a8_steps.py, glimmer_nvfp4_lora_steps.py, and step_limit.rs.
U = 2.0**-24
TINY = 2.0**-126
THIRD = (U * U) / 3.0
EXP_VAR = 64.0 * THIRD
ATTENTION_PARTS = 128
ATTENTION_LANES = 32
ATTENTION_SIGMA_MULTIPLIER = 6.0
NVFP4_W4A16_CHAINS = (16, 8)
NVFP4_W4A4_CHAINS = (64, 1)


class NonFiniteValueError(ValueError):
    """Raised when a measured value, threshold, or operand is NaN or infinite."""


class MeasuredQuantityMismatchError(ValueError):
    """Raised when a candidate or revised spec substitutes a different measured quantity."""


class PostHocChangeError(ValueError):
    """Raised when a post hoc threshold/control/exemption change silently hides a refusal."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def require_finite_number(value: Any, label: str) -> float:
    """Require a real, finite number (booleans, strings, NaN, and Inf are rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NonFiniteValueError(f"non-finite value for {label}: {value!r}")
    return float(value)


def require_finite_sequence(values: list[float] | tuple[float, ...], label: str) -> list[float]:
    if not values:
        raise NonFiniteValueError(f"empty sequence for {label}")
    return [require_finite_number(v, f"{label}[{idx}]") for idx, v in enumerate(values)]


# --- AC3: Pre-evaluation pinning and anti-post-hoc enforcement --------------------------------------


@dataclass(frozen=True)
class PinnedRuleSpec:
    """Immutable rule specification pinned before seeing any candidate scores."""

    rule_id: str
    limit_basis: str
    measured_quantity: str
    thresholds: dict[str, float]
    controls: tuple[str, ...]
    expected_layers: tuple[int, ...] = ()
    exemptions: tuple[str, ...] = ()
    pinned_digest: str = ""

    def payload(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "limit_basis": self.limit_basis,
            "measured_quantity": self.measured_quantity,
            "thresholds": {k: self.thresholds[k] for k in sorted(self.thresholds)},
            "controls": list(self.controls),
            "expected_layers": list(self.expected_layers),
            "exemptions": list(self.exemptions),
        }

    def compute_digest(self) -> str:
        return hashlib.sha256(_canonical_json(self.payload())).hexdigest()


def pin_rule_spec(
    *,
    rule_id: str,
    limit_basis: str,
    measured_quantity: str,
    thresholds: dict[str, float],
    controls: list[str] | tuple[str, ...],
    expected_layers: list[int] | tuple[int, ...] = (),
    exemptions: list[str] | tuple[str, ...] = (),
) -> PinnedRuleSpec:
    """Pin thresholds, controls, and measured quantity before seeing candidate scores."""
    if limit_basis not in LIMIT_BASES:
        raise ValueError(f"unknown limit_basis: {limit_basis!r}")
    if not rule_id.strip() or not measured_quantity.strip():
        raise ValueError("rule_id and measured_quantity must be non-empty")
    clean_thresholds = {
        str(k): require_finite_number(v, f"threshold.{k}") for k, v in thresholds.items()
    }
    if not clean_thresholds:
        raise ValueError("at least one threshold must be pinned")
    spec = PinnedRuleSpec(
        rule_id=rule_id,
        limit_basis=limit_basis,
        measured_quantity=measured_quantity,
        thresholds=clean_thresholds,
        controls=tuple(sorted(set(controls))),
        expected_layers=tuple(sorted(set(expected_layers))),
        exemptions=tuple(sorted(set(exemptions))),
        pinned_digest="",
    )
    return replace(spec, pinned_digest=spec.compute_digest())


def evaluate_pinned(spec: PinnedRuleSpec, candidate: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one candidate against a pre-pinned spec.

    Rejects non-finite metrics, substituted measured quantities, skipped layers, missing or
    untriggered required controls, and threshold exceedances.
    """
    if spec.pinned_digest != spec.compute_digest():
        raise PostHocChangeError("pinned rule spec digest mismatch; spec was mutated after pinning")
    candidate_quantity = candidate.get("measured_quantity")
    if candidate_quantity != spec.measured_quantity:
        raise MeasuredQuantityMismatchError(
            f"measured quantity substituted: expected {spec.measured_quantity!r}, got {candidate_quantity!r}"
        )

    reasons: list[str] = []
    scores = candidate.get("scores")
    if not isinstance(scores, dict):
        raise ValueError("candidate must provide a dict of scores")

    for metric, limit in spec.thresholds.items():
        if metric not in scores:
            reasons.append(f"missing metric: {metric}")
            continue
        value = require_finite_number(scores[metric], f"candidate.{metric}")
        if value > limit:
            reasons.append(f"{metric} exceeded limit ({value} > {limit})")

    if spec.expected_layers:
        present_layers = set(candidate.get("layers", ()))
        skipped = sorted(set(spec.expected_layers) - present_layers)
        if skipped:
            reasons.append(f"skipped layers: {skipped}")

    observed_controls = candidate.get("controls", {})
    if not isinstance(observed_controls, dict):
        raise ValueError("candidate controls must be a dict mapping control name -> refused bool")
    for control in spec.controls:
        if control not in observed_controls:
            reasons.append(f"missing control: {control}")
        elif not bool(observed_controls[control]):
            reasons.append(f"control accepted (failed to reject defect): {control}")

    return {
        "rule_id": spec.rule_id,
        "pinned_digest": spec.pinned_digest,
        "limit_basis": spec.limit_basis,
        "measured_quantity": spec.measured_quantity,
        "verdict": "refused" if reasons else "accepted",
        "refused": bool(reasons),
        "reasons": reasons,
    }


def verify_no_post_hoc_hiding(
    original_spec: PinnedRuleSpec,
    proposed_spec: PinnedRuleSpec,
    original_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reject any post hoc rule change that hides a refusal or substitutes a measured quantity."""
    if original_spec.pinned_digest != original_spec.compute_digest():
        raise PostHocChangeError("original spec digest mismatch")
    if proposed_spec.pinned_digest != proposed_spec.compute_digest():
        raise PostHocChangeError("proposed spec digest mismatch")
    if proposed_spec.measured_quantity != original_spec.measured_quantity:
        raise MeasuredQuantityMismatchError(
            "post hoc rule change substituted measured_quantity: "
            f"{original_spec.measured_quantity!r} -> {proposed_spec.measured_quantity!r}"
        )

    prior_refusals = []
    for idx, candidate in enumerate(original_candidates):
        before = evaluate_pinned(original_spec, candidate)
        if before["refused"]:
            prior_refusals.append((idx, candidate, before))

    if not prior_refusals:
        return {"ok": True, "prior_refusals": 0}

    widened = [
        name
        for name, old_limit in original_spec.thresholds.items()
        if name not in proposed_spec.thresholds or proposed_spec.thresholds[name] > old_limit
    ]
    dropped_controls = sorted(set(original_spec.controls) - set(proposed_spec.controls))
    added_exemptions = sorted(set(proposed_spec.exemptions) - set(original_spec.exemptions))

    hidden: list[int] = []
    for idx, candidate, _ in prior_refusals:
        after = evaluate_pinned(proposed_spec, candidate)
        if not after["refused"]:
            hidden.append(idx)

    if hidden or widened or dropped_controls or added_exemptions:
        details = []
        if hidden:
            details.append(f"silently hid refusals for candidate indices {hidden}")
        if widened:
            details.append(f"widened/removed thresholds {widened}")
        if dropped_controls:
            details.append(f"dropped required controls {dropped_controls}")
        if added_exemptions:
            details.append(f"added post hoc exemptions {added_exemptions}")
        raise PostHocChangeError("post hoc rule change rejected: " + "; ".join(details))

    return {"ok": True, "prior_refusals": len(prior_refusals)}


# --- AC2: Pure-Python arithmetic sensitivity models -------------------------------------------------


def gamma(n: int) -> float:
    return (n * U) / (1.0 - n * U)


def round_bf16(value: float) -> float:
    """Round an IEEE 754 float to BF16 (round-to-nearest-even)."""
    require_finite_number(value, "bf16_input")
    import struct

    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def nvfp4_lean_limit(size: float, norm: float, k: int, chains: tuple[int, int]) -> float:
    """Pure-Python exact equivalent of glimmer_nvfp4_lora_steps.lean_limit."""
    size = abs(require_finite_number(size, "size"))
    norm = abs(require_finite_number(norm, "norm"))
    if k < 2:
        raise ValueError("k must be >= 2")
    products, lanes = chains
    length = math.ceil(k / (products * lanes))
    steps_count = length * lanes
    shares = [m / steps_count for m in range(1, length + 1)]
    drift = math.fsum(s * s for s in shares) / length
    spread = math.fsum(s * (1.0 - s) for s in shares) / length
    return 2.0 * U * steps_count * math.sqrt(drift * size * size + spread * (k / (k - 1)) * norm * norm)


def nvfp4_reach(size: float, norm: float, k: int, chains: tuple[int, int], *, include_lean: bool = True) -> float:
    """NVFP4 rounding reach with (revised) or without (first draft) one-sided lean."""
    size = abs(require_finite_number(size, "size"))
    norm = abs(require_finite_number(norm, "norm"))
    base = U * (w4a8_steps.LAMBDA * math.sqrt(k - 1) * (size + norm) + 6.0 * size) + k * TINY
    if not include_lean:
        return base
    return base + nvfp4_lean_limit(size, norm, k, chains)


def nvfp4_worst_case_b(abs_sum: float, k: int, scale: float = 1.0, *, include_lean: bool = True) -> float:
    """NVFP4 worst-case bound B with (2*(k+4)) or without (k+4) one-sided truncation."""
    abs_sum = abs(require_finite_number(abs_sum, "abs_sum"))
    scale = abs(require_finite_number(scale, "scale"))
    factor = 2 * (k + 4) if include_lean else (k + 4)
    return (gamma(factor) * abs_sum + k * TINY) * scale + TINY


def check_nvfp4_accumulation(
    exact: float,
    candidate: float,
    *,
    norm: float,
    abs_sum: float,
    k: int,
    chains: tuple[int, int],
    scale: float = 1.0,
) -> dict[str, Any]:
    """Check one NVFP4 accumulation against both the old (unbiased) and revised (2u lean) bounds."""
    exact = require_finite_number(exact, "exact")
    candidate = require_finite_number(candidate, "candidate")
    error = abs(candidate - exact)
    reach_old = nvfp4_reach(exact, norm, k, chains, include_lean=False)
    reach_new = nvfp4_reach(exact, norm, k, chains, include_lean=True)
    bound_old = nvfp4_worst_case_b(abs_sum, k, scale, include_lean=False)
    bound_new = nvfp4_worst_case_b(abs_sum, k, scale, include_lean=True)
    lean = nvfp4_lean_limit(exact, norm, k, chains)
    return {
        "error": error,
        "lean_limit": lean,
        "old_reach": reach_old,
        "new_reach": reach_new,
        "old_bound_b": bound_old,
        "new_bound_b": bound_new,
        "passes_old_reach": error <= reach_old,
        "passes_new_reach": error <= reach_new,
        "passes_old_bound_b": error <= bound_old,
        "passes_new_bound_b": error <= bound_new,
    }


def _attention_score_variance(q: list[float], k_vec: list[float], score: float, scale: float) -> float:
    total = 0.0
    squares = 0.0
    for start in range(0, len(q), 4):
        lane = 0.0
        for a, b in zip(q[start : start + 4], k_vec[start : start + 4], strict=True):
            lane += a * b
            squares += lane * lane
        total += lane
        squares += total * total
    return THIRD * (scale * scale * squares + score * score)


def attention_step_reference_and_limits(
    q: list[float],
    k_rows: list[list[float]],
    v_rows: list[list[float]],
    scale: float,
) -> dict[str, Any]:
    """Pure-Python equivalent of `step_limit.rs` (6*sigma FP32 rounding model) + old heuristic limit."""
    q_f = require_finite_sequence(q, "q")
    scale_f = require_finite_number(scale, "scale")
    dim = len(q_f)
    if not k_rows or len(k_rows) != len(v_rows):
        raise ValueError("k_rows and v_rows must be non-empty and equal length")
    k_clean = [require_finite_sequence(row, f"k[{i}]") for i, row in enumerate(k_rows)]
    v_clean = [require_finite_sequence(row, f"v[{i}]") for i, row in enumerate(v_rows)]
    if any(len(row) != dim for row in k_clean) or any(len(row) != dim for row in v_clean):
        raise ValueError("all q, k, v rows must share head dimension")

    scores = [math.fsum(a * b for a, b in zip(q_f, k_vec, strict=True)) * scale_f for k_vec in k_clean]
    top = max(scores)

    parts_peak = [-math.inf] * ATTENTION_PARTS
    parts_mass = [0.0] * ATTENTION_PARTS
    parts_sum = [[0.0] * dim for _ in range(ATTENTION_PARTS)]

    errors = 0.0
    masses = 0.0
    linear = [0.0] * dim
    square = [0.0] * dim
    sums_sq = [0.0] * dim
    rescaled: list[tuple[float, float, list[float]]] = []

    for i, (s, k_vec, v_vec) in enumerate(zip(scores, k_clean, v_clean, strict=True)):
        p = i % ATTENTION_PARTS
        if s > parts_peak[p]:
            if parts_mass[p] > 0.0:
                change = s - parts_peak[p]
                rescaled.append((EXP_VAR + THIRD * change * change, parts_mass[p], list(parts_sum[p])))
                masses += parts_mass[p] * parts_mass[p]
                for j in range(dim):
                    sums_sq[j] += parts_sum[p][j] * parts_sum[p][j]
            parts_peak[p] = s
        w = math.exp(s - top)
        below = s - parts_peak[p]
        e = w * w * (_attention_score_variance(q_f, k_vec, s, scale_f) + EXP_VAR + THIRD * below * below)
        errors += e
        parts_mass[p] += w
        masses += parts_mass[p] * parts_mass[p]
        for j in range(dim):
            v_j = v_vec[j]
            parts_sum[p][j] += w * v_j
            sums_sq[j] += parts_sum[p][j] * parts_sum[p][j]
            linear[j] += e * v_j
            square[j] += e * v_j * v_j

    total_mass = 0.0
    total_sum = [0.0] * dim
    for lane in range(ATTENTION_LANES):
        lane_mass = 0.0
        lane_sum = [0.0] * dim
        # Strided lane reduction matching step_limit.rs (`parts.iter().skip(lane).step_by(LANES)`).
        for slot in range(ATTENTION_PARTS // ATTENTION_LANES):
            p = lane + slot * ATTENTION_LANES
            if parts_mass[p] > 0.0:
                change = top - parts_peak[p]
                rescaled.append((EXP_VAR + THIRD * change * change, parts_mass[p], list(parts_sum[p])))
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

    sigmas: list[float] = []
    for j in range(dim):
        y = exact[j]
        weight_var = (square[j] - 2.0 * y * linear[j] + y * y * errors) * inv_mass_sq
        rescale_var = math.fsum(
            var * (p_sum[j] - y * p_mass) * (p_sum[j] - y * p_mass) for var, p_mass, p_sum in rescaled
        ) * inv_mass_sq
        round_var = THIRD * ((sums_sq[j] + y * y * masses) * inv_mass_sq + y * y)
        sigmas.append(math.sqrt(max(0.0, weight_var + rescale_var + round_var)))

    rms_y = math.sqrt(math.fsum(y * y for y in exact) / dim)
    old_limit = 4e-7 * math.sqrt(len(k_clean)) * rms_y
    new_limits = [ATTENTION_SIGMA_MULTIPLIER * s for s in sigmas]
    return {
        "exact": exact,
        "sigmas": sigmas,
        "old_limit": old_limit,
        "new_limits": new_limits,
        "rms": rms_y,
    }


def check_attention_rounding(
    q: list[float],
    k_rows: list[list[float]],
    v_rows: list[list[float]],
    scale: float,
    candidate: list[float],
) -> dict[str, Any]:
    """Compare a candidate attention row against both old (4e-7*sqrt(keys)*rms) and new (6*sigma) limits."""
    cand = require_finite_sequence(candidate, "candidate")
    ref = attention_step_reference_and_limits(q, k_rows, v_rows, scale)
    if len(cand) != len(ref["exact"]):
        raise ValueError("candidate length does not match head dimension")
    abs_errors = [abs(a - b) for a, b in zip(cand, ref["exact"], strict=True)]
    max_error = max(abs_errors)
    worst_new_ratio = max(
        (err / lim if lim > 0.0 else (0.0 if err == 0.0 else math.inf))
        for err, lim in zip(abs_errors, ref["new_limits"], strict=True)
    )
    return {
        "max_error": max_error,
        "old_limit": ref["old_limit"],
        "max_new_limit": max(ref["new_limits"]),
        "worst_new_ratio": worst_new_ratio,
        "passes_old": max_error <= ref["old_limit"],
        "passes_new": worst_new_ratio <= 1.0,
    }


def check_projection_scale(
    exact: list[float],
    candidate: list[float],
    bound: float,
) -> dict[str, Any]:
    """Verify projection scale sensitivity via both arithmetic bound and pass_rules.distances."""
    exact_clean = require_finite_sequence(exact, "exact")
    cand_clean = require_finite_sequence(candidate, "candidate")
    bound_f = require_finite_number(bound, "bound")
    if bound_f < 0.0:
        raise ValueError("bound must be non-negative")
    d_max, d_rmse, d_dir = pass_rules.distances(cand_clean, exact_clean)
    return {
        "d_max": d_max,
        "d_rmse": d_rmse,
        "d_dir": d_dir,
        "bound": bound_f,
        "refused": d_max > bound_f,
    }


# --- AC1: Historical evidence replay under both grading rules ---------------------------------------


def _grade_checks(checks: list[dict[str, Any]] | None, *, tensors_available: bool) -> str:
    if checks is None:
        return UNVERIFIED_MISSING_TENSORS if not tensors_available else "not_graded"
    for item in checks:
        measured = require_finite_number(item["measured"], item["metric"])
        limit = require_finite_number(item["limit"], f"{item['metric']}.limit")
        if measured > limit:
            return "refused"
    return "accepted"


def load_sensitivity_fixture(path: Path = FIXTURE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def replay_historical_evidence(fixture: dict[str, Any] | None = None) -> dict[str, Any]:
    """Replay all historical cases under both old and new grading rules.

    Preserves each original verdict, distinguishes arithmetic bounds from calibrated limits,
    and keeps missing old tensors explicitly unverified.
    """
    data = fixture if fixture is not None else load_sensitivity_fixture()
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unexpected sensitivity fixture schema: {data.get('schema')!r}")

    replayed: list[dict[str, Any]] = []
    areas_seen: set[str] = set()
    for case in data["historical_cases"]:
        area = case["area"]
        limit_basis = case["limit_basis"]
        if limit_basis not in LIMIT_BASES:
            raise ValueError(f"invalid limit_basis in {case['id']}: {limit_basis!r}")
        areas_seen.add(area)
        tensors_available = bool(case["tensors_available"])
        old_verdict = _grade_checks(case["old_rule_checks"], tensors_available=True)
        new_verdict = _grade_checks(case["new_rule_checks"], tensors_available=tensors_available)
        if not tensors_available and new_verdict != UNVERIFIED_MISSING_TENSORS:
            raise ValueError(f"case {case['id']} is missing tensors and must stay unverified")
        replayed.append(
            {
                "id": case["id"],
                "area": area,
                "row": case["row"],
                "run_id": case["run_id"],
                "original_verdict": case["original_verdict"],
                "limit_basis": limit_basis,
                "old_rule_verdict": old_verdict,
                "new_rule_verdict": new_verdict,
                "tensors_available": tensors_available,
            }
        )

    missing_areas = sorted(set(REQUIRED_AREAS) - areas_seen)
    if missing_areas:
        raise ValueError(f"historical replay missing required areas: {missing_areas}")

    return {
        "schema": SCHEMA,
        "total_cases": len(replayed),
        "areas_covered": sorted(areas_seen),
        "unverified_missing_tensors_count": sum(
            1 for row in replayed if row["new_rule_verdict"] == UNVERIFIED_MISSING_TENSORS
        ),
        "preserved_refusals_count": sum(1 for row in replayed if row["original_verdict"] == "refused"),
        "by_limit_basis": {
            basis: sum(1 for row in replayed if row["limit_basis"] == basis) for basis in LIMIT_BASES
        },
        "cases": replayed,
        "remaining_exemptions": data["remaining_exemptions"],
    }


def verify_outcomes_alignment(root: Path = ROOT) -> dict[str, Any]:
    """Cross-check that every refused run in pass_rules_native_outcomes.json is preserved in replay."""
    outcomes = json.loads((root / "docs/evidence/glimmer/pass_rules_native_outcomes.json").read_text(encoding="utf-8"))
    replay = replay_historical_evidence(load_sensitivity_fixture(root / "crates/llm/testdata/glimmer/pass_rules_sensitivity_v1.json"))
    by_run = {row["run_id"]: row for row in replay["cases"]}
    missing: list[int] = []
    mismatched: list[int] = []
    for entry in outcomes["refused"]:
        run_id = entry["run_id"]
        if run_id not in by_run:
            missing.append(run_id)
        elif by_run[run_id]["original_verdict"] != "refused":
            mismatched.append(run_id)
    if missing or mismatched:
        raise ValueError(f"outcomes alignment failed: missing={missing}, mismatched={mismatched}")
    # Also verify locked LoRA layer check remains intact.
    lock_digest = lora_layers.require_lock(root)
    return {
        "outcomes_refused_verified": sorted(entry["run_id"] for entry in outcomes["refused"]),
        "lora_layers_lock_sha256": lock_digest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Run historical replay and alignment checks.")
    args = parser.parse_args(argv)
    summary = replay_historical_evidence()
    alignment = verify_outcomes_alignment()
    if args.check:
        print(json.dumps({"replay": summary, "alignment": alignment}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
