"""The Q8 drift limit with LoRA on MLX (rule A of crates/llm/testdata/glimmer/lora_q8_draft_rules_v1.md, SW-7687).

For the logits and taps, the 0.1 and 0.005 limits apply to the FP32 output of the sealed adapted Q8 reference, against the
sealed adapted BF16 reference, and the native drift in the same two metrics is recorded and never refuses. For the image and
video projections they apply to the native output, and the FP32 drift is recorded. The other metrics, and the comparison of
the native output with its own Q8 reference, keep their rules in glimmer_native.py.
"""
from __future__ import annotations

import json

from scripts.ci import glimmer_adapter_reference_artifact as adapter, glimmer_quant_reference_artifact as quant

SOURCES = ("scripts/ci/glimmer_adapted_q8.py",)
MOVED = ("max_relative_rmse", "max_cosine_distance")
LIMITS = {name: adapter.fmt.Q8_FIDELITY[name] for name in MOVED}
KEPT = {name: limit for name, limit in adapter.fmt.Q8_FIDELITY.items() if name not in MOVED}
FP32, NATIVE = "fp32-output-of-the-adapted-q8-reference", "native-output"
NATIVE_FIDELITY = "native-fidelity"
REFERENCE_PARITY_ONLY = "reference-parity-only"
FIDELITY_STATUSES = (NATIVE_FIDELITY, REFERENCE_PARITY_ONLY)
# The receipt names the limited output of each kind of matrix with this value, and the release gate accepts no other.
LIMITED = dict(rule="glimmer-lora-q8-draft-rules-v1", limited=dict(logits=FP32, taps=FP32, projections=NATIVE),
               recorded=dict(logits=NATIVE, taps=NATIVE, projections=FP32), against="adapted-bf16-reference", limits=LIMITS)


def selected(request):
    """MLX Q8 with an adapter, with or without a draft model."""
    return (request["backend"], request["build"]) == ("mlx", "mlx_q8") and request["adapter_origin"] is not None


def moved(key):
    """Whether the two limits of this matrix apply to the FP32 output. The vision tower output keeps them on the native one."""
    return key != "projection"


def drift(path, sealed, adapted_bf16, case, key, shape):
    """The distance of one output from the adapted BF16 reference. `path` is the native or the FP32 output."""
    label = f"{case['name']}.{key}"
    return quant.analyze_matrix(path, sealed / f"{label}.shadow.f32le", shape, adapted_bf16 / f"{label}.primary.f32le",
                                case["forced_ids"] if key == "logits" else None)[3]


def over(drifts):
    """Every value beyond a moved limit. A value that is no number counts."""
    return [dict(matrix=label, metric=name, value=values[name], limit=limit)
            for label, values in drifts.items() for name, limit in LIMITS.items() if not values[name] <= limit]


def verdict(native, reference):
    """Independent reference-parity and native-fidelity verdicts from per-matrix drifts."""
    missed, beyond = over(native), over(reference)
    refused = [entry for entry in beyond if moved(entry["matrix"].rsplit(".", 1)[1])]
    native_text = [entry for entry in missed if moved(entry["matrix"].rsplit(".", 1)[1])]
    native_vision = [entry for entry in missed if not moved(entry["matrix"].rsplit(".", 1)[1])]
    reference_passed = not refused
    native_passed = not missed
    return dict(
        reference_parity=dict(
            against="adapted-bf16-reference",
            limits=LIMITS,
            limited=LIMITED["limited"],
            passed=reference_passed,
            over_limit=beyond,
        ),
        native_fidelity=dict(
            against="adapted-bf16-reference",
            limits=LIMITS,
            passed=native_passed,
            logits_and_taps_passed=not native_text,
            projections_passed=not native_vision,
            over_limit=missed,
        ),
        fidelity_status=NATIVE_FIDELITY if native_passed else REFERENCE_PARITY_ONLY,
        native_over_limit=missed,
        reference_over_limit=beyond,
        refused=refused,
        passed=reference_passed and native_passed,
    )


def decisions(request, results, sealed, adapted_bf16):
    """What adapter.decisions decides, with the two moved limits of the logits and taps on the FP32 reference,
    plus an independent native-to-adapted-BF16 fidelity verdict.

    results: the native records."""
    native, kept = {}, []
    for case in results:
        record = dict(case)
        for key in adapter.matrix_shapes(case):
            values = case[key]["adapted_bf16_fidelity"]
            native[f"{case['name']}.{key}"] = {name: values[name] for name in MOVED}
            if moved(key):
                record[key] = dict(case[key], adapted_bf16_fidelity={name: value for name, value in values.items() if name not in MOVED})
        kept.append(record)
    reference = {f"{case['name']}.{key}": drift(sealed / f"{case['name']}.{key}.shadow.f32le", sealed, adapted_bf16, case, key, shape)
                 for case in quant.cases() for key, shape in adapter.matrix_shapes(case).items()}
    if native.keys() != reference.keys():
        raise ValueError("the adapted Q8 drift needs every frozen matrix")
    graded = verdict(native, reference)
    print(json.dumps(dict(
        q8_drift_limit=LIMITED["limited"],
        reference=worst(reference),
        native=worst(native),
        native_over_limit=graded["native_over_limit"],
        reference_over_limit=graded["reference_over_limit"],
        reference_parity_passed=graded["reference_parity"]["passed"],
        native_fidelity_passed=graded["native_fidelity"]["passed"],
        fidelity_status=graded["fidelity_status"],
    )), flush=True)
    decision = adapter.decisions(request, kept)
    if graded["refused"]:
        raise ValueError(f"the FP32 output of the adapted Q8 reference drifts too far from adapted BF16: {json.dumps(graded['refused'])}")
    return dict(decision, adapted_bf16_fidelity=dict(
        LIMITED,
        native_limits=dict(logits=KEPT, taps=KEPT, projections=adapter.fmt.Q8_FIDELITY),
        reference_drift=reference,
        native_drift=native,
        native_over_limit=graded["native_over_limit"],
        reference_over_limit=graded["reference_over_limit"],
        reference_parity=graded["reference_parity"],
        native_fidelity=graded["native_fidelity"],
        fidelity_status=graded["fidelity_status"],
        passed=graded["passed"],
    ))


def worst(drifts):
    """The largest value of each metric, for the logits and taps and for the projections."""
    groups = {True: {}, False: {}}
    for label, values in drifts.items():
        group = groups[moved(label.rsplit(".", 1)[1])]
        for name in MOVED:
            group[name] = max(group.get(name, values[name]), values[name])
    return dict(logits_and_taps=groups[True], projections=groups[False])
