"""The Q8 drift limit with LoRA on MLX (rule A of crates/llm/testdata/glimmer/lora_q8_draft_rules_v1.md, SW-7687).

The 0.1 and 0.005 limits apply to the FP32 output of the sealed adapted Q8 reference, against the sealed adapted BF16
reference. The drift of the native output in the same two metrics is recorded and never refuses. Its other metrics, and
the comparison of the native output with its own Q8 reference, keep their rules in glimmer_native.py.
"""
from __future__ import annotations

import json

from scripts.ci import glimmer_adapter_reference_artifact as adapter, glimmer_quant_reference_artifact as quant

SOURCES = ("scripts/ci/glimmer_adapted_q8.py",)
MOVED = ("max_relative_rmse", "max_cosine_distance")
LIMITS = {name: adapter.fmt.Q8_FIDELITY[name] for name in MOVED}
KEPT = {name: limit for name, limit in adapter.fmt.Q8_FIDELITY.items() if name not in MOVED}
# The receipt names the limited quantity with this value, and the release gate accepts no other.
LIMITED = dict(rule="glimmer-lora-q8-draft-rules-v1", limited="fp32-output-of-the-adapted-q8-reference",
               against="adapted-bf16-reference", native="recorded", limits=LIMITS)


def selected(request):
    """MLX Q8 with an adapter, with or without a draft model."""
    return (request["backend"], request["build"]) == ("mlx", "mlx_q8") and request["adapter_origin"] is not None


def drift(path, sealed, adapted_bf16, case, key, shape):
    """The distance of one output from the adapted BF16 reference. `path` is the native or the FP32 output."""
    label = f"{case['name']}.{key}"
    return quant.analyze_matrix(path, sealed / f"{label}.shadow.f32le", shape, adapted_bf16 / f"{label}.primary.f32le",
                                case["forced_ids"] if key == "logits" else None)[3]


def over(drifts):
    """Every value beyond a moved limit. A value that is no number counts."""
    return [dict(matrix=label, metric=name, value=values[name], limit=limit)
            for label, values in drifts.items() for name, limit in LIMITS.items() if not values[name] <= limit]


def decisions(request, results, sealed, adapted_bf16):
    """What adapter.decisions decides, with the two moved limits on the FP32 reference. results: the native records."""
    native, kept = {}, []
    for case in results:
        record = dict(case)
        for key in adapter.matrix_shapes(case):
            values = case[key]["adapted_bf16_fidelity"]
            native[f"{case['name']}.{key}"] = {name: values[name] for name in MOVED}
            record[key] = dict(case[key], adapted_bf16_fidelity={name: value for name, value in values.items() if name not in MOVED})
        kept.append(record)
    reference = {f"{case['name']}.{key}": drift(sealed / f"{case['name']}.{key}.shadow.f32le", sealed, adapted_bf16, case, key, shape)
                 for case in quant.cases() for key, shape in adapter.matrix_shapes(case).items()}
    if native.keys() != reference.keys():
        raise ValueError("the adapted Q8 drift needs every frozen matrix")
    missed, refused = over(native), over(reference)
    print(json.dumps(dict(q8_drift_limit=LIMITED["limited"], reference=worst(reference), native=worst(native), native_over_limit=missed)), flush=True)
    decision = adapter.decisions(request, kept)
    if refused:
        raise ValueError(f"the FP32 output of the adapted Q8 reference drifts too far from adapted BF16: {json.dumps(refused)}")
    return dict(decision, adapted_bf16_fidelity=dict(
        LIMITED, native_limits=KEPT, reference_drift=reference, native_drift=native, native_over_limit=missed, passed=True))


def worst(drifts):
    return {name: max(values[name] for values in drifts.values()) for name in MOVED}
