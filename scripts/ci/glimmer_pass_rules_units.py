"""The graded units of the v3 pass rules, and the measurement of one output against S (SW-7687).

One table names the file and position of every unit. The reference report reads it with vectorized FP64 numpy,
whose sum over the last, contiguous axis is pairwise. The native proof jobs have no numpy and use the math.fsum
version of scripts/ci/glimmer_pass_rules.py. Both follow section 3 of the document.
"""
from __future__ import annotations

from array import array
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys
from typing import NamedTuple

from scripts.ci import glimmer_adapter_reference_artifact as adapter, glimmer_adapter_reference_formats as adapter_fmt
from scripts.ci import glimmer_draft_reference_artifact as draft, glimmer_draft_reference_formats as draft_fmt
from scripts.ci import glimmer_pass_rules as rules, glimmer_training_contract as training

TRAINING_FILE = "training.f32le"
GRADED_PLANES = ("input", "base")


@lru_cache(maxsize=1)
def numpy():
    """numpy, or None in the native proof jobs. Loaded on first use, because planning must not load it."""
    try:
        import numpy as np
    except ImportError:
        return None
    return np


class Unit(NamedTuple):
    file: str
    offset: int  # In FP32 elements.
    count: int
    score: str
    field: str | None = None  # Scalars of one field share a scale.
    level: bool = False
    initial: str | None = None  # An update is compared as updated - initial.


def training_units():
    """The 175 units of glimmer_variants_artifact.units, in its order and with its names."""
    result = {}
    for key, item in training.layout().items():
        size = math.prod(item["shape"])
        if key.endswith((".logits", ".base")):
            for row in range(size // training.VOCAB):
                result[f"{key}[{row}]"] = Unit(TRAINING_FILE, item["offset"] + row * training.VOCAB, training.VOCAB, "rows",
                                               level=True)
        elif size <= training.GROUP:
            for index in range(size):
                result[f"{key}[{index}]"] = Unit(TRAINING_FILE, item["offset"] + index, 1, "scalars", field=key)
        else:
            result[key] = Unit(TRAINING_FILE, item["offset"], size, "factors", level=".gradient." in key,
                               initial=key.split(".updated.")[1] if ".updated." in key else None)
    return result


def draft_units():
    """All 1,991 floating-point rows of the 201 matrices."""
    result = {}
    for case in draft_fmt.CASES:
        for key, (rows, width) in draft_fmt.matrix_shapes(case).items():
            if key != "candidate_ids":
                for row in range(rows):
                    result[f"{case['name']}.{key}[{row}]"] = Unit(draft.matrix_file(case, key), row * width, width, "worst",
                                                                  level=True)
    return result


def adapter_units():
    """The input and base planes of the eight targets."""
    return {f"{target}.{plane}": Unit(adapter.witness_file(target, plane), 0, planes[plane][1], "worst")
            for target, planes in adapter_fmt.witness_shapes().items() for plane in GRADED_PLANES}


TABLES = dict(training=training_units, draft=draft_units, adapter=adapter_units)
_cache = {}


def table(kind):
    if kind not in _cache:
        _cache[kind] = TABLES[kind]()
    return _cache[kind]


def extents(kind):
    """FP32 elements of every file that holds graded units."""
    result = {}
    for unit in table(kind).values():
        result[unit.file] = max(result.get(unit.file, 0), unit.offset + unit.count)
    if kind == "training":
        result[TRAINING_FILE] = sum(math.prod(item["shape"]) for item in training.layout().values())
    return result


def load(kind, files):
    """Read every graded file. files maps a unit file name to its path."""
    result = {}
    for name, count in extents(kind).items():
        path = Path(files(name))
        if not path.is_file():
            raise rules.Refused(f"missing file {name}")
        data = path.read_bytes()
        if len(data) != 4 * count:
            raise rules.Refused(f"wrong extent of {name}")
        result[name] = data
    return result


def _values(unit, data, initial):
    np = numpy()
    raw = data[unit.file][4 * unit.offset:4 * (unit.offset + unit.count)]
    if np is not None:
        values = np.frombuffer(raw, "<f4").astype(np.float64)
        return raw, values if unit.initial is None else values - np.frombuffer(initial[unit.initial], "<f4").astype(np.float64)
    return raw, plain(raw, None if unit.initial is None else initial[unit.initial])


def plain(raw, initial=None):
    """The same values without numpy."""
    def unpack(part):
        values = array("f")
        values.frombytes(part)
        if sys.byteorder != "little":
            values.byteswap()
        return values

    # FP64 arrays, because a draft has 16 million values and Python lists would need half a gigabyte.
    return array("d", unpack(raw) if initial is None else
                 (a - b for a, b in zip(unpack(raw), unpack(initial), strict=True)))


def distances(x, s):
    if isinstance(x, array):
        return rules.distances(x, s)
    np = numpy()
    if not np.isfinite(x).all():
        raise rules.Refused("nonfinite value")
    errors = x - s
    power = float((s * s).sum())
    scale = float((x * s).sum()) / power if power else 0.
    rest = x - scale * s
    return [float(np.abs(errors).max()), math.sqrt(float((errors * errors).sum()) / len(s)),
            math.sqrt(float((rest * rest).sum()) / len(s))]


class Shadow:
    """The FP32 reference S, held in memory for one report or one native grade."""

    def __init__(self, kind, files, v0=None):
        self.kind = kind
        self.initial = training.initial_values() if kind == "training" else {}
        try:
            data = load(kind, files)
            self.rows = {name: _values(unit, data, self.initial) for name, unit in table(kind).items()}
            for _, values in self.rows.values():
                distances(values, values)
        except rules.Refused as error:
            raise rules.CampaignInvalid(f"S is unusable: {error}") from error
        self.sha256 = {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}
        self.units = None
        if v0 is not None:
            try:
                first = load(kind, v0)
                self.measure_data(first)
            except rules.Refused as error:
                raise rules.CampaignInvalid(f"V0 is unusable: {error}") from error
            self.units = {name: self.describe(name, unit, first) for name, unit in table(kind).items()}

    def describe(self, name, unit, v0):
        raw, values = self.rows[name]
        peak = max(map(abs, values)) if isinstance(values, array) else float(abs(values).max())
        power = math.fsum(x * x for x in values) if isinstance(values, array) else float((values * values).sum())
        return dict(score=unit.score, field=unit.field, level=unit.level, peak=float(peak),
                    rms=math.sqrt(power / unit.count), v0_same=raw == _values(unit, v0, self.initial)[0])

    def measure_data(self, data, skip=()):
        result = {}
        for name, unit in table(self.kind).items():
            if name.split(".")[0] in skip:
                continue
            raw, values = _values(unit, data, self.initial)
            shadow_raw, shadow = self.rows[name]
            try:
                measured = distances(values, shadow)
            except rules.Refused as error:
                raise rules.Refused(f"{name}: {error}") from error
            zero = not any(values) if isinstance(values, array) else not values.any()
            result[name] = [measured[:1] if unit.score == "scalars" else measured, raw == shadow_raw, bool(zero)]
        return result

    def measure(self, files):
        """{unit: [distances, same bytes as S, all zero]}. Raises Refused for a missing or nonfinite value."""
        return self.measure_data(load(self.kind, files))


# --- Does a control change anything? -------------------------------------------------------------------------------

BLOCK_PLANES = ("attn_pre", "q_norm", "q_rope", "k_norm", "k_rope", "attn_post", "mlp_pre", "mlp_post", "residual")
DOWN_51 = "model.language_model.layers.51.mlp.down_proj"
GATE_0 = "model.language_model.layers.0.self_attn.gate_proj"


def _onward(layer, plane):
    """Draft matrices that a change of one block plane reaches."""
    names = [f"layer{i}_{name}" for i in range(layer, 5) for name in BLOCK_PLANES]
    return names[names.index(f"layer{layer}_{plane}"):] + ["block_hidden", "selector_hidden", "raw_logits", "selector_scores"]


def _draft_reach(control):
    keys = [f"layer{i}_context_{name}" for i in range(5) for name in ("k_norm", "k_rope", "v")]
    rotary = ["layer0_q_rope", "layer0_k_rope", *_onward(0, "attn_post")]
    names = set({
        "rope-bf16": [name for name in keys if name.endswith("k_rope")] + rotary, "block-position": rotary,
        "context-row": ["context_fc", "context_norm", *keys, *_onward(0, "attn_post")],
        "projection-skip": _onward(2, "mlp_post"), "no-previous-row": _onward(3, "mlp_pre"), "one-head": _onward(2, "attn_post"),
        "conv-group": _onward(4, "attn_pre"), "window": _onward(0, "attn_post")}[control])
    # Only this case has a context row at the end of the window.
    cases = ("window",) if control == "window" else tuple(case["name"] for case in draft_fmt.CASES)
    return {case: [unit for name, unit in table("draft").items()
                   if name.split(".")[0] == case and name.split(".", 1)[1].split("[")[0] in names] for case in cases}


def _training_reach(control):
    result = {}
    for objective in training.OBJECTIVES:
        names = [name for name in table("training") if name.startswith(objective + ".")]
        if control == "gate-detached":
            # The factors of the detached gate itself. Its forward values stay.
            names = [name for name in names if "layers.0.self_attn.gate_proj." in name]
        elif control == "gradient-negated":
            # Two separate edits, and neither changes the other factor. The second moment is a square, so it stays.
            for side in ("lora_A", "lora_B"):
                result[f"{objective}.{side}"] = [table("training")[name] for name in names
                                                 if f"layers.0.self_attn.k_proj.{side}." in name and ".v." not in name]
            continue
        elif control.startswith("lora-"):
            # The base policy has no adapter.
            names = [name for name in names if not name.startswith(("grpo.base", "grpo.reference"))]
        elif control not in ("rope-bf16", "position-gap", "projection-skip", "one-head", *rules.BF16_ONLY):
            raise KeyError(control)
        result[objective] = [table("training")[name] for name in names]
    return result


def _adapter_reach(control):
    shapes = adapter_fmt.witness_shapes()

    def planes(targets, *names):
        return [Unit(adapter.witness_file(target, name), 0, shapes[target][name][1], "worst") for target in targets for name in names]

    # A changed residual is not graded, so section 9 judges these three controls by the witness recomputation. Its planes count.
    edited = {"lora-scale": [GATE_0], "lora-skip": [DOWN_51], "lora-negated": list(shapes)}
    result = {target: planes([target], "residual", "adapted") for target in edited.get(control, ())}
    if control == "wrong-row":
        return {target: planes([target], *GRADED_PLANES) for target in shapes}
    if control == "one-channel":
        return {plane: planes([DOWN_51], plane) for plane in ("base", "adapted")}
    if control in ("lora-scale", "lora-negated", "projection-skip", "one-head", "kv-unquantized"):
        result["layer 51"] = planes([target for target in shapes if ".layers.51." in target], *GRADED_PLANES)
    if not result:
        raise KeyError(control)
    return result


def reach(kind, control):
    """{place: units} that one control should change. A control with several separate edits has a place for each of them.

    A place is an objective, one factor of an objective, a draft case, or an adapter target, one of its planes or layer 51.
    """
    return dict(training=_training_reach, draft=_draft_reach, adapter=_adapter_reach)[kind](control)


def running(kind, control, stopped):
    """The places of `reach` whose objective did not stop."""
    return {place: members for place, members in reach(kind, control).items() if place.split(".")[0] not in stopped}


def baseline(role):
    """The output that one control is compared with: the same activations without the control. V0 has BF16, S has FP32."""
    return "s" if role.endswith("-fp32") else "v0"


def control_name(role):
    return role.removeprefix("control-").removesuffix("-fp32")


def differs(kind, role, files, base, stopped=()):
    """True when the control changed a value in every place it should reach. Nothing else about the change is returned.

    An objective that stopped has no values. V0 and S completed both, so that place has changed.
    """
    np = numpy()

    def values(lookup, unit):
        with Path(lookup(unit.file)).open("rb") as stream:
            stream.seek(4 * unit.offset)
            return np.frombuffer(stream.read(4 * unit.count), "<f4")

    return all(any(not np.array_equal(values(files, unit), values(base, unit)) for unit in units)
               for units in running(kind, control_name(role), stopped).values())
