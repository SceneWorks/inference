"""The locked v3 pass rules for Glimmer proofs (SW-7687): statistic, limits, validation, confirmation.

The method is crates/llm/testdata/glimmer/pass_rules_v3.md. This module holds numbers and decisions only. It
reads no file and needs no numpy, because the native proof jobs have none. Section numbers refer to that document.

Another host must recompute every sealed number to the last bit. So this module uses only + - * /, comparisons,
math.sqrt and math.fsum, which IEEE 754 or their definition rounds correctly everywhere. `x ** 2` calls the C pow of the
host, whose last bit differs between hosts: write x * x.
"""
from __future__ import annotations

import hashlib
import math
import struct

from scripts.ci.glimmer_training_fp32 import LIMIT as FP32_LIMIT

METHOD = "crates/llm/testdata/glimmer/pass_rules_v3.md"
SCHEMA = "glimmer-pass-rules-v3"
METRICS = ("max", "rmse", "dir")
KINDS = ("training", "draft", "adapter")
INPUTS = ("first", "second")
REHEARSAL = "rehearsal"
# Section 3.3 and the second campaign of section 10.2. Last seeds are included.
SEEDS = {
    "first": dict(a=(1001, 1032), b=(2001, 2199), d1=(3001, 3016), d2=(3101, 3132), f=(4001, 4032)),
    "second": dict(a=(5001, 5032), b=(5101, 5299), d1=(5301, 5316), d2=(5401, 5432), f=(5501, 5532)),
    # Not in the document. A rehearsal uses these numbers so that it never sees an output of a campaign.
    REHEARSAL: dict(a=(9101, 9102), b=(9103, 9104), d1=(9105, 9105), d2=(9001, 9004), f=(9106, 9106)),
}
# The v2 limits of the second training input come from V1..V8 on that input. They belong to no set of this document.
LIMIT_SEEDS = tuple(range(1, 9))
ADAPTER_B = {"first": (2001, 2099), "second": (5101, 5199)}
CEILINGS = {"training": dict(rows=10., factors=10., scalars=30., level=1.5),
            "draft": dict(worst=8., level=1.5), "adapter": dict(worst=8.)}
# Scores that take the maximum over their units, and the units of a level.
TRAINING_FLOOR = 32 / 2**23
FORWARD_FLOOR = 1 / 2**9
# Section 4.3 prints the constant 2^-16 * sqrt(19968/2) * 10 in six digits. The exact value decides.
FP32_LIMIT_PRINTED = 0.015245
MAX_REFUSED, MIN_OLD_ACCEPTED, VALIDATION_SIZE = 3, 46, 48
PUBLISHED_PER_SET = 8
STRUCTURAL_QUERY_TILE = 32
# Each required control, with every half or check that must refuse it. None is report only.
CONTROLS = {
    "training": {"rope-bf16": ("fp32",), "lora-scale": ("fp32",), "gate-detached": ("bf16", "fp32"),
                 "lora-negated": ("bf16", "fp32"), "gradient-negated": ("bf16", "fp32"), "position-gap": ("fp32",),
                 "projection-skip": ("bf16", "fp32"), "one-head": ("fp32",), "split-sum": None, "split-sum-one": None},
    "draft": {"rope-bf16": ("comparison",), "block-position": ("comparison",), "context-row": ("comparison",),
              "projection-skip": ("comparison",), "no-previous-row": ("comparison",), "one-head": ("comparison",),
              "conv-group": None, "window": None},
    "adapter": {"lora-scale": ("verify_witnesses",), "lora-skip": ("verify_witnesses",),
                "lora-negated": ("verify_witnesses",), "projection-skip": ("comparison",), "wrong-row": ("comparison",),
                "one-channel": ("comparison",), "one-head": None, "kv-unquantized": None},
}
BF16_ONLY = ("split-sum", "split-sum-one")
TRAINING_SUMMARY = ("Kernels that run only in the BF16 path are covered only to the BF16 column of the table in section 4.5 "
                    "of pass_rules_v3.md. The FP32 half never runs that path.")


class Refused(ValueError):
    """One output that a rule refuses outright (section 3.2)."""


class CampaignInvalid(ValueError):
    """S or V0 is unusable, or a step ran out of order."""


def seeds(kind, name, which="first"):
    short = kind == "adapter" and name == "b" and which in ADAPTER_B
    first, last = ADAPTER_B[which] if short else SEEDS[which][name]
    return tuple(range(first, last + 1))


def sets(kind):
    return ("a", "b", "d1", "d2", *(("f",) if kind == "training" else ()))


def controls(kind, mode=""):
    """Every control of one campaign. The KV control exists only in the Q4 KV modes."""
    return {name: need for name, need in CONTROLS[kind].items() if name != "kv-unquantized" or mode.endswith("-q4kv")}


def roles(kind, mode="", which="first"):
    """Every output of one campaign, in the order the child writes them."""
    result = ["s", "v0"]
    for name in sets(kind):
        both = kind == "training" and name in ("d1", "d2")
        for seed in seeds(kind, name, which):
            result += [f"{name}-{seed}", *([f"{name}-{seed}-fp32"] if both else [])]
    for name in controls(kind, mode):
        result += [f"control-{name}", *([f"control-{name}-fp32"] if kind == "training" and name not in BF16_ONLY else [])]
    return tuple(result)


def limit_roles(kind, which):
    """V1..V8 of the second training input. Only the old rule reads them."""
    return tuple(f"v-{seed}" for seed in LIMIT_SEEDS) if kind == "training" and which == "second" else ()


def rehearsal_roles(kind, mode="", which="first"):
    """What the child runs in a rehearsal: one output of every kind of role, every tile count and every control."""
    d2 = [f"d2-{seed}" for seed in seeds(kind, "d2", REHEARSAL)]
    names = [f"control-{name}{half}" for name in controls(kind, mode)
             for half in (("", "-fp32") if kind == "training" and name not in BF16_ONLY else ("",))]
    return ("s", "v0", *limit_roles(kind, which)[:1], f"a-{seeds(kind, 'a', REHEARSAL)[0]}", *d2, d2[0] + "-fp32", *names)


def series(request):
    """The seed table of one campaign request."""
    return REHEARSAL if request.get("rehearsal") else request["input"]


def report_roles(request):
    """Every output the report of one campaign reads, V1..V8 last. A rehearsal reads synthetic copies."""
    return roles(request["kind"], request["mode"], series(request)) + limit_roles(request["kind"], request["input"])


def child_roles(kind, mode, which, rehearsal=False):
    """Every output the child of one campaign runs."""
    return rehearsal_roles(kind, mode, which) if rehearsal else roles(kind, mode, which) + limit_roles(kind, which)


def role_set(role):
    return role.split("-", 1)[0]


def published(kind, mode="", which="first"):
    """Outputs whose raw rows are published (section 7). Only hashes and errors exist for the others."""
    if which == REHEARSAL:
        # One output of a set and one control, so that a verifier recomputes every kind of entry.
        return "s", "v0", f"a-{seeds(kind, 'a', which)[0]}", f"control-{next(iter(controls(kind, mode)))}"
    first = {f"{name}-{seed}" for name in sets(kind) for seed in seeds(kind, name, which)[:PUBLISHED_PER_SET]}
    return tuple(role for role in roles(kind, mode, which)
                 if role_set(role) in ("s", "v0", "control") or role.removesuffix("-fp32") in first)


def schedule(seed):
    """The existing prefill schedule, 1 to 8, that a forward run of the 30B model reuses."""
    return (seed - 1) % 8 + 1


def tile_count(seed):
    return 4 * 2 ** ((seed - 3101) % 4)


def tiles(size, count):
    """Contiguous tile sizes. They differ by at most one, and larger tiles come first."""
    count = min(size, count)
    small, larger = divmod(size, count)
    return [small + 1] * larger + [small] * (count - larger)


# --- Section 3: distances against S -------------------------------------------------------------------------------


def distances(x, s):
    """d_max, d_rmse and d_dir of one unit. math.fsum rounds each sum once."""
    if len(x) != len(s) or not len(s):
        raise Refused("wrong extent")
    if not all(map(math.isfinite, x)):
        raise Refused("nonfinite value")
    errors = [a - b for a, b in zip(x, s, strict=True)]
    power = math.fsum(b * b for b in s)
    scale = math.fsum(a * b for a, b in zip(x, s, strict=True)) / power if power else 0.
    count = len(s)
    return [max(map(abs, errors)), math.sqrt(math.fsum(e * e for e in errors) / count),
            math.sqrt(math.fsum(rest * rest for rest in (a - scale * b for a, b in zip(x, s, strict=True))) / count)]


def floors(score, peak, rms, field=None):
    """The smallest scale of one unit, from S alone (sections 4.2 and 5.2)."""
    if score in ("rows", "factors"):
        return [TRAINING_FLOOR * peak] * 3
    if score == "scalars":
        return [TRAINING_FLOOR * (peak if field.endswith((".norm", ".clip_scale")) else max(1., peak))]
    return [FORWARD_FLOOR * peak, FORWARD_FLOOR * rms, FORWARD_FLOOR * rms]


def ratio(distance, scale):
    # The scale is zero only where S and all of A are zero in value but not in bytes.
    return distance / scale if scale else 0. if distance == 0 else math.inf


def finite(value):
    return "infinite" if isinstance(value, float) and math.isinf(value) else value


def derive_scales(units, errors):
    """s of every unit from set A (section 3), with the share of its largest variant.

    units: {name: dict(score, field, level, peak, rms, v0_same)}
    errors: {role: {name: [distances, same bytes as S, all zero]}} of all 32 variants.
    """
    if not errors:
        raise CampaignInvalid("set A is empty")
    result, pools = {}, {}
    for name, unit in units.items():
        rows = [entry[name] for entry in errors.values()]
        exact = unit["v0_same"] and all(row[1] for row in rows)
        floor = floors(unit["score"], unit["peak"], unit["rms"], unit["field"])
        squares = [[row[0][m] * row[0][m] for row in rows] for m in range(len(floor))]
        raw = [math.sqrt(math.fsum(values) / len(values)) for values in squares]
        result[name] = dict(score=unit["score"], level=unit["level"], exact=exact, floor=floor,
                            scale=[max(a, b) for a, b in zip(floor, raw, strict=True)],
                            share=[max(values) / math.fsum(values) if any(values) else None for values in squares])
        if unit["score"] == "scalars" and not exact and raw[0] > floor[0]:
            pools.setdefault(unit["field"], []).append((name, raw[0], squares[0]))
    for members in pools.values():
        # Scalars of one field share the root mean square of their s values.
        pooled = math.sqrt(math.fsum(raw * raw for _, raw, _ in members) / len(members))
        totals = [math.fsum(values) for values in zip(*(values for _, _, values in members), strict=True)]
        for name, _, _ in members:
            result[name]["scale"] = [pooled]
            result[name]["share"] = [max(totals) / math.fsum(totals)]
    return result


def scores(kind, scales, errors):
    """Every score of one output, with the unit and metric behind each maximum."""
    if set(errors) != set(scales):
        raise Refused("missing unit")
    names = [name for name in CEILINGS[kind] if name != "level"]
    values = {name: dict(value=0., unit=None, metric=None) for name in names}
    level = []
    for name, unit in scales.items():
        measured, same, _ = errors[name]
        if unit["exact"]:
            ratios = [0. if same else math.inf] * len(unit["scale"])
        else:
            ratios = [ratio(d, s) for d, s in zip(measured, unit["scale"], strict=True)]
            if unit["level"] and unit["scale"][1] > unit["floor"][1]:
                level.append(ratios[1])
        for metric, value in zip(METRICS, ratios):
            if value > values[unit["score"]]["value"]:
                values[unit["score"]] = dict(value=value, unit=name, metric=metric)
    if "level" in CEILINGS[kind]:
        if not level:
            raise CampaignInvalid("no unit has a scale above its floor")
        values["level"] = dict(value=math.fsum(level) / len(level), unit=None, metric="rmse")
    return values


def over_limit(kind, scales, errors, limits):
    """Every unit and metric above the limit of its score, for the published report."""
    result = []
    for name, unit in scales.items():
        measured, same, _ = errors[name]
        ratios = ([0. if same else math.inf] * len(unit["scale"]) if unit["exact"] else
                  [ratio(d, s) for d, s in zip(measured, unit["scale"], strict=True)])
        for metric, distance, scale, value in zip(METRICS, measured, unit["scale"], ratios):
            if value > limits[unit["score"]]:
                result.append(dict(unit=name, metric=metric, score=unit["score"], distance=distance, scale=scale,
                                   ratio=finite(value), limit=finite(limits[unit["score"]]), exact=unit["exact"]))
    return sorted(result, key=lambda row: -math.inf if row["ratio"] == "infinite" else -row["ratio"])


def zero_units(errors, units):
    """All-zero native units whose S is not zero (section 3.2)."""
    return sorted(name for name, entry in errors.items() if entry[2] and units[name]["peak"])


def grade(kind, frozen, errors, refusals=()):
    """The comparison with a limit T: the BF16 half of training, or the whole comparison of a forward rule.

    refusals: reasons that no limit can excuse, such as a missing file or a failed exact check.
    """
    reasons, table, exceeded = list(refusals), {}, []
    over, exact = [], []
    if errors is not None:
        reasons += [f"all-zero unit: {name}" for name in zero_units(errors, frozen["units"])]
        try:
            table = scores(kind, frozen["scales"], errors)
        except Refused as error:
            reasons.append(str(error))
        else:
            over = over_limit(kind, frozen["scales"], errors, frozen["limits"])
            exact = [row["unit"] for row in over if row["exact"]]
            exceeded = [name for name, score in table.items() if score["value"] > frozen["limits"][name]]
    elif not reasons:
        raise ValueError("a missing output needs a reason")
    return dict(refused=bool(reasons or exceeded), reasons=reasons, exceeded=exceeded, over_limit=over,
                exact_units_changed=sorted(set(exact)), limits={name: finite(value) for name, value in frozen["limits"].items()},
                scores={name: dict(score, value=finite(score["value"])) for name, score in table.items()})


def grade_fp32(frozen, errors, refusals=()):
    """The FP32 half of the training rule (section 4.3). No T is involved."""
    reasons, over, between, worst = list(refusals), [], [], 0.
    if errors is not None:
        reasons += [f"all-zero unit: {name}" for name in zero_units(errors, frozen["units"])]
        if set(errors) != set(frozen["scales"]):
            reasons.append("missing unit")
            errors = {}
        for name, unit in frozen["scales"].items() if errors else ():
            measured, same, _ = errors[name]
            if unit["exact"]:
                if not same:
                    over.append(dict(unit=name, metric="bytes", distance=measured[0], limit=0., exact=True))
                    worst = math.inf
                continue
            for metric, distance, floor, scale in zip(METRICS, measured, unit["floor"], unit["scale"]):
                limit = max(floor, FP32_LIMIT * scale)
                worst = max(worst, ratio(distance, limit))
                if distance > limit:
                    over.append(dict(unit=name, metric=metric, distance=distance, limit=limit, exact=False))
                elif distance > max(floor, FP32_LIMIT_PRINTED * scale):
                    between.append(dict(unit=name, metric=metric, distance=distance, limit=limit))
    elif not reasons:
        raise ValueError("a missing output needs a reason")
    return dict(refused=bool(reasons or over), reasons=reasons, over_limit=over, between_constants=between,
                worst_fraction=finite(worst))


# --- Section 9: order of computation and validity -----------------------------------------------------------------


class Campaign:
    """Compute s from A, then T from B, freeze both, and only then admit any other output."""

    def __init__(self, kind, units, which="first"):
        # A fixed order makes the unit named for a tied maximum the same after a JSON round trip.
        self.kind, self.units, self.which = kind, dict(sorted(units.items())), which
        self.scales = self.limits = self.b = self.sealed = None
        self.failures = []

    def admit(self, role):
        """Refuse to read an output before the step that needs it."""
        name = role_set(role)
        if name in ("s", "v0", "a"):
            return
        if name == "b":
            if self.scales is None and not self.failures:
                raise CampaignInvalid("set B is read only after s is computed from set A")
        elif self.sealed is None:
            raise CampaignInvalid(f"{role} is read only after s and T are sealed")

    def _require(self, name, errors):
        expected = {f"{name}-{seed}" for seed in seeds(self.kind, name, self.which)}
        if set(errors) != expected:
            raise CampaignInvalid(f"set {name.upper()} does not have exactly its fixed seeds")

    def scale(self, errors):
        """errors: {role: per-unit errors, or a string with the reason the variant is refused outright}."""
        if self.scales is not None or self.failures:
            raise CampaignInvalid("s is computed once")
        self._require("a", errors)
        refused = {role: value for role, value in errors.items() if isinstance(value, str)}
        if refused:
            self.failures = [f"set A variant {role} is refused outright ({reason}), so the scale is undefined"
                             for role, reason in refused.items()]
            return None
        self.scales = derive_scales(self.units, errors)
        return self.scales

    def limit(self, errors):
        if self.limits is not None or self.sealed is not None:
            raise CampaignInvalid("T is computed once")
        if self.scales is None:
            raise CampaignInvalid("T needs the scales of set A")
        self._require("b", errors)
        self.b = {}
        for role, value in errors.items():
            if isinstance(value, str):
                self.b[role] = dict(refused=value, scores={name: math.inf for name in CEILINGS[self.kind]})
            else:
                table = scores(self.kind, self.scales, value)
                self.b[role] = dict(refused=None, scores={name: score["value"] for name, score in table.items()})
        self.limits = {name: max(row["scores"][name] for row in self.b.values()) for name in CEILINGS[self.kind]}
        return self.limits

    def seal(self, write):
        """write(document) stores the limits and returns their SHA-256. Nothing changes afterwards."""
        if self.sealed is not None or (self.limits is None and not self.failures):
            raise CampaignInvalid("the limits are sealed once, after s and T")
        self.sealed = write(self.document())
        return self.sealed

    def document(self):
        value = dict(schema=SCHEMA + "-limits", kind=self.kind, input=self.which, units=self.units, scales=self.scales,
                     limits=None, ceilings=CEILINGS[self.kind], failures=self.failures)
        if self.limits is not None:
            value["limits"] = {name: finite(value) for name, value in self.limits.items()}
            value["b"] = {role: dict(refused=row["refused"], scores={name: finite(v) for name, v in row["scores"].items()})
                          for role, row in self.b.items()}
            if self.kind == "adapter":
                value["b_by_schedule"] = by_schedule(self.b)
        return value

    def frozen(self):
        if self.sealed is None or self.limits is None:
            raise CampaignInvalid("the campaign has no sealed limits")
        return dict(units=self.units, scales=self.scales, limits=self.limits)


def by_schedule(b):
    """Scores of B for each prefill schedule (section 3.1). Adapter runs only: the others have no schedule."""
    result = {}
    for role, row in b.items():
        entry = result.setdefault(str(schedule(int(role.split("-")[1]))), {})
        for name, value in row["scores"].items():
            entry.setdefault(name, []).append(finite(value))
    return {key: result[key] for key in sorted(result)}


def validate(kind, *, which="first", failures=(), limits=None, v0_refused, d, controls_refused, old_d, old_controls,
             f=None, mode=""):
    """Every condition of section 9. A rule is valid only when all of them hold.

    d: {role without -fp32: refused}, controls_refused: {name: {half or check: refused}},
    old_d and old_controls: {role or name: refused by the old rule}, f: {role: refused by the FP32 half}.
    """
    expected = controls(kind, mode)
    wanted = {f"{name}-{seed}" for name in ("d1", "d2") for seed in seeds(kind, name, which)}
    if set(d) != wanted or set(old_d) != wanted or which != REHEARSAL and len(wanted) != VALIDATION_SIZE:
        raise CampaignInvalid("validation needs exactly the 48 variants of D1 and D2")
    if set(controls_refused) != set(expected) or set(old_controls) != set(expected):
        raise CampaignInvalid("validation needs exactly the declared controls")
    if kind == "training":
        if f is None or set(f) != {f"f-{seed}" for seed in seeds(kind, "f", which)}:
            raise CampaignInvalid("training validation needs exactly set F")
    elif f is not None:
        raise CampaignInvalid("set F belongs to training only")
    refused = {name: sorted(role for role, bad in d.items() if bad and role.startswith(name + "-")) for name in ("d1", "d2")}
    count = sum(map(len, refused.values()))
    missed = {name: [check for check in need if not controls_refused[name][check]]
              for name, need in expected.items() if need is not None}
    missed = {name: checks for name, checks in missed.items() if checks}
    accepted = sum(not bad for bad in old_d.values())
    discriminating = accepted >= MIN_OLD_ACCEPTED
    only_old = [name for name, bad in old_controls.items() if bad and not any(controls_refused[name].values())]
    over = {} if limits is None else {name: finite(limits[name]) for name, ceiling in CEILINGS[kind].items()
                                      if limits[name] > ceiling}
    conditions = {
        "false_refusals": dict(passed=not v0_refused and count <= MAX_REFUSED, v0_refused=v0_refused, refused=refused,
                               count=count, allowed=MAX_REFUSED),
        "controls": dict(passed=not missed, accepted_by=missed),
        "old_rule": dict(passed=not (discriminating and only_old), applies=discriminating, accepted_variants=accepted,
                         note=None if discriminating else "old rule not discriminating", refused_only_by_old_rule=only_old),
        "ceilings": dict(passed=limits is not None and not over, over=over, ceilings=CEILINGS[kind]),
    }
    if kind == "training":
        failed = sorted(role for role, bad in f.items() if bad)
        conditions["fp32_variants"] = dict(passed=not failed, refused=failed)
    if failures:
        conditions["limits"] = dict(passed=False, failures=list(failures))
    valid = all(condition["passed"] for condition in conditions.values())
    return dict(valid=valid, conditions=conditions,
                failed_conditions=[name for name, condition in conditions.items() if not condition["passed"]])


def first_line(label, verdict):
    if verdict["valid"]:
        return f"The v3 pass rule for {label} is valid."
    return (f"RULE FAILED for {label}: {', '.join(verdict['failed_conditions'])}. The old rule stays in force. "
            "Do not use these limits.")


def token_digest(ids):
    """SHA-256 of token IDs in decimal, joined by commas."""
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def pack(values):
    return struct.pack(f"<{len(values)}f", *values)
