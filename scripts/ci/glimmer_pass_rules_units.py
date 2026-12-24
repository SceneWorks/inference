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
