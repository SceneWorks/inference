"""Tables, adapter files, capture inventory, lock and verdict of the LoRA layer check on BF16 and INT4 (SW-7687).

The method is crates/llm/testdata/glimmer/lora_layers_v1.md; section numbers refer to it. This module imports no tensor
library. The targets, the ranks, the factor values, the row groups and the broken adapters are those of the locked check of
LoRA on NVFP4 (glimmer_nvfp4_lora.py). The spans, layers and widths are those of the locked step check (glimmer_w4a8_steps.py).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import NamedTuple

from scripts.ci import glimmer_nvfp4_lora as nvfp4
from scripts.ci import glimmer_w4a8_steps as steps

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = 'crates/llm/testdata/glimmer/lora_layers_v1.md'
LOCK = 'crates/llm/testdata/glimmer/lora_layers_v1.lock.json'
SCHEMA = 'glimmer-lora-layers-v1'
ADAPTERS = nvfp4.ADAPTERS
WIDTHS, INPUT, MODULES, HISTORY, PACK = steps.WIDTHS, steps.INPUT, nvfp4.MODULES, steps.HISTORY, steps.PACK
VOCABULARY, SKIP, EXTRA = steps.VOCABULARY, nvfp4.SKIP, nvfp4.EXTRA


class Component(NamedTuple):
    backend: str
    build: str
    mode: str
    product: str  # What a decoder projection multiplies: BF16, W4A16 or W4A8.
    limits: str  # The newest whole-model limits that this check replaces.
    v3: bool  # Whether valid v3 adapter limits exist. They then have to pass as well.
    offload: str  # Where the vision tower stays during the check. The decoder is always resident.

    @property
    def q4(self):
        return self.mode.endswith('-q4kv')

    @property
    def codes(self):
        return self.product == 'W4A8'


COMPONENTS = {(row.backend, row.build, row.mode): row for row in (
    Component('candle-cuda', 'bf16', 'native-bf16kv', 'BF16', 'v2', True, 'resident'),
    Component('mlx', 'bf16', 'native-bf16kv', 'BF16', 'v2', True, 'sequential'),
    Component('candle-cuda', 'int4', 'w4a16-q4kv', 'W4A16', 'v2', True, 'resident'),
    Component('mlx', 'int4', 'w4a8-q4kv', 'W4A8', 'v1', False, 'resident'))}

# Section 4: rounding controls, which are refused by the number of changed values.
ROUNDING = dict(BF16=('activation-int8', 'partial-bf16', 'weights-swapped'),
                W4A16=('activation-int8', 'partial-bf16', 'weight-fp32', 'scale-bf16', 'weights-swapped'),
                W4A8=('activation-unquantized', 'activation-bf16', 'accumulator-bf16', 'weight-fp32', 'weights-swapped'))
# Section 5: MLX may read the factors of a prompt row with 10 fraction bits, which hides these versions there.
PROMPT_HIDDEN = ('a-bf16', 'a-tf32', 'b-bf16', 'factors-bf16', 'packed-input')
ROWS = ('prompt rows', 'one-token rows')

# Files whose bytes decide a result. The lock holds their digests.
LOCKED = (
    DOCUMENT, *(f'scripts/ci/{name}.py' for name in (
        'glimmer_lora_layers', 'glimmer_lora_layers_steps', 'glimmer_nvfp4_lora', 'glimmer_nvfp4_lora_steps', 'glimmer_w4a8_steps',
        'glimmer_w4a8_components', 'glimmer_adapter_reference_formats', 'glimmer_quant_reference_artifact', 'glimmer_quant_reference_formats',
        'glimmer_quant_reference_model', 'glimmer_reference_artifact', 'glimmer_reference_model')),
    '.github/requirements/glimmer-mlx-steps-macos-arm64-py312.txt',
    '.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt',
    'crates/llm/testdata/glimmer/reference_inputs.json', 'crates/llm/testdata/glimmer/geometry.json',
    *(f'crates/llm/testdata/glimmer/peft/{origin}/{name}' for origin in ('bf16', 'int4') for name in nvfp4.fmt.FILES))


def fail(message):
    raise ValueError('LoRA layer check: ' + message)


def component(value):
    """The covered component of a request or a release row, or None."""
    return COMPONENTS.get(tuple(value.get(key) for key in ('backend', 'build', 'mode')))


# The full adapter: the locked generator with the publisher fields of another origin

FULL_DIGESTS = {
    'bf16': 'sha256:ec985f6e847e8e3ad24efca4cd64212bdd2863170c0310d8123f1af7395d0775',
    'int4': 'sha256:a4375ef9ad289da0e96b9c7e105254ae658e2823f0a2a64b71fa4f767a54f027',
}


def _generator(origin):
    """The locked file as a second module, whose configuration starts from the fixture of `origin`."""
    spec = importlib.util.spec_from_file_location(f'{__name__}_{origin}', nvfp4.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    locked = module.config
    fixture = json.loads((module.fmt.DATA / 'peft' / origin / module.fmt.FILES[0]).read_bytes())

    def config():
        value = json.loads(locked())
        value.update({key: fixture[key] for key in ('base_model_name_or_path', 'revision')})
        return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode('ascii')
    module.config, module.FULL_DIGEST = config, FULL_DIGESTS[origin]
    return module


GENERATORS = {origin: _generator(origin) for origin in FULL_DIGESTS}


def generate(origin, folder):
    """Write the full adapter of one origin. It is a function of the locked code only."""
    GENERATORS[origin].generate(folder)
    GENERATORS[origin].verify_full(folder)


# The lock


def file_digests(root=ROOT):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in LOCKED}


def require_lock(root=ROOT):
    """No native value is graded before the document and its code are locked, or after one of them changed."""
    path = root / LOCK
    if not path.is_file():
        fail('the document and its code are not locked')
    files, actual = json.loads(path.read_bytes())['files'], file_digests(root)
    if files != actual:
        changed = sorted(name for name in files.keys() | actual.keys() if files.get(name) != actual.get(name))
        fail('these files differ from the lock: ' + ', '.join(changed))
    return hashlib.sha256(path.read_bytes()).hexdigest()


# What a capture holds


def sizes(kind, adapter):
    """Every captured file and its byte length."""
    files, adapted = {}, nvfp4.targets(adapter)
    for name, case in nvfp4.frozen(adapter).items():
        total, predictors = len(case['position_ids']), steps.predictors(case)
        files[f'{name}.head.norm'] = 2*WIDTHS['input']*predictors
        if kind.codes:
            files.update({f'{name}.head.codes': 2*WIDTHS['input']*predictors, f'{name}.head.scale': 2*predictors})
        files[f'{name}.logits'] = 4*VOCABULARY*predictors
        if case['media']:
            files[f'{name}.projection'] = 2*WIDTHS['input']*len(steps.media_rows(case))
        for layer in nvfp4.layers(adapter, name):
            rows, stem = sum(b-a for a, b in nvfp4.spans(adapter, name, layer)), f'{name}.{layer}.'
            files.update({stem+key: 2*width*(total if key in HISTORY else rows) for key, width in WIDTHS.items()})
            if kind.q4 and steps.layer_global(layer):
                files.update({stem+key: size*total for key, size in PACK.items()})
            for key in MODULES:
                outputs, inputs = nvfp4.shape_of(key)
                if kind.codes:
                    files.update({f'{stem}{key}.codes': 2*rows*inputs, f'{stem}{key}.scale': 2*rows})
                if (layer, key) in adapted:
                    files.update({f'{stem}{key}.base': 2*rows*outputs, f'{stem}{key}.adapted': 2*rows*outputs,
                                  f'{stem}{key}.residual': 4*rows*outputs, f'{stem}{key}.h': 4*rows*adapted[layer, key][0]})
    return files


# Which steps and broken versions one place has


def rounding_controls(kind, adapter, layer, key):
    names = ROUNDING[kind.product]
    return (*names, 'extra-adapter') if adapter == 'fixture' and (layer, key) == EXTRA else names


def place_counts(kind, adapter, layer, rows):
    """Every step and broken version of one place, with its number of values."""
    adapted, wide, movement = nvfp4.targets(adapter), steps.layer_global(layer), {}
    native = {key: rows*width for key, width in WIDTHS.items() if key != 'input' and key not in MODULES}
    reference = dict(native)
    controls = {'one-head.attention': native['attention'], 'gate-silu.o_in': native['o_in']}
    if wide:
        controls['kv-unquantized.attention' if kind.q4 else 'kv-quantized.attention'] = native['attention']
    else:
        controls.update({f'rope-bf16.{key}': native[key] for key in ('q_rope', 'k_rope')})
    for key in MODULES:
        outputs, inputs = nvfp4.shape_of(key)
        native[key+'.base'] = reference[key+'.base'] = rows*outputs
        if kind.codes:
            native.update({key+'.codes': rows*inputs, key+'.scale': rows})
            controls.update({f'{name}.{key}': rows*inputs for name in ('codes-truncated', 'scale-128')})
        if (layer, key) == SKIP:
            controls[f'projection-skip.{key}'] = rows*outputs
        if (layer, key) in adapted:
            rank = adapted[layer, key][0]
            tests = {key+'.h': rows*rank, key+'.h.fp32': rows*rank, key+'.residual': rows*outputs,
                     key+'.residual.fp32': rows*outputs, key+'.adapted': rows*outputs}
            native.update(tests)
            native[key+'.route'] = rows*outputs
            reference.update(tests)
            names = nvfp4.adapter_controls(adapter, layer, key)
            controls.update({f'{name}.{key}': rows*outputs for name in names})
            movement.update({f'{name}.{key}': rows*rank for name in names if name in nvfp4.RARE})
    return dict(native=native, reference=reference, controls=controls, moved=movement,
                rounding={key: rows*nvfp4.shape_of(key)[0] for key in MODULES})


def expected(kind, adapter):
    """{place: counts} of one adapter. Every place must be in the report."""
    result, width = {}, WIDTHS['input']
    for name, case in nvfp4.frozen(adapter).items():
        media = set(steps.media_rows(case))
        for start, stop in nvfp4.groups(case, nvfp4.spans(adapter, name, 0)):
            rows = sum(row not in media for row in range(start, stop))
            if rows:
                result[f'{name} embedding {start}-{stop}'] = dict(
                    native=dict(input=rows*width), reference=dict(input=rows*width), controls={'next-token.input': rows*width}, moved={}, rounding={})
        for start, stop in nvfp4.head_groups(case):
            rows = stop-start
            tests, exact = dict(norm=rows*width, head=rows*VOCABULARY, logits=rows*VOCABULARY), {}
            controls = {'norm-scaled.norm': rows*width, 'multiplier-bf16.logits': rows*VOCABULARY}
            if kind.codes:
                exact = {'head.codes': rows*width, 'head.scale': rows}
                controls.update({'codes-truncated.head': rows*width, 'scale-128.head': rows*width})
            result[f'{name} head {start}-{stop}'] = dict(native=tests | exact, reference=tests, controls=controls, moved={},
                                                         rounding=dict(head=rows*VOCABULARY))
        for layer in nvfp4.layers(adapter, name):
            for start, stop in nvfp4.groups(case, nvfp4.spans(adapter, name, layer)):
                result[f'{name} {layer} {start}-{stop}'] = place_counts(kind, adapter, layer, stop-start)
            if kind.q4 and steps.layer_global(layer):
                total = len(case['position_ids'])
                result[f'{name} {layer} pack'] = dict(native=dict(kv_codes=total*512, kv_scale=total*16, kv_offset=total*16),
                                                      reference={}, controls={}, moved={}, rounding={})
    return result


def row_group(place, prompts):
    return nvfp4.group_of(place, prompts)


def loose(kind, group):
    """Whether section 5 lets this row group read its factors with 10 fraction bits."""
    return kind.backend == 'mlx' and group == ROWS[0]


# The verdict


def required(row, total, control):
    """Whether the operands predict that a broken version changes more than twice the values that a correct product may."""
    return 2*row['permitted'] < row['predicted'][control]*total


def elsewhere(category, needed):
    """Whether a rounding defect has a required place only with the other adapter, for the same projection and row group."""
    _, *defect = category
    return len(defect) == 3 and not needed[category] and any(needed.get((adapter, *defect), False) for adapter in ADAPTERS)


def verdict(kind, report):
    """Every failure, every exempt place, and every kind that only the other adapter had to refuse. Raises on an incomplete report."""
    found, exempt, needed, results = [], [], {}, {}
    prompts = {name: nvfp4.prompt(case) for name, case in steps.frozen().items()}

    def tally(row, total, label):
        if (not isinstance(row, list) or len(row) != 2 or any(type(value) is not int for value in row)
                or row[1] != total or not 0 <= row[0] <= total):
            fail('wrong count: ' + label)
        return row[0]

    def same(rows, counts, label):
        if not isinstance(rows, dict) or set(rows) != set(counts):
            fail('incomplete report: ' + label)

    def number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    def judged(category, must, refused, label):
        """Every kind of broken version that can be exempt needs a place that had to refuse it."""
        needed[category] = needed.get(category, False) or must
        results.setdefault(category, []).append(refused)
        if not must:
            exempt.append(label + (nvfp4.REFUSED if refused else ', accepted'))
        elif not refused:
            found.append('accepted ' + label)

    same(report, ADAPTERS, 'adapters')
    for adapter, places in report.items():
        wanted = expected(kind, adapter)
        same(places, wanted, adapter)
        for place, counts in wanted.items():
            result, where = places[place], f'{adapter} {place}'
            same(result, counts, where)
            for side in ('native', 'reference'):
                same(result[side], counts[side], where)
                for step, total in counts[side].items():
                    bad = tally(result[side][step], total, f'{where} {step}')
                    if bad:
                        found.append(f'{side} {where} {step}: {bad} of {total} values refused')
            same(result['controls'], counts['controls'], where)
            same(result['moved'], counts['moved'], where)
            group = None if place.endswith(' pack') else row_group(place, prompts)
            for control, total in counts['controls'].items():
                bad, name = tally(result['controls'][control], total, f'{where} {control}'), control.split('.')[0]
                label = f'{where} {control}: {bad} of {total}'
                if name in nvfp4.RARE:
                    *far, largest = result['moved'][control]
                    far = tally(far, counts['moved'][control], f'{where} {control}')
                    if not number(largest) or (largest > 1) != (far > 0):
                        fail(f'inconsistent movement of h: {where} {control}')
                    if not loose(kind, group):
                        judged((adapter, name, group), far > 0, bad > 0, f'{label}, h moves by at most {largest:.3f} of both bounds')
                        continue
                if name in PROMPT_HIDDEN and loose(kind, group):
                    exempt.append(label + (nvfp4.REFUSED if bad else ', accepted'))
                elif not bad:
                    found.append(f'accepted {label}')
            same(result['rounding'], counts['rounding'], where)
            for key, total in counts['rounding'].items():
                row, label = result['rounding'][key], f'{where} rounding {key}'
                same(row, ('permitted', 'expected', 'native', 'reference', 'controls', 'predicted'), label)
                names = ROUNDING[kind.product] if key == 'head' else rounding_controls(kind, adapter, int(place.split()[1]), key)
                same(row['controls'], names, label)
                same(row['predicted'], names, label)
                numbers = [row['permitted'], row['native'], row['reference'], *row['controls'].values()]
                if (any(type(value) is not int or not 0 <= value <= total for value in numbers)
                        or any(not number(value) or value > 1 for value in row['predicted'].values())
                        or not number(row['expected']) or not row['expected'] < row['permitted']+1
                        or (row['permitted'] < total and steps.refusal(row['permitted']+1, row['expected']) > math.log(steps.REFUSAL))):
                    fail('wrong count: ' + label)
                for side in ('native', 'reference'):
                    if row[side] > row['permitted']:
                        found.append(f"{side} {label}: {row[side]} of {total} values differ, {row['permitted']} permitted")
                for control, count in row['controls'].items():
                    judged((adapter, control, key, group), required(row, total, control), count > row['permitted'],
                           f"{label} {control}: {count} of {total} differ, {row['permitted']} permitted")
    covered = {kind: ' '.join(kind) + f': refused at all {len(refused)} places, required only with the other adapter'
               for kind, refused in sorted(results.items()) if elsewhere(kind, needed) and all(refused)}
    unmet = nvfp4.unmet({kind: seen for kind, seen in needed.items() if kind not in covered})
    return found + [nvfp4.UNMET + name for name in unmet], exempt, list(covered.values())


def exemptions(exempt):
    """{adapter: {broken version: [exempt places that refused it anyway, exempt places that accepted it]}}"""
    result = {}
    for line in exempt:
        adapter, label = line.split()[0], line.split(': ', 1)[0]
        row = result.setdefault(adapter, {}).setdefault(label.split()[-1].split('.')[0], [0, 0])
        row[not line.endswith(nvfp4.REFUSED)] += 1
    return result
