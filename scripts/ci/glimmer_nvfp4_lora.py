"""Tables, adapter file, capture inventory and verdict of the NVFP4 LoRA layer check (SW-7687).

The method is crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.md. This module imports no tensor library.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_w4a8_steps as steps

DOCUMENT = 'crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.md'
SCHEMA = 'glimmer-nvfp4-lora-layers-v1'
BUILD, MODE = 'nvfp4', 'mixed-bf16kv'
ADAPTERS = ('fixture', 'full')
DECODER_LAYERS = steps.DECODER_LAYERS
LAYERS, SPANS, EVERY_LAYER = steps.LAYERS, steps.SPANS, steps.EVERY_LAYER
WIDTHS, INPUT, HISTORY = steps.WIDTHS, steps.INPUT, steps.HISTORY
VOCABULARY = steps.VOCABULARY
MODULES = {key: module for key, (module, _) in steps.components.PROJECTIONS.items()}
PACKED = ('mlp_gate', 'up', 'down')  # W4A4. Every other projection is W4A16.
CAP = 1 << 30  # Bytes that one test may save.

# The full adapter: rank and alpha of target i (0-4 for q k v gate o, 0 for each MLP projection) in layer l are
# CLASSES[(l + i) % 5]. No wrong scale equals the right one, and the three MLP targets of a layer share a rank.
CLASSES = ((2, 3), (2, 5), (4, 3), (8, 5), (16, 3))
OFFSET = dict(q=0, k=1, v=2, gate=3, o=4, mlp_gate=0, up=0, down=0)
SEED = 'glimmer-nvfp4-lora-layers-v1'
AMPLITUDE = 15 / 1024
FULL_DIGEST = 'sha256:e8b3aecc0ea8f9db57f7528bbe842eb041574c968c930e302f81b4b41408490f'

# Section 7 of the document.
SUM_LIMIT, PARTIAL_LIMIT = .2, .5
ROUNDING = ('sum-bf16', 'partial-bf16', 'extra-adapter')
SPREAD_KEYS, SPREAD_QUERIES = 2, 8
FOCUS_KEYS = 64  # Section 5: above this many effective keys, one BF16 rounding stays below the score error.
FOCUS = ('weights-bf16', 'tiles-bf16', 'numerator-bf16')
SPREAD = ('scores-bf16', 'running-bf16', 'mass-bf16', *FOCUS)
RARE = ('a-bf16', 'a-tf32')  # Required where rounding A moves h beyond its bounds.
EXTRA = 1, 'down'  # A target without an adapter in the fixture.
SKIP = 26, 'down'


def fail(message):
    raise ValueError('NVFP4 LoRA layer check: ' + message)


def name_of(layer, key):
    return f'{fmt.LANGUAGE}{layer}.{MODULES[key]}'


def shape_of(key):
    """Outputs and inputs of one projection."""
    return WIDTHS[key], WIDTHS[INPUT[key]]


def targets(adapter):
    """{(layer, projection): (rank, alpha)}"""
    if adapter == 'full':
        return {(layer, key): CLASSES[(layer + OFFSET[key]) % 5] for layer in range(DECODER_LAYERS) for key in MODULES}
    keys = {module: key for key, module in MODULES.items()}
    if adapter != 'fixture':
        fail('unknown adapter')
    return {(int(name.split('.', 1)[0]), keys[name.split('.', 1)[1]]): value for name, value in fmt.TARGETS.items()}


def scale(rank, alpha):
    return alpha / math.sqrt(rank)


def far(layer):
    """The closest later layer with the same ranks, or an earlier one near the end."""
    return layer + 5 if layer + 5 < DECODER_LAYERS else layer - 5


# The adapter file


def factor_values(key, count):
    """FP32 values (n/2^23 - 1) * 15/1024 from the little-endian 24-bit integers n of one SHAKE-256 stream."""
    data = hashlib.shake_256(f'{SEED}/{key}'.encode('utf-8')).digest(3*count)
    values = array('f', ((n/2**23 - 1)*AMPLITUDE for n in (
        data[i] | data[i+1] << 8 | data[i+2] << 16 for i in range(0, len(data), 3))))
    if sys.byteorder != 'little':
        values.byteswap()
    return values.tobytes()


def header():
    """Factor names in the order of the file, with their shapes."""
    result = {}
    for (layer, key), (rank, _) in targets('full').items():
        outputs, inputs = shape_of(key)
        prefix = fmt.PREFIX + name_of(layer, key)
        result[prefix + '.lora_A.weight'] = [rank, inputs]
        result[prefix + '.lora_B.weight'] = [outputs, rank]
    return dict(sorted(result.items()))


def config():
    """The published fixture's PEFT fields with other targets, ranks and alphas."""
    value = json.loads((fmt.DATA / 'peft/nvfp4/adapter_config.json').read_bytes())
    ranks, alphas = {}, {}
    for number, (rank, alpha) in enumerate(CLASSES):
        parts = []
        for key, module in MODULES.items():
            layers = '|'.join(str(layer) for layer in range(DECODER_LAYERS) if (layer + OFFSET[key]) % 5 == number)
            parts.append(rf"(?:{layers})\.{module.replace('.', chr(92) + '.')}")
        pattern = rf"model\.language_model\.layers\.(?:{'|'.join(parts)})"
        ranks[pattern], alphas[pattern] = rank, alpha
    value.update(r=CLASSES[0][0], lora_alpha=CLASSES[0][1], rank_pattern=ranks, alpha_pattern=alphas, target_modules=(
        r'model\.language_model\.layers\.(?:[0-9]|[1-4][0-9]|5[01])\.(?:self_attn\.(?:q|k|v|gate|o)|mlp\.(?:gate|up|down))_proj'))
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode('ascii')


def generate(folder):
    """Write both adapter files. The result is a function of this module only."""
    folder.mkdir()
    (folder / fmt.FILES[0]).write_bytes(config())
    fields, offset = {}, 0
    for key, shape in header().items():
        size = 4*math.prod(shape)
        fields[key] = dict(dtype='F32', shape=shape, data_offsets=[offset, offset+size])
        offset += size
    head = json.dumps(fields, separators=(',', ':')).encode('ascii')
    head += b' ' * (-len(head) % 8)
    with (folder / fmt.FILES[1]).open('xb') as stream:
        stream.write(struct.pack('<Q', len(head)) + head)
        for key, shape in header().items():
            stream.write(factor_values(key, math.prod(shape)))
    return adapter_digest(folder)


def adapter_digest(folder):
    return fmt.adapter_digest({name: steps.artifact.file_digest(folder / name) for name in fmt.FILES})


def verify_full(folder):
    if {path.name for path in folder.iterdir()} != set(fmt.FILES) or adapter_digest(folder) != FULL_DIGEST:
        fail('the full adapter differs from its registered digest')


# What a capture holds


def frozen(adapter):
    cases = steps.frozen()
    return cases if adapter == 'fixture' else {name: cases[name] for name in EVERY_LAYER}


def layers(adapter, name):
    return range(DECODER_LAYERS) if name in EVERY_LAYER else LAYERS


def spans(adapter, name, layer):
    return SPANS[name] if adapter == 'fixture' and layer in LAYERS else EVERY_LAYER[name]


def prompt(case):
    return len(case['input_ids'])


def groups(case, wanted):
    """Split each span where the one-token rows begin."""
    cut = prompt(case)
    return [(a, b) for start, stop in wanted for a, b in ((start, min(stop, cut)), (max(start, cut), stop)) if a < b]


def head_groups(case):
    """The predictor row of the prompt, then the one-token rows."""
    return (0, 1), (1, steps.predictors(case))


def sizes(adapter):
    """Every captured file and its byte length."""
    files, adapted = {}, targets(adapter)
    for name, case in frozen(adapter).items():
        total, predictors = len(case['position_ids']), steps.predictors(case)
        files[f'{name}.head.norm'] = 2*WIDTHS['input']*predictors
        files[f'{name}.logits'] = 4*VOCABULARY*predictors
        if case['media']:
            files[f'{name}.projection'] = 2*WIDTHS['input']*len(steps.media_rows(case))
        for layer in layers(adapter, name):
            rows, stem = sum(b-a for a, b in spans(adapter, name, layer)), f'{name}.{layer}.'
            files.update({stem+key: 2*width*(total if key in HISTORY else rows) for key, width in WIDTHS.items()})
            for key in PACKED:
                inputs = shape_of(key)[1]
                files.update({f'{stem}{key}.codes': rows*inputs//2, f'{stem}{key}.scales': rows*inputs//16,
                              f'{stem}{key}.globals': 8})
            for key in MODULES:
                if (layer, key) in adapted:
                    outputs = shape_of(key)[0]
                    files.update({f'{stem}{key}.base': 2*rows*outputs, f'{stem}{key}.adapted': 2*rows*outputs,
                                  f'{stem}{key}.residual': 4*rows*outputs,
                                  f'{stem}{key}.h': 4*rows*adapted[layer, key][0]})
    return files


# Which broken versions apply


def adapter_controls(adapter, layer, key):
    """Every broken adapter that must be refused at one adapted target. Section 7 defines each by formula."""
    table = targets(adapter)
    rank, alpha = table[layer, key]
    right = scale(rank, alpha)
    names = [name for name, wrong in (('scale-alpha-over-r', alpha/rank), ('scale-sqrt-r', math.sqrt(rank)),
                                      ('scale-sqrt-alpha', math.sqrt(alpha))) if not math.isclose(wrong, right)]
    names += ['left-out', 'twice', 'negated', 'h-bf16', 'residual-bf16']
    if key in ('mlp_gate', 'up'):
        names.append('swapped-gate-up')
    if key == 'up':
        names.append('transposed-down')
    if key in PACKED:
        names.append('packed-input')
    if adapter == 'full':
        names += ['next-layer', 'b-from-other-layer', 'ranks-reversed', 'factors-bf16', 'a-bf16', 'b-bf16', 'a-tf32']
    return names


def place_counts(adapter, name, layer, start, stop):
    """Every step and control of one place, with its number of values."""
    rows, adapted, moved = stop-start, targets(adapter), {}
    native = {key: rows*width for key, width in WIDTHS.items() if key != 'input' and key not in MODULES}
    reference = dict(native)
    controls = {f'{control}.attention': native['attention'] for control in ('one-head', *SPREAD)}
    if not steps.layer_global(layer):
        controls.update({f'rope-bf16.{key}': native[key] for key in ('q_rope', 'k_rope')})
    for key in MODULES:
        outputs, inputs = shape_of(key)
        native[key+'.base'] = reference[key+'.base'] = rows*outputs
        controls[f'factor-missing.{key}'] = rows*outputs
        if key in PACKED:
            native.update({key+'.codes': rows*inputs, key+'.scales': rows*inputs//16, key+'.globals': 2})
            controls.update({f'codes-truncated.{key}': rows*inputs, f'scale-of-next-block.{key}': rows*inputs//16,
                             f'input-scale-doubled.{key}': rows*(inputs + inputs//16)})
        if (layer, key) == SKIP:
            controls[f'projection-skip.{key}'] = rows*outputs
        if (layer, key) in adapted:
            rank = adapted[layer, key][0]
            tests = {key+'.h': rows*rank, key+'.h.fp32': rows*rank, key+'.residual': rows*outputs,
                     key+'.residual.fp32': rows*outputs, key+'.adapted': rows*outputs}
            native.update(tests)
            native[key+'.route'] = rows*outputs
            reference.update(tests)
            names = adapter_controls(adapter, layer, key)
            controls.update({f'{control}.{key}': rows*outputs for control in names})
            moved.update({f'{control}.{key}': rows*rank for control in names if control in RARE})
    return dict(native=native, reference=reference, controls=controls, moved=moved,
                rounding={key: rows*shape_of(key)[0] for key in MODULES},
                **dict.fromkeys(('spread', 'focus'), rows*WIDTHS['attention']//128))


def rounding_controls(adapter, layer, key):
    return ROUNDING if adapter == 'fixture' and (layer, key) == EXTRA else ROUNDING[:2]


def end_counts(adapter, name, case):
    width, media = WIDTHS['input'], set(steps.media_rows(case))
    result = {}
    for start, stop in groups(case, spans(adapter, name, 0)):
        rows = sum(row not in media for row in range(start, stop))
        if rows:
            result[f'embedding {start}-{stop}'] = dict(native=dict(input=rows*width), reference=dict(input=rows*width),
                                                       controls={'next-token.input': rows*width}, rounding={})
    for start, stop in head_groups(case):
        rows = stop-start
        tests = dict(norm=rows*width, head=rows*VOCABULARY, logits=rows*VOCABULARY)
        result[f'head {start}-{stop}'] = dict(
            native=tests, reference=tests, rounding=dict(head=rows*VOCABULARY),
            controls={'norm-scaled.norm': rows*width, 'factor-missing.head': rows*VOCABULARY,
                      'multiplier-bf16.logits': rows*VOCABULARY})
    return result


# The probe of section 5: keys seen by the last query, cached rows, window, and the row counts of a query block.
PROBE = {'exact-128': (128, 128, None), 'exact-2048': (2048, 2048, None), 'exact-8192': (8192, 8192, None),
         'exact-16384': (16384, 16384, None), 'exact-window': (2048, 2367, 2048),
         'uneven-2039': (2039, 2039, None), 'uneven-17167': (17167, 17167, None)}
PROBE_ROWS = (1, 8, 32)
PROBE_CONTROLS = {'exact': ('tiles-bf16', 'running-bf16', 'window-short'),
                  'uneven-17167': ('weights-bf16', 'numerator-bf16', 'mass-bf16')}


def probe_controls(name):
    return PROBE_CONTROLS.get(name.split('-')[0], PROBE_CONTROLS.get(name, ()))


def probe_counts():
    result = {}
    for name in PROBE:
        for rows in PROBE_ROWS:
            n = rows*WIDTHS['attention']
            tests = dict(bound=n, **(dict(exact=WIDTHS['attention']) if name.startswith('exact') else {}))
            result[f'{name} {rows}'] = dict(native=tests, reference=tests, rounding={},
                                            controls=dict.fromkeys(probe_controls(name), WIDTHS['attention']))
    return result


def expected_places(adapter):
    result = {}
    for name, case in frozen(adapter).items():
        result.update({f'{name} {place}': counts for place, counts in end_counts(adapter, name, case).items()})
        for layer in layers(adapter, name):
            for start, stop in groups(case, spans(adapter, name, layer)):
                result[f'{name} {layer} {start}-{stop}'] = place_counts(adapter, name, layer, start, stop)
    return result


def expected(adapter):
    return probe_counts() if adapter == 'probe' else expected_places(adapter)


# The verdict


def factor_share(factor):
    """Share of the sums whose product with this factor changes when the sum is first rounded to BF16.

    It averages over the 128 BF16 mantissas, with the sums spread evenly over the values that round to each. Only the
    factor enters: near a power of two the second rounding returns the same value.
    """
    scaled, total = 2*math.frexp(factor)[0], 0.
    for index in range(128):
        mantissa = 1 + index/128
        low, high = scaled*(mantissa - (2**-9 if index == 0 else 2**-8)), scaled*(mantissa + 2**-8)
        fraction, exponent = math.frexp(mantissa*scaled)
        step = math.ldexp(1., exponent-8)
        target = round(math.ldexp(fraction, 8))*step
        below = step/4 if math.frexp(target)[0] == .5 and target >= math.ldexp(.5, exponent) else step/2
        above = step if target == math.ldexp(1., exponent) else step/2
        kept = max(0., min(high, target+above) - max(low, target-below))
        total += 1 - kept/(high-low)
    return total/128


def group_of(place, prompts):
    """The row group of a place. `prompts` holds the prompt length of every case."""
    name, *_, rows = place.split()
    first = int(rows.split('-')[0]) + (prompts[name]-1 if ' head ' in place else 0)
    return 'one-token rows' if first >= prompts[name] else 'prompt rows'


def need(adapter, place, counts, facts, prompts, control, key=None):
    """The kind of one broken version that section 7 may exempt, and whether this place requires its refusal.

    `facts` holds numbers of the operands only, never a result of the broken version. `key` names a rounding count.
    """
    name, rows = control.split('.')[0], group_of(place, prompts)
    if key is not None:
        row, total = facts['rounding'][key], counts['rounding'][key]
        # The rounded sum must be expected to change at least twice as many values as are permitted.
        limit = min(SUM_LIMIT, factor_share(row['factor'])/2) if control == 'sum-bf16' else PARTIAL_LIMIT
        return (adapter, control, key, rows), row['permitted'] < limit*total
    if name in SPREAD:
        layer = 'global' if steps.layer_global(int(place.split()[1])) else 'local'
        return (adapter, control, layer, rows), facts['focus' if name in FOCUS else 'spread'][0] >= SPREAD_QUERIES
    return (adapter, control, rows), facts['moved'][control][0] > 0


def exemptible(adapter, place, counts):
    """[(control, key)] of every broken version that `need` decides at this place. The probe has none."""
    if adapter == 'probe':
        return []
    layer = None if ' head ' in place or ' embedding ' in place else int(place.split()[1])
    return [(control, None) for control in counts['controls'] if control.split('.')[0] in (*SPREAD, *RARE)] + [
        (control, key) for key in counts['rounding']
        for control in (ROUNDING[:2] if key == 'head' else rounding_controls(adapter, layer, key))]


def unmet(needed):
    """The kinds without a required place. `needed` maps each kind to whether it has one."""
    return [' '.join(kind) for kind, seen in sorted(needed.items()) if not seen]


def missing(facts):
    """The kinds without a required place, from the numbers of the operands alone: {adapter: {place: facts}}."""
    prompts, needed = {name: prompt(case) for name, case in steps.frozen().items()}, {}
    if set(facts) != set(ADAPTERS):
        fail('the operands of an adapter are missing')
    for adapter, places in facts.items():
        wanted = {place: counts for place, counts in expected(adapter).items() if exemptible(adapter, place, counts)}
        if set(places) != set(wanted):
            fail('the operands of a place are missing')
        for place, counts in wanted.items():
            for control, key in exemptible(adapter, place, counts):
                kind, required = need(adapter, place, counts, places[place], prompts, control, key)
                needed[kind] = needed.get(kind, False) or required
    return unmet(needed)


REFUSED, UNMET = ', refused anyway', 'no required place: '


def exemptions(exempt):
    """{adapter: {broken version: [places that must refuse, exempt places that refused anyway, exempt places that did not]}}
    for every version that section 7 may exempt."""
    result = {}
    for adapter in ADAPTERS:
        rows = result[adapter] = {name: [0, 0, 0] for name in (*SPREAD, *RARE, *ROUNDING)}
        for place, counts in expected(adapter).items():
            for control, _ in exemptible(adapter, place, counts):
                rows[control.split('.')[0]][0] += 1
    for line in exempt:
        adapter, label = line.split()[0], line.rsplit(': ', 1)[0]
        row = result[adapter][label.split()[-1].split('.')[0]]
        row[0] -= 1
        row[1 if line.endswith(REFUSED) else 2] += 1
    return {adapter: {name: row for name, row in rows.items() if any(row)} for adapter, rows in result.items()}


def verdict(report):
    """Every refused step, every accepted broken version and every exempt place. Raises on an incomplete report."""
    found, exempt, needed = [], [], {}
    prompts = {name: prompt(case) for name, case in steps.frozen().items()}
    if set(report) != {*ADAPTERS, 'probe'}:
        fail('the report lacks an adapter or the probe')

    def tally(row, total, label):
        if (not isinstance(row, list) or len(row) != 2 or any(type(value) is not int for value in row)
                or row[1] != total or not 0 <= row[0] <= total):
            fail('wrong count: ' + label)
        return row[0]

    def same(rows, counts, label):
        if not isinstance(rows, dict) or set(rows) != set(counts):
            fail('incomplete report: ' + label)

    def judged(kind, required, refused, label):
        """Each kind needs one required place."""
        needed[kind] = needed.get(kind, False) or required
        if not required:
            exempt.append(label + (REFUSED if refused else ', accepted'))
        elif not refused:
            found.append('accepted ' + label)

    for adapter, places in report.items():
        wanted = expected(adapter)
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
            for name in {'spread', 'focus'} & set(counts):
                tally(result[name], counts[name], f'{where} {name}')
            same(result['controls'], counts['controls'], where)
            same(result.get('moved', {}), counts.get('moved', {}), where)
            for control, total in counts['controls'].items():
                bad, kind = tally(result['controls'][control], total, f'{where} {control}'), control.split('.')[0]
                label = f'{where} {control}: {bad} of {total}'
                if adapter != 'probe' and kind in SPREAD:
                    judged(*need(adapter, place, counts, result, prompts, control), bad > 0, label)
                elif kind in RARE:
                    *far, largest = result['moved'][control]
                    far = tally(far, counts['moved'][control], f'{where} {control}')
                    if type(largest) is not float or not math.isfinite(largest) or (largest > 1) != (far > 0):
                        fail(f'inconsistent movement of h: {where} {control}')
                    judged(*need(adapter, place, counts, result, prompts, control), bad > 0,
                           f'{label}, h moves by at most {largest:.3f} of both bounds')
                elif not bad:
                    found.append(f'accepted {label}')
            same(result['rounding'], counts['rounding'], where)
            for key, total in counts['rounding'].items():
                row, label = result['rounding'][key], f'{where} rounding {key}'
                same(row, ('permitted', 'expected', 'factor', 'native', 'reference', 'controls'), label)
                layer = int(place.split()[1]) if key != 'head' else None
                names = ROUNDING[:2] if key == 'head' else rounding_controls(adapter, layer, key)
                same(row['controls'], names, label)
                numbers = [row['permitted'], row['native'], row['reference'], *row['controls'].values()]
                if (any(type(value) is not int or not 0 <= value <= total for value in numbers)
                        or type(row['factor']) is not float or not 0 < row['factor'] < math.inf
                        or not isinstance(row['expected'], (int, float)) or not 0 <= row['expected'] < row['permitted']+1
                        or (row['permitted'] < total
                            and steps.refusal(row['permitted']+1, row['expected']) > math.log(steps.REFUSAL))):
                    fail('wrong count: ' + label)
                for side in ('native', 'reference'):
                    if row[side] > row['permitted']:
                        found.append(f"{side} {label}: {row[side]} of {total} values differ, {row['permitted']} permitted")
                for control, count in row['controls'].items():
                    text = f"{label} {control}: {count} of {total} differ, {row['permitted']} permitted"
                    judged(*need(adapter, place, counts, result, prompts, control, key), count > row['permitted'], text)
    return found + [UNMET + kind for kind in unmet(needed)], exempt
