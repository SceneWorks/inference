"""Check each captured MLX INT4 decoder step against the reference step on the same inputs (SW-7687).

W4A8 takes the locked rule and limits of glimmer_w4a8_steps.py, W4A16 those of glimmer_w4a16_steps.py. One refused
value refuses the source.
PyTorch evaluates them on the CPU, because Metal has no FP64. See crates/llm/testdata/glimmer/quant_native.md.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_app_build as app_build, glimmer_mlx_components as shared, glimmer_w4a8_components as components
from scripts.ci import glimmer_quant_reference_artifact as artifact, glimmer_w4a8_steps as steps, glimmer_w4a16_steps as w4a16

# The Mac's own kernels, and those of an older Mac on the same M5.
POLICIES = ('glimmer-w4a8-steps-mlx-v2', app_build.OLDER_STEP_POLICY)
SCHEMA = 'glimmer-mlx-w4a8-steps-v2'
W4A16_POLICIES = ('glimmer-w4a16-steps-mlx-v1', app_build.OLDER_W4A16_STEP_POLICY)
W4A16_SCHEMA = 'glimmer-mlx-w4a16-steps-v1'
SCRIPT = 'scripts/ci/glimmer_mlx_w4a8_steps.py'
REQUIREMENTS = '.github/requirements/glimmer-mlx-steps-macos-arm64-py312.txt'
SOURCES = (*app_build.SOURCES, SCRIPT, components.SCRIPT, 'scripts/ci/glimmer_w4a8_steps.py', shared.SCRIPT, REQUIREMENTS,
           'crates/llm/testdata/glimmer/quant_native.md',
           'crates/layers/mlx-layers/src/glimmer_int4.rs', 'crates/layers/mlx-layers/src/block_gemv.rs',
           'crates/layers/mlx-layers/src/glimmer_attention.rs', 'crates/layers/mlx-layers/src/glimmer_attention.metal',
           'crates/llm/mlx-llm/src/models/llama.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_components.rs',
           'crates/llm/mlx-llm/src/models/llama/glimmer_components/steps.rs',
           'crates/llm/mlx-llm/src/primitives/kv_cache/glimmer_attention.rs',
           'crates/llm/mlx-llm/src/provider/glimmer_proof/packed.rs')
TORCH = '2.11.0'
LABELS = ('nax',)  # The guard's own labels also match a Mac without the M5 matrix kernels.
WHOLE_MODEL = 'whole-model'
# Roundings that MLX attention can add, known from its source before any run. See attention_forms.
PARTIAL_KEYS, PARTIAL, OPERAND = 1024, 2.**-8, 2.**-11
WORST = 200  # Refused steps with a recorded worst value.


def validate_request(request):
    direct = request['policy'] in W4A16_POLICIES
    policies, modes = (W4A16_POLICIES, w4a16.MODES) if direct else (POLICIES, ('w4a8-bf16kv', 'w4a8-q4kv'))
    if (request['policy'] not in policies or request['backend'] != 'mlx' or request['build'] != 'int4'
            or request['mode'] not in modes or request['layer_residency'] != 'resident'
            or request['offload_policy'] != 'resident'):
        raise ValueError('the MLX step check requires an exact resident INT4 ' + ('W4A16 mode' if direct else 'W4A8 mode'))


def rule_of(mode):
    return w4a16.rule if mode in w4a16.MODES else steps


def schema(request):
    return W4A16_SCHEMA if request['mode'] in w4a16.MODES else SCHEMA


def named(request):
    """The projection arithmetic as messages name it: W4A8 or W4A16."""
    return request['mode'].partition('-')[0].upper()


def sources(request):
    return (*SOURCES, w4a16.SCRIPT) if request['mode'] in w4a16.MODES else SOURCES


def verify_scratch(root):
    rule_of(artifact.read_json(root / 'native.json')['request']['mode']).verify_scratch(root)


def operands(x, before, stem=''):
    """What a projection multiplies: the captured codes and scale, or its BF16 input itself."""
    return (x[stem + 'codes'], x[stem + 'scale']) if stem + 'codes' in x else (x[before], None)


def excess(torch, actual, limit, rounded=True):
    """How many times the bound must grow before it permits each value. At most 1 means permitted."""
    exact, bound = limit
    actual = actual.double().reshape(exact.shape)
    gap = (actual - exact).abs()
    if rounded:
        # Any result up to the midpoint of the next BF16 value rounds to this one.
        size = actual.abs()
        exponent = torch.frexp(size)[1]
        step = steps.power(torch, (exponent-8).clamp_min(-133))
        below = (size == steps.power(torch, exponent-1)) & (exact.abs() < size)
        gap = (gap - torch.where(below, step/4, step/2)).clamp_min(0)
    return torch.where(gap == 0, 0., gap/bound.clamp_min(2.**-1000))


def worst(torch, actual, limit, rounded=True):
    """The refused value that needs the largest bound: row and column inside the span, value, target, bound, excess."""
    over = excess(torch, actual, limit, rounded)
    row, column = divmod(int(over.argmax()), over[0].numel())
    flat = [t.double().reshape(len(over), -1)[row, column].item() for t in (actual, *limit, over)]
    return [row, column, *(min(value, 1e300) for value in flat)]


def attention_forms(q, ref, x, layer, start, history, prompt):
    """Attention again, with the extra roundings that MLX documents only in its kernels.

    A one-row step over 1,024 or more BF16 keys can store partial sums in BF16. Any other route can read the
    softmax weights with 10 fraction bits. Both change each product of a weight and a value by a relative error.
    """
    torch, cfg = q.torch, ref.text
    packed = 'kv_codes' in x
    key, value = steps.unpack(q, x) if packed else history
    window = cfg['sliding_window'] if cfg['layer_rope_theta'][layer] else None
    query = x['q_rope'].reshape(len(x['q_rope']), -1, cfg['head_dim'])
    exact, bound = steps.attention_limit(torch, query, key, value, start, window, packed)
    reach, _ = steps.attention_limit(torch, query, key, value.abs(), start, window, packed)
    unit = torch.full((len(query), 1), OPERAND, dtype=torch.float64, device=query.device)
    if not packed:
        for index in range(len(query)):
            keys = min(start+index+1, window or start+index+1)
            if start+index >= prompt and keys >= PARTIAL_KEYS:
                unit[index] = PARTIAL
    wide = exact, bound + unit*(reach+bound)
    return dict(locked=steps.tally(steps.refused(torch, x['attention'], (exact, bound))),
                mlx=steps.tally(steps.refused(torch, x['attention'], wide)),
                partial_rows=int((unit == PARTIAL).sum()))


def refused_steps(q, ref, x, layer, start, history, counts):
    """The worst value of every refused floating-point step of one span."""
    torch = q.torch
    found = [step for step, (bad, _) in counts.items() if bad and '.' not in step]
    if not found:
        return {}
    key, value = steps.unpack(q, x) if 'kv_codes' in x else history
    bounds = steps.limits(q, ref, x, layer, start, key, value)
    for step in found:
        if step in components.PROJECTIONS:
            module = f'model.language_model.layers.{layer}.{components.PROJECTIONS[step][0]}'
            bounds[step] = rule_of(ref.mode).projection(torch, q, ref, module, *operands(x, steps.INPUT[step], step + '.'))[0]
    return {step: worst(torch, x[step], bounds[step]) for step in found}


def refused_ends(q, ref, folder, case, counts):
    """The worst final norm, output head and logit of the predictor rows, if one was refused."""
    torch, cfg, name, rule = q.torch, ref.text, case['name'], rule_of(ref.mode)
    if not any(counts[step][0] for step in ('norm', 'head', 'logits')):
        return {}

    def read(path, dtype, width):
        return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).reshape(-1, width)

    x = {key: read(folder / f'{name}.head.{key}', torch.float16 if key == 'scale' else torch.bfloat16, width)
         for key, width in rule.HEAD.items()}
    tap = read(folder / f'{name}.{steps.LAYERS[-1]}.tap', torch.bfloat16, steps.WIDTHS['tap'])[-steps.predictors(case):]
    logits = read(folder.parent / f'{name}.logits.native.f32le', torch.float32, steps.VOCABULARY)
    multiplier, cap = cfg['output_multiplier'], cfg['final_logit_softcapping']
    head = steps.bf16(torch, (logits.double()/cap).atanh() * cap/multiplier)
    weight = ref.weight('model.language_model.norm.weight')
    rows = dict(norm=(x['norm'], steps.rms_limit(torch, tap, cfg['rms_norm_eps'], weight, 0)),
                head=(head, rule.projection(torch, q, ref, 'lm_head', *operands(x, 'norm'))[0]),
                logits=(logits, steps.logit_limit(torch, head, multiplier, cap), False))
    return {f'{name}.head.{step}': worst(torch, *row) for step, row in rows.items() if counts[step][0]}


def examine(q, ref, folder, case, layer, q4):
    """The check of one case and layer by the rule of its mode, then the detail that a refusal needs."""
    name, spans, rule = case['name'], steps.spans_of(case['name'], layer), rule_of(ref.mode)
    x = rule.load(q, folder, name, layer, q4)
    result, forms, details, saved = rule.check_layer(q, ref, x, layer, spans), {}, {}, 0
    history = tuple(x[key].reshape(len(x[key]), -1, 128) for key in steps.HISTORY)
    for start, stop in spans:
        part = {key: value[start:stop] if key in steps.HISTORY else value if key in steps.PACK
                else value[saved:saved+stop-start] for key, value in x.items()}
        saved += stop-start
        label = f'{name}.{layer}.{start}-{stop}'
        forms[label] = attention_forms(q, ref, part, layer, start, history, len(case['input_ids']))
        counts = result['spans'][f'{start}-{stop}']['native']
        details.update({f'{label}.{step}': row
                        for step, row in refused_steps(q, ref, part, layer, start, history, counts).items()})
    return result, forms, details


def split(found):
    """Refused native values, and failures of the method itself: a refused reference or an accepted control."""
    native = [line for line in found if line.startswith('native ') or re.match(r'rounding .* native [a-z_]+: ', line)]
    return native, [line for line in found if line not in native]


def comparison(plan, plan_sha, snapshot, scratch):
    from scripts.ci import glimmer_quant_reference_model as q, glimmer_reference_model as base
    torch, mode = q.torch, plan['request']['mode']
    validate_request(plan['request'])
    rule, check = rule_of(mode), named(plan['request'])
    if torch.__version__ != TORCH or sys.byteorder != 'little':
        raise ValueError('unexpected PyTorch build for the MLX step check')
    # The sealed equations name one device. Metal has no FP64, so every value here is computed on the CPU.
    q.DEVICE = base.DEVICE = torch.device('cpu')
    torch.use_deterministic_algorithms(True)
    rows = steps.verify_binding(plan, plan_sha, scratch)
    cfg, weights, scalars, _, _ = q.checkpoint(snapshot, plan['model'], None, plan['request']['source_sha'])
    text = cfg['text_config']
    if any(bool(text['layer_rope_theta'][i]) == steps.layer_global(i) for i in range(steps.DECODER_LAYERS)):
        raise ValueError(f'{check} step layers have another attention kind')
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'int4', mode, scalars)
    folder, q4, cases, forms, details = scratch / 'steps', mode.endswith('-q4kv'), {}, {}, {}
    with torch.inference_mode():
        for name, case in steps.frozen().items():
            cases[name] = rule.check_ends(q, ref, folder, case)
            details.update(refused_ends(q, ref, folder, case, cases[name]['head']['spans']['predictors']['native']))
            for layer in steps.layers(name):
                cases[name][str(layer)], form, detail = examine(q, ref, folder, case, layer, q4)
                forms.update(form)
                details.update(detail)
                print(f'{name} layer {layer}: {sorted(detail)}', flush=True)
    refused, method = split(rule.failures(cases, q4))
    report = dict(schema=schema(plan['request']), accepted=not (refused or method), rule=rule.SCHEMA,
                plan_sha256=plan_sha, mode=mode, torch=str(torch.__version__), device='cpu',
                refused=dict(count=len(refused), first=refused[:WORST]), method_failures=method,
                worst=dict(sorted(details.items(), key=lambda item: -item[1][-1])[:WORST]),
                attention_forms=forms, cases=cases, rows=rows, **rule.evidence(folder, q4))
    if not report['accepted']:
        # A failed run keeps this log as an artifact, but no comparison file.
        print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
        raise ValueError(f'the {check} step check failed {len(refused) + len(method)} times: ' + (refused + method)[0])
    return report


def verify_report(plan, report, plan_sha, quant_root, scratch=None):
    """The report covers every step and refused none. A published report no longer has its capture beside it."""
    validate_request(plan['request'])
    mode, check = plan['request']['mode'], named(plan['request'])
    rule = rule_of(mode)
    q4 = mode.endswith('-q4kv')
    fields = dict(schema=schema(plan['request']), accepted=True, rule=rule.SCHEMA, plan_sha256=plan_sha, mode=mode, torch=TORCH, device='cpu',
                  refused=dict(count=0, first=[]), method_failures=[], worst={})
    if (set(report) != {*fields, 'attention_forms', 'cases', 'rows', 'files', 'samples'}
            or report['accepted'] is not True or any(report[key] != value for key, value in fields.items())):
        raise ValueError('wrong MLX step report identity')
    samples = {f'long.{layer}.{key}': size for layer in steps.LAYERS for key, size in rule.sample_sizes().items()}
    if (set(report['files']) != set(rule.sizes(q4)) or set(report['rows']) != set(steps.row_names())
            or any(not re.fullmatch('[0-9a-f]{64}', value) for value in (*report['files'].values(), *report['rows'].values()))
            or {name: len(base64.b64decode(value, validate=True)) for name, value in report['samples'].items()} != samples):
        raise ValueError(f'wrong {check} step report evidence')
    found = rule.failures(report['cases'], q4)
    if found:
        raise ValueError(f'the {check} step check failed: ' + found[0])
    spans = {f'{name}.{layer}.{start}-{stop}' for name in steps.frozen() for layer in steps.layers(name)
             for start, stop in steps.spans_of(name, layer)}
    if set(report['attention_forms']) != spans:
        raise ValueError('MLX step report lacks an attention span')
    if scratch is not None and (
            report['rows'] != steps.verify_binding(plan, plan_sha, scratch)
            or dict(files=report['files'], samples=report['samples']) != rule.evidence(scratch / 'steps', q4)):
        raise ValueError('MLX step report belongs to another capture')


def keep_rows(scratch, out):
    """Copy the ordinary whole-model rows out of the scratch folder, for row_differences."""
    folder = out / WHOLE_MODEL
    folder.mkdir()
    for name in ('native.json', *steps.row_names()):
        shutil.copyfile(scratch / name, folder / name)


def row_differences(one, two):
    """How each whole-model row of one native run differs from the same row of another. No limit applies."""
    recorded = [artifact.read_json(folder / 'native.json') for folder in (one, two)]
    if any(recorded[0][key] != recorded[1][key] for key in ('model', 'inputs')) or any(
            recorded[0]['request'][key] != recorded[1]['request'][key] for key in ('backend', 'build', 'mode')):
        raise ValueError('the two runs used other inputs, modes or packages')
    result = {}
    for case in artifact.cases():
        for key, (count, width) in artifact.matrix_shapes(case).items():
            name = f'{case["name"]}.{key}.native.f32le'
            for folder, native in zip((one, two), recorded, strict=True):
                if artifact.file_digest(folder / name) != native['rows'][name]['sha256']:
                    raise ValueError('a whole-model row differs from its record: ' + name)
            with (one / name).open('rb') as first, (two / name).open('rb') as second:
                rows = []
                for _ in range(count):
                    gaps = [abs(a-b) for a, b in zip(artifact.row(first, width), artifact.row(second, width), strict=True)]
                    rows.append(dict(differ=sum(gap != 0 for gap in gaps), max_abs=max(gaps),
                                     rmse=math.sqrt(math.fsum(gap*gap for gap in gaps)/width)))
            result[f'{case["name"]}.{key}'] = rows
    return dict(sources=[native['source']['revision'] for native in recorded], rows=result)


if __name__ == '__main__':
    if sys.argv[1] == '--rows':
        print(json.dumps(row_differences(*map(Path, sys.argv[2:])), indent=1, sort_keys=True, allow_nan=False))
        sys.exit()
    paths = list(map(Path, sys.argv[1:]))
    shared.guarded_comparison(*paths, lambda plan, plan_sha, _, scratch: comparison(plan, plan_sha, paths[1], scratch))
