"""Manual W4A8 diagnostic and own-input step check. Never writes a whole-model proof or changes frozen equations."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_quant_reference as oracle
from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-w4a8-components-v1'
SCRIPT = 'scripts/ci/glimmer_w4a8_components.py'
SOURCES = (SCRIPT, '.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt',
           'crates/layers/candle-layers/src/glimmer_int4.rs', 'crates/llm/candle-llm/src/models/llama.rs',
           'crates/llm/candle-llm/src/models/llama/glimmer_components.rs',
           'crates/llm/candle-llm/src/models/llama/glimmer_components/steps.rs',
           'scripts/ci/glimmer_w4a8_steps.py', 'crates/llm/testdata/glimmer/quant_native.md')
POLICIES = {'glimmer-w4a8-components-gpu0-v1': oracle.policy_for(oracle.POLICY_ID),
            'glimmer-w4a8-components-gpu1-v1': oracle.policy_for(oracle.GPU1_POLICY_ID)}
STEP_POLICIES = {'glimmer-w4a8-steps-gpu0-v1': oracle.policy_for(oracle.POLICY_ID),
                 'glimmer-w4a8-steps-gpu1-v1': oracle.policy_for(oracle.GPU1_POLICY_ID)}
POLICIES |= STEP_POLICIES
CASES = ('short', 'tool', 'image')
ARMS = ('current', 'rsqrt')
WIDTHS = dict(input=6656, norm=6656, scale=1, codes=6656, q=4096, k=256, v=256,
              q_norm=4096, k_norm=256, q_rope=4096, k_rope=256, attention=4096, gate=4096,
              o_in=4096, o=6656, post_attn=6656, residual=6656, pre_ff=6656, mlp_gate=19968,
              up=19968, down_in=19968, down=6656, post_ff=6656, tap=6656)
PROJECTIONS = {'q': ('self_attn.q_proj', 'norm'), 'k': ('self_attn.k_proj', 'norm'),
               'v': ('self_attn.v_proj', 'norm'), 'gate': ('self_attn.gate_proj', 'norm'),
               'o': ('self_attn.o_proj', 'o_in'), 'mlp_gate': ('mlp.gate_proj', 'pre_ff'),
               'up': ('mlp.up_proj', 'pre_ff'), 'down': ('mlp.down_proj', 'down_in')}
RMS = [('input', 'norm', 'input_layernorm'), ('q', 'q_norm', None), ('k', 'k_norm', None),
       ('o', 'post_attn', 'post_attention_layernorm'), ('residual', 'pre_ff', 'pre_feedforward_layernorm'),
       ('down', 'post_ff', 'post_feedforward_layernorm')]


def selected(request):
    return request['policy'] in POLICIES


def step_check():
    from scripts.ci import glimmer_w4a8_steps
    return glimmer_w4a8_steps


def validate_request(request):
    modes = ('w4a8-bf16kv', 'w4a8-q4kv') if request['policy'] in STEP_POLICIES else ('w4a8-bf16kv',)
    if (not selected(request) or request['backend'] != 'candle-cuda' or request['build'] != 'int4'
            or request['mode'] not in modes or request['layer_residency'] != 'resident'
            or request['offload_policy'] != 'resident'):
        raise ValueError('component diagnostic requires an exact resident Candle INT4 W4A8 mode')


def cases():
    frozen = {c['name']: c for c in artifact.cases()}
    return {name: frozen[name] for name in CASES}


def verify_scratch(root):
    # Only the step check runs the ordinary proof body, which writes native.json.
    if (root / 'native.json').exists():
        return step_check().verify_scratch(root)
    expected = {'runtime.json'}
    for name, case in cases().items():
        n = len(case['position_ids'])
        if not 0 < n <= 729:
            raise ValueError('unexpected diagnostic token count')
        for arm in ARMS:
            folder = root / f'{name}.{arm}'
            expected.add(folder.name)
            if (linked(folder) or not folder.is_dir() or {p.name for p in folder.iterdir()}
                    != {f'{i}.{key}' for i in range(2) for key in WIDTHS}):
                raise ValueError('wrong diagnostic component directory')
            for path in folder.iterdir():
                if (linked(path) or not path.is_file() or path.stat().st_nlink != 1
                        or path.stat().st_size != n * WIDTHS[path.suffix[1:]] * 2):
                    raise ValueError('linked or wrong-sized diagnostic component')
    if {p.name for p in root.iterdir()} != expected:
        raise ValueError('unexpected diagnostic output')


def verify_report(plan, report, plan_sha, quant_root):
    if plan['request']['policy'] in STEP_POLICIES:
        return step_check().verify_report(plan, report, plan_sha)
    validate_request(plan['request'])
    if (report.get('schema') != SCHEMA or report.get('accepted') is not False
            or report.get('plan_sha256') != plan_sha or report.get('torch') != '2.11.0+cu130'
            or report.get('device_uuid') != plan['policy']['cudaDeviceUuid']
            or not 0 < report['peak_allocated_bytes'] <= report['peak_reserved_bytes'] <= plan['policy']['childGpuCapBytes']
            or set(report.get('cases', {})) != set(CASES)):
        raise ValueError('wrong diagnostic device or identity')
    for name, case in cases().items():
        result = report['cases'][name]
        if set(result) != set(ARMS) or len(case['forced_ids']) + len(case['input_ids']) != len(case['position_ids']):
            raise ValueError('missing diagnostic arm or predictor rows')
        sealed = artifact.file_digest(quant_root / f'{name}.tap1.primary.f32le')
        for layers in result.values():
            if len(layers) != 2:
                raise ValueError('missing diagnostic layer')
            if layers[1]['observed']['tap']['expected_predictor_sha256'] != sealed:
                raise ValueError('wrong sealed tap1 predictor rows')
            for index, layer in enumerate(layers):
                if set(layer['observed']) != set(WIDTHS) or set(layer['same_input']) != set(WIDTHS) - {'input'}:
                    raise ValueError('missing diagnostic component')
                for group in ('observed', 'same_input'):
                    for key, row in layer[group].items():
                        n, width = len(case['position_ids']), WIDTHS[key]
                        suffixes = ('sha256', 'predictor_sha256')
                        if (row['shape'] != [n, width]
                                or any(not re.fullmatch('[0-9a-f]{64}', row[side + suffix])
                                       for side in ('actual_', 'expected_') for suffix in suffixes)
                                or any(row['actual_' + s] != layer['observed'][key]['actual_' + s] for s in suffixes)
                                or (group == 'observed' and any(row['expected_' + s]
                                    != result['current'][index]['observed'][key]['expected_' + s] for s in suffixes))
                                or not 0 <= row['mismatched_rows'] <= n or not 0 <= row['mismatched_values'] <= n * width
                                or len(row['predictor_errors']) != 1 + len(case['forced_ids'])
                                or len(row['predictor_max_abs']) != 1 + len(case['forced_ids'])
                                or any(type(n) is not int or not 0 <= n <= width for n in row['predictor_errors'])
                                or any(not math.isfinite(v) or v < 0 for v in
                                       [row['rmse'], row['max_abs'], *row['predictor_max_abs']])):
                            raise ValueError('wrong diagnostic operands, dimensions or error')


def compare(torch, actual, reference, case, key):
    return compare_rows(torch, actual, reference,
                        [len(case['position_ids']), WIDTHS[key]], len(case['input_ids']) - 1)


def compare_rows(torch, actual, reference, shape, n):
    actual, reference = (t.reshape(shape).float() for t in (actual, reference))
    diff = (actual - reference).abs()
    if not torch.isfinite(diff).all().item():
        raise ValueError('nonfinite diagnostic operand')
    wrong = (diff != 0).sum(-1)
    worst = divmod(diff.argmax().item(), shape[1])
    first = (wrong != 0).nonzero()

    def witness(row):
        col = diff[row].argmax().item()
        return dict(row=row, col=col, expected=reference[row, col].item(), actual=actual[row, col].item())

    def digest(t):
        return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()

    return dict(shape=shape, actual_sha256=digest(actual), expected_sha256=digest(reference),
                actual_predictor_sha256=digest(actual[n:]), expected_predictor_sha256=digest(reference[n:]),
                mismatched_values=wrong.sum().item(), mismatched_rows=len(first),
                first=witness(first[0].item()) if len(first) else None, worst=witness(worst[0]),
                max_abs=diff.max().item(), rmse=diff.square().mean().sqrt().item(),
                predictor_errors=wrong[n:].tolist(), predictor_max_abs=diff[n:].amax(-1).tolist())


def capture_teacher(q, ref, case, selected):
    """Observe the unmodified teacher. Retain full rows only for selected layers."""
    layers = {i: {} for i in selected}
    weighted = dict.fromkeys(selected, 0)
    predictors = {}
    names = {v[0]: k for k, v in PROJECTIONS.items()}
    decoder = q.QuantReference.decoder_layer.__code__
    first = len(case['input_ids']) - 1

    def observe(frame, event, value):
        if event != 'return' or not frame.f_back:
            return
        code = frame.f_code
        if code == decoder:
            i = int(frame.f_locals['layer'].split('.')[-2])
            predictors[i] = value[first:].clone()
            if i in layers:
                layers[i]['tap'] = value.clone()
            return
        if frame.f_back.f_code != decoder:
            return
        i = int(frame.f_back.f_locals['layer'].split('.')[-2])
        if i not in layers:
            return
        rows = layers[i]
        args = frame.f_locals
        if code == q.rms.__code__:
            before, after, _ = RMS[weighted[i]]
            weighted[i] += 1
            rows[before], rows[after] = args['x'].clone(), value.clone()
        elif code == q.QuantReference.linear.__code__:
            key = names['.'.join(args['name'].split('.')[-2:])]
            rows[key] = value.clone()
            if key in ('o', 'down'):
                rows[PROJECTIONS[key][1]] = args['value'].clone()
        elif code == q.causal_attention.__code__:
            rows.update(q_rope=args['q'].clone(), k_rope=args['k'].clone(), attention=value.clone())

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        result = ref.forward(case)
    finally:
        sys.setprofile(previous)
    if any(count != len(RMS) for count in weighted.values()):
        raise ValueError('incomplete independent RMS capture')
    return layers, predictors, result


def teacher(q, ref, case, quant_root):
    layers, _, result = capture_teacher(q, ref, case, (0, 1))
    # Same full teacher-forced rows, no native chunking in the independent equations.
    frozen = (quant_root / (case['name'] + '.tap1.primary.f32le')).read_bytes()
    if result['tap1'].tobytes() != frozen:
        raise ValueError('instrumented teacher differs from the sealed independent tap1')
    for layer in layers.values():
        layer['codes'], layer['scale'] = q.per_token_int8(layer['norm'])
        if set(layer) != set(WIDTHS):
            raise ValueError('incomplete independent diagnostic capture')
    return list(layers.values())


def replay(q, ref, x, case, i, *, w4a8=True):
    """Hold each native input fixed to separate local error from accumulated differences."""
    prefix = f'model.language_model.layers.{i}.'
    positions = q.torch.tensor(case['position_ids'], device=q.DEVICE)
    cfg = ref.text
    theta = cfg['layer_rope_theta'][i]
    angles = q.frequencies(positions, 128, theta) if theta else None
    window = cfg['sliding_window'] if cfg['layer_types'][i] == 'sliding_attention' else None
    heads = lambda t: t.reshape(len(positions), -1, 128)
    out = {}
    for before, after, name in RMS:
        weight = ref.weight(prefix + name + '.weight') if name else None
        eps = cfg['post_norm_eps' if after.startswith('post_') else 'rms_norm_eps']
        out[after] = q.rms(x[before] if name else heads(x[before]), eps, weight, 1)
    if w4a8:
        out['codes'], out['scale'] = q.per_token_int8(x['norm'])
    for key, (name, before) in PROJECTIONS.items():
        out[key] = ref.linear(x[before], prefix + name)
    query, key = heads(x['q_norm']) * cfg['qk_scale_factor'], heads(x['k_norm'])
    out.update(q_rope=q.neox(query, angles) if theta else query,
               k_rope=q.neox(key, angles) if theta else key,
               attention=q.causal_attention(heads(x['q_rope']), heads(x['k_rope']), heads(x['v']),
                                            positions, window),
               o_in=x['attention'] * x['gate'].sigmoid(), residual=x['input'] + x['post_attn'],
               down_in=q.F.silu(x['mlp_gate']) * x['up'], tap=x['residual'] + x['post_ff'])
    return out


def guarded_reference(plan_path, snapshot, scratch, policies, validate, verify, *, min_cuda_cap=None):
    from scripts.ci import glimmer_quant_native as native

    plan = artifact.read_json(plan_path)
    request = plan['request']
    validate(request)
    source = request['source_sha']
    native.require_caller(os.environ, request, source)
    plan_sha = hashlib.sha256(canonical(plan)).hexdigest()
    if (os.name != 'nt' or sys.byteorder != 'little' or plan_sha != os.environ['GLIMMER_QUANT_NATIVE_PLAN_SHA256']
            or plan != native.plan(request, source) or plan['policy'] != policies[request['policy']]):
        raise ValueError('wrong component plan, policy or platform')
    verify(scratch)
    from scripts.ci import glimmer_quant_reference_model as q
    torch = q.torch
    if (torch.__version__ != '2.11.0+cu130' or torch.cuda.device_count() != 1
            or torch.cuda.current_device() != 0 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend() != 'native'):
        raise ValueError('unexpected CUDA or Torch device')
    info = torch.cuda.get_device_properties(q.DEVICE)
    uuid = 'GPU-' + str(UUID(bytes=bytes(info.uuid.bytes)))
    policy = plan['policy']
    if uuid != policy['cudaDeviceUuid'] or uuid != os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('wrong actual GPU')
    if min_cuda_cap is not None and tuple(torch.cuda.get_device_capability(q.DEVICE)) < min_cuda_cap:
        raise ValueError('unsupported CUDA capability for component diagnostic')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy['childGpuCapBytes'] / info.total_memory, q.DEVICE)
    torch.cuda.reset_peak_memory_stats(q.DEVICE)
    base = None
    if request['build'] == 'candle_q8':
        base = oracle.bf16.pinned_build(artifact.read_json(ROOT / oracle.MODEL_FILES))
    checkpoint = q.checkpoint(snapshot, plan['model'], base, source)
    return plan, plan_sha, q, uuid, checkpoint


def main(plan_path, snapshot, quant_root, scratch, report_path):
    plan, plan_sha, q, uuid, checkpoint = guarded_reference(
        plan_path, snapshot, scratch, POLICIES, validate_request, verify_scratch,
    )
    request = plan['request']
    if request['policy'] in STEP_POLICIES:
        return step_check().main(plan, plan_sha, q, uuid, checkpoint, scratch, report_path)
    torch = q.torch
    cfg, weights, scalars, _, _ = checkpoint
    cfg['text_config']['layer_types'] = cfg['text_config']['layer_types'][:2]
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'int4', request['mode'], scalars)
    results = {}
    with torch.inference_mode():
        for name, case in cases().items():
            expected = teacher(q, ref, case, quant_root)
            results[name] = {}
            for arm in ARMS:
                results[name][arm] = []
                for i, layer in enumerate(expected):
                    actual = {}
                    for key, width in WIDTHS.items():
                        path = scratch / f'{name}.{arm}' / f'{i}.{key}'
                        dtype = torch.float16 if key == 'scale' else torch.bfloat16
                        actual[key] = torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).view(-1, width).to(q.DEVICE)
                    local = replay(q, ref, actual, case, i)
                    results[name][arm].append({
                        label: {key: compare(torch, actual[key], target, case, key) for key, target in rows.items()}
                        for label, rows in [('observed', layer), ('same_input', local)]})
                    del local, actual
            del expected
    report = dict(schema=SCHEMA, accepted=False, plan_sha256=plan_sha, device_uuid=uuid,
                  torch=str(torch.__version__), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), cases=results)
    verify_report(plan, report, plan_sha, quant_root)
    report_path.write_bytes(canonical(report))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
