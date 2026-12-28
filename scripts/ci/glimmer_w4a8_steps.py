"""Check each captured W4A8 decoder step against the reference step on the same inputs (SW-7687).

The method, its coverage and its limits are in crates/llm/testdata/glimmer/quant_native.md.
"""
from __future__ import annotations

import base64
import hashlib
import math
import re
import sys

from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_w4a8_components as components
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-w4a8-steps-v2'
DECODER_LAYERS = 52
LAYERS = (0, 3, 37, 49, 51)
TAPS = artifact.fmt.TAP_LAYERS  # Whole-model taps bind the captured rows to the ordinary output.
SPANS = {'short': ((0, 32), (129, 161)), 'window': ((2032, 2064), (2335, 2367)),
         'long': ((8192, 8224), (16368, 16400), (17135, 17167)), 'image': ((132, 164),),
         'video': ((149, 181),), 'tool': ((697, 729),), 'schema': ((183, 215),)}
# Rows saved for every layer, so that each layer shows its own weights and scales.
EVERY_LAYER = {'short': ((153, 161),)}
WIDTHS = {key: width for key, width in components.WIDTHS.items() if key not in ('codes', 'scale')}
HISTORY = ('k_rope', 'v')
PACK = {'kv_codes': 256, 'kv_meta': 64}  # Bytes per token.
INPUT = {key: before for key, (_, before) in components.PROJECTIONS.items()}
# The final norm output and the activation of the output head, for every predictor row.
HEAD = {'norm': 6656, 'codes': 6656, 'scale': 1}
VOCABULARY = 202048
KV_TILE = 256
# Raw rows kept in the report: the last position of the long case, for each layer.
SAMPLES = ('norm', 'k.codes', 'k.scale', 'k', 'k_norm', 'k_rope', 'v', 'q_norm', 'q_rope', 'attention')
ROUNDING_CONTROLS = ('activation-bf16', 'accumulator-bf16', 'weight-fp32')

U = 2.**-24
TINY = 2.**-126
# Documented maximum errors of CUDA expf, sinf, cosf and rsqrtf (2 ULP) and powf
# (4 ULP). One ULP is at most 2U relative.
MATH, POW = 4*U, 8*U
# Projection rounding check: rounding errors up to LAMBDA standard deviations, and the
# largest probability with which one correct projection may be refused.
LAMBDA, REFUSAL = 4, 1e-12


def gamma(n):
    return n*U/(1-n*U)


def layer_global(layer):
    return layer % 4 == 3


def layers(name):
    return range(DECODER_LAYERS) if name in EVERY_LAYER else LAYERS


def spans_of(name, layer):
    return SPANS[name] if layer in LAYERS else EVERY_LAYER[name]


def predictors(case):
    return 1 + len(case['forced_ids'])


def sizes(q4):
    """Every captured file and its byte length."""
    files = {}
    for name, case in frozen().items():
        total = len(case['position_ids'])
        files.update({f'{name}.head.{key}': 2*width*predictors(case) for key, width in HEAD.items()})
        for layer in layers(name):
            rows, stem = sum(b-a for a, b in spans_of(name, layer)), f'{name}.{layer}.'
            files.update({stem+key: 2*width*(total if key in HISTORY else rows) for key, width in WIDTHS.items()})
            for key, before in INPUT.items():
                files.update({f'{stem}{key}.codes': 2*WIDTHS[before]*rows, f'{stem}{key}.scale': 2*rows})
            if q4 and layer_global(layer):
                files.update({stem+key: size*total for key, size in PACK.items()})
    return files


def frozen():
    cases = {case['name']: case for case in artifact.cases()}
    if list(cases) != list(SPANS) or any(len(case['position_ids']) != SPANS[name][-1][1] for name, case in cases.items()):
        raise ValueError('W4A8 step cases differ from the frozen inputs')
    return cases


def verify_scratch(root):
    native, folder = artifact.read_json(root / 'native.json'), root / 'steps'
    mode = native['request']['mode']
    if mode not in ('w4a8-bf16kv', 'w4a8-q4kv') or linked(folder) or not folder.is_dir():
        raise ValueError('wrong W4A8 step capture')
    expected = sizes(mode.endswith('-q4kv'))
    if {path.name for path in folder.iterdir()} != set(expected):
        raise ValueError('incomplete or unexpected W4A8 step capture')
    for name, size in expected.items():
        path = folder / name
        if linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != size:
            raise ValueError('linked or wrong-sized W4A8 step: ' + name)
    # The controller checks this identity record for every component policy.
    runtime = root / 'runtime.json'
    if not runtime.exists():
        runtime.write_bytes(canonical(native['runtime']))
    elif artifact.read_json(runtime) != native['runtime']:
        raise ValueError('W4A8 step runtime record changed')


def row_names():
    """Every whole-model matrix that the native proof also writes, in its order."""
    return [f'{name}.{key}.native.f32le' for name, case in frozen().items() for key in artifact.matrix_shapes(case)]


def verify_binding(plan, plan_sha, root):
    """The capture belongs to this plan and to the ordinary whole-model rows beside it.

    Returns the digest of each of those rows. The release check requires them in the native proof.
    """
    native = artifact.read_json(root / 'native.json')
    if (native['plan_sha256'] != plan_sha or native['request'] != plan['request']
            or set(native['inputs']) != set(SPANS)):
        raise ValueError('W4A8 step capture belongs to another plan')
    digests = {name: artifact.file_digest(root / name) for name in row_names()}
    if {name: row['sha256'] for name, row in native['rows'].items()} != digests:
        raise ValueError('W4A8 step run has other whole-model rows than it recorded')

    def saved(name, layer, key, rows):
        return (root / 'steps' / f'{name}.{layer}.{key}').read_bytes()[-rows*WIDTHS[key]*2:]

    def same(whole, narrow):
        # BF16 is the high half of its little-endian FP32 value.
        return (len(whole) == 2*len(narrow) and not any(whole[::4]) and not any(whole[1::4])
                and whole[2::4] == narrow[::2] and whole[3::4] == narrow[1::2])

    for name, case in frozen().items():
        observed = native['inputs'][name]
        if any(observed[key] != case[key] for key in ('input_ids', 'position_ids')):
            raise ValueError('W4A8 step capture used other inputs')
        for layer in set(TAPS) & set(layers(name)):
            if not same((root / f'{name}.tap{layer}.native.f32le').read_bytes(), saved(name, layer, 'tap', predictors(case))):
                raise ValueError(f'captured steps are not from the whole-model output: {name} layer {layer}')
        rows = sum(b-a for a, b in EVERY_LAYER.get(name, ()))
        for layer in layers(name)[:-1] if rows else ():
            if saved(name, layer, 'tap', rows) != saved(name, layer+1, 'input', rows):
                raise ValueError(f'the input of {name} layer {layer+1} is not the output of layer {layer}')
        if case['media']:
            # The decoder reads the vision tower output that the whole-model proof limits.
            whole = (root / f'{name}.projection.native.f32le').read_bytes()
            rows, size = [row for start, stop in SPANS[name] for row in range(start, stop)], WIDTHS['input']*2
            data = saved(name, 0, 'input', len(rows))
            for index, row in enumerate(media_rows(case)):
                at = rows.index(row)*size
                if not same(whole[2*index*size:2*(index+1)*size], data[at:at+size]):
                    raise ValueError(f'the input of {name} row {row} is not the vision tower output')
    return digests


def media_rows(case):
    return [row for item in case['media'] for start, stop in item['token_ranges'] for row in range(start, stop)]


def power(torch, exponent):
    """Exact FP64 powers of two. ldexp multiplies by a computed power, which a device may round."""
    return ((exponent.long() + 1023) << 52).view(torch.float64)


def bf16(torch, value):
    """Round FP64 once to BF16, ties to even. The result stays FP64."""
    exponent = (torch.frexp(value)[1] - 8).clamp(-133, 1015)
    return (value * power(torch, -exponent)).round() * power(torch, exponent)


def refused(torch, actual, limit):
    """True where no FP32 result inside the bound rounds to this BF16 value."""
    exact, bound = limit
    actual = actual.double().reshape(exact.shape)
    return ~((actual >= bf16(torch, exact-bound)) & (actual <= bf16(torch, exact+bound)))


def finite(value):
    """A control must be refused for its defect, not for an invalid number."""
    if not bool(value.isfinite().all()):
        raise ValueError('W4A8 step control is not finite')
    return value


def differs(torch, actual, target):
    return ~(actual.double().reshape(target.shape) == target.double())


def rms_limit(torch, x, eps, weight=None, offset=1):
    x = x.double()
    n = x.shape[-1]
    exact = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    if weight is not None:
        exact = exact * (weight.double() + offset)
    # n-1 adds, the mean factor and its product, epsilon and its add. Three more roundings follow.
    relative = (1-gamma(n+3))**-.5 * (1+MATH) * (1+U)**3 - 1
    return exact, exact.abs()*relative


def stored_weight(q, ref, name, rows):
    """The INT4 weights before their rounding to BF16."""
    codes = q.unpack4(ref.weight(name + '.weight_packed')[rows]).float()
    scale, offset = (ref.weight(f'{name}.{part}')[rows].float().unsqueeze(-1) for part in ('weight_scale', 'weight_offset'))
    return ((codes.reshape(len(codes), -1, 256) + offset) * scale).flatten(1)


def projection(torch, q, ref, name, codes, scale):
    """The exact result, its worst-case bound, the norm of its products and the rounding controls."""
    wide, factor = codes.double(), scale.double()
    codes, scale = codes.float(), scale.float()
    n, k = ref.dense[name + '.weight'][1]
    parts = []
    for first in range(0, n, 1024):
        rows = slice(first, min(n, first+1024))
        single = ref.matrix(name, rows).float().T
        weight, total = single.double(), codes @ single
        parts.append((
            wide @ weight * factor,
            (wide.abs() @ weight.abs() * gamma(k+2) + k*TINY) * factor,
            (wide.square() @ weight.square()).sqrt() * factor,
            ((codes*scale).bfloat16().float() @ single).bfloat16(),
            (total.bfloat16().float() * scale).bfloat16(),
            (codes @ stored_weight(q, ref, name, rows).T * scale).bfloat16()))
    exact, bound, norm, *wrong = (torch.cat(part, 1) for part in zip(*parts))
    return (exact, bound), norm, dict(zip(ROUNDING_CONTROLS, wrong))


def refusal(count, expected):
    """Natural log of the Chernoff bound on count or more events when expected occur on average."""
    if count <= expected:
        return 0.
    return count - expected - (count*math.log(count/expected) if expected else math.inf)


def rounding_limit(torch, exact, norm, k):
    """How many values of a correct projection may differ from the once-rounded exact result.

    Each code times BF16 weight is exact in FP32, so only k-1 additions and the scale product round.
    """
    size = exact.abs()
    reach = U*(LAMBDA*math.sqrt(k-1)*(size + norm) + size) + k*TINY
    near = int((bf16(torch, exact-reach) != bf16(torch, exact+reach)).sum())
    # Distance to the closest rounding midpoint. The spacing halves below a power of two.
    exponent = torch.frexp(size)[1]
    step = power(torch, (exponent-8).clamp_min(-133))
    distance = torch.minimum(((size/step) % 1 - .5).abs()*step, size - power(torch, (exponent-1).clamp_min(-1022)) + step/4)
    distance = (distance - U*size - k*TINY).clamp_min(0)
    variance = U*U*((k-1)*size.square() + k*norm.square()/4)
    expected = float((variance/distance.square()).nan_to_num(1., 1.).clamp_max(1).sum())
    while refusal(near+1, expected) > math.log(REFUSAL):
        near += 1
    return near, expected


def rope_limit(torch, x, rows, theta):
    """x is [rows, heads, width]. The angle error grows with the position."""
    a, b = x.double().chunk(2, -1)
    half = a.shape[-1]
    lane = torch.arange(half, dtype=torch.float64, device=x.device)
    angle = (rows.double()[:, None] * theta ** (-lane/half))[:, None]
    # Power, reciprocal and position product, then the sine or cosine itself.
    turn = angle * ((1+POW)*(1+U)**2/(1-POW) - 1) + MATH
    cos, sin = angle.cos(), angle.sin()
    exact = torch.cat((a*cos - b*sin, b*cos + a*sin), -1)
    size = torch.cat(((a*cos).abs() + (b*sin).abs(), (b*cos).abs() + (a*sin).abs()), -1)
    moved = ((a.abs() + b.abs()) * turn).repeat(1, 1, 2)
    return exact, moved + gamma(2)*(size + moved)


def attention_limit(torch, q, k, v, start, window, tiled):
    """Softmax attention of consecutive query rows at start over every legal earlier key."""
    rows, heads, dim = q.shape
    first = max(0, start+1-window) if window else 0
    kv, stop = k.shape[1], start+rows
    q = q.double().reshape(rows, kv, heads//kv, dim).transpose(0, 1).reshape(kv, -1, dim)
    k, v = (t[first:stop].double().transpose(0, 1) for t in (k, v))
    delta = torch.arange(start, stop, device=q.device)[:, None] - torch.arange(first, stop, device=q.device)
    blocked = (delta < 0) | (delta >= window if window else False)
    blocked = blocked[:, None].expand(-1, heads//kv, -1).reshape(1, -1, stop-first)
    scores = (q @ k.transpose(1, 2) * dim**-.5).masked_fill(blocked, -math.inf)
    error = q.abs() @ k.abs().transpose(1, 2) * dim**-.5 * gamma(dim+3)
    error = error.masked_fill(blocked, 0).amax(-1, keepdim=True)
    below = scores.amax(-1, keepdim=True) - scores
    weights = (-below).exp()
    keys = stop-first
    # A tiled sum rescales the older mass and values once per later tile.
    steps = math.ceil(keys/KV_TILE) if tiled else 0
    each = torch.expm1(error + U*(below.masked_fill(blocked, 0) + 2*error) + (steps+1)*(MATH + 2*U))
    each = (1+each)*(1+gamma(2*keys+4)) - 1
    mass = weights.sum(-1, keepdim=True)
    exact = weights @ v / mass
    shift = (weights*each).sum(-1, keepdim=True) / mass
    # Terms below the FP32 range may be flushed. The largest weight is one.
    lost = keys*TINY*v.abs().amax(1, keepdim=True)
    bound = ((weights*each) @ v.abs() / mass + exact.abs()*shift + lost) / (1-shift)

    def order(t):
        return t.reshape(kv, rows, heads//kv, dim).transpose(0, 1).reshape(rows, heads*dim)
    return order(exact), order(bound)


def gated_limit(torch, x, other, silu):
    """Sigmoid or SiLU in FP32, one BF16 rounding, then the exact product of two BF16 values."""
    x, other = x.double(), other.double()
    value = x.sigmoid() * (x if silu else 1)
    bound = value.abs()*(MATH + gamma(3))
    # Below here the sigmoid leaves the normal FP32 range and may be flushed to zero.
    bound = torch.where(x < math.log(TINY), value.abs(), bound)
    low, high = bf16(torch, value-bound), bf16(torch, value+bound)
    return other*(low+high)/2, other.abs()*(high-low)/2


def sum_limit(a, b):
    exact = a.double() + b.double()
    return exact, exact.abs()*U


def unpack(q, x):
    """The K and V that attention reads: [tokens, heads, 128] each, from the stored bytes."""
    codes = q.unpack4(x['kv_codes']).reshape(-1, 32)
    meta = x['kv_meta'].reshape(-1, 2).float()
    joined = ((codes.float() + meta[:, 1:]) * meta[:, :1]).bfloat16().reshape(-1, 2, 256)
    return joined[..., :128], joined[..., 128:]


def limits(q, ref, x, layer, start, key, value):
    """The exact value and error bound of every other floating-point step, on the captured inputs."""
    torch, cfg = q.torch, ref.text
    prefix = f'model.language_model.layers.{layer}.'
    rows = torch.arange(start, start+len(x['input']), device=x['input'].device)

    def heads(t):
        return t.reshape(len(rows), -1, cfg['head_dim'])

    result = {}
    for before, after, name in components.RMS:
        eps = cfg['post_norm_eps' if after.startswith('post_') else 'rms_norm_eps']
        weight = ref.weight(prefix + name + '.weight') if name else None
        result[after] = rms_limit(torch, x[before] if name else heads(x[before]), eps, weight)
    # The query scale has its own BF16 rounding and is not captured. Its FP32 product has two roundings.
    scaled = x['q_norm'].double() * cfg['qk_scale_factor']
    theta = cfg['layer_rope_theta'][layer]
    if theta:
        low, high = (bf16(torch, scaled*(1+sign*gamma(2))) for sign in (-1, 1))
        exact, bound = rope_limit(torch, heads((low+high)/2), rows, theta)
        # Zero unless a query sits on a BF16 rounding boundary.
        spread = heads((high-low).abs()/2)
        a, b = spread.chunk(2, -1)
        result['q_rope'] = exact, bound + (a+b).repeat(1, 1, 2)
        result['k_rope'] = rope_limit(torch, heads(x['k_norm']), rows, theta)
    else:
        result['q_rope'] = scaled, scaled.abs()*gamma(2)
        result['k_rope'] = x['k_norm'].double(), torch.zeros_like(x['k_norm'], dtype=torch.float64)
    window = cfg['sliding_window'] if theta else None
    result['attention'] = attention_limit(torch, heads(x['q_rope']), key, value, start, window, 'kv_codes' in x)
    result['o_in'] = gated_limit(torch, x['gate'], x['attention'], False)
    result['down_in'] = gated_limit(torch, x['mlp_gate'], x['up'], True)
    result['residual'] = sum_limit(x['input'], x['post_attn'])
    result['tap'] = sum_limit(x['residual'], x['post_ff'])
    return result


def sealed_attention(q, ref, x, layer, start, key, value):
    """The sealed reference attention for the captured query rows only."""
    torch, cfg = q.torch, ref.text
    window = cfg['sliding_window'] if cfg['layer_types'][layer] == 'sliding_attention' else None
    query = x['q_rope'].reshape(len(x['q_rope']), -1, cfg['head_dim'])
    stop = start+len(query)
    first = max(0, start+1-window) if window else 0
    full = torch.zeros((stop-first, *query.shape[1:]), dtype=query.dtype, device=query.device)
    full[start-first:] = query
    positions = torch.arange(first, stop, device=query.device)
    return q.causal_attention(full, key[first:stop], value[first:stop], positions, window)[start-first:]


def rounded_rope(q, ref, x, layer, start):
    """The sealed rotation with inverse frequencies rounded to BF16, as in glimmer_variants_model.py."""
    torch, cfg = q.torch, ref.text
    query, key = (x[name].reshape(len(x[name]), -1, cfg['head_dim']) for name in ('q_norm', 'k_norm'))
    one = torch.ones(1, device=query.device)
    inverse = q.frequencies(one, cfg['head_dim'], cfg['layer_rope_theta'][layer])[0].bfloat16()
    angles = torch.outer(torch.arange(start, start+len(query), device=query.device).float(), inverse.float())
    return dict(q_rope=q.neox(query*cfg['qk_scale_factor'], angles), k_rope=q.neox(key, angles))


def wrong_activations(torch, x):
    """The quantizer with truncated codes, and with 128 in place of 127."""
    x = x.float()
    peak = x.abs().amax(-1, keepdim=True)
    scale = (peak/127).clamp_min(2.**-24).half()
    other = (peak/128).clamp_min(2.**-24).half()
    return {'codes-truncated': ((x/scale.float()).clamp(-127, 127).trunc(), scale),
            'scale-128': ((x/other.float()).round().clamp(-127, 127), other)}


def tally(bad):
    return [int(bad.sum()), bad.numel()]


def check_embedding(q, ref, x, tokens):
    """x holds the first decoder input of consecutive text tokens."""
    torch, eps = q.torch, ref.text['rms_norm_eps']
    embedded = ref.embedding(tokens)
    limit = rms_limit(torch, embedded, eps)
    wrong = q.rms(ref.embedding((tokens+1) % VOCABULARY), eps)
    return dict(native=dict(input=tally(refused(torch, x, limit))),
                reference=dict(input=tally(refused(torch, q.rms(embedded, eps), limit))),
                controls={'next-token.input': tally(refused(torch, finite(wrong), limit))})


def logit_limit(torch, head, multiplier, cap):
    """FP32 logits of BF16 head outputs. No BF16 rounding follows.

    The argument has four roundings: both constants and both products. For a relative error e,
    tanh(z(1+e)) is within |e| of tanh(z), because tanh is concave above zero.
    """
    exact = cap * (head.double()*multiplier/cap).tanh()
    return exact, exact.abs()*((1+gamma(4))*(1+MATH)*(1+U) - 1) + TINY


def outside(actual, limit):
    return ~((actual.double() - limit[0]).abs() <= limit[1])


def check_head(q, ref, x):
    """Final norm, output head, multiplier and cap of the predictor rows.

    The head output is not captured. It is the BF16 value whose logit is closest, and that logit must match.
    """
    torch, cfg = q.torch, ref.text
    eps, multiplier, cap = cfg['rms_norm_eps'], cfg['output_multiplier'], cfg['final_logit_softcapping']
    weight = ref.weight('model.language_model.norm.weight')

    def logits(head, factor):
        return cap * (head.float()*factor/cap).tanh()

    def recover(value):
        return bf16(torch, (value.double()/cap).atanh() * cap/multiplier)

    norm = rms_limit(torch, x['tap'], eps, weight, 0)
    bound, size, wrong = projection(torch, q, ref, 'lm_head', x['codes'], x['scale'])
    head, sealed = recover(x['logits']), ref.linear(x['norm'], 'lm_head')
    codes, scale = q.per_token_int8(x['norm'])
    normed = q.rms(x['tap'], eps, weight)
    limit = logit_limit(torch, head, multiplier, cap)
    rounded = bf16(torch, bound[0])
    permitted, expected = rounding_limit(torch, bound[0], size, x['codes'].shape[-1])
    # A multiplier rounded to BF16, and a norm that is one BF16 step per unit too large.
    other = finite(logits(sealed, float(torch.tensor(multiplier).bfloat16())))
    controls = {'norm-scaled.norm': tally(refused(torch, finite((normed.float()*(1+2**-7)).bfloat16()), norm)),
                'multiplier-bf16.logits': tally(outside(other, logit_limit(torch, recover(other), multiplier, cap)))}
    for control, (bad, factor) in wrong_activations(torch, x['norm']).items():
        controls[f'{control}.head'] = tally(differs(torch, finite(bad), codes) | differs(torch, finite(factor), scale))
    return dict(
        native={'norm': tally(refused(torch, x['norm'], norm)), 'head': tally(refused(torch, head, bound)),
                'logits': tally(outside(x['logits'], limit)), 'head.codes': tally(differs(torch, x['codes'], codes)),
                'head.scale': tally(differs(torch, x['scale'], scale))},
        reference={'norm': tally(refused(torch, normed, norm)), 'head': tally(refused(torch, sealed, bound)),
                   'logits': tally(outside(logits(sealed, multiplier), logit_limit(torch, sealed, multiplier, cap)))},
        controls=controls,
        rounding={'head': dict(values=rounded.numel(), permitted=permitted, expected=expected,
                               native=tally(differs(torch, head, rounded))[0], reference=tally(differs(torch, sealed, rounded))[0],
                               controls={name: tally(differs(torch, finite(value), rounded))[0] for name, value in wrong.items()})})


def check_span(q, ref, x, layer, start, history):
    """x holds the captured span rows; history holds every K and V row up to its end."""
    torch = q.torch
    for step in WIDTHS:
        captured = x[step].double()
        if bool((captured.isfinite() & (bf16(torch, captured) != captured)).any()):
            raise ValueError('FP64 to BF16 rounding is not exact on this device: ' + step)
    packed = 'kv_codes' in x
    key, value = unpack(q, x) if packed else history
    bounds, projections = limits(q, ref, x, layer, start, key, value), {}
    for name, (module, _) in components.PROJECTIONS.items():
        bounds[name], *projections[name] = projection(
            torch, q, ref, f'model.language_model.layers.{layer}.{module}', x[name + '.codes'], x[name + '.scale'])
    rows = list(range(start, start+len(x['input'])))
    # Every floating-point step of the unmodified sealed equations must also pass.
    sealed = components.replay(q, ref, x, dict(position_ids=rows), layer, w4a8=False)
    sealed['attention'] = sealed_attention(q, ref, x, layer, start, key, value)
    if set(bounds) != set(sealed) or set(bounds) != set(WIDTHS) - {'input'}:
        raise ValueError('W4A8 step check does not cover every captured step')
    native = {step: tally(refused(torch, x[step], limit)) for step, limit in bounds.items()}
    reference = {step: tally(refused(torch, sealed[step], limit)) for step, limit in bounds.items()}
    controls = {}
    for name, before in INPUT.items():
        codes, scale = q.per_token_int8(x[before])
        for part, target in (('codes', codes), ('scale', scale)):
            native[f'{name}.{part}'] = tally(differs(torch, x[f'{name}.{part}'], target))
        for control, (wrong, other) in wrong_activations(torch, x[before]).items():
            controls[f'{control}.{name}'] = tally(differs(torch, finite(wrong), codes) | differs(torch, finite(other), scale))
    if ref.text['layer_rope_theta'][layer]:
        for step, wrong in rounded_rope(q, ref, x, layer, start).items():
            controls[f'rope-bf16.{step}'] = tally(refused(torch, finite(wrong), bounds[step]))
    if packed:
        wrong = sealed_attention(q, ref, x, layer, start, *history)
        controls['kv-unquantized.attention'] = tally(refused(torch, finite(wrong), bounds['attention']))
    rounding = {}
    for name, (norm, wrong) in projections.items():
        exact = bounds[name][0]
        rounded = bf16(torch, exact)
        permitted, expected = rounding_limit(torch, exact, norm, WIDTHS[INPUT[name]])
        # Values that differ from the once-rounded exact result.
        rounding[name] = dict(values=exact.numel(), permitted=permitted, expected=expected,
                              native=tally(differs(torch, x[name], rounded))[0],
                              reference=tally(differs(torch, sealed[name], rounded))[0],
                              controls={control: tally(differs(torch, finite(value), rounded))[0] for control, value in wrong.items()})
    return dict(native=native, reference=reference, controls=controls, rounding=rounding)


def check_pack(q, x, key, value):
    """Q4 codes, scales and offsets of every global K and V row."""
    torch = q.torch
    joined = torch.cat((key, value), -1)
    rows = joined.float().reshape(-1, 32)
    low, high = rows.amin(-1, keepdim=True), rows.amax(-1, keepdim=True)
    span = torch.where(high > low, high-low, high.abs())
    # The sealed equation with a tensor divisor. PyTorch CUDA turns division by a Python
    # number into multiplication by its rounded reciprocal, which can move an FP16 scale.
    # The native cache divides.
    scale = (span / torch.tensor(15., device=span.device)).clamp_min(2.**-24).half()
    offset = (low / scale.float()).half()
    codes = torch.round(rows / scale.float() - offset.float()).clamp(0, 15)
    meta = x['kv_meta'].reshape(-1, 2)
    return dict(kv_codes=tally(differs(torch, q.unpack4(x['kv_codes']).reshape(-1, 32), codes)),
                kv_scale=tally(differs(torch, meta[:, :1], scale)), kv_offset=tally(differs(torch, meta[:, 1:], offset)))


def load(q, folder, name, layer, q4):
    torch = q.torch

    def read(key, dtype, width):
        data = bytearray((folder / f'{name}.{layer}.{key}').read_bytes())
        return torch.frombuffer(data, dtype=dtype).reshape(-1, width).to(q.DEVICE)

    x = {key: read(key, torch.bfloat16, width) for key, width in WIDTHS.items()}
    for key, before in INPUT.items():
        x[key + '.codes'] = read(key + '.codes', torch.bfloat16, WIDTHS[before])
        x[key + '.scale'] = read(key + '.scale', torch.float16, 1)
    if q4 and layer_global(layer):
        x.update(kv_codes=read('kv_codes', torch.uint8, 256), kv_meta=read('kv_meta', torch.float16, 32))
    return x


def check_ends(q, ref, folder, case):
    """The decoder's first input from the token IDs, and the logits from its last output."""
    torch, name = q.torch, case['name']
    tokens, media = torch.tensor(case['input_ids'] + case['forced_ids'], device=q.DEVICE), set(media_rows(case))

    def read(path, dtype, width):
        return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).reshape(-1, width).to(q.DEVICE)

    first, embedding, saved = read(folder / f'{name}.0.input', torch.bfloat16, WIDTHS['input']), {}, 0
    for start, stop in SPANS[name]:
        rows = [row for row in range(start, stop) if row not in media]
        embedding[f'{start}-{stop}'] = check_embedding(q, ref, first[[saved+row-start for row in rows]], tokens[rows])
        saved += stop-start
    x = {key: read(folder / f'{name}.head.{key}', torch.float16 if key == 'scale' else torch.bfloat16, width)
         for key, width in HEAD.items()}
    x['tap'] = read(folder / f'{name}.{LAYERS[-1]}.tap', torch.bfloat16, WIDTHS['tap'])[-predictors(case):]
    x['logits'] = read(folder.parent / f'{name}.logits.native.f32le', torch.float32, VOCABULARY)
    return dict(embedding=dict(spans=embedding), head=dict(spans=dict(predictors=check_head(q, ref, x))))


def check_layer(q, ref, x, layer, spans):
    """One case and layer. K, V and their packed bytes hold every row, other steps only the spans."""
    history = tuple(x[key].reshape(len(x[key]), -1, 128) for key in HISTORY)
    result, saved = dict(spans={}), 0
    for start, stop in spans:
        part = {key: value[start:stop] if key in HISTORY else value if key in PACK
                else value[saved:saved+stop-start] for key, value in x.items()}
        result['spans'][f'{start}-{stop}'] = check_span(q, ref, part, layer, start, history)
        saved += stop-start
    if 'kv_codes' in x:
        result['pack'] = check_pack(q, x, *history)
    return result


def expected_counts(q4):
    """Every step and control that must have run, with its number of values."""
    result = {}
    for name, case in frozen().items():
        width, media, rows = WIDTHS['input'], media_rows(case), predictors(case)
        text = {f'{start}-{stop}': width*(stop-start - sum(start <= row < stop for row in media)) for start, stop in SPANS[name]}
        logits = rows*VOCABULARY
        result[name] = dict(
            embedding=dict(spans={span: dict(native=dict(input=n), reference=dict(input=n), controls={'next-token.input': n})
                                  for span, n in text.items()}),
            head=dict(spans=dict(predictors=dict(
                native={'norm': rows*width, 'head': logits, 'logits': logits, 'head.codes': rows*width, 'head.scale': rows},
                reference={'norm': rows*width, 'head': logits, 'logits': logits},
                controls={'norm-scaled.norm': rows*width, 'multiplier-bf16.logits': logits,
                          'codes-truncated.head': rows*width, 'scale-128.head': rows*width},
                rounding=dict(head=logits)))))
        for layer in layers(name):
            packed, spans, blocks = q4 and layer_global(layer), spans_of(name, layer), {}
            for start, stop in spans:
                n = stop-start
                steps = {key: n*width for key, width in WIDTHS.items() if key != 'input'}
                exact = {f'{key}.{part}': n*(WIDTHS[before] if part == 'codes' else 1)
                         for key, before in INPUT.items() for part in ('codes', 'scale')}
                controls = {f'{control}.{key}': n*WIDTHS[before] for key, before in INPUT.items()
                            for control in ('codes-truncated', 'scale-128')}
                if not layer_global(layer):
                    controls.update({f'rope-bf16.{key}': steps[key] for key in ('q_rope', 'k_rope')})
                if packed:
                    controls['kv-unquantized.attention'] = steps['attention']
                blocks[f'{start}-{stop}'] = dict(native=steps | exact, reference=steps, controls=controls,
                                                 rounding={key: steps[key] for key in INPUT})
            result[name][str(layer)] = dict(spans=blocks)
            if packed:
                total = len(case['position_ids'])
                result[name][str(layer)]['pack'] = dict(kv_codes=total*512, kv_scale=total*16, kv_offset=total*16)
    return result


def failures(cases, q4):
    """Every refused native or reference step and every control that was not refused."""
    found = []

    def table(label, rows, counts, control=False):
        if set(rows) != set(counts):
            raise ValueError('W4A8 step report is incomplete: ' + label)
        for step, row in rows.items():
            if (not isinstance(row, list) or [type(value) for value in row] != [int, int] or row[1] != counts[step]
                    or not 0 <= row[0] <= row[1]):
                raise ValueError(f'W4A8 step report has a wrong count: {label} {step}')
            if (row[0] == 0) if control else (row[0] != 0):
                found.append(f'{label} {step}: {row[0]} of {row[1]} values refused')

    def rounding(label, rows, counts):
        if set(rows) != set(counts):
            raise ValueError('W4A8 step report is incomplete: ' + label)
        for step, row in rows.items():
            numbers = [row.get(key) for key in ('native', 'reference', 'permitted')]
            if (set(row) != {'values', 'permitted', 'expected', 'native', 'reference', 'controls'}
                    or row['values'] != counts[step] or set(row['controls']) != set(ROUNDING_CONTROLS)
                    or any(type(value) is not int or not 0 <= value <= counts[step] for value in (*numbers, *row['controls'].values()))
                    or not isinstance(row['expected'], (int, float)) or not 0 <= row['expected'] < row['permitted']+1
                    or refusal(row['permitted']+1, row['expected']) > math.log(REFUSAL)):
                raise ValueError(f'W4A8 step report has a wrong count: {label} {step}')
            for name, count in dict(native=row['native'], reference=row['reference'], **row['controls']).items():
                if (count <= row['permitted']) if name in ROUNDING_CONTROLS else (count > row['permitted']):
                    found.append(f"{label} {name} {step}: {count} of {row['values']} values differ, {row['permitted']} permitted")

    expected = expected_counts(q4)
    if set(cases) != set(expected):
        raise ValueError('W4A8 step report lacks a case')
    for name, blocks in expected.items():
        if set(cases[name]) != set(blocks):
            raise ValueError('W4A8 step report lacks a layer')
        for layer, counts in blocks.items():
            actual = cases[name][layer]
            if set(actual) != set(counts) or set(actual['spans']) != set(counts['spans']):
                raise ValueError('W4A8 step report lacks a span')
            for span, groups in counts['spans'].items():
                if set(actual['spans'][span]) != set(groups):
                    raise ValueError('W4A8 step report lacks a group')
                for group, steps in groups.items():
                    if group == 'rounding':
                        rounding(f'rounding {name} layer {layer} rows {span}', actual['spans'][span][group], steps)
                        continue
                    table(f'{group} {name} layer {layer} rows {span}', actual['spans'][span][group], steps, group == 'controls')
            if 'pack' in counts:
                table(f'native {name} layer {layer} pack', actual['pack'], counts['pack'])
    return found


def sample_sizes():
    return {key: 2*(1 if key.endswith('.scale') else WIDTHS[INPUT[key[:-6]] if key.endswith('.codes') else key]) for key in SAMPLES}


def evidence(folder, q4):
    """The digest of every captured file and the raw last row of the long case."""
    files = {}
    for name in sizes(q4):
        with (folder / name).open('rb') as stream:
            files[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    samples = {}
    for layer in LAYERS:
        for key, size in sample_sizes().items():
            data = (folder / f'long.{layer}.{key}').read_bytes()[-size:]
            samples[f'long.{layer}.{key}'] = base64.b64encode(data).decode('ascii')
    return dict(files=files, samples=samples)


def verify_report(plan, report, plan_sha):
    components.validate_request(plan['request'])
    fields = dict(schema=SCHEMA, accepted=True, plan_sha256=plan_sha, torch='2.11.0+cu130',
                  device_uuid=plan['policy']['cudaDeviceUuid'], mode=plan['request']['mode'])
    memory = ('peak_allocated_bytes', 'peak_reserved_bytes')
    q4 = plan['request']['mode'].endswith('-q4kv')
    if (set(report) != {*fields, *memory, 'cases', 'failures', 'files', 'rows', 'samples'} or report['accepted'] is not True
            or any(report[key] != value for key, value in fields.items())
            or any(type(report[key]) is not int for key in memory)
            or not 0 < report[memory[0]] <= report[memory[1]] <= plan['policy']['childGpuCapBytes']):
        raise ValueError('wrong W4A8 step report identity')
    samples = {f'long.{layer}.{key}': size for layer in LAYERS for key, size in sample_sizes().items()}
    if (set(report['files']) != set(sizes(q4)) or set(report['rows']) != set(row_names())
            or any(not re.fullmatch('[0-9a-f]{64}', value) for value in (*report['files'].values(), *report['rows'].values()))
            or {name: len(base64.b64decode(value, validate=True)) for name, value in report['samples'].items()} != samples
            or report['failures'] != dict(count=0, first=[])):
        raise ValueError('wrong W4A8 step report evidence')
    found = failures(report['cases'], q4)
    if found:
        raise ValueError('W4A8 step check failed: ' + found[0])


def main(plan, plan_sha, q, uuid, checkpoint, scratch, report_path):
    torch, mode = q.torch, plan['request']['mode']
    rows = verify_binding(plan, plan_sha, scratch)
    cfg, weights, scalars, _, _ = checkpoint
    text = cfg['text_config']
    if any((text['layer_types'][i] == 'full_attention') != layer_global(i)
           or bool(text['layer_rope_theta'][i]) == layer_global(i) for i in range(DECODER_LAYERS)):
        raise ValueError('W4A8 step layers have another attention kind')
    ref = q.QuantReference(cfg, weights, torch.bfloat16, 'int4', mode, scalars)
    q4, cases = mode.endswith('-q4kv'), {}
    with torch.inference_mode():
        for name, case in frozen().items():
            cases[name] = check_ends(q, ref, scratch / 'steps', case) | {
                str(layer): check_layer(q, ref, load(q, scratch / 'steps', name, layer, q4), layer, spans_of(name, layer))
                for layer in layers(name)}
    found = failures(cases, q4)
    report = canonical(dict(
        schema=SCHEMA, accepted=not found, plan_sha256=plan_sha, device_uuid=uuid, mode=mode, torch=str(torch.__version__),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        failures=dict(count=len(found), first=found[:100]), cases=cases, rows=rows, **evidence(scratch / 'steps', q4)))
    if found:
        # A failed run keeps this log as an artifact, but no comparison file.
        sys.stdout.write(report.decode('ascii'))
        sys.stdout.flush()
        raise ValueError(f'W4A8 step check failed {len(found)} times: ' + found[0])
    report_path.write_bytes(report)
