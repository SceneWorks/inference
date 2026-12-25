"""Check captured NVFP4 decoder steps with LoRA against FP64 on the same operands (SW-7687).

The method is crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.md; section numbers refer to it. The capture may come
from native code or from the reference. `q` is scripts.ci.glimmer_quant_reference_model.
"""
from __future__ import annotations

import hashlib
import math

from scripts.ci import glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_w4a8_steps as steps
from scripts.ci.glimmer_w4a8_steps import MATH, TINY, U, bf16, differs, gamma, power, refused, tally

LAMBDA = 9  # Azuma's bound: at most 2*exp(-40.5) for one value.
WEIGHT_TILE = 1024  # Output rows of one decoded weight tile.
SUM_TILE = 256  # Inputs of one BF16 partial sum.
KEY_TILE = 64  # Keys of one BF16 partial sum.
QUERY_TILE = 8
# Section 3: products one tensor-core instruction adds, and parallel running sums. The first pair is
# nvfp4_gemv.cu, the second the widest FP4 instruction and the longest chain for cuBLASLt.
W4A16, W4A4 = (16, 8), (64, 1)


# Section 3: products


def lean_limit(size, norm, k, chains):
    """Root mean square, over column orders, of the one-sided error when each partial sum loses 2u of itself.

    It is no maximum: a single order can exceed it. The count needs only the root mean square, by Chebyshev's bound.
    `size` is the magnitude of the exact sum. Partial sum m of a chain holds the share m/steps of all products, where
    `steps` counts the instructions of all chains.
    """
    products, lanes = chains
    length = math.ceil(k/(products*lanes))
    steps_ = length*lanes
    shares = [m/steps_ for m in range(1, length+1)]
    drift, spread = (sum(values)/length for values in ([s*s for s in shares], [s*(1-s) for s in shares]))
    return 2*U*steps_*(drift*size.square() + spread*k/(k-1)*norm.square()).sqrt()


def activation(q, ref, x, key):
    """The exact FP32 operand that the base product multiplies, and the exact factor after the sum."""
    if key not in tables.PACKED:
        return x[tables.INPUT[key]].float(), None
    decoded = q.e2m1(q.unpack4(x[key+'.codes'])).reshape(len(x[key+'.codes']), -1, 16)
    return (decoded * q.e4m3(x[key+'.scales']).unsqueeze(-1)).flatten(1), None


def chains_of(key):
    return W4A4 if key in tables.PACKED else W4A16


def factor(ref, name, packed):
    value = ref.scalars[name + '.weight_scale_2']
    return value * ref.scalars[name + '.input_scale'] if packed else value


def product(wide, weight, scale):
    """The exact product of FP64 operands and the norm of its terms, both with the factor."""
    return wide @ weight * scale, (wide.square() @ weight.square()).sqrt() * scale


def product_facts(torch, ref, name, operand, chains, scale):
    """The permitted count of one product and its factor. Both depend on its operands alone."""
    n, k = ref.dense[name + '.weight'][1]
    wide = operand.double()
    parts = [product(wide, ref.matrix(name, slice(first, min(n, first+WEIGHT_TILE))).double().T, scale) for first in range(0, n, WEIGHT_TILE)]
    exact, norm = (torch.cat(part, 1) for part in zip(*parts))
    return dict(permitted=rounding_limit(torch, exact, norm, k, chains)[0], factor=float(scale))


def projection(torch, ref, name, operand, scale):
    """The exact result, its worst-case bound, the norm of its products, and the broken versions."""
    n, k = ref.dense[name + '.weight'][1]
    wide, parts = operand.double(), []
    tiles = operand.reshape(len(operand), -1, SUM_TILE).transpose(0, 1) if k % SUM_TILE == 0 else operand[None]
    for first in range(0, n, WEIGHT_TILE):
        single = ref.matrix(name, slice(first, min(n, first+WEIGHT_TILE)))
        weight, total = single.double().T, operand @ single.T
        split = single.reshape(len(single), -1, tiles.shape[-1]).permute(1, 2, 0)
        partial = torch.zeros_like(total)
        for step in tiles @ split:
            partial = (partial + step).bfloat16().float()
        value, size = product(wide, weight, scale)
        parts.append((value,
                      (wide.abs() @ weight.abs() * gamma(2*(k+4)) + k*TINY) * scale + TINY,
                      size,
                      (total.bfloat16().float() * scale).bfloat16(),
                      (partial * scale).bfloat16(),
                      total.bfloat16()))
    exact, bound, norm, rounded, partial, missing = (torch.cat(part, 1) for part in zip(*parts))
    return (exact, bound), norm, {'sum-bf16': rounded, 'partial-bf16': partial}, missing


def rounding_limit(torch, exact, norm, k, chains):
    """The W4A8 count with errors that may lean, and three roundings of the factor and its product instead of one."""
    size = exact.abs()
    lean = lean_limit(size, norm, k, chains)
    reach = U*(steps.LAMBDA*math.sqrt(k-1)*(size + norm) + 6*size) + k*TINY + lean
    near = int((bf16(torch, exact-reach) != bf16(torch, exact+reach)).sum())
    exponent = torch.frexp(size)[1]
    step = power(torch, (exponent-8).clamp_min(-133))
    distance = torch.minimum(((size/step) % 1 - .5).abs()*step, size - power(torch, (exponent-1).clamp_min(-1022)) + step/4)
    distance = (distance - 6*U*size - k*TINY).clamp_min(0)
    variance = (U*((k-1)*size.square() + k*norm.square()/4).sqrt() + lean).square()
    expected = float((variance/distance.square()).nan_to_num(1., 1.).clamp_max(1).sum())
    # At the full number of values nothing can exceed the count.
    while near < exact.numel() and steps.refusal(near+1, expected) > math.log(steps.REFUSAL):
        near += 1
    return near, expected


def rounding(torch, limit, norm, k, chains, scale, native, sealed, wrong):
    exact = limit[0]
    target = bf16(torch, exact)
    permitted, expected = rounding_limit(torch, exact, norm, k, chains)

    def count(value):
        return tally(differs(torch, value, target))[0]
    return dict(permitted=permitted, expected=expected, factor=float(scale), native=count(native), reference=count(sealed),
                controls={name: count(value) for name, value in wrong.items()})


def broken_packs(torch, q, x, scale):
    """W4A4 codes and block scales with one defect each."""
    codes, scales = q.nvfp4_input(x, scale)
    rows = x.float().reshape(-1, 16)
    local = q.e4m3(scales) * scale
    size = torch.where(local != 0, rows.abs()/local, 0.)
    cut = torch.zeros_like(codes)
    for code, level in enumerate((.5, 1., 1.5, 2., 3., 4., 6.), 1):
        cut = torch.where(size >= level, torch.full_like(cut, code), cut)
    other_codes, other_scales = q.nvfp4_input(x, 2*scale)
    return codes, scales, {
        'codes-truncated': [(cut, codes & 7)], 'scale-of-next-block': [(scales.roll(1, 0), scales)],
        'input-scale-doubled': [(other_codes, codes), (other_scales, scales)]}


# Section 4: the adapter


def h_limit(torch, x, a):
    """A sum of 2K roundings under the column-order assumption of section 3."""
    k, wide, factor_ = a.shape[1], x.double(), a.double().T
    exact, norm = wide @ factor_, (wide.square() @ factor_.square()).sqrt()
    return exact, LAMBDA*U*math.sqrt(2*k)*(exact.abs() + norm) + k*TINY


def rounded_a(torch, a):
    """A as each of the two versions that round only A has it."""
    return {'a-bf16': a.bfloat16().float(), 'a-tf32': reduced(torch, a)}


def moved(torch, x, a, name):
    """[values of h that the rounded A moves by more than its own bound plus the bound of the right A, all, largest share].

    The FP64 products decide. FP32 arithmetic adds at most one bound, so the broken version leaves the bound at each of these.
    """
    (exact, limit), (other, own) = h_limit(torch, x, a), h_limit(torch, x, rounded_a(torch, a)[name])
    share = (other - exact).abs()/(limit + own)
    return [*tally(share > 1), float(share.max())]


def residual_limit(h, b, scale):
    wide, factor_ = h.double(), b.double().T
    return wide @ factor_ * scale, (wide.abs() @ factor_.abs())*abs(scale)*gamma(b.shape[1]+2) + TINY


def not_fp32(torch, value):
    """Refuses a plane if more than half of its nonzero values are BF16 values. Returns [refused, total]."""
    nonzero = value != 0
    short = nonzero & (value.bfloat16().float() == value)
    count = int(short.sum())
    return [count if 2*count > int(nonzero.sum()) else 0, value.numel()]


def outside(value, limit):
    return ~((value.double() - limit[0]).abs() <= limit[1])


def reduced(torch, value):
    """The nearest value with 11 significant bits, as TF32 keeps."""
    mantissa, exponent = torch.frexp(value)
    return torch.ldexp((mantissa*2**11).round()/2**11, exponent)


def branch(x, a, b, scale):
    h = x.float() @ a.T
    return h, h @ b.T * scale


def judge(torch, x, slot, h, residual):
    """Values refused by the tests on h and the residual. h of another rank is refused as a whole, through the residual only."""
    a, b, scale = slot
    exact = h_limit(torch, x, a)
    if h.shape != exact[0].shape:
        h, own = x.float() @ a.T, 0
    else:
        own = int(outside(h, exact).sum()) + not_fp32(torch, h)[0]
    bad = int(outside(residual, residual_limit(h, b, scale)).sum()) + not_fp32(torch, residual)[0] + own
    return [min(bad, residual.numel()), residual.numel()]


def broken_adapters(torch, q, slots, adapter, layer, key, x, packed):
    """{name: (h, residual)} for every broken adapter that applies to this target."""
    a, b, scale = slots[layer, key]
    rank, alpha = tables.targets(adapter)[layer, key]
    h, residual = branch(x, a, b, scale)
    plain = h @ b.T

    def other(slot, right=None):
        return branch(x, slot[0], slot[1], slot[2] if right is None else right)

    def short(value):
        return value.bfloat16().float()

    makers = {
        'scale-alpha-over-r': lambda: (h, plain * (alpha/rank)),
        'scale-sqrt-r': lambda: (h, plain * math.sqrt(rank)),
        'scale-sqrt-alpha': lambda: (h, plain * math.sqrt(alpha)),
        'left-out': lambda: (torch.zeros_like(h), torch.zeros_like(residual)),
        'twice': lambda: (h, 2*residual),
        'negated': lambda: (h, -residual),
        'h-bf16': lambda: (short(h), short(h) @ b.T * scale),
        'residual-bf16': lambda: (h, short(residual)),
        'swapped-gate-up': lambda: other(slots[layer, 'up' if key == 'mlp_gate' else 'mlp_gate'], scale),
        'transposed-down': lambda: branch(x, slots[layer, 'down'][1].T, slots[layer, 'down'][0].T, scale),
        'packed-input': lambda: branch(packed, a, b, scale),
        'next-layer': lambda: other(slots[(layer+1) % tables.DECODER_LAYERS, key]),
        'b-from-other-layer': lambda: branch(x, a, slots[tables.far(layer), key][1], scale),
        'ranks-reversed': lambda: branch(x, a.flip(0), b, scale),
        'factors-bf16': lambda: branch(x, short(a), short(b), scale),
        'a-bf16': lambda: branch(x, rounded_a(torch, a)['a-bf16'], b, scale),
        'b-bf16': lambda: branch(x, a, short(b), scale),
        'a-tf32': lambda: branch(x, rounded_a(torch, a)['a-tf32'], b, scale)}
    return {name: makers[name]() for name in tables.adapter_controls(adapter, layer, key)}


def check_adapter(torch, q, slots, adapter, layer, key, x, packed, native, reference, controls, movement):
    slot = slots[layer, key]
    source, base = x[tables.INPUT[key]], x[key+'.base']
    h, residual = branch(source, *slot)

    def tests(h, residual, adapted):
        joined = (base.float() + residual).bfloat16()
        return {key+'.h': tally(outside(h, h_limit(torch, source, slot[0]))), key+'.h.fp32': not_fp32(torch, h),
                key+'.residual': tally(outside(residual, residual_limit(h, slot[1], slot[2]))),
                key+'.residual.fp32': not_fp32(torch, residual), key+'.adapted': tally(differs(torch, adapted, joined))}
    native.update(tests(x[key+'.h'], x[key+'.residual'], x[key+'.adapted']))
    native[key+'.route'] = tally(differs(torch, x[key], x[key+'.adapted']))
    reference.update(tests(h, residual, (base.float() + residual).bfloat16()))
    for name, wrong in broken_adapters(torch, q, slots, adapter, layer, key, source, packed).items():
        controls[f'{name}.{key}'] = judge(torch, source, slot, *wrong)
        if name in tables.RARE:
            movement[f'{name}.{key}'] = moved(torch, source, slot[0], name)


# Section 5: attention


def scene(torch, q, k, v, start, window):
    """Queries [kv, rows*heads/kv, 128], the keys and values of all visible rows, and the blocked pairs."""
    rows, heads, dim = q.shape
    first, stop, kv = max(0, start+1-window) if window else 0, start+rows, k.shape[1]
    q = q.reshape(rows, kv, heads//kv, dim).transpose(0, 1).reshape(kv, -1, dim)
    k, v = (t[first:stop].transpose(0, 1) for t in (k, v))
    delta = torch.arange(start, stop, device=q.device)[:, None] - torch.arange(first, stop, device=q.device)
    blocked = (delta < 0) | (delta >= window if window else False)

    def order(t):
        return t.reshape(kv, rows, heads//kv, dim).transpose(0, 1).reshape(rows, heads*dim)
    return q, k, v, blocked[:, None].expand(-1, heads//kv, -1).reshape(1, -1, stop-first), order


def attention_limit(torch, *operands):
    """The exact softmax attention, its bound, and how many queries weigh enough keys, and not too many (section 5)."""
    q, k, v, blocked, order = scene(torch, *operands)
    q, k, v = q.double(), k.double(), v.double()
    keys, dim = k.shape[1], k.shape[2]
    scores = (q @ k.transpose(1, 2) * dim**-.5).masked_fill(blocked, -math.inf)
    error = (q.abs() @ k.abs().transpose(1, 2) * dim**-.5 * gamma(dim+3)).masked_fill(blocked, 0)
    below = scores.amax(-1, keepdim=True) - scores
    weights = (-below).exp()
    weights = weights / weights.sum(-1, keepdim=True)
    each = torch.expm1(error + 2*U*(below.masked_fill(blocked, 0) + 2*error) + 2*(MATH + 2*U) + 4*U)
    moved = weights * each
    exact = weights @ v
    spread = torch.cat([(moved[:, i:i+QUERY_TILE, None] @ (v[:, None] - exact[:, i:i+QUERY_TILE, None]).abs()).squeeze(2)
                        for i in range(0, q.shape[1], QUERY_TILE)], 1)
    total = moved.sum(-1, keepdim=True)
    sums = LAMBDA*math.sqrt(2*keys)*U*(1 + gamma(2*keys))
    bound = (spread + (1+total)*sums*(weights @ v.abs() + exact.abs())) / (1 - total - sums) + 4*U*exact.abs()
    # Terms below the FP32 range may be flushed: a weight, a normalized weight, a product, and their share of the mass.
    bound = bound + 4*keys*TINY*v.abs().amax(1, keepdim=True).clamp_min(1)
    keys = 1/weights.square().sum(-1)
    many = keys >= tables.SPREAD_KEYS
    return (order(exact), order(bound)), dict(spread=tally(many), focus=tally(many & (keys <= tables.FOCUS_KEYS)))


def broken_attention(torch, *operands):
    q, k, v, blocked, order = scene(torch, *operands)
    q, k, v = q.float(), k.float(), v.float()

    def short(t):
        return t.bfloat16().float()
    scores = (q @ k.transpose(1, 2) * k.shape[-1]**-.5).masked_fill(blocked, -math.inf)
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    whole = torch.zeros((*scores.shape[:2], k.shape[-1]), device=q.device)
    tiles, running = whole.clone(), whole.clone()
    mass, small = weights.new_zeros((*scores.shape[:2], 1)), weights.new_zeros((*scores.shape[:2], 1))
    for first in range(0, k.shape[1], KEY_TILE):
        part = weights[..., first:first+KEY_TILE]
        step, add = part @ v[:, first:first+KEY_TILE], part.sum(-1, keepdim=True)
        whole, tiles, running = whole + step, tiles + short(step), short(running + step)
        mass, small = mass + add, short(small + add)
    return {name: order(value.bfloat16()) for name, value in {
        'scores-bf16': short(scores).softmax(-1) @ v, 'weights-bf16': short(weights/mass) @ v, 'tiles-bf16': tiles/mass,
        'running-bf16': running/mass, 'numerator-bf16': short(whole)/mass, 'mass-bf16': whole/small}.items()}


# Places


def check_span(q, ref, slots, adapter, x, layer, start, history):
    """x holds the rows of one place. `ref` is the reference without an adapter."""
    torch, prefix = q.torch, f'model.language_model.layers.{layer}.'
    for key in tables.WIDTHS:
        captured = x[key].double()
        if bool((captured.isfinite() & (bf16(torch, captured) != captured)).any()):
            raise ValueError('FP64 to BF16 rounding is not exact on this device: ' + key)
    rows = list(range(start, start+len(x['input'])))
    window = ref.text['sliding_window'] if ref.text['layer_rope_theta'][layer] else None
    bounds = steps.limits(q, ref, x, layer, start, *history)
    queries = x['q_rope'].reshape(len(rows), -1, 128)
    operands = queries, *history, start, window
    bounds['attention'], spread = attention_limit(torch, *operands)
    sealed = steps.components.replay(q, ref, x, dict(position_ids=rows), layer, w4a8=False)
    sealed['attention'] = steps.sealed_attention(q, ref, x, layer, start, *history)
    if set(bounds) | set(tables.MODULES) != set(sealed):
        raise ValueError('the check does not cover every captured step')
    native = {key: tally(refused(torch, x[key], limit)) for key, limit in bounds.items()}
    reference = {key: tally(refused(torch, sealed[key], limit)) for key, limit in bounds.items()}
    controls = {f'{name}.attention': tally(refused(torch, value, bounds['attention']))
                for name, value in broken_attention(torch, *operands).items()}
    zero = sealed['attention'].clone()
    zero[:, :128] = 0
    controls['one-head.attention'] = tally(refused(torch, zero, bounds['attention']))
    if window:
        for key, wrong in steps.rounded_rope(q, ref, x, layer, start).items():
            controls[f'rope-bf16.{key}'] = tally(refused(torch, wrong, bounds[key]))
    counts, movement, adapted = {}, {}, tables.targets(adapter)
    for key, module in tables.MODULES.items():
        name, packed = prefix + module, None
        scale = factor(ref, name, key in tables.PACKED)
        if key in tables.PACKED:
            incoming = ref.scalars[name + '.input_scale']
            codes, scales, wrong = broken_packs(torch, q, x[tables.INPUT[key]], incoming)
            native[key+'.codes'] = tally(differs(torch, q.unpack4(x[key+'.codes']).reshape(codes.shape), codes))
            native[key+'.scales'] = tally(differs(torch, x[key+'.scales'].reshape(scales.shape), scales))
            stored = torch.tensor([ref.scalars[name + '.weight_scale_2'], incoming], device=q.DEVICE)
            native[key+'.globals'] = tally(differs(torch, x[key+'.globals'].flatten(), stored))
            for control, pairs in wrong.items():
                bad = [tally(differs(torch, value, target)) for value, target in pairs]
                controls[f'{control}.{key}'] = [sum(part) for part in zip(*bad)]
            packed = (q.e2m1(codes) * q.e4m3(scales)).reshape(x[tables.INPUT[key]].shape)
        operand, _ = activation(q, ref, x, key)
        limit, norm, wrong, missing = projection(torch, ref, name, operand, scale)
        base = x[key+'.base'] if (layer, key) in adapted else x[key]
        native[key+'.base'] = tally(refused(torch, base, limit))
        reference[key+'.base'] = tally(refused(torch, sealed[key], limit))
        controls[f'factor-missing.{key}'] = tally(refused(torch, missing, limit))
        if (layer, key) == tables.SKIP:
            controls[f'projection-skip.{key}'] = tally(refused(torch, torch.zeros_like(base), limit))
        if adapter == 'fixture' and (layer, key) == tables.EXTRA:
            extra = branch(x[tables.INPUT[key]], *slots[tables.LAYERS[-1], key])[1]
            wrong['extra-adapter'] = (sealed[key].float() + extra).bfloat16()
        counts[key] = rounding(torch, limit, norm, operand.shape[1], chains_of(key), scale, base, sealed[key], wrong)
        if (layer, key) in adapted:
            check_adapter(torch, q, slots, adapter, layer, key, x, packed, native, reference, controls, movement)
    return dict(native=native, reference=reference, controls=controls, rounding=counts, moved=movement, **spread)


def span_facts(q, ref, slots, adapter, x, layer, start, history):
    """What decides at one place which broken versions must be refused. It reads operands and grades nothing."""
    torch, prefix, adapted = q.torch, f'model.language_model.layers.{layer}.', tables.targets(adapter)
    window = ref.text['sliding_window'] if ref.text['layer_rope_theta'][layer] else None
    _, spread = attention_limit(torch, x['q_rope'].reshape(len(x['input']), -1, 128), *history, start, window)
    return dict(
        spread, rounding={key: product_facts(torch, ref, prefix + module, activation(q, ref, x, key)[0], chains_of(key),
                                             factor(ref, prefix + module, key in tables.PACKED)) for key, module in tables.MODULES.items()},
        moved={f'{name}.{key}': moved(torch, x[tables.INPUT[key]], slots[layer, key][0], name)
               for key in tables.MODULES if (layer, key) in adapted
               for name in tables.adapter_controls(adapter, layer, key) if name in tables.RARE})


def check_head(q, ref, x):
    """Final norm, output head and logits of some predictor rows. The head output is recovered from each logit."""
    torch, cfg = q.torch, ref.text
    eps, multiplier, cap = cfg['rms_norm_eps'], cfg['output_multiplier'], cfg['final_logit_softcapping']
    weight = ref.weight('model.language_model.norm.weight')

    def logits(head, value):
        return cap * (head.float()*value/cap).tanh()

    def recover(value):
        return bf16(torch, (value.double()/cap).atanh() * cap/multiplier)
    norm = steps.rms_limit(torch, x['tap'], eps, weight, 0)
    scale = factor(ref, 'lm_head', False)
    limit, size, wrong, missing = projection(torch, ref, 'lm_head', x['norm'].float(), scale)
    head, sealed, normed = recover(x['logits']), ref.linear(x['norm'], 'lm_head'), q.rms(x['tap'], eps, weight)
    other = logits(sealed, float(torch.tensor(multiplier).bfloat16()))
    return dict(
        native=dict(norm=tally(refused(torch, x['norm'], norm)), head=tally(refused(torch, head, limit)),
                    logits=tally(steps.outside(x['logits'], steps.logit_limit(torch, head, multiplier, cap)))),
        reference=dict(norm=tally(refused(torch, normed, norm)), head=tally(refused(torch, sealed, limit)),
                       logits=tally(steps.outside(logits(sealed, multiplier), steps.logit_limit(torch, sealed, multiplier, cap)))),
        controls={'norm-scaled.norm': tally(refused(torch, (normed.float()*(1+2**-7)).bfloat16(), norm)),
                  'factor-missing.head': tally(refused(torch, missing, limit)),
                  'multiplier-bf16.logits': tally(steps.outside(other, steps.logit_limit(torch, recover(other), multiplier, cap)))},
        rounding=dict(head=rounding(torch, limit, size, x['norm'].shape[-1], W4A16, scale, head, sealed, wrong)))


# Captured files


def reader(q, folder, name):
    torch = q.torch
    # A decoder step is also named 'residual', so only a name with a dot is a plane of a projection.
    kinds = {'codes': torch.uint8, 'scales': torch.uint8, 'globals': torch.float32, 'h': torch.float32,
             'residual': torch.float32, 'logits': torch.float32}

    def read(key, width):
        data = bytearray((folder / f'{name}.{key}').read_bytes())
        return torch.frombuffer(data, dtype=kinds.get(key.split('.')[-1], torch.bfloat16) if '.' in key or key == 'logits' else torch.bfloat16).reshape(-1, width).to(q.DEVICE)
    return read


def load(q, folder, adapter, name, layer):
    read, adapted, x = reader(q, folder, f'{name}.{layer}'), tables.targets(adapter), {}
    for key, width in tables.WIDTHS.items():
        x[key] = read(key, width)
    for key in tables.MODULES:
        outputs, inputs = tables.shape_of(key)
        if key in tables.PACKED:
            x.update({key+'.codes': read(key+'.codes', inputs//2), key+'.scales': read(key+'.scales', inputs//16),
                      key+'.globals': read(key+'.globals', 2)})
        if (layer, key) in adapted:
            x.update({f'{key}.{part}': read(f'{key}.{part}', outputs) for part in ('base', 'residual', 'adapted')})
            x[key+'.h'] = read(key+'.h', adapted[layer, key][0])
    return x


def verify_files(folder, adapter):
    """The capture holds exactly the registered files. Returns their digests."""
    sizes = tables.sizes(adapter)
    if {path.name for path in folder.iterdir()} != set(sizes):
        tables.fail('incomplete or unexpected capture')
    result = {}
    for name, size in sizes.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            tables.fail('linked or wrong-sized capture: ' + name)
        with path.open('rb') as stream:
            result[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def verify_finite(q, folder, adapter):
    """An infinite or missing operand would make a bound meaningless."""
    for name in tables.sizes(adapter):
        case, place, *step = name.split('.')
        stem, key = (f'{case}.{place}', '.'.join(step)) if step else (case, place)
        if not bool(reader(q, folder, stem)(key, 1).isfinite().all()):
            tables.fail('nonfinite capture: ' + name)


def verify_chain(folder, adapter):
    """Each layer reads the output of the layer before, and media rows are the vision tower output."""
    for name, case in tables.frozen(adapter).items():
        rows = sum(b-a for a, b in tables.EVERY_LAYER.get(name, ()))

        def last(layer, key):
            return (folder / f'{name}.{layer}.{key}').read_bytes()[-rows*2*tables.WIDTHS[key]:]
        for layer in list(tables.layers(adapter, name))[:-1] if rows else ():
            if last(layer, 'tap') != last(layer+1, 'input'):
                tables.fail(f'the input of {name} layer {layer+1} is not the output of layer {layer}')
        if case['media']:
            size, media = 2*tables.WIDTHS['input'], steps.media_rows(case)
            whole, first = (folder / f'{name}.projection').read_bytes(), (folder / f'{name}.0.input').read_bytes()
            saved = [row for start, stop in tables.spans(adapter, name, 0) for row in range(start, stop)]
            for index, row in enumerate(saved):
                if row in media:
                    at = media.index(row)*size
                    if first[index*size:(index+1)*size] != whole[at:at+size]:
                        tables.fail(f'the input of {name} row {row} is not the vision tower output')


def head_places(q, adapter, folder, name, case):
    """[place, operands] of the final norm and the head."""
    read, count = reader(q, folder, name), steps.predictors(case)
    x = dict(norm=read('head.norm', tables.WIDTHS['input']), logits=read('logits', tables.VOCABULARY),
             tap=reader(q, folder, f'{name}.{tables.DECODER_LAYERS-1}')('tap', tables.WIDTHS['tap'])[-count:])
    for start, stop in tables.head_groups(case):
        yield f'{name} head {start}-{stop}', {key: value[start:stop] for key, value in x.items()}


def layer_places(q, adapter, folder, name, case, layer):
    """[place, operands, first row, keys and values of all rows] of one decoder layer."""
    x = load(q, folder, adapter, name, layer)
    history = tuple(x[key].reshape(len(x[key]), -1, 128) for key in tables.HISTORY)
    saved = [row for start, stop in tables.spans(adapter, name, layer) for row in range(start, stop)]
    for start, stop in tables.groups(case, tables.spans(adapter, name, layer)):
        at = saved.index(start)
        yield f'{name} {layer} {start}-{stop}', {
            key: value[start:stop] if key in tables.HISTORY else value if key.endswith('.globals') else value[at:at+stop-start]
            for key, value in x.items()}, start, history


def capture_facts(q, ref, slots, adapter, folder):
    """{place: facts} of one adapter, for `tables.missing`. No refusal is counted and no broken version is computed."""
    facts = {}
    for name, case in tables.frozen(adapter).items():
        for place, x in head_places(q, adapter, folder, name, case):
            facts[place] = dict(rounding=dict(head=product_facts(q.torch, ref, 'lm_head', x['norm'].float(), W4A16, factor(ref, 'lm_head', False))))
        for layer in tables.layers(adapter, name):
            for place, x, start, history in layer_places(q, adapter, folder, name, case, layer):
                facts[place] = span_facts(q, ref, slots, adapter, x, layer, start, history)
    return facts


def check_capture(q, ref, slots, adapter, folder, publish):
    """Every place of one adapter. publish(adapter, place, result) keeps each finished place."""
    torch = q.torch
    for name, case in tables.frozen(adapter).items():
        tokens = torch.tensor(case['input_ids'] + case['forced_ids'], device=q.DEVICE)
        media, first = set(steps.media_rows(case)), reader(q, folder, f'{name}.0')('input', tables.WIDTHS['input'])
        rows = [row for start, stop in tables.spans(adapter, name, 0) for row in range(start, stop)]
        for start, stop in tables.groups(case, tables.spans(adapter, name, 0)):
            text = [row for row in range(start, stop) if row not in media]
            if text:
                publish(adapter, f'{name} embedding {start}-{stop}', dict(
                    steps.check_embedding(q, ref, first[[rows.index(row) for row in text]], tokens[text]), rounding={}))
        for place, x in head_places(q, adapter, folder, name, case):
            publish(adapter, place, check_head(q, ref, x))
        for layer in tables.layers(adapter, name):
            for place, x, start, history in layer_places(q, adapter, folder, name, case, layer):
                publish(adapter, place, check_span(q, ref, slots, adapter, x, layer, start, history))
            print(f'checked {adapter} {name} layer {layer}', flush=True)


# The probe of section 5


def probe_operands(torch, device, name):
    """Zero queries, and keys and values from one SHAKE-256 stream."""
    keys, total, window = tables.PROBE[name]
    data = hashlib.shake_256(f'glimmer-nvfp4-lora-probe-v1/{name}'.encode('utf-8')).digest(2*total*2*128)
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(2, total, 2, 128).to(device).float()
    values = raw[1].remainder(255) - 127 if name.startswith('exact') else 1 + raw[1].remainder(128)/128
    return torch.zeros((max(tables.PROBE_ROWS), 32, 128), device=device).bfloat16(), ((raw[0] - 127.5)/64).bfloat16(), values.bfloat16(), window


def check_probe(q, attend, publish):
    """attend(q, k, v, start, window) returns the BF16 attention of consecutive query rows."""
    torch = q.torch
    for name in tables.PROBE:
        queries, k, v, window = probe_operands(torch, q.DEVICE, name)
        for rows in tables.PROBE_ROWS:
            operands = queries[:rows], k, v, len(k)-rows, window
            limit, _ = attention_limit(torch, *operands)
            keys = tables.PROBE[name][0]
            mean = bf16(torch, v[-keys:].double().mean(0))[:, None].expand(-1, 16, -1).reshape(-1)

            def tests(value):
                found = dict(bound=tally(refused(torch, value, limit)))
                if name.startswith('exact'):
                    found['exact'] = tally(differs(torch, value[-1], mean))
                return found
            wrong = broken_attention(torch, *operands)
            wrong['window-short'] = attention_limit(torch, queries[:rows], k, v, len(k)-rows, keys-1)[0][0]
            controls = {}
            for control in tables.probe_controls(name):
                value = wrong[control][-1]
                if name.startswith('exact'):
                    controls[control] = tally(differs(torch, bf16(torch, value.double()), mean))
                else:
                    controls[control] = tally(refused(torch, value[None], tuple(part[-1:] for part in limit)))
            publish('probe', f'{name} {rows}', dict(native=tests(attend(*operands)), reference=tests(sealed_probe(q, *operands)),
                                                    controls=controls, rounding={}))


def sealed_probe(q, queries, k, v, start, window):
    """The sealed reference attention with zero queries in the earlier rows."""
    torch, stop = q.torch, start+len(queries)
    full = torch.zeros((stop, *queries.shape[1:]), dtype=queries.dtype, device=queries.device)
    full[start:] = queries
    return q.causal_attention(full, k[:stop], v[:stop], torch.arange(stop, device=queries.device), window)[start:]
