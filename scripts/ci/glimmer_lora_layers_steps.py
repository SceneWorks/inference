"""Check captured BF16 and INT4 decoder steps with LoRA against FP64 on the same operands (SW-7687).

The method is crates/llm/testdata/glimmer/lora_layers_v1.md; section numbers refer to it. `q` is
scripts.ci.glimmer_quant_reference_model. Every step except the products and the adapter is the locked
glimmer_w4a8_steps.py. The adapter tests and its broken versions are the locked glimmer_nvfp4_lora_steps.py.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import re

from scripts.ci import glimmer_lora_layers as tables
from scripts.ci import glimmer_nvfp4_lora as nvfp4
from scripts.ci import glimmer_nvfp4_lora_steps as strict
from scripts.ci import glimmer_w4a8_steps as steps
from scripts.ci.glimmer_w4a8_steps import TINY, U, bf16, differs, finite, gamma, refused, tally

WEIGHT_TILE = 1024  # Output rows of one decoded weight tile.
SUM_TILE = 256  # Inputs of one BF16 partial sum.
CUBLAS = (16, 1)  # Section 3: products of one BF16 tensor-core instruction, and parallel running sums.
OPERAND = 2.**-10  # Section 5: the largest relative change of a factor that keeps 10 fraction bits.
ROOT_MEAN = 2.**-7/math.sqrt(24)  # Root mean square of one relative BF16 rounding.


def reference(kind, q, cfg, weights, scalars):
    """The sealed PyTorch reference without an adapter. A BF16 product sums in FP32 and is rounded once, on every device."""
    class Dense(q.QuantReference):
        def linear(self, value, name, bias=False):
            if kind.build != 'bf16':
                return super().linear(value, name, bias)
            if bias:
                raise ValueError('a decoder projection has no bias')
            return q.torch.cat([q.F.linear(value.float(), self.matrix(name, slice(first, first+WEIGHT_TILE))).bfloat16()
                                for first in range(0, self.dense[name + '.weight'][1][0], WEIGHT_TILE)], -1)
    return Dense(cfg, weights, q.torch.bfloat16, kind.build, kind.mode, scalars)


# Section 5: an MLX prompt row may read its factors with 10 fraction bits


def loose_h(torch, x, a):
    exact, bound = strict.h_limit(torch, x, a)
    norm = (x.double().square() @ a.double().T.square()).sqrt()
    return exact, bound + OPERAND*exact.abs() + strict.LAMBDA*OPERAND/2*norm


def loose_residual(h, b, scale):
    exact, bound = strict.residual_limit(h, b, scale)
    return exact, bound + abs(scale)*((1+OPERAND)**2 - 1)*(h.double().abs() @ b.double().T.abs())


_spec = importlib.util.spec_from_file_location(__name__ + '_loose', strict.__file__)
relaxed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(relaxed)
relaxed.h_limit, relaxed.residual_limit = loose_h, loose_residual


# Section 3: products


def rounding_limit(kind, torch, exact, norm, k):
    """How many values of a correct product may differ from the once-rounded exact result."""
    if kind.backend == 'candle-cuda':
        return strict.rounding_limit(torch, exact, norm, k, CUBLAS)
    near, expected = steps.rounding_limit(torch, exact, norm, k)
    return min(near, exact.numel()), expected


def stored_weight(q, ref, name, rows, short_scale=False):
    """The INT4 weights before their rounding to BF16, or with their FP16 scale rounded to BF16."""
    if not short_scale:
        return steps.stored_weight(q, ref, name, rows)
    codes = q.unpack4(ref.weight(name + '.weight_packed')[rows]).float()
    scale, offset = (ref.weight(f'{name}.{part}')[rows].unsqueeze(-1) for part in ('weight_scale', 'weight_offset'))
    return ((codes.reshape(len(codes), -1, 256) + offset.float()) * scale.bfloat16().float()).flatten(1).bfloat16().float()


def neighbour(name):
    """A matrix of the same shape that a wrong tensor name could load."""
    if name == 'lm_head':
        return 'model.language_model.embed_tokens'
    prefix, layer, module = re.fullmatch(r'(.*\.layers\.)(\d+)(\..*)', name).groups()
    return f'{prefix}{(int(layer)+1) % nvfp4.DECODER_LAYERS}{module}'


def short(value):
    return value.bfloat16().float()


def projection(kind, torch, q, ref, name, x, codes=None, scale=None):
    """The exact result, its worst-case bound, the norm of its products, the norm of each weight row and the
    broken versions that the count must refuse. W4A8 multiplies the captured `codes` and `scale`, any other build `x`."""
    n, k = ref.dense[name + '.weight'][1]
    x = x.float()
    if kind.codes:
        operand, factor = codes.float(), scale.float()
        roundings = k+2
    else:
        operand, factor = x, 1.
        roundings = k-1 if kind.backend == 'mlx' else 2*(k+4)
        eight, eight_scale = (value.float() for value in q.per_token_int8(x))
    wide, wide_factor, parts = operand.double(), factor.double() if kind.codes else 1., []
    for first in range(0, n, WEIGHT_TILE):
        rows = slice(first, min(n, first+WEIGHT_TILE))
        weight, other = (ref.matrix(which, rows).float().T for which in (name, neighbour(name)))
        double, wrong = weight.double(), {}
        if kind.codes:
            wrong = {'activation-unquantized': x @ weight, 'activation-bf16': short(operand*factor) @ weight,
                     'accumulator-bf16': short(operand @ weight)*factor}
        else:
            partial = 0.
            for at in range(0, k, SUM_TILE):
                partial = short(partial + operand[:, at:at+SUM_TILE] @ weight[at:at+SUM_TILE])
            wrong = {'activation-int8': eight @ weight * eight_scale, 'partial-bf16': partial}
        if kind.build == 'int4':
            wrong['weight-fp32'] = operand @ stored_weight(q, ref, name, rows).T * factor
            if not kind.codes:
                wrong['scale-bf16'] = operand @ stored_weight(q, ref, name, rows, True).T
        wrong['weights-swapped'] = operand @ other * factor
        parts.append((wide @ double * wide_factor,
                      (wide.abs() @ double.abs() * gamma(roundings) + k*TINY) * wide_factor,
                      (wide.square() @ double.square()).sqrt() * wide_factor,
                      double.square().sum(0, keepdim=True).sqrt(),
                      *(wrong[control].bfloat16() for control in tables.ROUNDING[kind.product])))
    exact, bound, norm, rows, *wrong = (torch.cat(part, 1) for part in zip(*parts))
    return (exact, bound), norm, rows, dict(zip(tables.ROUNDING[kind.product], wrong, strict=True))


# Section 4: where a rounding defect must be refused


def share(torch, exact, deviation):
    """The mean probability that an error of this standard deviation changes the rounded value."""
    step = steps.power(torch, (torch.frexp(exact.abs())[1]-8).clamp_min(-133))
    return float((math.sqrt(2/math.pi)*deviation/step).clamp_max(1).mean())


def predicted(kind, torch, q, exact, norm, weights, x, scale, k, extra=None):
    """The predicted share of changed values for every broken version. It reads operands only."""
    sums = k/SUM_TILE
    eight = (scale if kind.codes else q.per_token_int8(x)[1]).double()/math.sqrt(12)*weights
    deviations = {'activation-int8': eight, 'activation-unquantized': eight, 'weights-swapped': math.sqrt(2)*norm,
                  'partial-bf16': ROOT_MEAN*(sums*(exact.square()/3 + norm.square()/6)).sqrt(),
                  **dict.fromkeys(('activation-bf16', 'weight-fp32', 'scale-bf16'), ROOT_MEAN*norm)}
    result = {name: share(torch, exact, deviations[name]) for name in tables.ROUNDING[kind.product] if name in deviations}
    if kind.codes:
        factors = scale.double().flatten().tolist()
        result['accumulator-bf16'] = sum(map(nvfp4.factor_share, factors))/len(factors)
    if extra is not None:
        result['extra-adapter'] = share(torch, exact, extra.double().abs())
    return result


def check_product(kind, q, ref, name, x, native, sealed, codes=None, scale=None, extra=None):
    """The bound of one base product, and the counts of values that differ from the once-rounded exact result."""
    torch, k = q.torch, x.shape[-1]
    limit, norm, weights, wrong = projection(kind, torch, q, ref, name, x, codes, scale)
    if extra is not None:
        wrong['extra-adapter'] = (sealed.float() + extra).bfloat16()
    target = bf16(torch, limit[0])
    permitted, expected = rounding_limit(kind, torch, limit[0], norm, k)

    def count(value):
        return tally(differs(torch, finite(value), target))[0]
    return limit, dict(permitted=permitted, expected=expected, native=count(native), reference=count(sealed),
                       controls={control: count(value) for control, value in wrong.items()},
                       predicted=predicted(kind, torch, q, limit[0], norm, weights, x, scale, k, extra))


def check_codes(torch, q, x, codes, scale, key):
    """The W4A8 activation of one projection: exact comparison, and two broken quantizers."""
    right, factor = q.per_token_int8(x)
    native = {f'{key}.codes': tally(differs(torch, codes, right)), f'{key}.scale': tally(differs(torch, scale, factor))}
    controls = {f'{name}.{key}': tally(differs(torch, finite(wrong), right) | differs(torch, finite(other), factor))
                for name, (wrong, other) in steps.wrong_activations(torch, x).items()}
    return native, controls


def quantized(q, x):
    """The value that a W4A8 projection multiplies."""
    codes, scale = q.per_token_int8(x)
    return codes.float() * scale.float()


# Places


def check_span(kind, q, ref, slots, adapter, x, layer, start, history, loose):
    """x holds the rows of one place, with the packed K/V bytes of all rows. `ref` is the reference without an adapter."""
    torch, prefix = q.torch, f'model.language_model.layers.{layer}.'
    for key in tables.WIDTHS:
        captured = x[key].double()
        if bool((captured.isfinite() & (bf16(torch, captured) != captured)).any()):
            raise ValueError('FP64 to BF16 rounding is not exact on this device: ' + key)
    packed = 'kv_codes' in x
    if packed != (kind.q4 and steps.layer_global(layer)):
        tables.fail('the capture has another K/V format')
    read = steps.unpack(q, x) if packed else history
    bounds = steps.limits(q, ref, x, layer, start, *read)
    rows = list(range(start, start+len(x['input'])))
    sealed = steps.components.replay(q, ref, x, dict(position_ids=rows), layer, w4a8=False)
    sealed['attention'] = steps.sealed_attention(q, ref, x, layer, start, *read)
    if set(bounds) | set(tables.MODULES) != set(sealed):
        raise ValueError('the check does not cover every captured step')
    native = {key: tally(refused(torch, x[key], limit)) for key, limit in bounds.items()}
    reference = {key: tally(refused(torch, sealed[key], limit)) for key, limit in bounds.items()}

    def control(value, key):
        return tally(refused(torch, finite(value), bounds[key]))
    zero = sealed['attention'].clone()
    zero[:, :ref.text['head_dim']] = 0
    controls = {'one-head.attention': control(zero, 'attention'),
                'gate-silu.o_in': control(x['attention'] * q.F.silu(x['gate']), 'o_in')}
    if steps.layer_global(layer):
        other = history if packed else tuple(map(q.fractional_cache, history))
        name = 'kv-unquantized.attention' if packed else 'kv-quantized.attention'
        controls[name] = control(steps.sealed_attention(q, ref, x, layer, start, *other), 'attention')
    else:
        for key, wrong in steps.rounded_rope(q, ref, x, layer, start).items():
            controls[f'rope-bf16.{key}'] = control(wrong, key)
    counts, movement, adapted = {}, {}, nvfp4.targets(adapter)
    for key, module in tables.MODULES.items():
        source = x[tables.INPUT[key]]
        codes, scale, extra = x.get(key+'.codes'), x.get(key+'.scale'), None
        if kind.codes:
            for rows_, found in zip((native, controls), check_codes(torch, q, source, codes, scale, key)):
                rows_.update(found)
        if adapter == 'fixture' and (layer, key) == tables.EXTRA:
            extra = strict.branch(source, *slots[nvfp4.LAYERS[-1], key])[1]
        base = x[key+'.base'] if (layer, key) in adapted else x[key]
        limit, counts[key] = check_product(kind, q, ref, prefix+module, source, base, sealed[key], codes, scale, extra)
        native[key+'.base'] = tally(refused(torch, base, limit))
        reference[key+'.base'] = tally(refused(torch, sealed[key], limit))
        if (layer, key) == tables.SKIP:
            controls[f'projection-skip.{key}'] = tally(refused(torch, torch.zeros_like(base), limit))
        if (layer, key) in adapted:
            (relaxed if loose else strict).check_adapter(
                torch, q, slots, adapter, layer, key, x, quantized(q, source), native, reference, controls, movement)
    return dict(native=native, reference=reference, controls=controls, moved=movement, rounding=counts)


def check_head(kind, q, ref, x):
    """Final norm, output head and logits of some predictor rows. The head output is recovered from each logit."""
    torch, cfg = q.torch, ref.text
    eps, multiplier, cap = cfg['rms_norm_eps'], cfg['output_multiplier'], cfg['final_logit_softcapping']
    weight = ref.weight('model.language_model.norm.weight')

    def logits(head, value):
        return cap * (head.float()*value/cap).tanh()

    def recover(value):
        return bf16(torch, (value.double()/cap).atanh() * cap/multiplier)
    norm = steps.rms_limit(torch, x['tap'], eps, weight, 0)
    head, sealed, normed = recover(x['logits']), ref.linear(x['norm'], 'lm_head'), q.rms(x['tap'], eps, weight)
    limit, counts = check_product(kind, q, ref, 'lm_head', x['norm'], head, sealed, x.get('codes'), x.get('scale'))
    other = finite(logits(sealed, float(torch.tensor(multiplier).bfloat16())))
    native, controls = check_codes(torch, q, x['norm'], x['codes'], x['scale'], 'head') if kind.codes else ({}, {})

    def logit_test(value, output):
        return tally(steps.outside(value, steps.logit_limit(torch, output, multiplier, cap)))
    return dict(
        native=dict(norm=tally(refused(torch, x['norm'], norm)), head=tally(refused(torch, head, limit)),
                    logits=logit_test(x['logits'], head)) | native,
        reference=dict(norm=tally(refused(torch, normed, norm)), head=tally(refused(torch, sealed, limit)),
                       logits=logit_test(logits(sealed, multiplier), sealed)),
        controls={'norm-scaled.norm': tally(refused(torch, finite((normed.float()*(1+2**-7)).bfloat16()), norm)),
                  'multiplier-bf16.logits': logit_test(other, recover(other))} | controls,
        moved={}, rounding=dict(head=counts))


# Captured files


def reader(q, folder, stem):
    torch = q.torch
    # A decoder step is also named 'residual', so only a name with a dot is a plane of a projection.
    kinds = {'scale': torch.float16, 'h': torch.float32, 'residual': torch.float32}
    whole = {'logits': torch.float32, 'kv_codes': torch.uint8, 'kv_meta': torch.float16}

    def read(key, width):
        dtype = whole.get(key) or (kinds.get(key.split('.')[-1]) if '.' in key else None) or torch.bfloat16
        return torch.frombuffer(bytearray((folder / f'{stem}.{key}').read_bytes()), dtype=dtype).reshape(-1, width).to(q.DEVICE)
    return read


def load(kind, q, folder, adapter, name, layer):
    read, adapted, x = reader(q, folder, f'{name}.{layer}'), nvfp4.targets(adapter), {}
    for key, width in tables.WIDTHS.items():
        x[key] = read(key, width)
    if kind.q4 and steps.layer_global(layer):
        x.update(kv_codes=read('kv_codes', 256), kv_meta=read('kv_meta', 32))
    for key in tables.MODULES:
        outputs, inputs = nvfp4.shape_of(key)
        if kind.codes:
            x.update({key+'.codes': read(key+'.codes', inputs), key+'.scale': read(key+'.scale', 1)})
        if (layer, key) in adapted:
            x.update({f'{key}.{part}': read(f'{key}.{part}', outputs) for part in ('base', 'residual', 'adapted')})
            x[key+'.h'] = read(key+'.h', adapted[layer, key][0])
    return x


def verify_files(kind, folder, adapter):
    """The capture holds exactly the registered files. Returns their digests."""
    wanted = tables.sizes(kind, adapter)
    if {path.name for path in folder.iterdir()} != set(wanted):
        tables.fail('incomplete or unexpected capture')
    result = {}
    for name, size in wanted.items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            tables.fail('linked or wrong-sized capture: ' + name)
        with path.open('rb') as stream:
            result[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def verify_finite(kind, q, folder, adapter):
    """An infinite or missing operand would make a bound meaningless."""
    for name in tables.sizes(kind, adapter):
        case, place, *step = name.split('.')
        # The planes of a layer are read by their layer, and those of the head by their case, as `load` and `head_places` do.
        stem, key = (f'{case}.{place}', '.'.join(step)) if step and place != 'head' else (case, '.'.join([place, *step]))
        if key != 'kv_codes' and not bool(reader(q, folder, stem)(key, 1).isfinite().all()):
            tables.fail('nonfinite capture: ' + name)


def head_places(kind, q, folder, name, case):
    """[place, operands] of the final norm and the head."""
    read, count = reader(q, folder, name), steps.predictors(case)
    x = dict(norm=read('head.norm', tables.WIDTHS['input']), logits=read('logits', tables.VOCABULARY),
             tap=reader(q, folder, f'{name}.{nvfp4.DECODER_LAYERS-1}')('tap', tables.WIDTHS['tap'])[-count:])
    if kind.codes:
        x.update(codes=read('head.codes', tables.WIDTHS['input']), scale=read('head.scale', 1))
    for start, stop in nvfp4.head_groups(case):
        yield f'{name} head {start}-{stop}', {key: value[start:stop] for key, value in x.items()}


def check_capture(kind, q, ref, slots, adapter, folder, publish):
    """Every place of one adapter. publish(adapter, place, result) keeps each finished place."""
    torch = q.torch
    prompts = {name: nvfp4.prompt(case) for name, case in steps.frozen().items()}
    for name, case in nvfp4.frozen(adapter).items():
        tokens = torch.tensor(case['input_ids'] + case['forced_ids'], device=q.DEVICE)
        media, first = set(steps.media_rows(case)), reader(q, folder, f'{name}.0')('input', tables.WIDTHS['input'])
        rows = [row for start, stop in nvfp4.spans(adapter, name, 0) for row in range(start, stop)]
        for start, stop in nvfp4.groups(case, nvfp4.spans(adapter, name, 0)):
            text = [row for row in range(start, stop) if row not in media]
            if text:
                publish(adapter, f'{name} embedding {start}-{stop}', dict(
                    steps.check_embedding(q, ref, first[[rows.index(row) for row in text]], tokens[text]), moved={}, rounding={}))
        for place, x in head_places(kind, q, folder, name, case):
            publish(adapter, place, check_head(kind, q, ref, x))
        for layer in nvfp4.layers(adapter, name):
            x = load(kind, q, folder, adapter, name, layer)
            history = tuple(x[key].reshape(len(x[key]), -1, 128) for key in tables.HISTORY)
            saved = [row for start, stop in nvfp4.spans(adapter, name, layer) for row in range(start, stop)]
            for start, stop in nvfp4.groups(case, nvfp4.spans(adapter, name, layer)):
                at, place = saved.index(start), f'{name} {layer} {start}-{stop}'
                # The last query of a place sees no later key.
                part = {key: value[start:stop] if key in tables.HISTORY else value if key in tables.PACK else value[at:at+stop-start]
                        for key, value in x.items()}
                publish(adapter, place, check_span(kind, q, ref, slots, adapter, part, layer, start, history,
                                                   tables.loose(kind, tables.row_group(place, prompts))))
            if 'kv_codes' in x:
                publish(adapter, f'{name} {layer} pack', dict(native=steps.check_pack(q, x, *history), reference={}, controls={},
                                                              moved={}, rounding={}))
