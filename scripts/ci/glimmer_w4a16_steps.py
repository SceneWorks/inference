"""Check each captured INT4 W4A16 decoder step against the reference step on the same inputs (SW-7687).

W4A16 multiplies BF16 activations by the INT4 weights. It has no activation codes or scales, so the projection
has its own bound and controls. `rule` runs the locked file glimmer_w4a8_steps.py as a second module, with the
names at the end of this file replaced. Every other step, bound, case, layer and control is the locked code, and
its error texts still say W4A8. See crates/llm/testdata/glimmer/quant_native.md.
"""
from __future__ import annotations

import importlib.util
import re

from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.ci import glimmer_w4a8_steps as steps
from scripts.ci.model_inference_proofs import linked
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-w4a16-steps-v1'
SCRIPT = 'scripts/ci/glimmer_w4a16_steps.py'
MODES = ('w4a16-bf16kv', 'w4a16-q4kv')
HEAD = {'norm': steps.HEAD['norm']}
SAMPLES = tuple(key for key in steps.SAMPLES if key not in ('k.codes', 'k.scale'))
ROUNDING_CONTROLS = ('activation-int8', 'partial-bf16', 'weight-fp32', 'scale-bf16', 'weights-swapped')
PARTIAL = 256  # Inputs per partial sum of the partial-bf16 control.


def without_codes(table):
    """Drop what the locked code says about activation codes and scales."""
    return {key: value for key, value in table.items()
            if not key.endswith(('.codes', '.scale')) and not key.startswith(('codes-truncated.', 'scale-128.'))}


def sizes(q4):
    """Every captured file and its byte length."""
    return without_codes(steps.sizes(q4))


def verify_scratch(root):
    native, folder = artifact.read_json(root / 'native.json'), root / 'steps'
    mode = native['request']['mode']
    if mode not in MODES or linked(folder) or not folder.is_dir():
        raise ValueError('wrong W4A16 step capture')
    expected = sizes(mode.endswith('-q4kv'))
    if {path.name for path in folder.iterdir()} != set(expected):
        raise ValueError('incomplete or unexpected W4A16 step capture')
    for name, size in expected.items():
        path = folder / name
        if linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != size:
            raise ValueError('linked or wrong-sized W4A16 step: ' + name)
    # The controller checks this identity record for every component policy.
    runtime = root / 'runtime.json'
    if not runtime.exists():
        runtime.write_bytes(canonical(native['runtime']))
    elif artifact.read_json(runtime) != native['runtime']:
        raise ValueError('W4A16 step runtime record changed')


def neighbour(name):
    """A matrix of the same shape that a wrong tensor name could load."""
    if name == 'lm_head':
        return 'model.language_model.embed_tokens'
    prefix, layer, module = re.fullmatch(r'(.*\.layers\.)(\d+)(\..*)', name).groups()
    return f'{prefix}{(int(layer)+1) % steps.DECODER_LAYERS}{module}'


def bf16_scale(q, ref, name, rows):
    """The INT4 weights with their FP16 scale rounded to BF16."""
    codes = q.unpack4(ref.weight(name + '.weight_packed')[rows]).float()
    scale, offset = (ref.weight(f'{name}.{part}')[rows].unsqueeze(-1) for part in ('weight_scale', 'weight_offset'))
    return ((codes.reshape(len(codes), -1, 256) + offset.float()) * scale.bfloat16().float()).flatten(1).bfloat16().float()


def projection(torch, q, ref, name, x, _=None):
    """The exact result on BF16 activations, its worst-case bound, the norm of its products and the rounding controls."""
    wide, single = x.double(), x.float()
    codes, scale = (value.float() for value in q.per_token_int8(x))
    n, k = ref.dense[name + '.weight'][1]
    parts = []
    for first in range(0, n, 1024):
        rows = slice(first, min(n, first+1024))
        weight = ref.matrix(name, rows).float()
        double, partial = weight.double().T, 0.
        for at in range(0, k, PARTIAL):
            partial = (partial + single[:, at:at+PARTIAL] @ weight[:, at:at+PARTIAL].T).bfloat16().float()
        parts.append((
            wide @ double,
            wide.abs() @ double.abs() * steps.gamma(k-1) + k*steps.TINY,
            (wide.square() @ double.square()).sqrt(),
            (codes @ weight.T * scale).bfloat16(),
            partial.bfloat16(),
            *((single @ other.T).bfloat16() for other in (
                steps.stored_weight(q, ref, name, rows), bf16_scale(q, ref, name, rows),
                ref.matrix(neighbour(name), rows).float()))))
    exact, bound, norm, *wrong = (torch.cat(part, 1) for part in zip(*parts))
    return (exact, bound), norm, dict(zip(ROUNDING_CONTROLS, wrong, strict=True))


def check_head(q, ref, x):
    # The head multiplies the final norm itself.
    result = LOCKED['check_head'](q, ref, x | dict(codes=x['norm'], scale=x['norm'][:, :1]))
    return result | {group: without_codes(result[group]) for group in ('native', 'controls')}


def check_span(q, ref, x, layer, start, history):
    """The locked check, whose projections read their BF16 inputs, and two more controls."""
    torch = q.torch
    direct = {f'{key}.{part}': x[before] if part == 'codes' else x[before][:, :1]
              for key, before in steps.INPUT.items() for part in ('codes', 'scale')}
    result = LOCKED['check_span'](q, ref, x | direct, layer, start, history)
    result.update({group: without_codes(result[group]) for group in ('native', 'controls')})

    def control(value, limit):
        return steps.tally(steps.refused(torch, steps.finite(value), limit))
    result['controls']['gate-silu.o_in'] = control(
        x['attention'] * q.F.silu(x['gate']), steps.gated_limit(torch, x['gate'], x['attention'], False))
    if steps.layer_global(layer) and 'kv_codes' not in x:
        query = x['q_rope'].reshape(len(x['q_rope']), -1, ref.text['head_dim'])
        packed = steps.sealed_attention(q, ref, x, layer, start, *map(q.fractional_cache, history))
        result['controls']['kv-quantized.attention'] = control(
            packed, steps.attention_limit(torch, query, *history, start, None, False))
    return result


def load(q, folder, name, layer, q4):
    torch = q.torch

    def read(key, dtype, width):
        data = bytearray((folder / f'{name}.{layer}.{key}').read_bytes())
        return torch.frombuffer(data, dtype=dtype).reshape(-1, width).to(q.DEVICE)

    x = {key: read(key, torch.bfloat16, width) for key, width in steps.WIDTHS.items()}
    if q4 and steps.layer_global(layer):
        x.update(kv_codes=read('kv_codes', torch.uint8, 256), kv_meta=read('kv_meta', torch.float16, 32))
    return x


def expected_counts(q4):
    """Every step and control that must have run, with its number of values."""
    result = steps.expected_counts(q4)
    for blocks in result.values():
        for layer, block in blocks.items():
            for groups in block['spans'].values():
                groups.update({group: without_codes(groups[group]) for group in ('native', 'controls')})
                if layer.isdigit():
                    groups['controls']['gate-silu.o_in'] = groups['native']['o_in']
                    if steps.layer_global(int(layer)) and not q4:
                        groups['controls']['kv-quantized.attention'] = groups['native']['attention']
    return result


_spec = importlib.util.spec_from_file_location(__name__ + '_rule', steps.__file__)
rule = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rule)
REPLACED = ('SCHEMA', 'HEAD', 'SAMPLES', 'ROUNDING_CONTROLS', 'sizes', 'verify_scratch', 'projection', 'check_head', 'check_span',
            'load', 'expected_counts')
LOCKED = {name: getattr(rule, name) for name in REPLACED}
vars(rule).update({name: globals()[name] for name in REPLACED})
