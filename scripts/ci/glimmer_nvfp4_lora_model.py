"""Guarded PyTorch child of the NVFP4 LoRA layer check (SW-7687): run the sealed reference, capture, grade.

Only the manual Windows CUDA job runs this file. The arithmetic is that of the sealed adapter reference. A rehearsal uses
random weights of the real shapes, so its numbers say nothing about the model.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from safetensors import safe_open
import torch
import torch.nn.functional as F

from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_adapter_reference_model as adapted
from scripts.ci import glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_nvfp4_lora_steps as check
from scripts.ci import glimmer_quant_reference_model as quant
from scripts.ci import glimmer_reference_model as bf16
from scripts.ci.sensenova_loop_assets import write

KEYS = {module: key for key, module in tables.MODULES.items()}


def raw(tensor):
    return tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes()


class Capture(adapted.AdaptedReference):
    """The sealed adapted reference, which also saves the operands of the selected rows."""

    folder = case = None

    def begin(self, adapter, folder, case):
        self.adapter, self.folder, self.case = adapter, folder, case

    def rows(self, layer):
        name = self.case['name']
        if layer not in tables.layers(self.adapter, name):
            return None
        return [row for start, stop in tables.spans(self.adapter, name, layer) for row in range(start, stop)]

    def save(self, layer, **tensors):
        rows = self.rows(layer)
        if rows is None:
            return
        for key, value in tensors.items():
            selected = value if key in tables.HISTORY else value[rows]
            self.store(f'{layer}.{key}', selected)

    def store(self, key, tensor):
        with (self.folder / f"{self.case['name']}.{key}").open('xb') as stream:
            stream.write(raw(tensor))

    def linear(self, value, name, bias=False):
        if not name.startswith(fmt.LANGUAGE):
            return super().linear(value, name, bias)
        layer, module = name[len(fmt.LANGUAGE):].split('.', 1)
        layer, key = int(layer), KEYS[module]
        rows = self.rows(layer)
        if rows is not None and key in tables.PACKED:
            incoming = self.scalars[name + '.input_scale']
            codes, scales = quant.nvfp4_input(value[rows], incoming)
            codes = codes.reshape(len(rows), -1)
            self.store(f'{layer}.{key}.codes', codes[:, ::2] | codes[:, 1::2] << 4)
            self.store(f'{layer}.{key}.scales', scales.reshape(len(rows), -1))
            self.store(f'{layer}.{key}.globals', torch.tensor([self.scalars[name + '.weight_scale_2'], incoming]))
        base = quant.QuantReference.linear(self, value, name, bias)
        if name not in self.slots:
            return base
        a, b, scale = self.slots[name]
        self.used_slots.add(name)
        planes = {'h': [], 'residual': [], 'adapted': []}
        for first in range(0, len(value), quant.ROW_TILE):
            part = slice(first, first+quant.ROW_TILE)
            h = F.linear(value[part].float(), a)
            residual = F.linear(h, b) * scale
            planes['h'].append(h)
            planes['residual'].append(residual)
            planes['adapted'].append((base[part].float() + residual).to(self.dtype))
        planes = {plane: torch.cat(parts) for plane, parts in planes.items()}
        self.save(layer, **{f'{key}.base': base}, **{f'{key}.{plane}': tensor for plane, tensor in planes.items()})
        return planes['adapted']

    def decoder_layer(self, x, layer, positions, theta, window):
        """quant.QuantReference.decoder_layer for a BF16 cache, with every step saved."""
        cfg, index = self.text, int(layer.split('.')[-2])
        eps, post, dim, attention = cfg['rms_norm_eps'], cfg['post_norm_eps'], cfg['head_dim'], layer + 'self_attn.'

        def norm(value, epsilon, name):
            return quant.rms(value, epsilon, self.weight(layer + name + '.weight'), 1)
        y = norm(x, eps, 'input_layernorm')
        q, k, v = [self.linear(y, attention + part + '_proj').view(len(x), -1, dim) for part in 'qkv']
        self.save(index, input=x, norm=y, q=q.flatten(1), k=k.flatten(1), v=v.flatten(1))
        q, k = quant.rms(q, eps), quant.rms(k, eps)
        self.save(index, q_norm=q.flatten(1), k_norm=k.flatten(1))
        q = q * cfg['qk_scale_factor']
        if theta:
            angles = quant.frequencies(positions, dim, theta)
            q, k = quant.neox(q, angles), quant.neox(k, angles)
        result = quant.causal_attention(q, k, v, positions, window)
        gate = self.linear(y, attention + 'gate_proj')
        self.save(index, q_rope=q.flatten(1), k_rope=k.flatten(1), attention=result, gate=gate)
        result = result * gate.sigmoid()
        self.save(index, o_in=result)
        result = self.linear(result, attention + 'o_proj')
        after = norm(result, post, 'post_attention_layernorm')
        x = x + after
        self.save(index, o=result, post_attn=after, residual=x)
        del q, k, v, result, after
        y = norm(x, eps, 'pre_feedforward_layernorm')
        gate, up = self.linear(y, layer + 'mlp.gate_proj'), self.linear(y, layer + 'mlp.up_proj')
        joined = F.silu(gate) * up
        self.save(index, pre_ff=y, mlp_gate=gate, up=up, down_in=joined)
        del gate, up
        down = self.linear(joined, layer + 'mlp.down_proj')
        after = norm(down, post, 'post_feedforward_layernorm')
        x = x + after
        self.save(index, down=down, post_ff=after, tap=x)
        if index == tables.DECODER_LAYERS-1:
            self.last = x[len(self.case['input_ids'])-1:]
        return x

    def finish(self, rows):
        """The final norm, the logits and the vision tower output of the case that just ran."""
        head = quant.rms(self.last, self.text['rms_norm_eps'], self.weight('model.language_model.norm.weight'))
        self.store('head.norm', head)
        self.store('logits', torch.from_numpy(rows['logits'].copy()))
        if self.case['media']:
            self.store('projection', torch.from_numpy(rows['projection'].copy()).bfloat16())


def load_slots(folder, adapter):
    """{module: (A, B, scale)} from one adapter file."""
    if adapter == 'fixture':
        shapes = {key: shape for key, (_, shape) in fmt.expected_header().items()}
    else:
        tables.verify_full(folder)
        shapes = tables.header()
    factors = {}
    with safe_open(folder / fmt.FILES[1], framework='pt', device='cpu', backend='pread') as source:
        if set(source.keys()) != set(shapes):
            tables.fail('wrong adapter factor inventory')
        for key, shape in shapes.items():
            tensor = source.get_tensor(key)
            if tensor.dtype != torch.float32 or list(tensor.shape) != list(shape) or not bool(tensor.isfinite().all()):
                tables.fail('invalid adapter factor ' + key)
            factors[key] = tensor.to(bf16.DEVICE)
    if adapter == 'full':
        verify_full_factors(factors)
    slots = {}
    for (layer, key), (rank, alpha) in tables.targets(adapter).items():
        name = tables.name_of(layer, key)
        slots[name] = (factors[f'{fmt.PREFIX}{name}.lora_A.weight'], factors[f'{fmt.PREFIX}{name}.lora_B.weight'],
                       tables.scale(rank, alpha))
    return slots


def verify_full_factors(factors):
    """Section 4: no two factors are equal, and at least 99% of the values are not BF16 values."""
    seen, short, total = set(), 0, 0
    for tensor in factors.values():
        seen.add(raw(tensor.flatten()[:64]))
        short += int((tensor.bfloat16().float() == tensor).sum())
        total += tensor.numel()
    if len(seen) != len(factors) or short > .01*total:
        tables.fail('the full adapter repeats a factor or holds BF16 values')


def random_model(text, random):
    """Random NVFP4 language weights of the real shapes. Every layer has its own storage, as in the checkpoint."""
    weights, scalars, formats = {}, {}, {}

    def packed(name, outputs, inputs, algorithm, size):
        weights[name + '.weight'] = torch.randint(0, 256, (outputs, inputs//2), generator=random, device=bf16.DEVICE).byte()
        # E4M3 codes 56 to 71 hold 1 to 3.75.
        weights[name + '.weight_scale'] = torch.randint(56, 72, (outputs, inputs//16), generator=random, device=bf16.DEVICE).byte()
        values = {'weight_scale_2': size/inputs**.5}
        if algorithm == 'NVFP4':
            values['input_scale'] = 1/64
        for key, value in values.items():
            tensor = torch.tensor(value, dtype=torch.float32)
            weights[f'{name}.{key}'], scalars[f'{name}.{key}'] = tensor, tensor.item()
        formats[name] = dict(quant_algo=algorithm)
    hidden = tables.WIDTHS['input']
    packed('model.language_model.embed_tokens', tables.VOCABULARY, hidden, 'W4A16_NVFP4', 8.)
    packed('lm_head', tables.VOCABULARY, hidden, 'W4A16_NVFP4', .2)
    for layer in range(tables.DECODER_LAYERS):
        for key in tables.MODULES:
            packed(tables.name_of(layer, key), *tables.shape_of(key), 'NVFP4' if key in tables.PACKED else 'W4A16_NVFP4', .15)
        for part in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
            weights[f'{fmt.LANGUAGE}{layer}.{part}.weight'] = .1*torch.randn(hidden, generator=random, device=bf16.DEVICE).bfloat16()
    weights['model.language_model.norm.weight'] = (1 + .1*torch.randn(hidden, generator=random, device=bf16.DEVICE)).bfloat16()
    return dict(text_config=text, vision_config={}, quantization_config=dict(quantized_layers=formats)), weights, scalars


def random_media(self, item):
    rows = sum(stop-start for start, stop in item['token_ranges'])
    random = torch.Generator(bf16.DEVICE).manual_seed(rows)
    return torch.randn((rows, tables.WIDTHS['input']), generator=random, device=bf16.DEVICE).bfloat16()


def grade(cfg, weights, scalars, folders, work, started, publish, stop):
    """Capture both adapters and run the probe, then call `started` once and check every place.

    Everything that can fail without a graded model value happens before `started`. publish(adapter, place, result) keeps
    each finished place. If the operands leave a kind of broken version without a required place, `stop` says whether to
    return only the names of these kinds, before anything is graded or published.
    """
    parts = cfg, weights, torch.bfloat16, tables.BUILD, tables.MODE, scalars
    ref, files, ratios, factors, passes = quant.QuantReference(*parts), {}, {}, {}, 0
    for adapter in tables.ADAPTERS:
        slots, folder = load_slots(folders[adapter], adapter), work / adapter
        folder.mkdir()
        capture, plain = Capture(*parts, slots), adapted.AdaptedReference(*parts, slots)
        for case in tables.frozen(adapter).values():
            print(f"{adapter} {case['name']} tokens={len(case['position_ids'])}", flush=True)
            capture.begin(adapter, folder, case)
            rows, expected = capture.forward(case), plain.forward(case)
            capture.finish(rows)
            passes += 2
            if {key: value.tobytes() for key, value in rows.items()} != {key: value.tobytes() for key, value in expected.items()}:
                tables.fail(f"the capture changed the sealed reference: {adapter} {case['name']}")
        if capture.used_slots != set(slots) or plain.used_slots != set(slots):
            tables.fail('not every adapter factor was used')
        files[adapter] = check.verify_files(folder, adapter)
        check.verify_finite(quant, folder, adapter)
        check.verify_chain(folder, adapter)
        factors[adapter] = {(layer, key): slots[tables.name_of(layer, key)] for layer, key in tables.targets(adapter)}
        ratios[adapter] = {}
        for layer, key in tables.targets(adapter):
            read = check.reader(quant, folder, f'short.{layer}')
            base, residual = (read(f'{key}.{plane}', tables.shape_of(key)[0]).double().square().mean().sqrt().item() for plane in ('base', 'residual'))
            ratios[adapter][f'{layer}.{key}'] = residual/base
        del capture, plain, slots
    missing = tables.missing({adapter: check.capture_facts(quant, ref, factors[adapter], adapter, work / adapter) for adapter in tables.ADAPTERS})
    if missing and stop:
        return dict(missing=missing)
    check.check_probe(quant, lambda *operands: check.sealed_probe(quant, *operands), publish)
    started()
    for adapter in tables.ADAPTERS:
        check.check_capture(quant, ref, factors[adapter], adapter, work / adapter, publish)
        shutil.rmtree(work / adapter)
    return dict(files=files, residual_to_base=ratios, passes=passes, missing=missing)


def publisher(path, report):
    """Append each finished place to a file, so that a later crash cannot lose it."""
    def publish(adapter, place, result):
        report.setdefault(adapter, {})[place] = result
        with path.open('a', encoding='ascii') as stream:
            stream.write(json.dumps(dict(adapter=adapter, place=place, result=result), allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    return publish


def mark(path, run):
    """Use up the one reference run. Only one process can create the marker."""
    with path.open('xb') as stream:
        stream.write(json.dumps(run).encode('ascii'))
        stream.flush()
        os.fsync(stream.fileno())


@torch.inference_mode()
def main(plan_path, paths_path, out):
    if (os.name != 'nt' or os.environ.get('GITHUB_EVENT_NAME') != 'workflow_dispatch'
            or os.environ.get('GITHUB_ACTIONS') != 'true' or sys.byteorder != 'little'):
        raise RuntimeError('manual Windows CUDA reference only')
    plan, paths = json.loads(plan_path.read_bytes()), json.loads(paths_path.read_bytes())
    policy, device = plan['policy'], bf16.DEVICE
    if (torch.__version__ != '2.11.0+cu130' or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend() != 'native'):
        raise RuntimeError('the reference requires the pinned PyTorch and one CUDA device')
    info = torch.cuda.get_device_properties(device)
    uuid, cap = 'GPU-' + str(UUID(bytes=bytes(info.uuid.bytes))), torch.cuda.get_device_capability(device)
    if uuid != policy['cudaDeviceUuid'] or uuid != os.environ['CUDA_VISIBLE_DEVICES'] or cap < (12, 0):
        raise RuntimeError('the reference opened an unapproved GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy['childGpuCapBytes'] / info.total_memory, device)
    torch.cuda.reset_peak_memory_stats(device)
    full = out / 'full-adapter'
    if tables.generate(full) != tables.FULL_DIGEST:
        tables.fail('the generated adapter differs from its registered digest')
    reserve = None
    if plan['request']['rehearsal']:
        text = json.loads((fmt.DATA / 'geometry.json').read_bytes())['publisher'][tables.BUILD]['config']['text_config']
        cfg, weights, scalars = random_model(text, torch.Generator(device).manual_seed(1))
        Capture.project = adapted.AdaptedReference.project = random_media
        # The vision tower is not built, so its memory is reserved instead.
        missing = plan['model']['live_tensor_bytes'] - torch.cuda.memory_allocated()
        reserve = torch.empty(max(0, missing), dtype=torch.uint8, device=device)
    else:
        cfg, weights, scalars, _, _ = quant.checkpoint(Path(paths['snapshot']), plan['model'], plan['bf16_model'], plan['source']['revision'])
    loaded = torch.cuda.memory_allocated()
    work = out / 'capture'
    work.mkdir()
    places = {}
    result = grade(cfg, weights, scalars, dict(fixture=fmt.DATA / 'peft/nvfp4', full=full), work,
                   lambda: mark(Path(paths['marker']), paths['run']), publisher(out / 'places.jsonl', places),
                   stop=not plan['request']['rehearsal'])
    del reserve
    if 'passes' not in result:
        write(out / 'missing.json', result['missing'])
        return
    passes = result.pop('passes')
    shutil.rmtree(work)
    shutil.rmtree(full)
    torch.cuda.synchronize()
    write(out / 'report.json', dict(schema=tables.SCHEMA, places=places, **result))
    write(out / 'device.json', dict(
        uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(), name=info.name, torch=str(torch.__version__),
        cuda=torch.version.cuda, compute_capability=list(cap), total_bytes=info.total_memory, passes=passes, tensor_count=len(weights),
        allocated_after_load_bytes=loaded, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    main(*(Path(arg) for arg in sys.argv[1:]))
