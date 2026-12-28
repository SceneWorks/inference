"""Isolated CUDA child of the explicit, nonqualifying forward comparison."""
import os
from pathlib import Path
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_training_forward as control
from scripts.ci.glimmer_training_forward import artifact, rms
from scripts.media_campaign_supervisor import canonical


def layer_zero(teacher, decoder, positions, x, full, observed, load):
    """One frozen block, first intact, then teacher operations on native operands.

    The intact decomposition must reproduce Decoder.block exactly. All
    individual comparisons are against the passive native captures, never
    against a newly generated native input or a second model.
    """
    torch, cfg = teacher.torch, decoder.text
    layer = teacher.spec.LANG + 'layers.0.'
    if (decoder.slots or cfg['layer_types'][0] != 'sliding_attention' or not cfg['layer_rope_theta'][0]
            or cfg['sliding_window'] != 2048 or x.shape != (159, 6656)):
        raise ValueError('wrong frozen block geometry')
    eps, post = cfg['rms_norm_eps'], cfg['post_norm_eps']
    comparison, primitive = {}, {}

    def difference(a, b):
        if (a.device != teacher.DEVICE or b.device != teacher.DEVICE or a.dtype != b.dtype
                or a.shape != b.shape or not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item()):
            raise ValueError('invalid block component')
        bits = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        count = torch.count_nonzero(a.view(bits) != b.view(bits)).item()
        # Bounded symmetric L2 error, counting signed-zero bit drift too.
        norm = torch.linalg.vector_norm
        a, b = a.double(), b.double()
        return [count, (norm(a-b) / (norm(a)+norm(b)).clamp_min(1.e-30)).item()]

    def compare(key, expected):
        actual = load(key, expected)
        primitive[key] = difference(actual, expected)
        return actual

    def replay(inject):
        def site(name, result):
            # Scores are finite on exactly the legal prefix. Check the
            # absolute mask separately from the finite-value arithmetic.
            actual = observed if name == 'output' else load('l0.'+name, result)
            if name.startswith('scores'):
                if not torch.equal(actual.isneginf(), result.isneginf()):
                    raise ValueError('native causal mask changed')
                legal = ~actual.isneginf()
                a, b = actual[legal], result[legal]
            else:
                a, b = actual, result
            delta = difference(a, b)
            if inject:
                comparison[name].extend(delta)
                return actual
            comparison[name] = delta[:1]
            return result

        def weighted(key, value, name, epsilon):
            weight = decoder.weight(layer+name+'_layernorm.weight') if name else None
            frozen = teacher.rms(value, epsilon, weight, 1)
            actual = site(key, frozen)
            if inject:
                scale = torch.rsqrt(value.float().square().mean(dim=-1, keepdim=True) + epsilon)
                weighted_value = value.float() * scale
                if weight is not None:
                    weighted_value *= weight.float() + 1
                def same_store(fp, bf):
                    if not torch.equal(fp.bfloat16().view(torch.int16), bf.view(torch.int16)):
                        raise ValueError('weighted output changed at BF16 narrowing')
                same_store(weighted_value, frozen)
                for arm in ('stock', 'vector'):
                    prefix = f'rms.{key}.{arm}.'
                    compare(prefix+'scale', scale)
                    fp = compare(prefix+'weighted', weighted_value)
                    bf = actual if arm == 'stock' else compare(prefix+'bf16', frozen)
                    same_store(fp, bf)
            return actual

        def linear(key, value, projection):
            frozen = decoder.linear(value, layer+projection+'_proj')
            if inject and key in control.PROJECTIONS:
                for arm in ('stock', 'workspace'):
                    for api in ('strided', 'single'):
                        compare(f'gemm.{arm}.{api}.{key}', frozen)
            return site(key, frozen)

        y = weighted('norm', x, 'input', eps)
        q, k, v = [linear(key, y, 'self_attn.'+key).view(159, -1, 128) for key in 'qkv']
        q = site('q_scaled', weighted('q_norm', q, None, eps)*cfg['qk_scale_factor'])
        k = weighted('k_norm', k, None, eps)
        angles = teacher.frequencies(positions, 128, cfg['layer_rope_theta'][0])
        q, k = site('q_rope', teacher.neox(q, angles)), site('k_rope', teacher.neox(k, angles))
        attended = torch.empty_like(q)
        # Match glimmer_reference_model.causal_attention exactly. Both
        # absolute prefixes start at 0 for this 159-token sliding case.
        for i, start in enumerate(range(0, 159, teacher.TILE)):
            stop = min(159, start+teacher.TILE)
            rows = stop-start
            query = q[start:stop].reshape(rows, 2, 16, 128).transpose(0, 1).reshape(2, -1, 128).float()
            key = k[:stop].transpose(0, 1).float()
            scores = torch.bmm(query, key.transpose(1, 2)).mul_(128**-0.5).view(2, rows, 16, stop)
            delta = positions[start:stop, None] - positions[None, :stop]
            mask = (delta < 0) | (delta >= cfg['sliding_window'])
            scores.masked_fill_(mask[None, :, None, :], -float('inf'))
            scores = site(f'scores{i}', scores.view(2, -1, stop))
            probs = site(f'prob{i}', scores.softmax(-1))
            product = site(f'pv{i}', torch.bmm(probs, v[:stop].transpose(0, 1).float()))
            attended[start:stop] = product.view(2, rows, 16, 128).transpose(0, 1).reshape(rows, 32, 128)
        heads = site('attention', attended.flatten(1))
        gate = site('gate_sigmoid', linear('gate', y, 'self_attn.gate').sigmoid())
        o = linear('o', site('o_in', heads * gate), 'self_attn.o')
        residual = site('residual', x + weighted('post_attn', o, 'post_attention', post))
        y = weighted('pre_ff', residual, 'pre_feedforward', eps)
        silu = site('silu', teacher.F.silu(linear('mlp_gate', y, 'mlp.gate')))
        product = site('down_in', silu * linear('up', y, 'mlp.up'))
        down = linear('down', product, 'mlp.down')
        return site('output', residual + weighted('post_ff', down, 'post_feedforward', post))

    if not torch.equal(replay(False).view(torch.int16), full.view(torch.int16)):
        raise ValueError('decomposed teacher differs from original layer zero')
    replay(True)
    control.check_comparison(comparison, primitive)
    return comparison, primitive


def compare(work, snapshot, plan):
    # Keep Torch out of the workflow planner, controller and ordinary proofs.
    from scripts.ci import glimmer_training_model as teacher
    torch, device = teacher.torch, teacher.DEVICE
    policy = plan['policy']
    if (torch.__version__ != artifact.spec.CONDITIONS['torch'] or teacher.TILE != 128
            or torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0
            or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != 'native'):
        raise ValueError('wrong teacher runtime')
    info = torch.cuda.get_device_properties(device)
    uid = 'GPU-' + str(UUID(bytes=bytes(info.uuid.bytes)))
    if uid != policy['cudaDeviceUuid'] or uid != os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('wrong teacher CUDA lease')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy['childGpuCapBytes'] / info.total_memory, device)
    torch.cuda.reset_peak_memory_stats(device)
    out = work / 'training'
    hashes = control.inventory(out)
    data = rms.read(out / 'native.f32le', out, artifact.WIDTH)
    if artifact.sha(data) != control.STOCK:
        raise ValueError('stock native run changed')
    stock = artifact.decode(data)
    original = control.teacher_rows(work / 'reference')
    job = artifact.spec.contract()
    config, weights = teacher.checkpoint(snapshot, plan['model'])
    frozen = {k: w._version for k, w in weights.items()}

    class Probe(teacher.Decoder):
        def __init__(self, case):
            super().__init__(config, weights, torch.bfloat16, case != 'base')
            self.case = case
            self.comparisons = {}
            self.active = control.CASES[case][1]
            # Separate state keeps the sealed decoder's layer/use accounting intact.
            self.replay = teacher.Decoder(config, weights, torch.bfloat16, case != 'base')

        def load(self, key, like):
            name = f'{self.case}.{key}'
            expected = torch.float32 if key.removeprefix('l0.') in control.FP32 or key in control.RMS32 else torch.bfloat16
            size = like.numel() * like.element_size()
            raw = rms.read(out/'boundaries'/name, out, size)
            if len(raw) != size or artifact.sha(raw) != hashes[name] or like.dtype != expected:
                raise ValueError('changed training boundary')
            return torch.frombuffer(bytearray(raw), dtype=expected).reshape(like.shape).to(device)

        def measure(self, key, native, full, same):
            if key in self.comparisons:
                raise ValueError('duplicate teacher boundary')
            bits = torch.int16 if native.dtype == torch.bfloat16 else torch.int32
            def changed(value):
                if (value.shape != native.shape or value.dtype != native.dtype or value.device != device
                        or not torch.isfinite(value).all().item()):
                    raise ValueError('invalid teacher boundary')
                return torch.count_nonzero(native.view(bits) != value.view(bits)).item()
            if native.device != device or not torch.isfinite(native).all().item():
                raise ValueError('invalid native boundary')
            self.comparisons[key] = [changed(full), changed(same)]

        def block(self, x, positions, index):
            local = self.load(str(index), x)
            if index == 0:
                self.measure('0', local, x, x)
            actual = super().block(x, positions, index)
            observed = self.load(str(index + 1), actual)
            # Reuse the full teacher block when the input is bit-identical.
            same = (self.replay.block(local, positions, index)
                    if self.comparisons[str(index)][0] else actual)
            self.measure(str(index + 1), observed, actual, same)
            if index == 0 and self.case == 'base':
                if self.comparisons['0'] != [0, 0]:
                    raise ValueError('embedding drift before layer zero')
                self.layer_zero = layer_zero(teacher, self.replay, positions, x, actual, observed, self.load)
            if index == 51:
                self.tail = observed[-self.active:]
            return actual

        def linear(self, value, name, bias=False):
            raw = super().linear(value, name, bias)
            if name == 'lm_head':
                normalized = self.load('norm', value)
                same = teacher.rms(self.tail, self.text['rms_norm_eps'], self.weight('model.language_model.norm.weight'))
                self.measure('norm', normalized, value, same)
                self.raw = self.load('head', raw)
                self.measure('head', self.raw, raw, self.replay.linear(normalized, name))
            return raw

    controls, components, primitive = {}, None, None
    with torch.no_grad():
        for case, (tokens, active, field) in control.CASES.items():
            probe = Probe(case)
            logits = probe.logits(job['token_ids'][:tokens], active)
            observed = logits.cpu().numpy().astype('<f4', copy=False).tobytes()
            if observed != original[field].tobytes():
                raise ValueError('sealed BF16 teacher did not reproduce the original FP32 rows')
            native = torch.frombuffer(bytearray(stock[field]), dtype=torch.float32).reshape(logits.shape).to(device)
            cap = probe.text['final_logit_softcapping']
            same = cap * ((probe.raw.float() * probe.text['output_multiplier']) / cap).tanh()
            probe.measure('logits', native, logits, same)
            controls[case] = dict(teacher_logits_sha256=artifact.sha(observed), comparisons=probe.comparisons)
            if case == 'base':
                components, primitive = probe.layer_zero
            del probe
    if any(w.requires_grad or w.grad is not None or w._version != frozen[k] for k,w in weights.items()):
        raise ValueError('teacher base mutated')
    torch.cuda.synchronize()
    teacher.write(work / 'teacher.json', dict(controls=controls, hashes=hashes, layer_zero=components, primitive=primitive,
                  device=dict(uuid=uid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(),
                              torch=str(torch.__version__), cuda=torch.version.cuda,
                              peak_bytes=torch.cuda.max_memory_reserved(device))))


def main(work, snapshot):
    from scripts.ci import glimmer_native_training as native
    source = os.environ['GITHUB_SHA']
    plan = artifact.document((work / 'plan.json').read_bytes())
    request = plan['request']
    native.require_caller(os.environ, request, source)
    if (os.name != 'nt' or sys.byteorder != 'little' or request['mode'] != control.MODE
            or native.plan(request, source) != plan
            or artifact.sha(canonical(plan)) != os.environ['GLIMMER_NATIVE_TRAINING_PLAN_SHA256']):
        raise ValueError('unapproved training comparison')
    compare(work, snapshot, plan)


if __name__ == '__main__':
    main(*(Path(arg) for arg in sys.argv[1:]))
