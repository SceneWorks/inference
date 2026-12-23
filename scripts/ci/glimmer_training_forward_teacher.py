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
            raw = rms.read(out/'boundaries'/name, out, like.numel() * 2)
            if artifact.sha(raw) != hashes[name] or like.dtype != torch.bfloat16:
                raise ValueError('changed BF16 boundary')
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(like.shape).to(device)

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

    controls = {}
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
            del probe
    if any(w.requires_grad or w.grad is not None or w._version != frozen[k] for k,w in weights.items()):
        raise ValueError('teacher base mutated')
    torch.cuda.synchronize()
    teacher.write(work / 'teacher.json', dict(controls=controls, hashes=hashes,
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
