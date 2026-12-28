# SPDX-License-Identifier: Apache-2.0
"""Rerun one sealed Glimmer reference with other FP32 accumulation orders (SW-7687).

Guarded Windows CUDA child only. The equations, weights and BF16 rounding points
come from the sealed reference modules. This file changes operand order, row
schedule, or one named control.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
from uuid import UUID

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from scripts.ci import glimmer_adapter_reference_model as adapter, glimmer_quant_reference_model as quant
from scripts.ci import glimmer_reference_model as bf16, glimmer_training_contract as spec
from scripts.ci import glimmer_training_model as training, glimmer_variants as controller
from scripts.ci import glimmer_variants_artifact as artifact
from scripts.ci.glimmer_nvfp4_schedule import causal_prefixes

# Each sealed module holds its own imported names.
MODULES = (bf16, quant, training)
CLASSES = {"bf16": bf16.Reference, "quant": quant.QuantReference, "adapter": adapter.AdaptedReference,
           "training": training.Decoder}


class Take(torch.autograd.Function):
    """Exact permutation of one dimension in both directions."""

    @staticmethod
    def forward(ctx, value, dim, order, inverse):
        ctx.selection = dim, inverse
        return value.index_select(dim, order)

    @staticmethod
    def backward(ctx, gradient):
        dim, inverse = ctx.selection
        return gradient.index_select(dim, inverse), None, None, None


def take(value, dim, permutation):
    return Take.apply(value, dim, *permutation)


def restore(value, dim, permutation):
    return Take.apply(value, dim, *reversed(permutation))


@lru_cache(maxsize=1024)
def permutation(key, size, device):
    """The same seed, module and tile always give the same order."""
    generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:7], "little"))
    order = torch.randperm(size, generator=generator)
    return order.to(device), order.argsort().to(device)


class Order(TorchFunctionMode):
    """Permute the contracted dimension of every projection, attention sum and norm."""

    def __init__(self, seed, backward):
        super().__init__()
        self.seed, self.backward = seed, backward
        # Checkpoint recomputation runs on an autograd engine thread.
        self.local = threading.local()

    @contextmanager
    def scope(self, name, *, root=False):
        """Name one module. A root scope does not depend on its caller, so recomputation repeats it."""
        stack = self.local.__dict__.setdefault("stack", [])
        path = name if root or not stack else f"{stack[-1][0]}/{name}"
        stack.append((path, Counter()))
        keys, self.local.keys = getattr(self.local, "keys", None), None
        try:
            with self if len(stack) == 1 else nullcontext():
                yield
        finally:
            stack.pop()
            self.local.keys = keys

    def next(self, kind, size, device):
        path, counts = self.local.stack[-1]
        index = counts[kind]
        counts[kind] += 1
        return permutation(f"{self.seed}/{path}/{kind}/{index}", size, device)

    def product(self, a, b, call, dim, inner):
        """a[..., rows, inner] with b, whose inner and output dimensions are given by dim."""
        rows = columns = None
        a, b = take(a, a.ndim - 1, inner), take(b, dim, inner)
        if self.backward:
            # Backward sums over token rows and output features.
            other = b.ndim - 1 if dim == b.ndim - 2 else b.ndim - 2
            rows = self.next("rows", a.shape[-2], a.device)
            columns = self.next("columns", b.shape[other], a.device)
            a, b = take(a, a.ndim - 2, rows), take(b, other, columns)
        value = call(a, b, columns)
        if self.backward:
            value = restore(restore(value, value.ndim - 2, rows), value.ndim - 1, columns)
        return value

    def linear(self, value, weight, bias=None):
        def call(a, b, columns):
            return F.linear(a, b, bias if bias is None or columns is None else take(bias, 0, columns))

        return self.product(value, weight, call, 1, self.next("linear", value.shape[-1], value.device))

    def matmul(self, a, b):
        # The value sum uses the key order of its softmax.
        inner, self.local.keys = self.local.keys, None
        if inner is None:
            inner = self.next("matmul", a.shape[-1], a.device)
        elif len(inner[0]) != a.shape[-1]:
            raise ValueError("attention sum does not follow its softmax")
        return self.product(a, b, lambda x, y, _: torch.matmul(x, y), b.ndim - 2, inner)

    def softmax(self, scores, dim):
        if dim != -1:
            raise ValueError("unexpected softmax dimension")
        self.local.keys = self.next("softmax", scores.shape[-1], scores.device)
        last = scores.ndim - 1
        return restore(take(scores, last, self.local.keys).softmax(-1), last, self.local.keys)

    def layer_norm(self, value, shape, weight, bias, eps):
        order = self.next("layer_norm", value.shape[-1], value.device)
        result = F.layer_norm(take(value, value.ndim - 1, order), shape, take(weight, 0, order), take(bias, 0, order), eps)
        return restore(result, value.ndim - 1, order)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name, kwargs = getattr(func, "__name__", ""), kwargs or {}
        if name in ("bmm", "__matmul__"):
            name = "matmul"
        if name in ("linear", "matmul", "softmax", "layer_norm"):
            return getattr(self, name)(*args, **kwargs)
        return func(*args, **kwargs)


class Variant:
    """Sits before one sealed reference class and adds an order, a schedule or a control."""

    order = steps = control = decoded = None
    seed = predictors = 0
    in_vision = False

    def scope(self, name, **options):
        return nullcontext() if self.order is None else self.order.scope(name, **options)

    def rows(self, value):
        """Decoder row counts of each prefill step. Vision and full passes are not split."""
        if self.steps is None or self.in_vision:
            return None
        if len(value) == sum(self.steps):
            return self.steps
        if len(value) == self.predictors:
            return [1] * self.predictors
        raise ValueError("operand rows match neither the sequence nor the predictor rows")

    def matrix(self, name, rows):
        # One projection decodes its stored weight once for all steps.
        if self.decoded is None or not isinstance(rows, slice):
            return super().matrix(name, rows)
        key = name, rows.start, rows.stop
        if key not in self.decoded:
            self.decoded[key] = super().matrix(name, rows)
        return self.decoded[key]

    def linear(self, value, name, bias=False):
        def step(part):
            with self.scope(name):
                return super(Variant, self).linear(part, name, bias)

        rows = self.rows(value)
        if rows is None:
            result = step(value)
        else:
            self.decoded = {}
            try:
                result = torch.cat([step(part) for part in value.split(rows)])
            finally:
                self.decoded = None
        if self.control == "gate-detached" and name.endswith("self_attn.gate_proj"):
            result = result.detach() + 0 * result
        return result

    def layer_norm(self, value, name):
        if self.control != "vision-ln-bf16":
            return super().layer_norm(value, name)
        normal = F.layer_norm(value, (value.shape[-1],), None, None, self.vision["layer_norm_eps"]).bfloat16().float()
        return (normal * self.weight(name + ".weight").float() + self.weight(name + ".bias").float()).to(self.dtype)

    def project_group(self, *args):
        self.in_vision = True
        try:
            with self.scope("vision", root=True):
                return super().project_group(*args)
        finally:
            self.in_vision = False

    def decoder_layer(self, x, layer, *args):
        with self.scope(layer, root=True):
            return super().decoder_layer(x, layer, *args)

    def block(self, x, positions, index):
        with self.scope(f"layers.{index}", root=True):
            return super().block(x, positions, index)

    def logits(self, *args):
        with self.scope("decoder", root=True):
            return super().logits(*args)

    def forward(self, case):
        self.steps = artifact.prompt_steps(self.seed, len(case["input_ids"]), len(case["forced_ids"])) if self.seed else None
        self.predictors = 1 + len(case["forced_ids"])
        with self.scope("decoder", root=True):
            return super().forward(case)


def build(kind, role, arguments, options=None):
    """One reference instance. V0 is the unmodified sealed class."""
    base = CLASSES[kind]
    if role == "v0":
        return base(*arguments, **(options or {}))
    net = type("Variant" + base.__name__, (Variant, base), {})(*arguments, **(options or {}))
    if role in artifact.VARIANTS:
        net.seed = int(role[1:])
        net.order = Order(net.seed, kind == "training")
        if kind == "training":
            net.seed = 0  # No chunking in training. The order keeps its seed.
    elif role in artifact.CONTROLS:
        net.control = role
        if role == "kv-unquantized":
            if not net.mode.endswith("-q4kv"):
                raise ValueError("this mode has no Q4 KV quantization to omit")
            net.mode = net.mode.removesuffix("-q4kv") + "-bf16kv"
        if role == "lora-scale":
            for suffix, (_, _, rank, alpha) in spec.TARGETS.items():
                name = spec.LANG + "layers." + suffix
                if name in net.slots:
                    net.slots[name] = (*net.slots[name][:2], alpha / rank)
    else:
        raise ValueError("unknown reference variant")
    return net


@contextmanager
def patched(net):
    """Route the sealed module functions of one run through its order, schedule or control."""
    order = getattr(net, "order", None)
    replaced = {}

    def rms(x, eps, weight=None, offset=0):
        rows = net.rows(x)
        last = x.ndim - 1
        inner = order.next("rms", x.shape[-1], x.device)
        permuted = None if weight is None else take(weight, 0, inner)
        parts = [take(part, last, inner) for part in ((x,) if rows is None else x.split(rows))]
        return restore(torch.cat([sealed_rms(part, eps, permuted, offset) for part in parts]), last, inner)

    def attention(q, k, v, positions, window):
        if net.steps is None:
            return sealed_attention(q, k, v, positions, window)
        return causal_prefixes(torch, q, k, v, positions, window, artifact.attention_tiles(net.seed, net.steps))

    def frequencies(positions, dim, theta):
        rounded = sealed_frequencies(torch.ones(1, device=positions.device), dim, theta)[0].bfloat16()
        return torch.outer(positions.float(), rounded.float())

    sealed_rms, sealed_attention, sealed_frequencies = bf16.rms, bf16.causal_attention, bf16.frequencies
    if order is not None:
        replaced.update(rms=rms, causal_attention=attention)
    if getattr(net, "control", None) == "rope-bf16":
        replaced["frequencies"] = frequencies
    saved = [(module, name, getattr(module, name)) for module in MODULES for name in replaced]
    try:
        for module, name, _ in saved:
            setattr(module, name, replaced[name])
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def store(path, matrix, shape):
    if list(matrix.shape) != shape or matrix.dtype.str != "<f4":
        raise ValueError(f"invalid reference variant matrix: {path.name}")
    with path.open("xb") as stream:
        stream.write(matrix.tobytes())


def same_primary(sealed, name, data):
    sha = hashlib.sha256(data).hexdigest()
    if sha != artifact.quant.file_digest(sealed / name):
        raise ValueError(f"the V0 rerun differs from the sealed BF16 primary: {name}")
    return sha


@torch.inference_mode()
def forward_variants(request, arguments, cases, out, sealed, tiny=False):
    """Every variant on every case, and each control on its real cases."""
    weights, matrices = arguments[1], artifact.matrices(request)
    roles = ("v0", *artifact.VARIANTS, *(() if tiny else artifact.controls(request)))
    nets = {role: build(request["kind"], role, arguments) for role in roles}
    digests, passes = {}, 0
    for case in cases:
        labels = {key: ("tiny." if tiny else "") + f"{case['name']}.{key}" for key in artifact.quant.matrix_shapes(case)}
        labels = {key: label for key, label in labels.items() if label in matrices}
        for role, net in nets.items():
            if role in artifact.CONTROLS and not any(artifact.applies(role, matrices[label]) for label in labels.values()):
                continue
            print(f"{role} {case['name']} tokens={len(case['position_ids'])}", flush=True)
            with patched(net):
                rows = net.forward(case)
            passes += 1
            if set(rows) != set(labels):
                raise ValueError("wrong reference variant outputs")
            for key, label in labels.items():
                if role == "v0":
                    name = matrices[label]["primary"]
                    digests[name] = same_primary(sealed, name, rows[key].tobytes())
                else:
                    store(out / f"{role}.{label}.f32le", rows[key], matrices[label]["shape"])
    if any(net.used != set(weights) for net in nets.values()):
        raise ValueError("a reference variant did not use every checkpoint tensor")
    return digests, passes


def training_role(role, config, weights, job, actions):
    """The supervised and GRPO updates of one role, in the sealed file layout."""
    prompt = job["token_ids"][:spec.CONDITIONS["prefix_length"]]

    def decoder(adapted=True):
        return build("training", role, (config, weights, torch.bfloat16), dict(adapted=adapted))

    def supervised(net):
        return training.supervised(net, job)

    def group(net):
        return training.group(net, job, prompt, base, actions)

    values, reasons = {}, {}
    net = decoder(False)
    with torch.no_grad(), patched(net):
        base = net.logits(prompt, 1)
    for objective, run in zip(spec.OBJECTIVES, (supervised, group), strict=True):
        net = decoder()
        try:
            with patched(net):
                values.update(run(net))
        except ValueError as error:
            # A valid variant must finish. A wrong control may leave the sampled
            # support or the clipping regime. That objective is recorded as missing.
            if role not in artifact.CONTROLS:
                raise ValueError(f"{role} left the sampled support or the training contract: {error}") from error
            reasons[objective] = str(error)
    parts = []
    for key, item in spec.layout().items():
        array = values.pop(key, None)
        if array is None:
            parts.append(bytes(4 * math.prod(item["shape"])))
        elif list(array.shape or (1,)) != item["shape"]:
            raise ValueError("wrong training variant layout")
        else:
            parts.append(array.tobytes())
    if values:
        raise ValueError("extra training variant output")
    return b"".join(parts), reasons


def training_variants(request, config, weights, out, sealed):
    manifest = json.loads((sealed / "manifest.json").read_bytes())
    job, actions = manifest["contract"], manifest["actions"]
    if job != spec.contract():
        raise ValueError("the sealed training contract changed")
    frozen = {name: weight._version for name, weight in weights.items()}
    digests, incomplete, passes = {}, {}, 0
    for role in ("v0", *artifact.VARIANTS, *artifact.controls(request)):
        print(f"{role} supervised and GRPO updates", flush=True)
        data, reasons = training_role(role, config, weights, job, actions)
        passes += 3
        if role == "v0":
            digests["bf16.f32le"] = same_primary(sealed, "bf16.f32le", data)
            continue
        if reasons:
            incomplete[role] = reasons
        (out / f"{role}.f32le").write_bytes(data)
    if any(weight.requires_grad or weight.grad is not None or weight._version != frozen[name]
           for name, weight in weights.items()):
        raise ValueError("a training variant modified the frozen base")
    return digests, passes, incomplete


def generate(plan, snapshot, out, sealed):
    request, model = plan["request"], plan["model"]
    digests, passes, incomplete = {}, 0, {}
    if request["kind"] == "bf16":
        tiny = json.loads((sealed / "tiny/manifest.json").read_bytes())
        config, weights = bf16.checkpoint(sealed / "tiny", tiny["model"])
        cases = json.loads((bf16.FIXTURES / "reference_tiny_inputs.json").read_bytes())
        digests, passes = forward_variants(request, (config, weights, torch.bfloat16), cases, out, sealed, tiny=True)
        del weights
        torch.cuda.empty_cache()
    config, weights, scalars, _, _ = adapter.checkpoint(snapshot, model, plan["bf16_model"], plan["source"]["revision"])
    loaded = torch.cuda.memory_allocated()
    if request["kind"] == "training":
        digests, passes, incomplete = training_variants(request, config, weights, out, sealed)
    else:
        arguments = [config, weights, torch.bfloat16]
        if request["kind"] != "bf16":
            arguments += [request["build"], request["mode"], scalars]
        if request["kind"] == "adapter":
            fixture = adapter.fmt.DATA / "peft" / plan["adapter"]["origin"]
            arguments.append(adapter.load_factors(request, plan["adapter"], fixture)[1])
        real, count = forward_variants(request, arguments, artifact.quant.cases(), out, sealed)
        digests.update(real)
        passes += count
    bf16.write(out / "child.json", dict(schema=artifact.SCHEMA, request=request, v0=digests, incomplete=incomplete))
    return dict(passes=passes, tensor_count=len(weights), allocated_after_load_bytes=loaded,
                live_tensor_bytes=sum(weight.numel() * weight.element_size() for weight in weights.values()))


def main(plan_file, snapshot, out, sealed):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or sys.byteorder != "little"):
        raise RuntimeError("manual Windows CUDA reference variants only")
    plan = json.loads(plan_file.read_bytes())
    policy = plan["policy"]
    if (controller.document(plan["request"], plan["source"]) != plan or torch.__version__ != "2.11.0+cu130"
            or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()
            or torch.cuda.get_allocator_backend() != "native"):
        raise RuntimeError("reference variants require their exact plan and one native BF16 device")
    info = torch.cuda.get_device_properties(bf16.DEVICE)
    uuid = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if (uuid != policy["cudaDeviceUuid"] or uuid != os.environ["CUDA_VISIBLE_DEVICES"] or torch.cuda.current_device() != 0
            or plan["request"]["build"] == "nvfp4" and torch.cuda.get_device_capability(bf16.DEVICE) < (12, 0)):
        raise RuntimeError("reference variants opened an unapproved GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(policy["childGpuCapBytes"] / info.total_memory, bf16.DEVICE)
    torch.cuda.reset_peak_memory_stats(bf16.DEVICE)
    result = generate(plan, snapshot, out, sealed)
    torch.cuda.synchronize()
    bf16.write(out / "device.json", dict(
        uuid=uuid, ordinal=torch.cuda.current_device(), visible=torch.cuda.device_count(), name=info.name,
        cuda=torch.version.cuda, torch=str(torch.__version__), total_bytes=info.total_memory,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(), **result))


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
