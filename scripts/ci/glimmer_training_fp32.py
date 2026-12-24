"""Manual FP32 activation check of native training. No result is a qualification.

The sealed reference holds two runs of one case on the same BF16 weights: `bf16`
rounds activations to BF16 and `fp32` (the shadow) keeps them in FP32. This runs
the native trainer like the shadow and grades each unit against the shadow.

The criterion below was fixed before any native FP32 run. No useful rigorous bound
exists: worst-case error analysis multiplies a growth factor per layer, and over 52
residual layers and their adjoints that product exceeds the values themselves. The
weaker argument uses the sealed BF16 error as a measurement of that growth:

* To first order one Jacobian carries both kinds of rounding to the output, so it
  cancels in error(native, shadow) / error(bf16, shadow). The ratio of the local
  errors remains. A BF16 activation is rounded with unit 2^-8, FP32 with 2^-24.
* The BF16 run accumulates its products in FP32 and rounds the sum once. An FP32 run
  has only the accumulation error, which depends on the kernel's summation order.
  For n random terms added in sequence it is sqrt(n/2) units of the sum. The longest
  sum is the MLP down projection, n = 19968, which gives 100 units.
* Each unit has one BF16 sample. A normal sample is under a tenth of its standard
  deviation in 8% of draws, so the scale gets a factor of 10.

LIMIT = 2^-16 * 100 * 10 = 0.0153. At or below it, rounding explains the unit. An
error of at least sqrt(LIMIT) = 0.124 is nearer, in log scale, to the BF16 error that
FP32 activations should have removed than to the limit: evidence of a defect. Between
the two the result is unexplained. The random summation and first-order assumptions
are not proved for this decoder.

What the verdicts do not show. The ratios here are estimates, not measurements:

* One hidden BF16 rounding should give a ratio of 0.02 to 0.05, and TF32 matrix
  products up to about 0.12. Both normally grade "unexplained", not "defect". A BF16
  step in every layer should give about 0.2, a "defect". The dtype witness reads layer
  boundaries only and cannot see a step inside a layer, so any cluster of
  "unexplained" units must be investigated.
* A difference at or below about 1% of the BF16 error passes by design.
* Where 32 FP32 ulp exceed LIMIT times the scale, that floor decides. It decides all
  four grpo.kl units, so "rounding" there only excludes defects above about 3.8e-6.
"""
import json
import math

from scripts.ci import glimmer_pass_rules as rules, glimmer_training_artifact as artifact, glimmer_training_rms as rms
from scripts.ci import glimmer_variants_artifact as variants, model_inference_proofs as native

MODE = 'fp32-diagnostic'
SCHEMA = 'glimmer-training-fp32-diagnostic-v1'
POLICIES = {'candle-cuda': ('gpu1',),
            'mlx': ('mlx-nax-cv-validation-bf16-512-v1', 'mlx-nax-bf16-512-v1')}
# The pinned Metal FP32 GEMM reads TF32 operands on NAX. BF16 training never calls it.
ENVIRONMENT = {'candle-cuda': {}, 'mlx': {'MLX_ENABLE_TF32': '0'}}
WITNESS = {'candle-cuda': dict(activations='F32', weights='BF16'),
           'mlx': dict(activations='Float32', weights='Bfloat16')}
LLM = 'crates/llm/'
SOURCES = {
    'candle-cuda': [
        'scripts/ci/glimmer_training_fp32.py', 'scripts/ci/glimmer_pass_rules.py', rms.SCRIPT, 'scripts/ci/glimmer_variants_artifact.py',
        *(LLM+'candle-llm/src/models/'+path for path in (
            'llama.rs', 'llama/glimmer_rms.rs', 'llama/glimmer_sigmoid.rs', 'llama/glimmer_lora.rs',
            'llama/glimmer_training.rs', 'llama/glimmer_training/graph.rs',
            'llama/glimmer_training/objective.rs', 'qwen35/training.rs'))],
    'mlx': [
        'scripts/ci/glimmer_training_fp32.py', 'scripts/ci/glimmer_pass_rules.py', rms.SCRIPT, 'scripts/ci/glimmer_variants_artifact.py',
        'crates/layers/mlx-layers/src/strict_training.rs', 'crates/layers/mlx-layers/src/llm_projection.rs',
        'crates/layers/mlx-layers/src/adapters.rs', 'crates/layers/mlx-layers/src/norm.rs',
        *(LLM+'mlx-llm/src/models/'+path for path in (
            'llama.rs', 'llama/glimmer_training_attention.rs', 'qwen35/training.rs'))],
}

HIDDEN, INNER, LAYERS, VOCAB = 6656, 19968, 52, 202048
LIMIT = rules.FP32_LIMIT
DEFECT = math.sqrt(LIMIT)
FACTOR = 'base_model.model.model.language_model.layers.51.self_attn.v_proj.lora_A.weight'
# The two checks that native BF16 training failed, and the gradient behind the second.
NAMED = ('grpo.kl[2]', 'sft.v.' + FACTOR, 'sft.gradient.' + FACTOR)
VERDICTS = ('rounding', 'unexplained', 'defect')
NOTES = (
    'ratio = native / scale. For a matrix row, scale is its BF16 error. For a scalar, it is the RMS BF16 error '
    'of its field, so ratio differs from native / bf16. Cosine distance uses the squared limits.',
    'decided_by names the limit that set the verdict: the 32 ulp floor or the ratio limit.',
    'The floor decides grpo.kl: "rounding" there only excludes defects above about 3.8e-6.',
    'A difference at or below about 1% of the BF16 error passes by design.',
    'Estimates: one hidden BF16 rounding gives a ratio of 0.02-0.05 and TF32 products up to about 0.12, both '
    'normally "unexplained". Investigate any cluster of "unexplained" units.',
)


def estimate(backend, staged, policy, short=None):
    """Price the BF16 case plus what FP32 activations add. The caps do not change."""
    n = 512
    # The Rust estimates already price a layer's interior and the logits in FP32. Only
    # the saved boundaries double, and each BF16 weight is widened where it is used.
    # Neither backend differentiates frozen weights. Charge two copies of one layer
    # and of the head for allocator reuse and for copies made by a transpose.
    boundaries = (LAYERS + 2) * n * HIDDEN * 2
    layer = 4 * HIDDEN * (3*4096 + 2*256 + 3*INNER)
    head = 4 * HIDDEN * VOCAB
    extra = boundaries + 2 * (layer + head)
    if backend == 'mlx':
        base, cap = short['training_bytes'] + short['post_drop_allowance_bytes'], policy['childFootprintCapBytes']
    else:
        # estimate() in llama/glimmer_training.rs at this length.
        source = sum(size for name, size in staged['file_sizes'].items() if name.endswith('.safetensors'))
        shapes = artifact.spec.factors().values()
        parameters = 4 * sum(map(math.prod, shapes))
        rank = max(map(min, shapes))
        interior = 4*n*(32*HIDDEN + 18*INNER + 16*(4096 + 512) + 3*8*rank) + 8*4*32*n*n
        base = (source + LAYERS*4*HIDDEN*4 + 4*parameters + min(4 << 30, source // 20)
                + boundaries + max(3*parameters + interior, 20*4*64*VOCAB))
        cap = policy['childGpuCapBytes']
    if base + extra > cap:
        raise ValueError('FP32 activations exceed the existing training cap')
    return dict(max_seq_len=n, bf16_bytes=base, layer_weight_bytes=layer, head_weight_bytes=head,
                boundary_bytes=boundaries, fp32_extra_bytes=extra, estimated_peak_bytes=base+extra, cap_bytes=cap)


def grade(name, scalar, shadow, errors, scales):
    """Classify one unit from its errors against the shadow and its BF16 scale.

    decided_by is the limit that applied to the metric furthest over (or nearest to) it.
    """
    floor = artifact.spec.CALIBRATION['fp32_floor']  # The frozen FP32 allowance, 32 ulp.
    if scalar:
        # Losses and policy terms are differences of log probabilities of order one.
        # Norms and clip scales are not, so they get a relative allowance.
        relative = name.split('[')[0].endswith(('.norm', '.clip_scale'))
        floors, powers = [floor * (abs(shadow) if relative else max(1, abs(shadow)))], [1]
    else:
        peak = floor * max(map(abs, shadow))
        floors, powers = [peak, peak, floor**2], [1, 1, 2]  # Cosine distance is quadratic.
    metrics = []
    for error, scale, smallest, power in zip(errors, scales, floors, powers, strict=True):
        limit = max(smallest, LIMIT**power * scale)
        verdict = 0 if error <= limit else 2 if error >= DEFECT**power * scale else 1
        excess = error / limit if limit else math.inf if error else 0
        metrics.append((verdict, excess, 'floor' if limit == smallest else 'ratio'))
    verdict, _, decided_by = max(metrics)
    return dict(verdict=VERDICTS[verdict], decided_by=decided_by, floor=floors)


def compare(primary, shadow, actual):
    rows = {}
    fields = {}
    for name, scalar, (a, b, x) in variants.units([primary, shadow, actual]):
        if not scalar and not any(x):
            raise ValueError('a native FP32 row is zero')
        rows[name] = (scalar, b, variants.unit_errors(x, b, scalar), variants.unit_errors(a, b, scalar))
        if scalar:
            fields.setdefault(name.split('[')[0], []).append(rows[name][3][0])
    report = {}
    for name, (scalar, b, errors, reference) in rows.items():
        scales = reference
        if scalar:
            # One scalar error can be near zero by chance. Its field shares one scale.
            values = fields[name.split('[')[0]]
            scales = [math.sqrt(math.fsum(v*v for v in values) / len(values))]
        report[name] = dict(native=errors, bf16=reference, scale=scales, **grade(name, scalar, b, errors, scales),
                            ratio=[error / scale if scale else None
                                   for error, scale in zip(errors, scales, strict=True)])
    return report


def result(out, context, reference, expected, backend):
    if expected != rms.RECEIPT or context.get('fp32_diagnostic') is not True:
        raise ValueError('wrong FP32 oracle or child context')
    ref = rms.REFERENCE
    if (artifact.verify_directory(reference, ref['source_sha'], ref['run_id'], ref['run_attempt'], ref['gpu'])
            != expected or artifact.sha((reference/'manifest.json').read_bytes()) != context['manifest']):
        raise ValueError('FP32 training reference changed')
    native.unlinked_path(out, out.parent)
    if {p.name for p in out.iterdir()} != {'receipt.json', 'native.f32le', 'fp32.json'}:
        raise ValueError('unexpected FP32 child inventory')
    if artifact.document(rms.read(out/'fp32.json', out, 4096)) != WITNESS[backend]:
        raise ValueError('the decoder did not run FP32 activations on BF16 weights')
    data = rms.read(out/'native.f32le', out, artifact.WIDTH)
    child = artifact.document(rms.read(out/'receipt.json', out, 4096))
    if child != dict(schema='native-glimmer-training-v1', mode='numerical', source=context['source'],
                     manifest=context['manifest'], details=dict(native=artifact.sha(data))):
        raise ValueError('FP32 child source or numerical inventory mismatch')
    actual = artifact.decode(data)
    manifest = json.loads((reference/'manifest.json').read_bytes())
    arithmetic = 'consistent'
    try:
        artifact.check_math(actual, manifest['contract'], manifest['actions'])
    except ValueError as error:
        arithmetic = str(error)  # A fixed message and a field name. No child text.
    units = compare(*(artifact.decode((reference/(role+'.f32le')).read_bytes())
                      for role in artifact.spec.ROLES), actual)
    if len(units) != 175:
        raise ValueError('incomplete FP32 comparison')
    counts = {verdict: sum(row['verdict'] == verdict for row in units.values()) for verdict in VERDICTS}
    return dict(accepted=False, native_sha256=artifact.sha(data), arithmetic=arithmetic,
                criterion=dict(rounding_limit=LIMIT, defect_threshold=DEFECT, notes=NOTES), counts=counts,
                named={name: units[name] for name in NAMED}, units=units)
