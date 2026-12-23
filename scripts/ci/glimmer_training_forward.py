"""Bounded, nonqualifying CUDA comparison against the original Glimmer training oracle."""
import math
import os
from pathlib import Path
import shutil
import sys
from contextlib import contextmanager

from scripts.ci import glimmer_training_artifact as artifact, glimmer_training_rms as rms
from scripts.ci import glimmer_model_snapshot as snapshots, glimmer_quant_native as guard
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.ci.model_proof_resources import shared_owned_completion
from scripts.media_campaign_supervisor import canonical, load_policy

MODE = 'forward-diagnostic'
SCHEMA = 'glimmer-training-forward-diagnostic-v3'
TEACHER = 'scripts/ci/glimmer_training_forward_teacher.py'
SOURCES = [
    TEACHER, 'scripts/ci/glimmer_training_forward.py', rms.SCRIPT,
    '.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt',
    'scripts/ci/real-weights/candle-llm/install-reviewed-cpython-3-12.cmd',
    'crates/llm/candle-llm/src/models/llama.rs',
    *('crates/llm/candle-llm/src/models/llama/' + f for f in (
        'glimmer_training.rs', 'glimmer_training/forward.rs', 'glimmer_training/graph.rs',
        'glimmer_training/objective.rs', 'glimmer_rms.rs', 'glimmer_sigmoid.rs')),
    'crates/kernels/candle-quant-kernels/src/glimmer_softmax.cu',
    'crates/llm/candle-llm/src/glimmer_parity/components.rs',
    'scripts/ci/glimmer_w8a16_workspace.py',
    *('crates/kernels/candle-quant-kernels/src/' + f for f in (
        'glimmer_rms.cu', 'glimmer_rms.rs', 'glimmer_rms_diagnostic.cu')),
    *('crates/llm/candle-llm/src/' + f for f in (
        'device.rs', 'provider.rs', 'provider/glimmer.rs', 'provider/glimmer/tests.rs',
        'provider/glimmer/tests/workspace.rs', 'models/llama/glimmer_rms/diagnostic.rs',
        'models/llama/glimmer_training/forward/controls.rs')),
    'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/mod.rs',
    'crates/media/candle-gen/vendor/candle-nn/src/linear.rs',
    'crates/layers/candle-layers/src/llm_projection.rs',
    'crates/llm/candle-llm/src/primitives/nn.rs',
]
# Original GPU1 numerical execution 51353110466/1, stock direct-division path.
# Diagnose only that exact rejection. A change (even a pass) requires a new baseline.
STOCK = 'a44755ecd1c1605d9641dd344e067df9489586560b4ca9858cb0fe8f26858a95'
FAILURES = [[i, 0] for i in (12, 19, 24, 28, 35, 48, 49, 51, 53, 58, 59, 60, 62, 67,
                            83, 85, 91, 99, 106, 107, 115, 117, 123, 132, 142)]
# Full residual rows, active tail rows and original archive key in exact native order.
CASES = {'sft': (169, 15, 'sft.logits'), 'base': (159, 1, 'grpo.base'), 'grpo': (159, 1, 'grpo.logits')}


def elements(case):
    rows, active, _ = CASES[case]
    return {**{str(i): rows * 6656 for i in range(53)}, 'norm': active * 6656,
            'head': active * artifact.spec.VOCAB}


# Keep all original observations identical to authenticated diagnostic
# 51363493613/1. Finer controls cover only the 159-token unadapted layer 0.
PRIOR_BOUNDARIES = 'b60f8d82cf7c752cdd33b670796d92933b9d7a42443f033b0e1b7520769a5c8d'
PRIOR_COMPARISONS = '0aa322d2cfe0d6ce7219852f96941666e549dc8c4c0e0a6b58c1207548c29d5e'
BF16 = {name: 159 * width for width, sites in (
    (6656, 'norm o post_attn residual pre_ff down post_ff'),
    (4096, 'q q_norm q_scaled q_rope attention gate gate_sigmoid o_in'),
    (256, 'k k_norm k_rope v'), (19968, 'mlp_gate silu up down_in'))
    for name in sites.split()}
# Masked scores, probabilities and value products before the BF16 store.
FP32 = {name+str(index): 32 * rows * (128 if name == 'pv' else length)
        for index, (rows, length) in enumerate(((128, 128), (31, 159)))
        for name in ('scores', 'prob', 'pv')}


def _original():
    return {f'{case}.{key}': n * 2 for case in CASES for key, n in elements(case).items()}


def _layer_zero():
    return _original() | {f'base.l0.{k}': n * width for width, fields in ((2, BF16), (4, FP32))
                          for k, n in fields.items()}


# CUDA 51374272577/1 reproduced every original row and pinned the
# first block's real operands. No interpretation if that stock run drifts.
LAYER_BOUNDARIES = '4631297e1f86203713f931b6442255367e8930458e4247cbe5a13ad7642e53db'
LAYER_COMPARISONS = '955495bb0879f42907ba4d7eb6b5337b9f9400b89efa86494ae498f99d6bfa5e'
PROJECTIONS = ('q', 'k', 'v', 'gate')
RMS_ROWS = dict(norm=159, post_attn=159, pre_ff=159, post_ff=159, q_norm=159*32, k_norm=159*2)
GEMM = {f'gemm.{arm}.{api}.{key}': BF16[key] for key in PROJECTIONS
        for arm in ('stock', 'workspace', 'restored') for api in ('strided', 'single')}
RMS32 = {f'rms.{key}.{arm}.{field}': rows if field == 'scale' else BF16[key]
         for key, rows in RMS_ROWS.items() for arm in ('stock', 'vector') for field in ('scale', 'weighted')}
RMS16 = {f'rms.{key}.vector.bf16': BF16[key] for key in RMS_ROWS}
HANDLE = 'base.handle.json'


def _members():
    return _layer_zero() | {HANDLE: 1024} | {
        'base.'+key: count * size for size, fields in ((2, GEMM | RMS16), (4, RMS32))
        for key, count in fields.items()}


def check_native(hashes, state):
    from scripts.ci.glimmer_w8a16_workspace import verify_handle
    verify_handle(state)
    if state['config'] != ':4096:8' or state['tf32_override'] != '0':
        raise ValueError('unexpected training cuBLAS environment')
    if artifact.sha(canonical({k: hashes[k] for k in _layer_zero()})) != LAYER_BOUNDARIES:
        raise ValueError('original first block operands changed')
    for key in PROJECTIONS:
        if hashes[f'base.gemm.stock.strided.{key}'] != hashes[f'base.l0.{key}']:
            raise ValueError('stock BF16 projection replay changed')
        for api in ('strided', 'single'):
            if hashes[f'base.gemm.stock.{api}.{key}'] != hashes[f'base.gemm.restored.{api}.{key}']:
                raise ValueError('restored BF16 projection changed')


def check_comparison(layer, comparisons):
    check_layer_zero(layer)
    if artifact.sha(canonical(layer)) != LAYER_COMPARISONS:
        raise ValueError('original first block comparison changed')
    expected = {key: count for key, count in (GEMM | RMS32 | RMS16).items()
                if not key.startswith('gemm.restored.')}
    if not isinstance(comparisons, dict) or comparisons.keys() != expected.keys():
        raise ValueError('missing source controls')
    for key, count in expected.items():
        row = comparisons[key]
        if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not 0 <= row[0] <= count
                or type(row[1]) is not float or not math.isfinite(row[1]) or not 0 <= row[1] <= 1
                or (not row[0] and row[1] != 0.)):
            raise ValueError('invalid primitive comparison')
    if any(comparisons[f'gemm.stock.strided.{name}'] != layer[name][1:] for name in PROJECTIONS):
        raise ValueError('stock strided projection comparison changed')


def preflight(out):
    size = sum(_members().values())
    if size != 475_622_992 or shutil.disk_usage(out).free < (1 << 30) + size + artifact.WIDTH:
        raise ValueError('insufficient disk for private native traces')


def check_layer_zero(comparisons):
    fields = BF16 | FP32 | {'output': 159 * 6656}
    if not isinstance(comparisons, dict) or comparisons.keys() != fields.keys():
        raise ValueError('incomplete layer-zero controls')
    for name, count in fields.items():
        result = comparisons[name]
        if (not isinstance(result, list) or len(result) != 3
                or any(type(n) is not int or not 0 <= n <= count for n in result[:2])
                or type(result[2]) not in (float, int) or not math.isfinite(result[2]) or not 0 <= result[2] <= 1
                or (not result[1] and result[2] != 0)):
            raise ValueError('invalid layer-zero control')
    if comparisons['norm'][0] != comparisons['norm'][1] or comparisons['output'][0] != 155481:
        raise ValueError('original layer-zero input or output changed')


def _discard(root, out, original):
    trace = out / 'boundaries'
    native.unlinked_path(trace, root)
    if not os.path.samestat(out.stat(), original):
        raise ValueError('training output replaced')
    if not trace.exists():
        return
    # Only the enumerated files created by this run, including partial
    # writes on a failed child. Never recurse or follow an unknown entry.
    for name, size in _members().items():
        path = trace / name
        native.unlinked_path(path, root)
        if path.exists():
            if not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > size:
                raise ValueError('unsafe boundary cleanup')
            path.unlink()
    trace.rmdir()  # refuses any unexpected members


@contextmanager
def disposable(root, out):
    """Own only this attempt's observation files, until both processes are gone."""
    native.unlinked_path(out, root)
    if out.name != 'training' or not out.is_dir() or any(out.iterdir()):
        raise ValueError('expected fresh training output')
    original = out.stat()
    terminal = True

    def run(argv, *args, **kwargs):
        nonlocal terminal

        def on_admission(_policy):
            nonlocal terminal
            # guarded resolves the command after the lease is granted.
            # A refused teacher claim cannot leave an active reader.
            terminal = False
            return argv

        try:
            watch = guarded(on_admission, *args, **kwargs)
        except BaseException as error:
            terminal = terminal or shared_owned_completion(
                {'owned_execution_completion': getattr(error, 'owned_completion', None)})
            raise
        terminal = shared_owned_completion(watch['device_claim'])
        if not terminal:
            raise ValueError('missing closed CUDA process tree')
        return watch

    def cleanup():
        if not terminal:
            return 'retained-completion-unverified'
        _discard(root, out, original)
        return None

    try:
        yield run
    except BaseException as error:
        try:
            reason = cleanup()
        except Exception:
            reason = 'cleanup-refused-or-incomplete'
        if reason:
            # The caller reports only the primary exception type. Emit a
            # fixed status here, without any path or secondary error text.
            message = 'forward boundaries=' + reason
            error.add_note(message)
            try:
                print(message, file=sys.stderr, flush=True)
            except Exception:
                pass
        raise
    else:
        reason = cleanup()
        if reason:
            raise ValueError('forward boundaries=' + reason)


def inventory(out):
    trace = out / 'boundaries'
    native.unlinked_path(trace, out)
    files = _members()
    if {p.name for p in trace.iterdir()} != files.keys():
        raise ValueError('unexpected forward trace members')
    hashes = {}
    for name, size in files.items():
        raw = rms.read(trace / name, out, size)
        if name != HANDLE and len(raw) != size:
            raise ValueError('wrong BF16 trace shape')
        hashes[name] = artifact.sha(raw)
    return hashes


def stock(out, context, reference, expected, matrix_failures):
    if (expected != rms.RECEIPT or context.get('forward_diagnostic') is not True
            or {p.name for p in out.iterdir()} != {'native.f32le', 'receipt.json', 'boundaries'}):
        raise ValueError('wrong forward diagnostic identity')
    child = artifact.document(rms.read(out / 'receipt.json', out, 4096))
    data = rms.read(out / 'native.f32le', out, artifact.WIDTH)
    if artifact.sha(data) != STOCK or child != dict(schema='native-glimmer-training-v1',
            source=context['source'], mode='numerical', manifest=context['manifest'], details=dict(native=STOCK)):
        raise ValueError('stock numerical result did not reproduce')
    ref = rms.REFERENCE
    args = (reference, ref['source_sha'], ref['run_id'], ref['run_attempt'], ref['gpu'])
    if artifact.verify_directory(*args) != expected or digest(reference / 'manifest.json') != context['manifest']:
        raise ValueError('wrong original training oracle')
    try:
        artifact.checked_result(*args, native=data)
    except ValueError as error:
        if not str(error).startswith('grpo.reference: scalar error '):
            raise
    else:
        raise ValueError('expected the original GPU1 rejection')
    result = matrix_failures(reference, expected, data, include_ratios=True)
    if result['failed_rows'] != FAILURES or result['matrix_rows'] != 145 or len(result['ratios']) != 145:
        raise ValueError('stock matrix rejection changed')
    return dict(accepted=False, native_sha256=STOCK, first_failed_field=4, **result)


def teacher_rows(reference):
    receipt = rms.read(reference / 'receipt.json', reference, artifact.MAX_BYTES)
    manifest = rms.read(reference / 'manifest.json', reference, artifact.MAX_BYTES)
    data = rms.read(reference / 'bf16.f32le', reference, artifact.WIDTH)
    if (artifact.sha(receipt) != rms.RECEIPT or artifact.sha(manifest) != artifact.document(receipt)['manifest_sha256']
            or artifact.sha(data) != artifact.document(manifest)['sha256']['bf16']):
        raise ValueError('wrong teacher checkpoint')
    return artifact.decode(data)


def check_controls(control, targets):
    if not isinstance(control, dict) or control.keys() != CASES.keys():
        raise ValueError('incomplete training histories')
    for case, (_, rows, key) in CASES.items():
        expected = dict(elements(case), logits=rows * artifact.spec.VOCAB)
        trace = control[case]
        if (trace.keys() != {'teacher_logits_sha256', 'comparisons'}
                or trace['teacher_logits_sha256'] != artifact.sha(targets[key].tobytes())
                or trace['comparisons'].keys() != expected.keys()):
            raise ValueError('original teacher logits or boundaries changed')
        for field, count in expected.items():
            # Each pair reports differing elements, first against the full
            # teacher and then against teacher math on the native input.
            pair = trace['comparisons'][field]
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(n) is not int or not 0 <= n <= count for n in pair)):
                raise ValueError('invalid forward difference count')
            if field == '0' and pair[0] != pair[1]:
                raise ValueError('embedding lacks the common token input')
        keys = [str(i) for i in range(53)] + ['norm', 'head', 'logits']
        for a, b in zip(keys, keys[1:]):
            before, after = (trace['comparisons'][k] for k in (a, b))
            if not before[0] and after[0] != after[1]:
                raise ValueError('same input control changed a matching operand')


def teacher(doc, work, snapshot, result, run):
    root = artifact.spec.ROOT
    out, ref = work / 'training', work / 'reference'
    hashes = inventory(out)
    if artifact.sha(canonical({k: hashes[k] for k in _original()})) != PRIOR_BOUNDARIES:
        raise ValueError('original stock residuals changed')
    state = rms.read(out / 'boundaries' / HANDLE, out, 1024)
    if artifact.sha(state) != hashes[HANDLE]:
        raise ValueError('changed device control')
    state = artifact.document(state)
    check_native(hashes, state)
    policy = load_policy(work / 'policy.json')
    if policy.sha256 != artifact.sha(canonical(doc['policy'])) or doc['policy']['backend'] != 'windows-cuda':
        raise ValueError('teacher requires the same physical GPU and policy')
    env = offline_environment()
    for key in ('PYTHONPATH', 'HF_TOKEN_PATH', 'HF_HOME', 'HF_MODULES_CACHE', 'HF_HUB_CACHE',
                'PYTORCH_NO_CUDA_MEMORY_CACHING', 'PYTORCH_CUDA_ALLOC_CONF', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        env.pop(key, None)
    env.update(PYTORCH_ALLOC_CONF='backend:native', CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
    temp = Path(env['RUNNER_TEMP'])
    python = temp / f"glimmer-forward-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}" / 'Scripts/python.exe'
    native.unlinked_path(python, temp)
    argv = [str(python), '-I', str(root / TEACHER), str(work), str(snapshot)]
    # Native supervision has already verified root exit, process-tree
    # completion and lease release. This child must acquire its own lease.
    audit = native.owned_output(work / 'teacher-audit', work)
    watch = run(argv, 'candle-cuda', policy, audit, env, label='teacher')
    guard.verify_supervision(doc, watch, argv)
    write(audit / 'supervision.json', watch)
    snapshots.verify_bf16_bytes(doc, snapshot)
    if (inventory(out) != hashes or digest(out/'native.f32le') != STOCK
            or artifact.document((work / 'plan.json').read_bytes()) != doc):
        raise ValueError('forward input or source changed')
    packet = artifact.document(rms.read(work/'teacher.json', work, 65536))
    uid = doc['policy']['cudaDeviceUuid']
    if (packet.keys() != {'device', 'controls', 'hashes', 'layer_zero', 'primitive'} or packet['hashes'] != hashes
            or canonical(packet['device']) != canonical(dict(uuid=uid, ordinal=0, visible=1,
                    torch=artifact.spec.CONDITIONS['torch'], cuda='13.0', peak_bytes=packet['device']['peak_bytes']))
            or type(packet['device']['peak_bytes']) is not int
            or not 59_553_253_376 <= packet['device']['peak_bytes'] <= policy.child_gpu_cap_bytes):
        raise ValueError('unverified teacher process or native boundaries')
    check_controls(packet['controls'], teacher_rows(ref))
    if artifact.sha(canonical(packet['controls'])) != PRIOR_COMPARISONS:
        raise ValueError('original teacher comparisons changed')
    check_comparison(packet['layer_zero'], packet['primitive'])
    result.update(teacher=packet['controls'], device=packet['device'], base_layer_zero=packet['layer_zero'],
                  handle=state, primitive=packet['primitive'],
                  boundaries_sha256=artifact.sha(canonical(hashes)),
                  teacher_supervision_sha256=artifact.sha(canonical(watch)))
