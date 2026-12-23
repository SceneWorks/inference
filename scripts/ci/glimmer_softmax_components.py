"""Nonqualifying CUDA softmax experiment. Replay sealed rows without a second GPU job."""
import contextlib
import hashlib
import io
import math
import struct
import zipfile

from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import glimmer_schedule_diagnostic as schedule
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

SCHEMA = 'glimmer-softmax-components-v1'
SCRIPT = 'scripts/ci/glimmer_softmax_components.py'
SOURCES = (SCRIPT, 'scripts/ci/glimmer_schedule_diagnostic.py', 'scripts/ci/glimmer_q8_diagnostic.py',
           'crates/kernels/candle-quant-kernels/src/glimmer_softmax.cu',
           'crates/kernels/candle-quant-kernels/src/glimmer_softmax.rs',
           'crates/llm/candle-llm/src/models/glimmer_source.rs',
           'crates/llm/candle-llm/src/primitives/attention.rs',
           'crates/llm/candle-llm/src/primitives/mod.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/native.rs',
           'crates/llm/candle-llm/src/provider/glimmer/tests/softmax.rs',
           'crates/layers/candle-layers/src/attention.rs',
           'crates/media/candle-gen/vendor/candle-kernels/src/reduce.cu')
ADAPTER = 'glimmer-adapter-native-softmax-gpu0-v1'
QUANT = 'glimmer-w8a16-softmax-gpu1-v2'
QUANT_SCHEMA = 'glimmer-w8a16-softmax-components-v2'
QUANT_SOURCES = SOURCES + (
    'crates/llm/candle-llm/src/models/llama.rs',
    'crates/llm/candle-llm/src/models/llama/glimmer_components.rs',
    'crates/llm/candle-llm/src/device.rs',
    'crates/llm/candle-llm/src/provider.rs',
    'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/mod.rs',
    'crates/media/candle-gen/vendor/candle-core/src/cuda_backend/workspace.rs',
)
QUANT_CAP = 52 << 20
# Failed ordinary run, original first frozen rejection, and separately
# authenticated reciprocal/physical 32 MiB A/B/A comparison on f7d.
CURRENT = (51353499487, '662532e19ce5aceff1bb590a5a01dde9732f73638395846e3636f82aa46c950b')
MISS = 'window.tap49 native row 4: max_abs 3.5 > 3.18670654296875'
HISTORICAL = (51344758536, 'd86c006c58d82f4a12f45143a1bc85a67da9c03ca62e7a7b8f7447f6464f5902')
WORKSPACE_SHA = '89e745f5e014f5de72adcc5977430d76300ffe805397a665aa043176a93b61e1'
PHYSICAL = ('physical-stock', 'physical-division')
ARMS = ('stock', 'division')
# Historical adapter v1 binds the sorted short/tool row digests.
# W8A16 v2 instead requires exact reproduction of the original first miss.
# "stock" names the Candle reciprocal primitive, "division" the rejected
# W8A16 baseline from 51353499487. Only window tests the physical ring mask.
STOCK = {
    'bf16': 'a447bd0cd6d9ebf17e39e3d551bda4e40f76f0b95c08189e7347d16156941c1e',
}
# Previously authenticated diagnostic.json bytes. Both include the exact
# original teacher hashes and matched rows. There is no BF16 short capture.
MATCHED = {
    'bf16': (51322152006, 'ddf45e6b9e2fbcb7e89be22bc95e6cc3bdd93c397f05e078096f42bb41317bf3'),
    'candle_q8': (51322152254, '316aebc171488fa55d8e5eee56eea13098719c6a30295f6fac12062473f3316c'),
}


def request(source, build):
    from scripts.ci import glimmer_q8_diagnostic as q8

    common = dict(source_sha=source, backend='candle-cuda', build=build, download_missing=True,
                  layer_residency='resident', offload_policy='resident', bf16_reference=dict(q8.BF16))
    if build == 'bf16':
        return dict(common, selection='glimmer-adapter-native', policy=ADAPTER, mode='native-bf16kv',
                    adapter_origin='bf16', adapter_digest=q8.adapter.fmt.FIXTURE_DIGESTS['bf16'],
                    base_reference=dict(q8.BF16), adapter_reference=dict(q8.ADAPTED),
                    draft_tier=None, draft_reference=None, adapted_bf16_reference=None)
    if build == 'candle_q8':
        return dict(common, selection='glimmer-quant-native', policy=QUANT, mode='w8a16-bf16kv',
                    quant_reference=dict(schedule.Q8))
    raise ValueError('wrong native softmax diagnostic target')


def validate_request(req):
    if canonical(req) != canonical(request(req['source_sha'], req['build'])):
        raise ValueError('softmax diagnostic requires the exact frozen pair and placement')


def cases(build='bf16'):
    by_name = {c['name']: c for c in raw.cases()}
    for name in (('short', 'window', 'tool') if build == 'candle_q8' else ('short', 'tool')):
        case = by_name[name]
        chunks = schedule.geometry(case)['chunks']
        if not 32 <= chunks[0] <= sum(chunks) <= (2367 if name == 'window' else 2048):
            raise ValueError('outside the FP32 warp comparator')
        yield case, chunks


def sample_shapes(build):
    for case, chunks in cases(build):
        for i, q in enumerate(chunks):
            end = sum(chunks[:i+1])
            stem = f"{case['name']}.{i}"
            if build == 'bf16':
                yield stem, q, end, 0
                continue
            # Final query of head zero. A local prefill still sees the
            # masked 2303-row ring. Singleton decode sees 2048 legal keys.
            local = min(end, 2048 if q == 1 else 2303)
            yield stem + '.0', 1, local, max(0, local-2048)
            yield stem + '.3', 1, end, 0
            if q == 1 and case['name'] == 'window':
                yield stem + '.physical', 1, 2303, 255


def arms(case):
    return ARMS + PHYSICAL if case['name'] == 'window' else ARMS


def inventory(build='bf16'):
    sizes = {}
    for case, _ in cases(build):
        for key, shape in raw.matrix_shapes(case).items():
            for arm in arms(case):
                sizes[f"{case['name']}.{key}.{arm}.f32le"] = 4 * math.prod(shape)
    for stem, q, k, _ in sample_shapes(build):
        for key in ('scores', 'operands', *ARMS):
            sizes[f'{stem}.{key}.f32le'] = 4 * q * (k + (key == 'operands'))
    return sizes


def names(build='bf16'):
    from scripts.ci import glimmer_native as native

    return ((native.BASE_OUTPUTS - {'rows/native.json'}) | {'rows/runtime.json', 'diagnostic.json'}
            | {'rows/' + key for key in inventory(build)})


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def operands(values, stock, division, *, max_width=2048):
    """Replay *the same* expf and reduction operands. No host exp approximation."""
    exps, total = values[:-1], values[-1]
    if max(exps) != 1 or min(exps) < 0 or not 32 <= len(exps) <= max_width:
        raise ValueError('invalid exponential row')
    lanes = [0.] * 32
    for j, value in enumerate(exps):
        lanes[j % 32] = f32(lanes[j % 32] + value)
    for mask in (16, 8, 4, 2, 1):
        lanes = [f32(lanes[i] + lanes[i ^ mask]) for i in range(32)]
    if total != lanes[0]:
        raise ValueError('division denominator differs from the FP32 warp reduction')
    inverse = f32(1. / total)
    changed = stock_misses = 0
    for e, a, b in zip(exps, stock, division, strict=True):
        if not 0 <= a <= 1 or b != f32(e / total):
            raise ValueError('unexpected probability or incorrect FP32 division')
        stock_misses += a != f32(e * inverse)
        changed += a != b
    return changed, stock_misses


def samples(folder, build='bf16'):
    result = {}
    for stem, q, k, masked in sample_shapes(build):
        with contextlib.ExitStack() as stack:
            files = [stack.enter_context((folder / f'{stem}.{key}.f32le').open('rb'))
                     for key in ('scores', 'operands', *ARMS)]
            changed = misses = 0
            for _ in range(q):
                scores, values, stock, division = [raw.row(f, width) for f, width in zip(files, (k, k+1, k, k), strict=True)]
                if build == 'candle_q8' and (any(v != f32(-1e30) for v in scores[:masked])
                        or any(v <= f32(-1e30) for v in scores[masked:]) or any(values[:masked])):
                    raise ValueError('wrong Glimmer local mask')
                if values[max(range(k), key=scores.__getitem__)] != 1.:
                    raise ValueError('score peak differs from numerator')
                count, mismatch = operands(values, stock, division, max_width=2367 if build == 'candle_q8' else 2048)
                changed += count
                misses += mismatch
            result[stem] = dict(shape=[q, k], changed=changed, reciprocal_replay_mismatches=misses)
    return result


def workspace_identity(files):
    # For short and tool the physical and legal intervals coincide.
    # Matching here tests whether the historical comparison transferred to
    # the new private handle. A different hash rules out that attribution.
    def original(name, key):
        arm = 'physical-stock' if name == 'window' else 'stock'
        return files[f'rows/{name}.{key}.{arm}.f32le']

    ordered = sorted((case['name'], key) for case, _ in cases('candle_q8') for key in raw.matrix_shapes(case))
    value = hashlib.sha256(''.join(original(*pair) for pair in ordered).encode('ascii')).hexdigest()
    return dict(f7d=HISTORICAL, historical_replay_sha256=value, historical_exact=value == WORKSPACE_SHA)


def verify_baseline(rows, anchor, base):
    # Replay the original direct-division arm against every original gate up
    # to the exact observed failure. An earlier failure is not a reproduction.
    for case, _ in cases('candle_q8'):
        for key, shape in raw.matrix_shapes(case).items():
            path = rows / f"{case['name']}.{key}.division.f32le"
            try:
                raw.verify_native_rows(path, anchor, case, key, shape, base)
            except ValueError as error:
                if (case['name'], key) == ('window', 'tap49') and str(error) == MISS:
                    return
                raise ValueError('different first failure on the W8A16 division baseline') from error
    raise ValueError('missing original W8A16 rejection')


def evidence(out, doc):
    from scripts.ci import glimmer_native as native

    build = doc['request']['build']
    validate_request(doc['request'])
    files = native.proof_files(out)
    files.pop('diagnostic.json', None)
    if (set(files) != names(build) - {'diagnostic.json'} or (out / 'receipt.json').exists()
            or any((out / 'rows' / key).stat().st_size != size for key, size in inventory(build).items())
            or (out / 'plan.json').read_bytes() != canonical(doc)):
        raise ValueError('unexpected diagnostic raw inventory or plan')
    runtime = raw.read_json(out / 'rows/runtime.json')
    native.quant_native.verify_identity(doc, runtime)
    if build == 'candle_q8':
        if sum((out / p).stat().st_size for p in files) > QUANT_CAP:
            raise ValueError('W8A16 control exceeds archive bound')
        if type(runtime.get('workspace_bytes')) is not int or runtime['workspace_bytes'] != 32 << 20:
            raise ValueError('wrong W8A16 workspace')
        return dict(files=files, samples=samples(out / 'rows', build), runtime=runtime,
                    prior_native=CURRENT, expected_first_failure=MISS, prior_schedule=MATCHED[build],
                    **workspace_identity(files))
    native.verify_pair(doc, runtime)
    keys = sorted(f"rows/{c['name']}.{key}.stock.f32le" for c, _ in cases() for key in raw.matrix_shapes(c))
    hashes = ''.join(files[k] for k in keys)
    stock = hashlib.sha256(hashes.encode('ascii')).hexdigest()
    return dict(files=files, samples=samples(out / 'rows'), runtime=runtime, stock_sha256=stock,
                stock_exact=stock == STOCK[build], prior_native=schedule.NATIVE[build], prior_schedule=MATCHED[build])


def seal(out, doc, run, attempt, **execution):
    report = evidence(out, doc)
    schema = QUANT_SCHEMA if doc['request']['build'] == 'candle_q8' else SCHEMA
    write(out / 'diagnostic.json', dict(schema=schema, accepted=False, run_id=run, run_attempt=attempt,
                                         **execution, **report))
    if schema == QUANT_SCHEMA:
        if sum((out / p).stat().st_size for p in names('candle_q8')) > QUANT_CAP:
            raise ValueError('oversized W8A16 control')
        print(dict(accepted=False, diagnostic=schema, run_id=run, historical_exact=report['historical_exact']))
    else:
        print(dict(accepted=False, diagnostic=schema, run_id=run, stock_exact=report['stock_exact']))


def compare(rows, build, base, anchor, matched):
    """Offline only, after verification. Keep original gates and every missed row."""
    from scripts.ci import glimmer_adapter_reference_artifact as peft

    run, expected = MATCHED[build]
    path = matched / 'diagnostic.json'
    if digest(path) != expected:
        raise ValueError('wrong matched schedule diagnostic')
    receipt = raw.read_json(path)
    if receipt['run_id'] != run or receipt['accepted'] is not False:
        raise ValueError('wrong matched schedule provenance')
    adapter = raw.read_json(anchor / 'manifest.json')['request'] if build == 'bf16' else None
    result = {}
    for case, _ in cases(build):
        for key, shape in raw.matrix_shapes(case).items():
            label = f"{case['name']}.{key}"
            full = {tag: anchor / f'{label}.{tag}.f32le' for tag in schedule.TAGS}
            controls = dict(full=full)
            if label in receipt['matrices']:
                controls['matched'] = {tag: matched / ('matched.' + p.name) for tag, p in full.items()}
                for phase, paths in controls.items():
                    if any(digest(p) != receipt['matrices'][label][tag][phase] for tag, p in paths.items()):
                        raise ValueError('wrong sealed full or matched raw matrix')
            elif not (adapter and case['name'] == 'short'):
                raise ValueError('missing matched controls')
            limits = raw.analyze_matrix(full['primary'], full['shadow'], shape)[0]
            result[label] = dict(original_limits=limits)
            for arm in arms(case):
                candidate = rows / f'{label}.{arm}.f32le'
                retained = {phase: {tag: schedule.compare(p, candidate, shape) for tag, p in paths.items()}
                            for phase, paths in controls.items()}
                try:
                    gate = (peft.verify_native_rows(candidate, anchor, adapter, case, key, shape, base, None)
                            if adapter else raw.verify_native_rows(candidate, anchor, case, key, shape, base))
                except ValueError as error:
                    # No numerical failure may be mistaken for a qualifying receipt.
                    gate = dict(failure=str(error))
                    if key == 'logits':
                        baseline = base / f"{label}.bf16.f32le"
                        cross = raw.analyze_matrix(candidate, full['shadow'], shape, baseline, case['forced_ids'])[3]
                        gate['unadapted_delta' if adapter else 'bf16_fidelity'] = cross
                result[label][arm] = dict(native_gate=gate, **retained)
    quality = {}
    for arm in (ARMS + PHYSICAL if build == 'candle_q8' else ARMS):
        # Only logits have an unadapted BF16 counterpart among these text matrices.
        selected = []
        for case, _ in cases(build):
            record = dict(case)
            for key in raw.matrix_shapes(case):
                actual = arm if arm in arms(case) else arm.removeprefix('physical-')
                record[key] = dict(result[f"{case['name']}.{key}"][actual]['native_gate'])
                if record[key].get('bf16_fidelity') is None:
                    record[key].pop('bf16_fidelity', None)
            selected.append(record)
        try:
            quality[arm] = peft.decisions(adapter, selected) if adapter else raw.fidelity_decision(build, selected)
        except ValueError as error:
            quality[arm] = dict(failure=str(error))
    return dict(matrices=result, selected_case_quality=quality)


def replay(out, doc, run, attempt, base, anchor, matched):
    from scripts.ci import glimmer_native as native

    report = raw.read_json(out / 'diagnostic.json')
    build = doc['request']['build']
    schema = QUANT_SCHEMA if build == 'candle_q8' else SCHEMA
    expected = dict(schema=schema, accepted=False, run_id=run, run_attempt=attempt, **evidence(out, doc))
    if canonical({k:report[k] for k in expected}) != canonical(expected) or (build == 'bf16' and not expected['stock_exact']):
        raise ValueError('wrong softmax diagnostic receipt or original stock baseline')
    native.replay_execution(out, doc, report)
    if build == 'bf16':
        native.verify_loaded(doc, report['input_assessment'], report['paths'])
        bindings = native.reference_binding(doc, dict(bf16_reference=base, base_reference=base,
                                                       adapter_reference=anchor, adapted_bf16_reference=None))
    else:
        native.quant_native.verify_loaded_shards(doc, report['input_assessment'], report['paths']['model'])
        bindings = native.quant_native.reference_binding(doc, anchor, base)
    if report['bindings'] != bindings:
        raise ValueError('wrong independent reference binding')
    details = {}
    if build == 'candle_q8':
        verify_baseline(out / 'rows', anchor, base)
        details = dict(reproduced=MISS, **workspace_identity(expected['files']))
    return dict(accepted=False, diagnostic_only=True, **details, run_id=run, run_attempt=attempt,
                source=doc['source'], request=doc['request'], receipt_sha256=digest(out / 'diagnostic.json'),
                samples=expected['samples'], **compare(out / 'rows', build, base, anchor, matched))


def fetch_and_compare(coordinate, out, build, base, anchor, matched):
    from scripts.ci import glimmer_native as native

    native.adapter_ctrl.validate_coordinate(coordinate)
    source, run, attempt, aid = (coordinate[k] for k in ('source_sha', 'run_id', 'run_attempt', 'artifact_id'))
    req = request(source, build)
    doc = native.plan('adapter', req, source) if build == 'bf16' else native.quant_native.plan(req, source)
    actual = native.bf16_art.api(f'runs/{run}/attempts/{attempt}')
    meta = native.bf16_art.api(f'artifacts/{aid}')
    if ((actual['id'], actual['run_attempt'], actual['head_sha'], actual['event'], actual['path'],
         actual['status'], actual['conclusion']) != (run, attempt, source, 'workflow_dispatch',
                                                    native.CALLER, 'completed', 'success')
            or actual['head_repository']['full_name'].lower() != 'sceneworks/inference'
            or meta['id'] != aid or meta['expired'] is not False
            or meta['workflow_run']['id'] != run or meta['workflow_run']['head_sha'] != source
            or meta['name'] != f'glimmer-softmax-components-{source}-{run}-{attempt}'
            or meta['digest'] != 'sha256:' + coordinate['artifact_sha256']):
        raise ValueError('wrong softmax diagnostic Actions provenance')
    data = native.archive_bytes(aid)
    if hashlib.sha256(data).hexdigest() != coordinate['artifact_sha256']:
        raise ValueError('wrong diagnostic archive hash')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        allowed = names(build)
        if (set(archive.namelist()) != allowed or len(archive.infolist()) != len(allowed)
                or sum(f.file_size for f in archive.infolist()) > (QUANT_CAP if build == 'candle_q8' else native.MAX_ARCHIVE)):
            raise ValueError('unexpected diagnostic archive')
        out.mkdir()
        (out / 'rows').mkdir()
        for name in allowed:
            (out / name).write_bytes(archive.read(name))
    return replay(out, doc, run, attempt, base, anchor, matched)
