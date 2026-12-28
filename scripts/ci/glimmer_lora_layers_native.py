"""Native run, grading and receipt of the LoRA layer check on BF16 and INT4 (SW-7687).

The method is crates/llm/testdata/glimmer/lora_layers_v1.md. The ordinary adapter profile starts this check through its own
policies. The same file, run as a script, is the guarded PyTorch child that grades the capture. It also says what the
whole-model limits still decide in the ordinary adapter and combined proofs of the four components.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci import glimmer_adapter_reference_artifact as adapter_art, glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_pass_rules_native as pass_rules, glimmer_variants_artifact as variants
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import canonical, load_policy

FIELD = 'lora_layers'
SCRIPT = 'scripts/ci/glimmer_lora_layers_native.py'
MARKER = 'Glimmer LoRA layer check graded'
ARTIFACT = 'glimmer-lora-layers'
FULL = 'GLIMMER_LORA_LAYERS_FULL'
CUDA, MLX = 'glimmer-adapter-native-lora-layers-gpu', 'glimmer-adapter-native-lora-layers-mlx-nax'
ROUTES = {f'{CUDA}0-v1': 'gpu0-v1', f'{CUDA}1-v1': 'gpu1-v1', f'{MLX}-v1': 'mlx-nax', f'{MLX}-cv-validation-v1': 'mlx-nax-cv-validation'}
DEADLINE = 7200  # Seconds for each of the two guarded processes, as in the NVFP4 check.
TORCH = {'candle-cuda': '2.11.0+cu130', 'mlx': '2.11.0'}
REPORT_BYTES = 32 << 20
KEPT = 20  # Refused places whose operands are published.
RUST = tuple(f'crates/llm/{name}.rs' for name in (
    'mlx-llm/src/models/llama/glimmer_components/steps', 'mlx-llm/src/provider/glimmer_draft_proof/lora_layers',
    'candle-llm/src/models/llama/glimmer_components/steps', 'candle-llm/src/provider/glimmer/tests/lora_layers',
    'candle-llm/src/provider/glimmer/tests/native'))
EXECUTION = {'compiled', 'executable_sha256', 'toolchain', 'build_preparation', 'discovery', 'discovery_argv', 'supervision',
             'body_argv', 'execution', 'input_assessment'}


class Tables:
    """glimmer_lora_layers, imported when it is first used.

    glimmer_native imports this file, and the controller of the NVFP4 check imports glimmer_native. That controller may
    not load the locked method, of which the tables are a part.
    """

    def __getattr__(self, name):
        from scripts.ci import glimmer_lora_layers
        return getattr(glimmer_lora_layers, name)


tables = Tables()


# The ordinary adapter and combined proofs of the four components


def covers(request):
    """Whether the layer check decides where the whole-model limits of this adapter or combined proof miss (section 1).

    A request of a component with v3 limits that does not bind its v2 and v3 limits keeps the old rule in full.
    """
    if request.get('adapter_origin') is None or request.get('layer_residency') != 'resident' or request['policy'] in ROUTES:
        return False
    kind = tables.component(request)
    if kind is None:
        return False
    graded = pass_rules.requested_limits(request) is not None and request[pass_rules.FIELD]['input'] == 'first'
    if kind.v3:
        return graded and variants.FIELD in request
    # v3 can grade the draft model of this component only (lora_q8_draft_rules_v1.md, section B).
    return variants.FIELD not in request and (request.get(pass_rules.FIELD) is None or graded and request['draft_tier'] is not None)


def whole_model(value):
    return dict(limits=tables.component(value).limits, verdict='replaced', requires=tables.SCHEMA)


def recorded_rows(path, oracle, request, case, key, shape, base_root):
    """What verify_native_rows of the adapter reference reports under v1, without its verdict. A wrong top token still refuses."""
    from scripts.ci import glimmer_quant_native as quant_native
    record = adapter_art.matrix_record(oracle, request, case, key, shape, base_root, None)
    logits = key == 'logits'
    top = list(zip(record['top_ids'], record['margins'], strict=True)) if logits else None
    primary = oracle / record['file']
    graded = variants.grade(primary, path, shape, dict(v1=[record['limits'][name] for name in adapter_art.METRICS]), top)
    if logits:
        if 'top_id' in graded['v1']['rejected_by']:
            raise ValueError(f"{case['name']}.{key}: native adapted stable top token differs")
        quant_native.require_top_tokens(f"{case['name']}.{key}", path, primary, shape, record['limits']['max_abs'])
    delta = adapter_art.quant.analyze_matrix(path, oracle / record['shadow']['file'], shape,
                                             adapter_art.base_file(request, base_root, case, key), case['forced_ids'] if logits else None)[3]
    return dict(errors=dict(zip(adapter_art.METRICS, graded['errors'], strict=True)), limits=record['limits'],
                stable_top_ids=graded['v1']['stable_top_ids'], **({} if delta is None else dict(unadapted_delta=delta)))


def require_vision(misses, limits):
    """Print every recorded miss. The vision tower output still refuses, because no decoder step covers it.

    `limits` is the version that decided this component before. A miss of another version is only recorded.
    """
    print(json.dumps(dict(whole_model_limits='replaced', requires=tables.SCHEMA, misses=misses), allow_nan=False), flush=True)
    for entry in misses:
        if entry['matrix'] == 'projection' and limits in entry['rejected_by']:
            raise ValueError(f"{entry['case']}.projection native row {entry['row']} fails the vision tower limits: {entry['metric']} {entry['value']}")
    return misses


# The request and the plan of the check


def route(kind, request):
    """The plan of the check, or None for another policy. Without the lock no plan exists, so nothing can be graded."""
    if request['policy'] not in ROUTES:
        return None
    layer = tables.component(request)
    if (kind != 'adapter' or layer is None or (layer.backend == 'mlx') != request['policy'].startswith(MLX)
            or request['draft_tier'] is not None or (request['layer_residency'], request['offload_policy']) != ('resident', layer.offload)):
        raise ValueError('the LoRA layer check needs one of its four components, the adapter alone, a resident decoder and the registered device')
    return dict(schema=tables.SCHEMA, lock_sha256=tables.require_lock(),
                adapters=dict(fixture=fmt.FIXTURE_DIGESTS[layer.build], full=tables.FULL_DIGESTS[layer.build]))


def placement(request):
    """The guard of the ordinary proof of the component, and its runner."""
    from scripts.ci import glimmer_native as g
    key = 'glimmer-quant-native-' + ROUTES[request['policy']]
    if request['backend'] == 'mlx':
        key += '-v1' if request['build'] == 'bf16' else '-packed-resident-v1'
    policy = g.MLX_BF16_ADAPTER_POLICY if (request['backend'], request['build']) == ('mlx', 'bf16') else g.quant_native.POLICIES[key]
    return policy, g.quant_native.runner_for(dict(request, policy=key))


def sources(request):
    """The files that decide the check, and every proof that it replaces limits for. Neither has a plan without the lock."""
    if request['policy'] not in ROUTES and not covers(request):
        return ()
    tables.require_lock()
    return (*tables.LOCKED, tables.LOCK, SCRIPT, *RUST)


def refuse(document):
    if FIELD in document or document.get('request', {}).get('policy') in ROUTES:
        raise ValueError('the LoRA layer check cannot qualify an adapter proof')


def prepare(document, work, env):
    """Generate the full adapter for the native test. Returns its folder, or None for every other run."""
    if FIELD not in document:
        return None
    folder = work / 'full-adapter'
    tables.generate(document['request']['build'], folder)
    env[FULL] = str(folder)
    return folder


# What the native run must show


def verify_paths(kind, adapter, paths):
    """On CUDA, prompt rows take the prompt path and every later row takes the one-token path of production."""
    cases = tables.nvfp4.frozen(adapter)
    if not isinstance(paths, dict) or set(paths) != set(cases):
        raise ValueError('the native run does not name the path of every case')
    for name, case in cases.items():
        at, prompt, total = 0, tables.nvfp4.prompt(case), len(case['position_ids'])
        for forward in paths[name]:
            single = at >= prompt
            expected = dict(products='fixed-order', attention='stored') if single else dict(products='ordinary', attention='dense')
            if kind.q4:
                expected['packed_attention'] = 'stored' if single else 'tiled'
            rows = forward.get('rows')
            if (type(rows) is not int or rows < 1 or (rows != 1 if single else at + rows > prompt)
                    or forward != dict(expected, first=at, rows=rows)):
                raise ValueError(f'{adapter} {name} row {at} did not take the production path')
            at += rows
        if at != total:
            raise ValueError(f'{adapter} {name} has rows without a path')


def verify_runtime(document, runtime):
    from scripts.ci import glimmer_native as g
    kind = tables.component(document['request'])
    if not isinstance(runtime, dict) or set(runtime) != set(tables.ADAPTERS):
        raise ValueError('the native run did not load both adapters')
    for adapter, observed in runtime.items():
        g.quant_native.verify_identity(document, observed)
        expected = document[FIELD]['adapters'][adapter], len(tables.nvfp4.targets(adapter)), False
        if (observed.get('adapter_digest'), observed.get('targets'), observed.get('capture_changed_output')) != expected:
            raise ValueError('the native run used another adapter, or the capture changed its output')
        if kind.backend == 'candle-cuda':
            verify_paths(kind, adapter, observed.get('paths'))


def judge(kind, report, plan_sha, backend):
    """The verdict that follows from the published report. The job and the release replay share it."""
    if (set(report) != {'schema', 'plan_sha256', 'device', 'files', 'places'} or report['schema'] != tables.SCHEMA
            or report['plan_sha256'] != plan_sha or report['device'].get('torch') != TORCH[backend] or set(report['files']) != set(tables.ADAPTERS)):
        raise ValueError('wrong report of the LoRA layer check')
    for adapter, files in report['files'].items():
        if set(files) != set(tables.sizes(kind, adapter)) or not all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in files.values()):
            raise ValueError('the report does not name every captured file')
    found, exempt, covered = tables.verdict(kind, report['places'])
    return dict(accepted=not found, failures=found, covered=covered, exempt=exempt, exempt_places=tables.exemptions(exempt))


def grading_policy(document):
    return dict(document['policy'], deadlineSeconds=DEADLINE)


def grading_argv(python, script, plan, snapshot, full, child, report):
    return [python, '-I', '-B', script, plan, snapshot, full, child, report]


def verify_grading(document, record, paths, run, attempt):
    """The grading child ran under its guard, from the sealed checkout, on this run's own files."""
    from scripts.ci import glimmer_native as g
    path = PureWindowsPath if document['request']['backend'] == 'candle-cuda' else PurePosixPath
    argv = record['argv']
    if not isinstance(argv, list) or len(argv) != 9 or not all(isinstance(value, str) for value in argv):
        raise ValueError('wrong grading command')
    work = path(argv[8]).parent
    name = f'glimmer-adapter-native-{{}}{run}-{attempt}'
    if (argv != grading_argv(argv[0], argv[3], *argv[4:]) or not all(path(value).is_absolute() for value in (argv[0], *argv[3:]))
            or work.name != name.format('work-') or path(argv[4]) != work.parent / name.format('') / 'plan.json' or argv[5] != paths['model']
            or (path(argv[6]), path(argv[7]), path(argv[8])) != (work / 'full-adapter', work / 'rows', work / 'report.json')
            or path(argv[3]).parts[-4:] != (name.format('src-'), *path(SCRIPT).parts)):
        raise ValueError('the grading child read files of another run')
    g.quant_native.verify_supervision(dict(policy=grading_policy(document)), record['supervision'], argv)


def validate(document, result, run, attempt):
    """Replay everything that a published result states, except the captured operands, which are too large to publish."""
    from scripts.ci import glimmer_native as g
    request, proof = document['request'], document['proof']
    kind, plan_sha = tables.component(request), hashlib.sha256(canonical(document)).hexdigest()
    if document.get(FIELD) != route('adapter', request) or document[FIELD] is None:
        raise ValueError('this plan is not a LoRA layer check of the locked method')
    verdict = judge(kind, result['report'], plan_sha, request['backend'])
    fixed = dict(schema=tables.SCHEMA, source=document['source'], request=request, run_id=run, run_attempt=attempt, plan_sha256=plan_sha, **verdict)
    if (set(result) != {*fixed, *EXECUTION, 'bindings', 'paths', 'runtime', 'report', 'grading'}
            or canonical({key: result[key] for key in fixed}) != canonical(fixed)):
        raise ValueError('the result of the LoRA layer check does not follow from its report')
    verify_runtime(document, result['runtime'])
    compiled = result['compiled']
    if (not re.fullmatch('[0-9a-f]{64}', result['executable_sha256']) or not set(proof['cargo_features']) <= set(compiled['features'])
            or result['toolchain']['declaration_sha256'] != document['native_files']['rust-toolchain.toml']
            or result['discovery_argv'] != g.native.command(proof, True)
            or result['body_argv'] != [compiled['executable'], proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1']
            or result['execution']['body_completed'] != 1 or result['execution']['actual_devices'] != proof['expected_devices']):
        raise ValueError('the LoRA layer check did not run its registered native test')
    g.quant_native.verify_process(result['discovery'], g.metadata_policy_payload(document['policy']))
    g.quant_native.verify_supervision(document, result['supervision'], result['body_argv'])
    verify_grading(document, result['grading'], result['paths'], run, attempt)
    g.verify_loaded(document, result['input_assessment'], result['paths'], generated=result['grading']['argv'][6])
    return verdict


# The job


def grading_environment():
    env = offline_environment()
    for key in ('HF_TOKEN_PATH', 'HF_HOME', 'HF_MODULES_CACHE', 'HF_HUB_CACHE', 'PYTORCH_NO_CUDA_MEMORY_CACHING',
                'PYTORCH_CUDA_ALLOC_CONF', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        env.pop(key, None)
    env.update(PYTORCH_ALLOC_CONF='backend:native', CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
    return env


def grading_python(backend, root, run, attempt):
    """The hash-locked PyTorch environment: a separate one on Windows, the job's own on a Mac."""
    from scripts.ci import model_inference_proofs as native
    if backend == 'mlx':
        return Path(sys.executable)
    python = root / f'glimmer-adapter-teacher-{run}-{attempt}' / 'Scripts/python.exe'
    native.unlinked_path(python, root)
    if native.linked(python) or not python.is_file():
        raise ValueError('missing hash-locked PyTorch environment')
    return python


def keep_refused(failures, child, target):
    """Copy the operands of the first refused native places, so that their bounds can be computed again."""
    places = list(dict.fromkeys(tuple(line.replace(':', '').split()[1:4]) for line in failures if line.startswith('native ')))
    for adapter, case, place in places[:KEPT]:
        stems = {'embedding': [f'{case}.0.input'], 'head': [f'{case}.head.', f'{case}.logits', f'{case}.{tables.nvfp4.DECODER_LAYERS-1}.tap']}
        for path in sorted((child / adapter).iterdir()):
            if path.name.startswith(tuple(stems.get(place, [f'{case}.{place}.']))):
                (target / adapter).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target / adapter / path.name)


def summary(document, verdict):
    request = document['request']
    lines = [f"## LoRA layer check, {request['build']} {request['mode']} on {request['backend']}: {'passed' if verdict['accepted'] else 'refused'}", '',
             f"{len(verdict['failures'])} failures, {len(verdict['exempt'])} exempt places.", '',
             '| Adapter | Broken version | Exempt, refused anyway | Exempt, accepted |', '| --- | --- | --- | --- |']
    lines += [f"| {adapter} | {name} | {' | '.join(map(str, row))} |"
              for adapter, rows in verdict['exempt_places'].items() for name, row in rows.items()]
    if verdict['covered']:
        lines += ['', 'Covered only by the exception of section 4:', '', *(f'- {line}' for line in verdict['covered'])]
    return '\n'.join([*lines, '', *(f'- {line}' for line in verdict['failures'][:50]), ''])


def seal(out, work, child, document, run, attempt, *, generated, bindings, plan_sha, paths, **execution):
    """Grade the capture, publish the report whether it passes or not, and refuse the job if it does not pass."""
    from scripts.ci import glimmer_native as g
    request = document['request']
    g.replay_execution(out, document, execution)
    runtime = g.quant_art.read_json(child / 'runtime.json')
    verify_runtime(document, runtime)
    tables.require_lock()
    policy = work / 'grading-policy-input.json'
    write(policy, grading_policy(document))
    argv = grading_argv(*map(str, (grading_python(request['backend'], work.parent, run, attempt), g.ROOT / SCRIPT, out / 'plan.json',
                                   paths['model'], generated, child, work / 'report.json')))
    supervision = guarded(argv, request['backend'], load_policy(policy), work, grading_environment(), label='grading')
    if (work / 'grading.stdout.log').read_text(encoding='utf-8').splitlines().count(MARKER) != 1:
        raise ValueError('the grading child did not finish')
    tables.GENERATORS[request['build']].verify_full(generated)
    g.verify_source_bytes(document, paths)
    if g.plan('adapter', request, request['source_sha']) != document or digest(out / 'plan.json') != plan_sha:
        raise ValueError('the source or the plan changed during the LoRA layer check')
    report = g.quant_art.read_json(work / 'report.json')
    verdict = judge(tables.component(request), report, plan_sha, request['backend'])
    result = dict(schema=tables.SCHEMA, source=document['source'], request=request, run_id=run, run_attempt=attempt, plan_sha256=plan_sha,
                  **verdict, bindings=bindings, paths=paths, runtime=runtime, report=report, grading=dict(argv=argv, supervision=supervision),
                  **execution)
    (out / 'diagnostic.json').write_bytes(canonical(result))
    if (out / 'diagnostic.json').stat().st_size + (out / 'plan.json').stat().st_size > REPORT_BYTES:
        raise ValueError('oversized report of the LoRA layer check')
    keep_refused(verdict['failures'], child, out / 'refused')
    text = summary(document, verdict)
    print(text, flush=True)
    if 'GITHUB_STEP_SUMMARY' in os.environ:
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(text)
    validate(document, result, run, attempt)
    if verdict['failures']:
        raise ValueError(f"the LoRA layer check failed {len(verdict['failures'])} times: {verdict['failures'][0]}")


def fetch_verified_receipt(coordinate, request, source):
    """For the release gate: the replayed result and its digest. `source` is the identity that the gate has checked."""
    from scripts.ci import glimmer_native as g, glimmer_nvfp4_lora_native as published
    g.adapter_ctrl.validate_coordinate(coordinate)
    if request.get('policy') not in ROUTES or coordinate['source_sha'] != source['revision']:
        raise ValueError('this link does not select a LoRA layer check of its source')
    document = g.plan('adapter', request, source['revision'], replay=True)
    members = published.download(coordinate, ARTIFACT, {'plan.json', 'diagnostic.json'})
    if document['source'] != source or members['plan.json'] != canonical(document):
        raise ValueError('the LoRA layer check has another plan or source')
    result = json.loads(members['diagnostic.json'])
    validate(document, result, coordinate['run_id'], coordinate['run_attempt'])
    return result, hashlib.sha256(members['diagnostic.json']).hexdigest()


# The guarded PyTorch child


def load_slots(q, origin, adapter, folder):
    """{(layer, module): (A, B, scale)} of one adapter file."""
    generator = tables.GENERATORS[origin]
    if adapter == 'full':
        generator.verify_full(folder)
        shapes = generator.header()
    else:
        shapes = {key: shape for key, (_, shape) in fmt.expected_header().items()}
    from safetensors import safe_open
    factors = {}
    with safe_open(folder / fmt.FILES[1], framework='pt', device='cpu') as source:
        if set(source.keys()) != set(shapes):
            tables.fail('wrong adapter factor inventory')
        for key, shape in shapes.items():
            tensor = source.get_tensor(key)
            if tensor.dtype != q.torch.float32 or list(tensor.shape) != list(shape) or not bool(tensor.isfinite().all()):
                tables.fail('invalid adapter factor ' + key)
            factors[key] = tensor.to(q.DEVICE)
    return {place: (*(factors[f'{fmt.PREFIX}{tables.nvfp4.name_of(*place)}.lora_{side}.weight'] for side in 'AB'), tables.nvfp4.scale(rank, alpha))
            for place, (rank, alpha) in tables.nvfp4.targets(adapter).items()}


def mapped(torch, snapshot, model):
    """The BF16 decoder on the CPU. The weights stay in mapped file pages, so they do not count against the guard."""
    from safetensors import safe_open
    index = json.loads((snapshot / 'model.safetensors.index.json').read_bytes())['weight_map']
    weights = {}
    for shard in sorted(name for name in model['sha256'] if name.endswith('.safetensors')):
        with safe_open(snapshot / shard, framework='pt', device='cpu') as source:
            for name in source.keys():
                weights[name] = source.get_tensor(name)
                if index.get(name) != shard or weights[name].dtype != torch.bfloat16:
                    tables.fail('unexpected BF16 tensor ' + name)
    if weights.keys() != index.keys():
        tables.fail('incomplete BF16 model')
    return json.loads((snapshot / 'config.json').read_bytes()), weights


def open_device(document, torch, q, base):
    """Metal has no FP64, so a Mac grades on the CPU. CUDA grades on the card of the guard."""
    backend, policy = document['request']['backend'], document['policy']
    if torch.__version__ != TORCH[backend] or sys.byteorder != 'little':
        tables.fail('grading requires the pinned PyTorch')
    torch.use_deterministic_algorithms(True)
    if backend == 'mlx':
        q.DEVICE = base.DEVICE = torch.device('cpu')
        return dict(torch=str(torch.__version__), device='cpu')
    from uuid import UUID
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported() or torch.cuda.get_allocator_backend() != 'native':
        tables.fail('grading requires one CUDA device')
    info = torch.cuda.get_device_properties(base.DEVICE)
    uuid = 'GPU-' + str(UUID(bytes=bytes(info.uuid.bytes)))
    if uuid != policy['cudaDeviceUuid'] or uuid != os.environ['CUDA_VISIBLE_DEVICES']:
        tables.fail('grading opened an unapproved GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(min(1., policy['childGpuCapBytes'] / info.total_memory), base.DEVICE)
    return dict(torch=str(torch.__version__), device='cuda', uuid=uuid, name=info.name)


def grade(q, base, check, document, snapshot, folders, captures):
    """The digests of both captures, and the result of every place."""
    kind, model = tables.component(document['request']), document['model']
    if kind.build != 'bf16':
        cfg, weights, scalars = q.checkpoint(snapshot, model, None, document['source']['revision'])[:3]
    else:
        cfg, weights = mapped(q.torch, snapshot, model) if kind.backend == 'mlx' else base.checkpoint(snapshot, model)
        scalars = {}
    ref, files, places = check.reference(kind, q, cfg, weights, scalars), {}, {adapter: {} for adapter in tables.ADAPTERS}
    slots = {adapter: load_slots(q, kind.build, adapter, folders[adapter]) for adapter in tables.ADAPTERS}
    for adapter in tables.ADAPTERS:
        files[adapter] = check.verify_files(kind, captures[adapter], adapter)
        check.verify_finite(kind, q, captures[adapter], adapter)
        check.strict.verify_chain(captures[adapter], adapter)

    def publish(adapter, place, result):
        if place in places[adapter]:
            tables.fail('repeated place ' + place)
        places[adapter][place] = result
    for adapter in tables.ADAPTERS:
        check.check_capture(kind, q, ref, slots[adapter], adapter, captures[adapter], publish)
    return dict(files=files, places=places)


def main(plan_path, snapshot, full, child, report_path):
    from scripts.ci import glimmer_native as g
    document = g.quant_art.read_json(plan_path)
    request = document['request']
    g.require_caller('adapter', os.environ, request, request['source_sha'])
    g.require_checkout('adapter', document, os.environ)
    if g.plan('adapter', request, request['source_sha']) != document or document.get(FIELD) is None:
        raise ValueError('grading needs the plan of this LoRA layer check')
    from scripts.ci import glimmer_quant_reference_model as q, glimmer_reference_model as base, glimmer_lora_layers_steps as check
    tables.require_lock()
    device = open_device(document, q.torch, q, base)
    with q.torch.inference_mode():
        result = grade(q, base, check, document, snapshot, dict(fixture=fmt.DATA / 'peft' / request['build'], full=full),
                       {adapter: child / adapter for adapter in tables.ADAPTERS})
    if request['backend'] == 'candle-cuda':
        device['peak_reserved_bytes'] = q.torch.cuda.max_memory_reserved()
    with report_path.open('xb') as stream:
        stream.write(canonical(dict(schema=tables.SCHEMA, plan_sha256=digest(plan_path), device=device, **result)))
    print(MARKER, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
