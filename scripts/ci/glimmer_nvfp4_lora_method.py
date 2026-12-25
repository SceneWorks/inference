"""The planning facts, reference check, grading and verdict of the native NVFP4 LoRA layer check, from the locked files (SW-7687).

Usage: python -I glimmer_nvfp4_lora_method.py <locked tree> <command>. The controller writes the locked commit to that tree.
Every scripts module comes from there, so a later change to a shared helper can neither break nor alter the method.
A command reads its arguments as JSON from stdin and prints a JSON value. `grade` starts the PyTorch child instead.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import struct
import sys

if __name__ == '__main__':
    sys.path.insert(0, sys.argv[1])

from scripts.ci import glimmer_nvfp4_lora as tables, glimmer_nvfp4_lora_reference as reference
from scripts.ci import glimmer_quant_reference as quant, glimmer_reference as bf16
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS

SELECTION = 'glimmer-nvfp4-lora-native'
FIELDS = {'selection', 'source_sha', 'gpu', 'download_missing', 'reference'}
NATIVE_PLAN = 'glimmer-nvfp4-lora-native-plan-v1'  # The schema that the Rust test expects.
PRODUCT_PATHS = {False: ('ordinary', 'dense'), True: ('fixed-order', 'stored')}  # Prompt rows, one-token rows.
GRADER = Path(__file__).with_name('glimmer_nvfp4_lora_grade.py')


# Request, plan and the passed reference run


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) != FIELDS or request['selection'] != SELECTION
            or not isinstance(source, str) or not re.fullmatch('[0-9a-f]{40}', source) or request['source_sha'] != source
            or type(request['gpu']) is not int or request['gpu'] not in (0, 1) or request['download_missing'] is not True):
        raise ValueError('the native NVFP4 LoRA check requires an exact source, GPU and reference receipt')
    reference.adapter.validate_coordinate(request['reference'])
    uuid, = [card for card, index in REGISTERED_CUDA_CARDS.items() if index == request['gpu']]
    base = dict(bf16.POLICY, cudaDeviceUuid=uuid)
    small = dict(base, childFootprintCapBytes=16*1024**3, childGpuCapBytes=8*1024**3)
    return dict(rounding=small, fixture=base, full=base, grading=dict(base, deadlineSeconds=reference.DEADLINE))


def describe(request, source):
    """The part of the plan that the locked files decide."""
    policies = exact_request(request, source)
    manifest, fmt = json.loads((reference.ROOT / bf16.MODEL_FILES).read_bytes()), tables.fmt
    factors = fmt.binding(tables.BUILD, tables.BUILD, fmt.FIXTURE_DIGESTS[tables.BUILD], manifest)
    return dict(policies=policies, files=reference.closure(), model=fmt.model_for(tables.BUILD, manifest), bf16_model=bf16.pinned_build(manifest),
                adapter=factors['adapter_digest'], full_adapter=tables.FULL_DIGEST)


def verify_reference(folder, coordinate, files):
    """The one reference run of exactly these locked files passed. Returns the digest of its receipt."""
    raw, body = ((Path(folder) / name).read_bytes() for name in ('receipt.json', 'report.json'))
    receipt, report = json.loads(raw), json.loads(body)
    document = receipt['plan']
    if ((receipt['schema'], receipt['accepted'], receipt['rehearsal'], receipt['run_id'], receipt['run_attempt'])
            != (tables.SCHEMA, True, False, coordinate['run_id'], coordinate['run_attempt'])
            or receipt['plan_sha256'] != quant.plan_sha256(document) or document['files'] != files
            or document['request']['rehearsal'] is not False or document['source']['revision'] != coordinate['source_sha']
            or receipt['report_sha256'] != hashlib.sha256(body).hexdigest()
            or tables.verdict(report['places']) != ([], receipt['exempt']) or receipt['failures'] != []):
        raise ValueError('the reference run did not pass, or it belongs to other files')
    return hashlib.sha256(raw).hexdigest()


# The operands and the plans of the native test


def bf16_bytes(values):
    """Little-endian BF16. Every probe value is exact, so a value that would be rounded is an error."""
    out = bytearray()
    for value in values:
        single = struct.pack('<f', value)
        if single[:2] != b'\0\0':
            tables.fail('a probe operand is not a BF16 value')
        out += single[2:]
    return bytes(out)


def probe_operands(name):
    """The keys and values of check.probe_operands, which the grading child derives again with PyTorch."""
    count = tables.PROBE[name][1]*2*128
    data = hashlib.shake_256(f'glimmer-nvfp4-lora-probe-v1/{name}'.encode('utf-8')).digest(2*count)
    def value(byte):
        return byte % 255 - 127 if name.startswith('exact') else 1 + (byte % 128)/128
    # One table for the 256 bytes, because the longest probe has 8.8 million values.
    keys, values = ([bf16_bytes([make(byte)]) for byte in range(256)] for make in (lambda byte: (byte - 127.5)/64, value))
    return b''.join(keys[byte] for byte in data[:count]), b''.join(values[byte] for byte in data[count:])


def native_plan(document, adapter):
    return dict(schema=NATIVE_PLAN, policy=document['policies'][adapter], adapter=document['adapter'],
                full_adapter=document['full_adapter'], probe={name: [total, window or 0] for name, (_, total, window) in tables.PROBE.items()})


def prepare(document, full, probe):
    """Write the full adapter and the probe operands. Returns the folder of each adapter and the plan of each capture."""
    if tables.generate(Path(full)) != tables.FULL_DIGEST:
        raise ValueError('the generated adapter differs from its registered digest')
    Path(probe).mkdir()
    for name in tables.PROBE:
        for key, data in zip('kv', probe_operands(name)):
            (Path(probe) / f'{name}.{key}').write_bytes(data)
    return dict(adapters=dict(fixture=str(tables.fmt.DATA / 'peft' / tables.BUILD), full=full),
                plans={adapter: native_plan(document, adapter) for adapter in tables.ADAPTERS})


def verify_full(full):
    tables.verify_full(Path(full))


# What the native runs must show


def verify_paths(adapter, paths):
    """Prompt rows take the prompt path, and every later row takes the one-token path of production."""
    cases = tables.frozen(adapter)
    if not isinstance(paths, dict) or set(paths) != set(cases):
        raise ValueError('the native run does not name the path of every case')
    for name, case in cases.items():
        at, prompt, total = 0, tables.prompt(case), len(case['position_ids'])
        for forward in paths[name]:
            single = at >= prompt
            if (set(forward) != {'first', 'rows', 'products', 'attention'} or forward['first'] != at or type(forward['rows']) is not int
                    or forward['rows'] < 1 or (forward['rows'] != 1 if single else at + forward['rows'] > prompt)
                    or (forward['products'], forward['attention']) != PRODUCT_PATHS[single]):
                raise ValueError(f'{adapter} {name} row {at} did not take the production path')
            at += forward['rows']
        if at != total:
            raise ValueError(f'{adapter} {name} has rows without a path')


def verify_runtime(document, adapter, folder):
    runtime = json.loads((Path(folder) / f'{adapter}.runtime.json').read_bytes())
    expected = document['adapter' if adapter == 'fixture' else 'full_adapter'], len(tables.targets(adapter)), False
    if (runtime['adapter_digest'], runtime['targets'], runtime['capture_changed_output']) != expected:
        raise ValueError('the native run used another adapter, or the capture changed its output')
    verify_paths(adapter, runtime['paths'])


def judge(folder):
    """The verdict on the published report."""
    report = json.loads((Path(folder) / 'report.json').read_bytes())
    captured = {adapter: set(tables.sizes(adapter)) for adapter in tables.ADAPTERS}
    captured['probe'] = {f'{name}.{rows}' for name in tables.PROBE for rows in tables.PROBE_ROWS}
    if report['schema'] != tables.SCHEMA or any(
            set(report['files'][adapter]) != names or not all(re.fullmatch('[0-9a-f]{64}', value) for value in report['files'][adapter].values())
            for adapter, names in captured.items()):
        raise ValueError('the report does not name every captured file')
    found, exempt = tables.verdict(report['places'])
    return dict(accepted=not found, failures=found, exempt=exempt, exempt_places=tables.exemptions(exempt), captured_files=report['files'])


def keep_refused(failures, captures, out):
    """The operands of every place where native code was refused, so that its bound can be computed again."""
    for line in failures:
        side, adapter, case, place = line.replace(':', '').split()[:4]
        if side != 'native':
            continue
        stems = {place: [f'{case}.{place}']} if adapter == 'probe' else {'embedding': [f'{case}.0.input'], 'head': [f'{case}.head.', f'{case}.logits', f'{case}.{tables.DECODER_LAYERS-1}.tap']}
        for path in Path(captures[adapter]).iterdir():
            if path.name.startswith(tuple(stems.get(place, [f'{case}.{place}.']))):
                target = Path(out) / 'refused' / adapter / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(path, target)


# The process


COMMANDS = {command.__name__: command for command in (describe, verify_reference, prepare, verify_full, verify_runtime, judge, keep_refused)}


def require_locked(tree):
    """The files of the tree are the locked ones, and every imported scripts module is one of the tree."""
    reference.require_lock(dict(rehearsal=False), reference.closure())
    tree = Path(tree).resolve(strict=True)
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] == 'scripts':
            places = [module.__file__] if getattr(module, '__file__', None) else list(module.__path__)
            if not places or not all(Path(place).resolve().is_relative_to(tree) for place in places):
                raise ValueError(f'{name} does not come from the locked tree')


def main(tree, command, *paths):
    if command == 'grade':
        spec = importlib.util.spec_from_file_location('glimmer_nvfp4_lora_grade', GRADER)
        grader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(grader)
        require_locked(tree)
        grader.main(*map(Path, paths))
        return
    require_locked(tree)
    value = COMMANDS[command](**json.loads(sys.stdin.buffer.read()))
    require_locked(tree)
    print(json.dumps(value, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
