"""Native run of the NVFP4 LoRA layer check: request, plan, operands, replay, and synthetic grading (SW-7687)."""
import contextlib
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

from scripts.ci import glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_nvfp4_lora_method as locked
from scripts.ci import glimmer_nvfp4_lora_native as controller
from scripts.tests import test_glimmer_nvfp4_lora as base

ROOT, SOURCE = controller.ROOT, 'a' * 40
REFERENCE = dict(source_sha=controller.LOCK_COMMIT, run_id=5, run_attempt=1, artifact_id=6, artifact_sha256='c'*64)


def request(**change):
    return dict(selection=controller.SELECTION, source_sha=SOURCE, gpu=1, download_missing=True, reference=REFERENCE) | change


def inline(tree, command, **values):
    """A command of the locked process without a process. The tests of the locked tree start the real one."""
    return json.loads(json.dumps(locked.COMMANDS[command](**json.loads(json.dumps(values)))))


def paths(adapter):
    """Two prompt pieces and one-token rows for each case, on the paths of production."""
    result = {}
    for name, case in tables.frozen(adapter).items():
        prompt = tables.prompt(case)
        pieces = [(0, 1), (1, prompt-1)] + [(row, 1) for row in range(prompt, len(case['position_ids']))]
        result[name] = [dict(first=at, rows=rows, products=locked.PRODUCT_PATHS[at >= prompt][0],
                             attention=locked.PRODUCT_PATHS[at >= prompt][1]) for at, rows in pieces]
    return result


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.tree = controller.locked_tree(Path(folder.name))
        cls.document = json.loads(controller.canonical(controller.plan_for_source(request(), dict(revision=SOURCE, tree='d'*40), cls.tree)))

    def setUp(self):
        patch = mock.patch.object(controller, 'method', inline)
        patch.start()
        self.addCleanup(patch.stop)
        self.method = patch.temp_original

    def test_exact_request(self):
        policies = locked.exact_request(request(), SOURCE)
        self.assertEqual(set(policies), set(controller.STAGES))
        self.assertEqual(len({policy['cudaDeviceUuid'] for policy in policies.values()}), 1)
        self.assertNotEqual(policies['full']['cudaDeviceUuid'], locked.exact_request(request(gpu=0), SOURCE)['full']['cudaDeviceUuid'])
        for change in (dict(gpu=2), dict(gpu=True), dict(source_sha='b'*40), dict(download_missing=False), dict(extra=1),
                       dict(reference=None), dict(reference=REFERENCE | dict(run_id=0)), dict(selection='glimmer-nvfp4-lora-reference')):
            with self.subTest(change), self.assertRaises((ValueError, TypeError)):
                locked.exact_request(request(**change), SOURCE)

    def test_registered_caller(self):
        text = (ROOT / controller.CALLER).read_text(encoding='utf-8')
        controller.caller_route(text)
        for old, new in ((f'uses: ./{controller.WORKFLOW}', 'uses: ./other.yml'), (f', {controller.SELECTION},', ','),
                         ('  cancel-in-progress: false', '  cancel-in-progress: true')):
            self.assertIn(old, text)
            with self.subTest(new), self.assertRaises(ValueError):
                controller.caller_route(text.replace(old, new))

    def test_plan_binds_the_locked_and_every_native_file(self):
        self.assertEqual(self.document['files'], json.loads((ROOT / controller.LOCK).read_bytes())['files'])
        self.assertLessEqual({*controller.SOURCES, f'{controller.CALLER}#{controller.SELECTION}'}, set(self.document['native_files']))
        self.assertTrue(all(self.document['native_files'].values()))
        self.assertFalse(set(controller.SOURCES) & set(self.document['files']))
        self.assertEqual((self.document['proofs']['layers']['fqn'], self.document['full_adapter']), (controller.FQN, tables.FULL_DIGEST))
        self.assertEqual((controller.BUILD, controller.MODE, controller.ADAPTERS, controller.SELECTION, controller.REFERENCE),
                         (tables.BUILD, tables.MODE, tables.ADAPTERS, locked.SELECTION, locked.reference.SELECTION))
        with self.assertRaisesRegex(ValueError, 'another source than the locked commit'):
            controller.plan_for_source(request(reference=REFERENCE | dict(source_sha='b'*40)), dict(revision=SOURCE), self.tree)

    def test_the_tree_holds_exactly_the_locked_bytes(self):
        files = json.loads((ROOT / controller.LOCK).read_bytes())['files']
        for name, value in files.items():
            if '#' not in name:
                self.assertEqual(controller.digest(self.tree / name), value, name)

    def test_a_checkout_without_the_locked_commit_gets_the_same_bytes(self):
        """In a repository of its own, because a fetch changes the repository."""
        with tempfile.TemporaryDirectory() as folder:
            origin = Path(folder) / 'origin'
            def git(root, *args):
                return subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.com', *args], cwd=root, check=True,
                                      capture_output=True, text=True, encoding='utf-8').stdout.strip()
            def commit(name, data):
                (origin / name).write_bytes(data)
                git(origin, 'add', '-A')
                git(origin, 'commit', '-qm', name)
                return git(origin, 'rev-parse', 'HEAD')
            texts = {'scripts/ci/a.py': b'a\nb\n', 'scripts/x.cmd': b'echo\r\n', controller.CALLER: b'on:\n'}
            files = {name: hashlib.sha256(data).hexdigest() for name, data in texts.items()} | {controller.CALLER + '#x': '0'}
            lock = json.dumps(dict(files=files)).encode('ascii')
            for name, data in {**texts, controller.LOCK: lock, 'scripts/ci/helper.py': b'1\n'}.items():
                (origin / name).parent.mkdir(parents=True, exist_ok=True)
                (origin / name).write_bytes(data)
            git(origin, 'init', '-q')
            commit('.gitattributes', b'* text=auto\n')
            commit('other.txt', b'\n')
            locked_commit = commit('other.txt', b'x\n')
            commit('scripts/ci/a.py', b'later\n')
            # One commit, as in CI, and a complete clone that has only an older branch.
            git(origin, 'branch', 'old', locked_commit + '~1')
            for index, options in enumerate((['--depth=1'], ['--single-branch', '--branch=old'])):
                clone, tree = Path(folder) / f'clone{index}', Path(folder) / f'tree{index}'
                git(Path(folder), 'clone', '-q', '-c', 'core.autocrlf=true', *options, origin.as_uri(), clone.name)
                self.assertIn(b'\r\n', (clone / 'scripts/ci/a.py').read_bytes())
                with self.assertRaises(subprocess.CalledProcessError):
                    git(clone, 'cat-file', '-e', locked_commit)
                (clone / controller.LOCK).write_bytes(lock)
                with mock.patch.multiple(controller, ROOT=clone, LOCK_COMMIT=locked_commit):
                    controller.locked_tree(tree)
                    self.assertEqual({path.relative_to(tree).as_posix(): path.read_bytes() for path in tree.rglob('*') if path.is_file()},
                                     {**texts, controller.LOCK: lock, 'scripts/ci/helper.py': b'1\n'})
                    self.assertEqual(git(clone, 'rev-parse', '--is-shallow-repository'), 'false' if index else 'true')
                    (clone / controller.LOCK).write_text(json.dumps(dict(files=files | {'scripts/ci/a.py': '0'*64})), encoding='utf-8')
                    with tempfile.TemporaryDirectory() as target, self.assertRaisesRegex(ValueError, 'lock.json of the locked commit differs'):
                        controller.locked_tree(Path(target))
            # A commit that does not hold what its own lock says.
            commit('scripts/ci/a.py', texts['scripts/ci/a.py'])
            for name, message in (('scripts/ci/a.py', 'a.py of the locked commit differs'), ('scripts/x.cmd', 'x.cmd of the locked commit differs'),
                                  ('missing', 'lacks a locked file')):
                wrong = commit(controller.LOCK, json.dumps(dict(files=files | {name: '0'*64})).encode('ascii'))
                with (self.subTest(name), tempfile.TemporaryDirectory() as target, mock.patch.multiple(controller, ROOT=origin, LOCK_COMMIT=wrong),
                      self.assertRaisesRegex(ValueError, message)):
                    controller.locked_tree(Path(target))

    def test_a_changed_shared_helper_neither_breaks_the_method_nor_reaches_it(self):
        """The real process, started from a checkout whose shared helpers and even arithmetic would all fail."""
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder)
            shutil.copytree(ROOT / 'scripts', changed / 'scripts', ignore=lambda path, names: [
                name for name in names if not (name.endswith('.py') or (Path(path) / name).is_dir())])
            for path in changed.rglob('*.py'):
                if path.relative_to(changed).as_posix() not in controller.SOURCES:
                    path.write_text('raise RuntimeError("the changed checkout")\n', encoding='utf-8')
            environment = dict(os.environ, PYTHONPATH=str(changed), GH_TOKEN='secret')
            with mock.patch.object(controller, 'ROOT', changed), mock.patch.dict(os.environ, environment), contextlib.chdir(changed):
                facts = self.method(self.tree, 'describe', request=request(), source=SOURCE)
                self.assertEqual(facts, {key: self.document[key] for key in facts})
                with controller.published(self.members()) as members:
                    self.assertIs(self.method(self.tree, 'judge', folder=str(members))['accepted'], True)
                # The grading child starts from the same tree. It stops here because this is no Windows job, or for want of PyTorch.
                grade = subprocess.run([sys.executable, '-I', str(changed / controller.METHOD), str(self.tree), 'grade', *'abc'],
                                       capture_output=True, text=True, encoding='utf-8')
                self.assertRegex(grade.stderr, "manual Windows CUDA grading only|No module named '(torch|safetensors)'")
                self.assertNotIn('the changed checkout', grade.stderr)
                # Pointed at the changed checkout, the process fails.
                with self.assertRaisesRegex(ValueError, 'the changed checkout'):
                    self.method(changed, 'describe', request=request(), source=SOURCE)

    def test_the_process_refuses_a_tree_that_differs_from_the_lock_or_a_module_from_elsewhere(self):
        for name in ('scripts/ci/glimmer_quant_native.py', 'scripts/ci/glimmer_nvfp4_lora_steps.py', controller.LOCK):
            path = self.tree / name
            original = path.read_bytes()
            path.write_bytes(original + b'\n#' if name.endswith('.py') else b'{}')
            try:
                with self.subTest(name), self.assertRaisesRegex(ValueError, 'not locked in this form'):
                    self.method(self.tree, 'describe', request=request(), source=SOURCE)
            finally:
                path.write_bytes(original)
        with mock.patch.object(locked.reference, 'require_lock'), self.assertRaisesRegex(ValueError, 'does not come from the locked tree'):
            locked.require_locked(self.tree)

    def test_the_controller_imports_no_part_of_the_method(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import scripts.ci.glimmer_nvfp4_lora_native; "
                "print([name for name in sys.modules if 'nvfp4_lora' in name])")
        result = subprocess.run([sys.executable, '-I', '-c', code, str(ROOT)], capture_output=True, text=True, check=True, encoding='utf-8')
        self.assertEqual(result.stdout.strip(), "['scripts.ci.glimmer_nvfp4_lora_native']")

    def test_only_shared_helpers_may_change_after_the_lock(self):
        controller.require_unchanged()
        files = json.loads((ROOT / controller.LOCK).read_bytes())['files']
        digest = controller.digest
        for name, refused in ((tables.DOCUMENT, True), ('crates/llm/candle-llm/tests/nvfp4_gemv.rs', True),
                              ('crates/llm/testdata/glimmer/reference_inputs.json', True), (controller.REQUIREMENTS, True), *((name, True) for name in controller.ARITHMETIC),
                              ('scripts/ci/glimmer_quant_native.py', False), ('scripts/ci/model_inference_proofs.py', False)):
            self.assertIn(name, files)
            with self.subTest(name), mock.patch.object(controller, 'digest', side_effect=lambda path: '0' if path == ROOT / name else digest(path)):
                if refused:
                    with self.assertRaisesRegex(ValueError, 'changed after the lock'):
                        controller.require_unchanged()
                    with self.assertRaisesRegex(ValueError, 'changed after the lock'):
                        controller.plan_for_source(request(), dict(revision=SOURCE), self.tree)
                else:
                    controller.require_unchanged()

    def test_rust_and_python_use_the_same_adapter_config_and_plan_schema(self):
        path = ROOT / 'crates/contracts/core-llm/src/adapter/glimmer/nvfp4_layer_check_config.json'
        self.assertEqual(path.read_bytes(), tables.config())
        rust = ''.join(path.read_text(encoding='utf-8') for path in (ROOT / 'crates/llm/candle-llm/src').rglob('*.rs'))
        self.assertIn(f'"{locked.NATIVE_PLAN}"', rust)
        plan = locked.native_plan(self.document, 'full')
        self.assertEqual({name: tuple(value) for name, value in plan['probe'].items()},
                         {name: (total, window or 0) for name, (_, total, window) in tables.PROBE.items()})

    def test_every_row_needs_its_production_path(self):
        for adapter in tables.ADAPTERS:
            locked.verify_paths(adapter, paths(adapter))
        name = next(iter(tables.frozen('fixture')))
        prompt = tables.prompt(tables.frozen('fixture')[name])
        def change(edit):
            value = paths('fixture')
            edit(value)
            with self.assertRaises(ValueError):
                locked.verify_paths('fixture', value)
        change(lambda value: value.pop(name))
        change(lambda value: value[name].pop())
        change(lambda value: value[name].pop(0))
        for at, products in ((0, 'fixed-order'), (-1, 'ordinary')):
            change(lambda value, at=at, products=products: value[name][at].update(products=products))
        for at, attention in ((0, 'stored'), (-1, 'dense')):
            change(lambda value, at=at, attention=attention: value[name][at].update(attention=attention))
        # The last prompt piece may not take a one-token row with it, and two one-token rows may not go together.
        def joined(value):
            value[name][1]['rows'] += 1
            value[name].pop(2)
        change(joined)
        def pair(value):
            row = next(i for i, forward in enumerate(value[name]) if forward['first'] == prompt)
            value[name][row]['rows'] = 2
            value[name].pop(row+1)
        change(pair)
        with mock.patch.object(controller.guard, 'verify_identity'):
            runtime = dict(adapter_digest=self.document['adapter'], targets=len(tables.targets('fixture')), capture_changed_output=False,
                           paths=paths('fixture'))
            def verify(value):
                with controller.published({'fixture.runtime.json': controller.canonical(value)}) as folder:
                    controller.verify_runtime(self.document, 'fixture', folder, None)
            verify(runtime)
            for bad in (dict(adapter_digest=tables.FULL_DIGEST), dict(targets=1), dict(capture_changed_output=True), dict(capture_changed_output=None)):
                with self.subTest(bad), self.assertRaises(ValueError):
                    verify(runtime | bad)

    def members(self, report=None):
        """Every published file of a passed run. The guards of the shared modules are replaced in the tests that use it."""
        report = dict(schema=tables.SCHEMA, places=report or base.passing(), files={
            **{adapter: dict.fromkeys(tables.sizes(adapter), '1'*64) for adapter in tables.ADAPTERS},
            'probe': {f'{name}.{rows}': '2'*64 for name in tables.PROBE for rows in tables.PROBE_ROWS}})
        runtime = {adapter: dict(adapter_digest=self.document['adapter' if adapter == 'fixture' else 'full_adapter'],
                                 targets=len(tables.targets(adapter)), capture_changed_output=False, paths=paths(adapter)) for adapter in tables.ADAPTERS}
        policy = self.document['policies']['grading']
        device = dict(uuid=policy['cudaDeviceUuid'], ordinal=0, visible=1, torch='2.11.0+cu130', tensor_count=self.document['model']['tensor_count'],
                      allocated_after_load_bytes=1, peak_allocated_bytes=2, peak_reserved_bytes=3, total_bytes=policy['childGpuCapBytes'])
        values = {'plan.json': self.document, 'report.json': report, 'device.json': device,
                  'rounding.json': dict(suite='glimmer_nvfp4_rounding', failures=[], rows=[dict(inside=True)]),
                  'graded.json': dict(source=SOURCE, run_id=7, run_attempt=1),
                  **{f'{adapter}.runtime.json': value for adapter, value in runtime.items()}}
        return {**dict.fromkeys(controller.OUTPUTS, b'log\n'), **{name: controller.canonical(value) for name, value in values.items()}}

    def edit(self, members, name, change):
        value = json.loads(members[name])
        change(value)
        return members | {name: controller.canonical(value)}

    def judge(self, members):
        with controller.published(members) as folder:
            return controller.judge(self.document, folder, None)

    def test_published_files_decide(self):
        with mock.patch.object(controller.guard, 'verify_identity'):
            members = self.members()
            result = self.judge(members)
            self.assertEqual((result['accepted'], result['failures']), (True, []))
            for name, change in (
                    ('rounding.json', lambda value: value.update(rows=[])), ('rounding.json', lambda value: value['failures'].append('x')),
                    ('rounding.json', lambda value: value['rows'][0].update(inside=False)), ('device.json', lambda value: value.update(visible=2)),
                    ('device.json', lambda value: value.update(uuid='GPU-other')), ('device.json', lambda value: value.update(peak_reserved_bytes=2**60)),
                    ('full.runtime.json', lambda value: value.update(capture_changed_output=True)),
                    ('report.json', lambda value: value['files']['full'].popitem()), ('report.json', lambda value: value['files'].update(probe={})),
                    ('report.json', lambda value: value['places']['full'].popitem())):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    self.judge(self.edit(members, name, change))
            report = base.passing()
            place = next(name for name in report['full'] if 'o.residual' in report['full'][name]['native'])
            report['full'][place]['native']['o.residual'][0] = 1
            result = self.judge(self.members(report))
            self.assertFalse(result['accepted'])
            self.assertEqual(len(result['failures']), 1)
            self.assertIn('o.residual', result['failures'][0])

    def test_the_identity_of_both_native_runs_is_verified(self):
        members = self.members()
        with mock.patch.object(controller.guard, 'verify_identity') as identity:
            self.judge(members)
        self.assertEqual([call.args for call in identity.call_args_list], [
            (controller.stage_document(self.document, adapter), json.loads(members[f'{adapter}.runtime.json'])) for adapter in tables.ADAPTERS])
        # These members name no model, cache mode or device.
        with self.assertRaisesRegex(ValueError, 'wrong observed packed runtime'):
            self.judge(members)

    def test_a_receipt_is_replayed_from_its_files(self):
        document, members = self.document, self.members()
        stage = dict(execution=1, input_assessment=2)
        with (mock.patch.object(controller.guard, 'verify_identity'), mock.patch.object(controller, 'verify_stage', return_value=stage) as stages,
              mock.patch.object(controller.guard, 'verify_process') as process, mock.patch.object(controller.guard, 'verify_supervision') as supervision):
            receipt = dict(schema=controller.SCHEMA, plan=document, plan_sha256=controller.quant.plan_sha256(document), run_id=7, run_attempt=1,
                           reference_receipt_sha256='e'*64, files={name: hashlib.sha256(data).hexdigest() for name, data in members.items()},
                           **self.judge(members), stages={name: dict(stage) for name in controller.STAGES[:-1]},
                           toolchain=dict(declaration_sha256=controller.digest(ROOT / 'rust-toolchain.toml')),
                           discovery=dict(layers={}, rounding={}), grading=dict(supervision={}, argv=controller.grading_argv(
                               r'D:\venv\python.exe', 'D:\\src\\' + controller.METHOD.replace('/', '\\'), 'tree', 'plan', 'paths', 'out')))
            def verify(change=lambda value: None, files=members, reference='e'*64, run=7):
                value = deepcopy(receipt)
                change(value)
                return controller.verify_receipt(document, files | {'receipt.json': controller.canonical(value)}, run, 1, reference, None)
            self.assertTrue(verify()['accepted'])
            self.assertEqual((stages.call_count, process.call_count, supervision.call_count), (3, 2, 1))
            for change in (lambda value: value.update(accepted=False), lambda value: value.update(extra=1), lambda value: value.pop('grading'),
                           lambda value: value['stages'].pop('rounding'), lambda value: value['stages']['full'].update(execution=3),
                           lambda value: value['toolchain'].update(declaration_sha256='0'), lambda value: value['files'].popitem()):
                with self.assertRaises(ValueError):
                    verify(change)
            script = receipt['grading']['argv'][2]
            for change in (lambda argv: argv.pop(1), lambda argv: argv.__setitem__(1, '-B'), lambda argv: argv.__setitem__(4, 'judge'),
                           lambda argv: argv.append('x'), lambda argv: argv.clear(), lambda argv: argv.__setitem__(2, script + 'c'),
                           lambda argv: argv.__setitem__(2, script.replace('lora_method', 'lora_grade')),
                           lambda argv: argv.__setitem__(2, script.replace('scripts', 'other'))):
                with self.assertRaisesRegex(ValueError, 'did not run through the locked files'):
                    verify(lambda value: change(value['grading']['argv']))
            for name in ('rounding.stdout.log', 'places.jsonl', 'graded.json'):
                with self.subTest(name), self.assertRaises(ValueError):
                    verify(files=members | {name: b'{}'})
            for change in (dict(reference='f'*64), dict(run=8)):
                with self.assertRaises(ValueError):
                    verify(**change)
            # The published plan must be the plan, even if the receipt states its digest.
            with self.assertRaises(ValueError):
                verify(lambda value: value['files'].update({'plan.json': hashlib.sha256(b'{}').hexdigest()}), files=members | {'plan.json': b'{}'})

    def test_the_job_runs_its_stages_in_order_and_stops_at_the_first_failure(self):
        """The whole job with a stand-in for the guarded processes."""
        def run(change=None, missing=None, report=None, ledger=None, crash=None, mark=True, table=None):
            members, started = self.members(report), []
            if change:
                members = self.edit(members, *change)
            with tempfile.TemporaryDirectory() as tmp:
                temp = Path(tmp)
                ledger = ledger or temp
                compiled = {}
                for name in ('layers', 'rounding'):
                    (temp / name).write_text(name, encoding='utf-8')
                    compiled[name] = dict(executable=str(temp / name))
                out = temp / f'{controller.SELECTION}-7-1'

                def process(argv, backend, policy, work, env, label):
                    started.append(label)
                    for stream in ('stdout', 'stderr'):
                        (work / f'{label}.{stream}.log').write_text('', encoding='utf-8')
                    if label != 'grading':
                        self.assertEqual({key: value for key, value in env.items() if key.startswith('CANDLE_LLM_')}, dict(CANDLE_LLM_CUDA_STREAM='own'))
                    if label == crash:
                        raise ValueError('crash')
                    if label == 'rounding':
                        Path(env['GLIMMER_NVFP4_ROUNDING_OUTPUT']).write_bytes(members['rounding.json'] if table is None else table)
                    elif label == 'grading':
                        if missing:
                            (out / 'missing.json').write_text(json.dumps(missing), encoding='utf-8')
                        elif mark:
                            paths = json.loads(Path(argv[-2]).read_bytes())
                            with Path(paths['marker']).open('x', encoding='utf-8') as stream:
                                json.dump(paths['run'], stream)
                        for name in () if missing else ('graded.json', 'places.jsonl', 'report.json', 'device.json'):
                            (out / name).write_bytes(members[name])
                    else:
                        output = Path(env[controller.ENVIRONMENT + 'OUTPUT'])
                        self.assertEqual(env[controller.ENVIRONMENT + 'ADAPTER'], label)
                        (output / 'runtime.json').write_bytes(members[f'{label}.runtime.json'])
                        for name in ('capture', 'probe'):
                            (output / name).mkdir()
                    return {}
                environment = {'RUNNER_TEMP': tmp, 'GITHUB_STEP_SUMMARY': str(temp / 'summary.md'),
                               'GLIMMER_NVFP4_LORA_PLAN_SHA256': controller.quant.plan_sha256(self.document)}
                quiet = dict.fromkeys(('require_caller', 'runner_hub_cache', 'load_policy'), mock.DEFAULT)
                with (mock.patch.object(controller, 'os', SimpleNamespace(name='nt', environ=environment)), mock.patch('builtins.print'),
                      mock.patch.multiple(controller, **quiet, checkout=lambda *args: (7, 1), plan=lambda *args: self.document,
                                          offline_environment=lambda: dict(CANDLE_LLM_NVFP4_GEMV='0', CANDLE_LLM_DEVICE='cpu'),
                                          fetch_reference=lambda *args: 'e'*64, locked_tree=lambda tree: tree, grading_environment=dict,
                                          build=lambda *args: (compiled, {}), verify_stage=lambda *args: {}, guarded=process),
                      mock.patch.object(controller.custody, 'parent', return_value=ledger),
                      mock.patch.object(controller.native, 'require_host'), mock.patch.object(controller.snapshots, 'stage', return_value=temp),
                      mock.patch.object(controller.native, 'verified_toolchain',
                                        return_value=dict(declaration_sha256=controller.digest(ROOT / 'rust-toolchain.toml'))),
                      mock.patch.object(locked.tables, 'generate', return_value=tables.FULL_DIGEST), mock.patch.object(locked.tables, 'verify_full'),
                      mock.patch.object(locked, 'probe_operands', return_value=(b'k', b'v')),
                      mock.patch.object(controller.guard, 'verify_identity'), mock.patch.object(controller.guard, 'verify_supervision'),
                      mock.patch.object(controller.quant, 'verify_source_bytes')):
                    try:
                        controller.execute(self.document)
                        error = None
                    except ValueError as caught:
                        error = str(caught)
                return error, started, {path.name: json.loads(path.read_bytes()) for path in out.glob('*.json') if path.name != 'rounding.json'}
        error, started, files = run()
        self.assertEqual((error, started, files['receipt.json']['accepted']), (None, list(controller.STAGES), True))
        self.assertNotIn('unaccepted.json', files)
        # Each failure stops the job where it happens. Nothing is graded after it.
        for change, stages, message in (
                (('rounding.json', lambda value: value['failures'].append('x')), ['rounding'], 'accumulation test'),
                (('fixture.runtime.json', lambda value: value.update(capture_changed_output=True)), ['rounding', 'fixture'], 'changed its output'),
                (('full.runtime.json', lambda value: value['paths'].popitem()), ['rounding', 'fixture', 'full'], 'path of every case')):
            error, started, files = run(change)
            with self.subTest(message):
                self.assertRegex(error, message)
                # A failed accumulation test is a result. The other two stopped before there was one.
                spent = stages == ['rounding']
                self.assertEqual((started, files['repeat.json']), (stages, dict(stage=stages[-1], graded=False, kinds_missing=False,
                                                                                marker_created=spent, may_repeat=not spent)))
                self.assertNotIn('receipt.json', files)
        error, _, files = run(missing=['full sum-bf16 k prompt rows'])
        self.assertEqual(error, 'no required place, nothing was graded: full sum-bf16 k prompt rows')
        self.assertEqual(files['repeat.json'], dict(stage='grading', graded=False, kinds_missing=True, marker_created=True, may_repeat=False))
        self.assertNotIn('receipt.json', files)
        # A refusal is published with its receipt, and it fails the job.
        report = base.passing()
        place = next(name for name in report['full'] if 'o.residual' in report['full'][name]['native'])
        report['full'][place]['native']['o.residual'][0] = 1
        error, _, files = run(report=report)
        self.assertRegex(error, 'refused native code 1 times: native full')
        self.assertEqual((files['receipt.json']['accepted'], files['repeat.json']['graded'], files['repeat.json']['may_repeat']), (False, True, False))
        error, _, files = run(mark=False)
        self.assertRegex(error, 'without its marker')
        self.assertNotIn('receipt.json', files)
        self.assertFalse(files['repeat.json']['may_repeat'])
        # A result stands: neither a refusal nor a pass can be followed by another run of the same source.
        for first in (dict(report=report), {}, dict(missing=['kind']), dict(change=('rounding.json', lambda value: value['failures'].append('x')))):
            with self.subTest(sorted(first)), tempfile.TemporaryDirectory() as folder:
                run(**first, ledger=Path(folder))
                marker, = Path(folder).iterdir()
                self.assertEqual(marker, controller.marker_path(Path(folder), self.document))
                error, started, files = run(ledger=Path(folder))
                self.assertRegex(error, 'already has a native result')
                self.assertEqual((started, files['repeat.json']['may_repeat']), ([], False))
        error, _, files = run(table=b'{"failures": [')
        self.assertEqual((files['unaccepted.json']['message'], files['repeat.json']['may_repeat']), (error, True))
        self.assertRegex(error, 'Expecting value')
        # A run that stopped before it graded anything may be repeated.
        for stage in controller.STAGES:
            with self.subTest(stage), tempfile.TemporaryDirectory() as folder:
                error, _, files = run(crash=stage, ledger=Path(folder))
                self.assertEqual((error, files['repeat.json']['may_repeat'], list(Path(folder).iterdir())), ('crash', True, []))
                self.assertIsNone(run(ledger=Path(folder))[0])

    def test_an_unreadable_accumulation_table_is_no_result_and_hides_no_error(self):
        for data in (b'', b'{"failures": [', b'\xff', b'[]', b'{}'):
            with self.subTest(data), tempfile.TemporaryDirectory() as folder:
                out, marker, run = Path(folder), Path(folder) / 'marker', dict(run_id=1)
                (out / 'rounding.json').write_bytes(data)
                self.assertEqual(controller.repeat(out, marker, run, 'rounding'), dict(
                    stage='rounding', graded=False, kinds_missing=False, marker_created=False, may_repeat=True))
                (out / 'graded.json').write_bytes(b'')
                self.assertFalse(controller.repeat(out, marker, run, 'grading')['may_repeat'])

    def test_the_marker_belongs_to_one_source_and_one_locked_method(self):
        folder, path = Path('/ledger'), controller.marker_path
        others = [self.document | dict(source=dict(revision='f'*40)), self.document | dict(files={})]
        self.assertEqual(len({path(folder, document) for document in (self.document, *others)}), 3)
        self.assertEqual(path(folder, self.document), path(folder, self.document | dict(request=request(gpu=0))))

    def test_the_ordinary_adapter_run_uses_the_same_environment(self):
        env = dict(CANDLE_LLM_NVFP4_GEMV='0', CANDLE_LLM_DEVICE='cpu', CANDLE_LLM_CUDA_STREAM='legacy', PATH='x', RUSTC_WRAPPER='y')
        controller.shared.cuda_environment(env)
        self.assertEqual(env, dict(CANDLE_LLM_CUDA_STREAM='own', PATH='x', RUSTC_WRAPPER=''))
        for module in (controller, controller.shared):
            self.assertIn('cuda_environment(env)', inspect.getsource(module.execute))

    def test_only_the_passed_reference_run_of_these_files_counts(self):
        report = dict(places=base.passing())
        document = dict(files=self.document['files'], request=dict(rehearsal=False), source=dict(revision=REFERENCE['source_sha']))
        def verify(change=lambda value: None, body=report):
            data = controller.canonical(body)
            receipt = dict(schema=tables.SCHEMA, accepted=True, rehearsal=False, run_id=5, run_attempt=1, plan=deepcopy(document), failures=[],
                           exempt=tables.verdict(body['places'])[1], report_sha256=hashlib.sha256(data).hexdigest())
            change(receipt)
            receipt.setdefault('plan_sha256', controller.quant.plan_sha256(receipt['plan']))
            raw = controller.canonical(receipt)
            with mock.patch.object(controller, 'download', return_value={'receipt.json': raw, 'report.json': data}) as download:
                self.assertEqual(controller.fetch_reference(self.document, None), hashlib.sha256(raw).hexdigest())
            download.assert_called_once_with(REFERENCE, 'glimmer-nvfp4-lora-reference', controller.REFERENCE_FILES)
        verify()
        for change in (lambda value: value.update(accepted=False), lambda value: value.update(rehearsal=True), lambda value: value.update(run_id=6),
                       lambda value: value['plan']['request'].update(rehearsal=True), lambda value: value['plan']['files'].popitem(),
                       lambda value: value['plan']['source'].update(revision=SOURCE), lambda value: value.update(report_sha256='0'),
                       lambda value: value.update(failures=['x']), lambda value: value.update(plan_sha256='0')):
            with self.assertRaises(ValueError):
                verify(change)
        bad = base.passing()
        place = next(name for name in bad['full'] if 'o.residual' in bad['full'][name]['reference'])
        bad['full'][place]['reference']['o.residual'][0] = 1
        with self.assertRaises(ValueError):
            verify(body=dict(places=bad))

    def test_download_accepts_only_the_exact_successful_artifact(self):
        def archive(*names):
            data = io.BytesIO()
            with zipfile.ZipFile(data, 'w') as file:
                for name in names:
                    file.writestr(name, name)
            return data.getvalue()
        def fetch(data, run=None, meta=None):
            coordinate = REFERENCE | dict(artifact_sha256=hashlib.sha256(data).hexdigest())
            answers = {'runs/5/attempts/1': dict(id=5, run_attempt=1, head_sha=REFERENCE['source_sha'], event='workflow_dispatch', path=controller.CALLER, status='completed',
                                                 conclusion='success', head_repository=dict(full_name='SceneWorks/inference')) | (run or {}),
                       'artifacts/6': dict(id=6, expired=False, name=f"x-{REFERENCE['source_sha']}-5-1", workflow_run=dict(id=5, head_sha=REFERENCE['source_sha']),
                                           digest='sha256:' + coordinate['artifact_sha256']) | (meta or {})}
            with mock.patch.object(controller.actions, 'api', side_effect=lambda path, archive=False: data if archive else answers[path]):
                return controller.download(coordinate, 'x', {'a', 'b'})
        self.assertEqual(fetch(archive('a', 'b')), dict(a=b'a', b=b'b'))
        for data in (archive('a'), archive('a', 'b', 'c')):
            with self.assertRaises(ValueError):
                fetch(data)
        for change in (dict(run=dict(conclusion='failure')), dict(run=dict(event='push')), dict(run=dict(head_sha=SOURCE)),
                       dict(meta=dict(expired=True)), dict(meta=dict(name='y')), dict(meta=dict(digest='sha256:0'))):
            with self.subTest(change), self.assertRaises(ValueError):
                fetch(archive('a', 'b'), **change)

    def test_the_operands_of_a_refused_place_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, out = Path(tmp) / 'full', Path(tmp) / 'out'
            for path in (folder, out):
                path.mkdir()
            for name in ('short.4.q', 'short.4.q.base', 'short.40.q', 'short.51.tap', 'short.logits', 'short.head.norm', 'short.0.input', 'short.0.q'):
                (folder / name).write_bytes(b'1')
            def kept(line):
                locked.keep_refused([line], dict(full=folder), out)
                return {path.name for path in (out / 'refused/full').iterdir()} if (out / 'refused').exists() else set()
            self.assertEqual(kept('reference full short 4 0-8: q 1 of 2'), set())
            self.assertEqual(kept('native full short 4 0-8: q 1 of 2'), {'short.4.q', 'short.4.q.base'})
            self.assertEqual(kept('native full short head 0-8: norm 1 of 2'),
                             {'short.4.q', 'short.4.q.base', 'short.51.tap', 'short.logits', 'short.head.norm'})

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch', 'numpy', 'safetensors')), 'needs PyTorch')
    def test_synthetic_grading_in_its_own_process(self):
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_nvfp4_lora_native.Synthetic'], cwd=ROOT,
                                env=os.environ | {base.SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('skipped', result.stderr)


@unittest.skipUnless(base.SYNTHETIC in os.environ, 'runs in the child process of Native')
class Synthetic(unittest.TestCase):
    """The grading child on captures of the small random decoder that the reference tests use. No model weights."""

    HIDDEN, MLP, LAYERS, VOCABULARY = (getattr(base.Synthetic, name) for name in ('HIDDEN', 'MLP', 'LAYERS', 'VOCABULARY'))
    capture = base.Synthetic.capture

    @classmethod
    def setUpClass(cls):
        base.Synthetic.setUpClass.__func__(cls)
        from scripts.ci import glimmer_nvfp4_lora_grade as grade
        cls.grade, tmp = grade, tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.captures = {name: Path(tmp.name) / name for name in (*tables.ADAPTERS, 'probe')}
        with cls.torch.inference_mode():
            for adapter in tables.ADAPTERS:
                cls.captures[adapter].mkdir()
                base.Synthetic.capture(cls, adapter, cls.captures[adapter])
            cls.captures['probe'].mkdir()
            for name in tables.PROBE:
                queries, k, v, window = cls.check.probe_operands(cls.torch, cls.q.DEVICE, name)
                for rows in tables.PROBE_ROWS:
                    value = cls.check.sealed_probe(cls.q, queries[:rows], k, v, len(k)-rows, window)
                    (cls.captures['probe'] / f'{name}.{rows}').write_bytes(value.contiguous().view(cls.torch.uint8).numpy().tobytes())

    def run_grade(self):
        events, places = [], {}
        with tempfile.TemporaryDirectory() as tmp, self.torch.inference_mode():
            refusals, log = self.grade.Refusals(Path(tmp) / 'refused.jsonl'), Path(tmp) / 'places.jsonl'
            with mock.patch.multiple(self.check, **{name: getattr(self.check, name) for name in ('reader', 'refused', 'outside', 'differs')}):
                refusals.install()
                publish = refusals.publisher(self.child.publisher(log, places))
                def record(*args):
                    events.append(args[0])
                    publish(*args)
                result = self.grade.grade(self.model, self.folders, self.captures, lambda: events.append('marker'), record, refusals.name)
            found = [json.loads(line) for line in refusals.path.read_text(encoding='utf-8').splitlines()] if refusals.path.exists() else []
        return result, json.loads(json.dumps(places)), events, found

    def flip(self, path, at):
        """Change one stored value. Returns the original bytes."""
        original = path.read_bytes()
        data = bytearray(original)
        data[at:at+2] = struct.pack('<H', struct.unpack('<H', data[at:at+2])[0] ^ 0x40)
        path.write_bytes(data)
        self.addCleanup(path.write_bytes, original)

    def test_probe_operands_equal_those_of_the_reference(self):
        for name in tables.PROBE:
            _, *expected, _ = self.check.probe_operands(self.torch, self.q.DEVICE, name)
            for data, value in zip(locked.probe_operands(name), expected, strict=True):
                self.assertEqual(data, value.contiguous().view(self.torch.uint8).numpy().tobytes(), name)

    def test_correct_captures_pass_and_the_marker_precedes_every_result(self):
        result, places, events, found = self.run_grade()
        self.assertEqual((events[0], events.count('marker'), found), ('marker', 1, []))
        self.assertEqual(tables.verdict(places)[0], [])
        self.assertEqual({name: set(files) for name, files in result['files'].items()},
                         {name: {path.name for path in folder.iterdir()} for name, folder in self.captures.items()})

    def test_a_refusal_names_its_value_and_its_place(self):
        # BF16 bit 6 is one of the seven stored fraction bits: a change of half a unit of the leading place.
        self.flip(self.captures['full'] / 'short.4.attention', 2*5)
        name = next(iter(tables.PROBE))
        self.flip(self.captures['probe'] / f'{name}.1', 2*7)
        _, places, _, found = self.run_grade()
        failures = tables.verdict(places)[0]
        self.assertTrue(failures and all(line.startswith(('native full short 4 ', 'native probe ')) for line in failures), failures[:5])
        first = {(row['adapter'], row['place']): row['first'] for row in found}
        self.assertEqual({adapter for adapter, _ in first}, {'full', 'probe'})
        attention, = [rows for (adapter, _), rows in first.items() if adapter == 'full']
        row = next(row for row in attention if row['tensor'] == 'short.4.attention')
        self.assertEqual(row['index'], 5)
        self.assertGreater(abs(row['value'] - row['exact']), row['bound'])
        self.assertIn(7, [row['index'] for rows in (rows for (adapter, _), rows in first.items() if adapter == 'probe') for row in rows])

    def test_nothing_is_graded_if_a_kind_has_no_required_place(self):
        names = ['full sum-bf16 k prompt rows']
        with mock.patch.object(self.grade.tables, 'missing', return_value=names):
            result, places, events, found = self.run_grade()
        self.assertEqual((result, places, events, found), (dict(missing=names), {}, [], []))

    def test_the_child_publishes_names_only_when_it_stops(self):
        uuid = 'GPU-00000000-0000-0000-0000-000000000000'
        plan = dict(policies=dict(grading=dict(cudaDeviceUuid=uuid, childGpuCapBytes=1)), model={}, bf16_model={}, source=dict(revision=SOURCE))
        fake = mock.MagicMock(__version__='2.11.0+cu130')
        fake.version.cuda, fake.cuda.device_count.return_value, fake.cuda.get_allocator_backend.return_value = '13.0', 1, 'native'
        fake.cuda.get_device_properties.return_value = SimpleNamespace(uuid=SimpleNamespace(bytes=bytes(16)), total_memory=1, name='x')
        fake.cuda.get_device_capability.return_value, fake.cuda.current_device.return_value = (12, 0), 0
        for name in ('memory_allocated', 'max_memory_allocated', 'max_memory_reserved'):
            getattr(fake.cuda, name).return_value = 1
        environment = dict(GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_ACTIONS='true', CUDA_VISIBLE_DEVICES=uuid)

        def graded(model, adapters, captures, started, publish, name):
            self.assertEqual((adapters, captures), (dict(full=Path('/a')), dict(full=Path('/c'))))
            started()
            publish('full', 'place', dict(native={}, rounding={}))
            return dict(files={})
        for grade, files in ((lambda *args: dict(missing=['kind']), {'missing.json'}), (graded, {'graded.json', 'places.jsonl', 'report.json', 'device.json'})):
            with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(self.grade, 'os', SimpleNamespace(name='nt', environ=environment)),
                  mock.patch.object(self.grade, 'torch', fake), mock.patch.object(self.grade.quant, 'checkpoint', return_value=(1, {}, 3, 4, 5)),
                  mock.patch.object(self.grade.Refusals, 'install') as install, mock.patch.object(self.grade, 'grade', side_effect=grade)):
                inputs, out = Path(tmp) / 'in', Path(tmp) / 'out'
                inputs.mkdir()
                out.mkdir()
                (inputs / 'plan').write_text(json.dumps(plan), encoding='utf-8')
                (inputs / 'paths').write_text(json.dumps(dict(snapshot=tmp, adapters=dict(full='/a'), captures=dict(full='/c'), run=dict(run_id=7),
                                                                marker=str(inputs / 'marker'))), encoding='utf-8')
                self.grade.main(inputs / 'plan', inputs / 'paths', out)
                install.assert_called_once()
                self.assertEqual({path.name for path in out.iterdir()}, files)
                self.assertEqual((inputs / 'marker').exists(), grade is graded)
                if grade is graded:
                    for path in (out / 'graded.json', inputs / 'marker'):
                        self.assertEqual(json.loads(path.read_bytes()), dict(run_id=7))
                    self.assertEqual(json.loads((out / 'report.json').read_bytes())['places'], dict(full=dict(place=dict(native={}, rounding={}))))

    def test_incomplete_or_nonfinite_captures_are_refused_before_the_marker(self):
        path = self.captures['probe'] / f'{next(iter(tables.PROBE))}.1'
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.unlink()
        with self.assertRaises(ValueError):
            self.run_grade()
        path.write_bytes(b'\x80\x7f' * (len(original)//2))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            self.run_grade()
