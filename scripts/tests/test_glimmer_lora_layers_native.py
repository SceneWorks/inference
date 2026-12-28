"""Native run of the LoRA layer check on BF16 and INT4: scope, plan, replay and refusals. No model and no device (SW-7687)."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.ci import glimmer_lora_layers as tables
from scripts.ci import glimmer_lora_layers_native as check
from scripts.ci import glimmer_native as g
from scripts.tests.test_glimmer_lora_layers import KINDS, passing
from scripts.tests.test_glimmer_native import COORD, SOURCE, request as ordinary

SCOPES = sorted(tables.COMPONENTS)
SOURCE_IDENTITY = dict(revision=SOURCE, tree='c' * 40)
LOCK = 'e' * 64


def proof(scope, combined=False, **change):
    """An ordinary adapter or combined proof of one component that binds what the component has."""
    kind = tables.COMPONENTS[scope]
    value = ordinary('adapter', *scope, with_draft=combined)
    if kind.offload == 'sequential':
        value.update(offload_policy='sequential')
    if kind.v3:
        value[g.variants.FIELD] = COORD
        value[g.pass_rules.FIELD] = dict(input='first', limits={name: COORD for name in ('adapter', *(('draft',) if combined else ()))})
    elif combined:
        value[g.pass_rules.FIELD] = dict(input='first', limits=dict(draft=COORD))
    return value | change


def request(scope, **change):
    kind = tables.COMPONENTS[scope]
    policy = check.CUDA + '0-v1' if kind.backend == 'candle-cuda' else check.MLX + '-v1'
    return ordinary('adapter', *scope, with_draft=False) | dict(policy=policy, offload_policy=kind.offload) | change


@contextlib.contextmanager
def planning(lock=LOCK):
    """controller.plan without git. `lock` is what require_lock returns, or the error that it raises."""
    shared = SimpleNamespace(SOURCE_CLOSURE_PATHS=('crates',), source_identity=lambda *_: SOURCE_IDENTITY)
    outcome = dict(side_effect=lock) if isinstance(lock, Exception) else dict(return_value=lock)
    with (mock.patch.dict(sys.modules, {'scripts.ci.glimmer_source_closure': shared}), mock.patch.object(g, 'git', return_value=SOURCE),
          mock.patch.object(g.native, 'repository_identity', return_value=SOURCE_IDENTITY), mock.patch.object(g, 'digest', return_value='d' * 64),
          mock.patch.object(g, 'metadata', side_effect=lambda value, *_: dict(
              model=dict(repo='model', revision=SOURCE, sha256={'config.json': 'c'*64}), draft=None, adapter={}, reference_files={})),
          mock.patch.object(g.variants, 'plan_sources', return_value=()), mock.patch.object(g.pass_rules, 'plan_sources', return_value=()),
          mock.patch.object(tables, 'require_lock', **outcome)):
        yield


def paths(kind, adapter):
    result = {}
    for name, case in tables.nvfp4.frozen(adapter).items():
        prompt = tables.nvfp4.prompt(case)
        rows = [(0, 1), (1, prompt-1), *((row, 1) for row in range(prompt, len(case['position_ids'])))]
        result[name] = [dict(first=at, rows=count, products='fixed-order' if at >= prompt else 'ordinary', attention='stored' if at >= prompt else 'dense',
                             **(dict(packed_attention='stored' if at >= prompt else 'tiled') if kind.q4 else {})) for at, count in rows]
    return result


class Scope(unittest.TestCase):
    def test_the_controller_loads_no_locked_method_before_it_needs_one(self):
        code = ('import sys; from scripts.ci import glimmer_native; '
                "print([name for name in sys.modules if 'nvfp4_lora' in name or name.endswith(('lora_layers', 'lora_layers_steps'))])")
        self.assertEqual(subprocess.run([sys.executable, '-c', code], cwd=tables.ROOT, check=True, capture_output=True, encoding='utf-8').stdout.strip(), '[]')

    def test_exactly_the_four_components_are_covered(self):
        found = set()
        for build, backends in g.draft_fmt.PAIRINGS.items():
            for backend in backends:
                for mode in g.draft_fmt.TARGET_MODES[build]:
                    for combined in (False, True):
                        for bound in (False, True):
                            value = ordinary('adapter', backend, build, mode, with_draft=combined)
                            if bound:
                                value |= {g.variants.FIELD: COORD, g.pass_rules.FIELD: dict(input='first', limits=dict(adapter=COORD))}
                            if check.covers(value):
                                found.add((backend, build, mode, bound))
        self.assertEqual(found, {(*scope, tables.COMPONENTS[scope].v3) for scope in SCOPES})

    def test_a_proof_that_lacks_an_adapter_its_limits_or_a_resident_decoder_keeps_the_old_rule(self):
        for scope in SCOPES:
            for combined in (False, True):
                value = proof(scope, combined)
                with self.subTest(scope=scope, combined=combined):
                    self.assertTrue(check.covers(value) and g.layer_checked(value))
                    self.assertEqual(g.whole_model(value), dict(limits=tables.COMPONENTS[scope].limits, verdict='replaced', requires=tables.SCHEMA))
                    changes = [dict(adapter_origin=None), dict(layer_residency='sequential'), dict(policy=next(iter(check.ROUTES)))]
                    if tables.COMPONENTS[scope].v3:
                        limits = value[g.pass_rules.FIELD]['limits']
                        changes += [{g.pass_rules.FIELD: None}, {g.pass_rules.FIELD: dict(input='first', limits=None)},
                                    {g.pass_rules.FIELD: dict(input='second', limits=limits)}]
                        self.assertFalse(check.covers({key: item for key, item in value.items() if key != g.variants.FIELD}))
                    else:
                        changes += [{g.variants.FIELD: COORD}, {g.pass_rules.FIELD: dict(input='first', limits=None)}]
                        # Without v3 the old fixed draft limits decide the draft. v3 never grades the adapter of this component.
                        self.assertTrue(check.covers(value | {g.pass_rules.FIELD: None}))
                        for parts in (('adapter',), ('adapter', 'draft')):
                            named = value | {g.pass_rules.FIELD: dict(input='first', limits=dict.fromkeys(parts, COORD))}
                            if combined:
                                with self.assertRaisesRegex(ValueError, 'need limits for exactly draft'):
                                    g.exact_request('adapter', named, SOURCE)
                            else:
                                self.assertFalse(check.covers(named))
                    for change in changes:
                        self.assertFalse(check.covers(value | change), change)

    def test_the_nvfp4_rule_is_unchanged(self):
        value = ordinary('adapter', 'candle-cuda', 'nvfp4', 'mixed-bf16kv', with_draft=False)
        self.assertTrue(g.layer_checked(value) and not check.covers(value))
        self.assertIs(g.whole_model(value), g.WHOLE_MODEL)


class Decisions(unittest.TestCase):
    """What the ordinary proofs of the four components still refuse."""

    def comparison(self, value, miss=None, top=None, witness=None, rejected=('v1', 'v2')):
        recorded = [] if miss is None else [dict(case='image', matrix=miss, row=1, metric='max_abs', value=9., limits=dict(v1=1.), rejected_by=list(rejected))]
        bound = g.variants.FIELD in value
        versions = {key: dict(accepted=True, rejected_by=[]) for key in ('v1', 'v2')}
        document = dict(request=value, adapter=dict(origin=value['adapter_origin'], bf16_origin_transfer='refused'), draft=None)
        roots = dict(adapter_reference=Path('/r'), base_reference=Path('/b'), adapted_bf16_reference=None)
        read = g.quant_art.read_json
        with (mock.patch.object(g, 'versioned_rows', side_effect=top, return_value=dict(versions=versions)) as versioned,
              mock.patch.object(check, 'recorded_rows', side_effect=top, return_value={}) as rows,
              mock.patch.object(g.adapter_art, 'verify_native_rows', side_effect=ValueError('v1 limits')), 
              mock.patch.object(g.quant_art, 'read_json', side_effect=lambda path: dict(request={}) if path.name == 'receipt.json' else read(path)),
              mock.patch.object(g, 'limit_misses', return_value=recorded), mock.patch.object(g.variants, 'require_bound'),
              mock.patch.object(g.adapter_art, 'verify_witnesses', side_effect=witness, return_value={}), mock.patch.object(g.draft_art, 'compare_native_matrix'),
              mock.patch.object(g.adapter_art, 'decisions', return_value=dict(adapted_bf16_fidelity=dict(passed=None))), contextlib.redirect_stdout(io.StringIO()) as printed):
            result = g.target_comparison(document, Path('/x'), roots, limits={} if bound else None)
        self.assertEqual((versioned.called, rows.called), (bound, not bound))
        return result, printed.getvalue()

    def test_old_misses_are_recorded_and_printed_but_vision_top_tokens_and_witnesses_refuse(self):
        for scope in SCOPES:
            for combined in (False, True):
                value = proof(scope, combined)
                with self.subTest(scope=scope, combined=combined):
                    result, printed = self.comparison(value, 'tap37')
                    self.assertEqual([entry['matrix'] for entry in result['whole_model_misses']], ['tap37'])
                    self.assertEqual(json.loads(printed.splitlines()[-1])['misses'], result['whole_model_misses'])
                    for change, message in ((dict(miss='projection'), 'vision tower limits'), (dict(top=ValueError('top token')), 'top token'),
                                            (dict(witness=ValueError('exact adapter arithmetic')), 'exact adapter arithmetic')):
                        with self.assertRaisesRegex(ValueError, message):
                            self.comparison(value, **change)
                    # Only the version that decided this component before refuses the vision tower. The other one is recorded.
                    decided = tables.COMPONENTS[scope].limits
                    self.assertEqual(decided, 'v2' if tables.COMPONENTS[scope].v3 else 'v1')
                    with self.assertRaisesRegex(ValueError, 'vision tower limits'):
                        self.comparison(value, 'projection', rejected=[decided])
                    if decided == 'v2':
                        result, printed = self.comparison(value, 'projection', rejected=['v1'])
                        self.assertEqual([entry['rejected_by'] for entry in result['whole_model_misses']], [['v1']])
                        self.assertEqual(json.loads(printed.splitlines()[-1])['misses'], result['whole_model_misses'])
        # Without the rule the old refusal stays.
        with self.assertRaisesRegex(ValueError, 'v1 limits'):
            self.comparison(proof(('mlx', 'int4', 'w4a8-q4kv'), mode='w4a8-bf16kv'))

    def test_recorded_rows_report_v1_misses_and_refuse_a_wrong_top_token(self):
        shape, case = (2, 4), dict(name='short', forced_ids=[1, 2])
        truth = [[1., 2., 3., 9.], [8., 1., 2., 3.]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def save(name, rows):
                (root / name).write_bytes(struct.pack('<8f', *(value for row in rows for value in row)))
            for key in ('logits', 'tap1'):
                save(f'short.{key}.primary.f32le', truth)
                save(f'short.{key}.shadow.f32le', [[value + .01 for value in row] for row in truth])

            def recorded(key, rows):
                save('native', rows)
                with mock.patch.object(g.adapter_art, 'base_file', return_value=None):
                    return check.recorded_rows(root / 'native', root, {}, case, key, shape, root)
            far = [[value + .5 for value in row] for row in truth]
            for key in ('logits', 'tap1'):
                result = recorded(key, far)
                self.assertGreater(result['errors']['max_abs'], result['limits']['max_abs'])
                self.assertEqual(result['errors']['max_abs'], .5)
            wrong = [[1., 2., 9.5, 9.], truth[1]]
            recorded('tap1', wrong)
            with self.assertRaisesRegex(ValueError, 'stable top token differs'):
                recorded('logits', wrong)
            # Without a clear lead, a token close to the first one is no error and a token far below it is.
            truth[0][2] = 8.99
            save('short.logits.primary.f32le', truth)
            save('short.logits.shadow.f32le', [[value + .01 for value in row] for row in truth])
            recorded('logits', [[1., 2., 9.1, 9.], truth[1]])
            with self.assertRaisesRegex(ValueError, 'below the reference top'):
                recorded('logits', [[9.5, 2., 8.99, 9.], truth[1]])
            save('native', truth)
            with (root / 'native').open('ab') as stream:
                stream.write(b'1234')
            with mock.patch.object(g.adapter_art, 'base_file', return_value=None), self.assertRaisesRegex(ValueError, 'byte length'):
                check.recorded_rows(root / 'native', root, {}, case, 'tap1', shape, root)

    def test_every_v3_score_still_decides(self):
        """A refused or ungraded part stops the proof of every component before the receipt."""
        good, bad, none = dict(refused=False, status='accepted'), dict(refused=True, status='refused'), dict(refused=False, status=g.pass_rules.NOT_GRADED)
        for scope in SCOPES:
            value = proof(scope, True)
            names = tuple(value[g.pass_rules.FIELD]['limits'])
            self.assertEqual(set(names), {'draft', 'adapter'} if tables.COMPONENTS[scope].v3 else {'draft'})
            document = {key: None for key in ('source', 'model', 'proof')} | dict(request=value, draft={}, adapter={})
            child = dict(schema='glimmer-adapter-native-child-v1', request=value, source=None, model=None, proof=None, plan_sha256='p', bindings={},
                         inputs={}, rows={}, runtime={}, generation=dict(sampled=dict(rows=1)))
            with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(g.quant_art, 'read_json', return_value=child),
                  mock.patch.multiple(g, expected_inputs=dict, matrix_inventory=lambda *_: {}, verify_runtime=lambda *_: None,
                                      verify_generation=lambda *_: {}, limit_misses=lambda *_: []),
                  mock.patch.object(g.pass_rules, 'require_bound'), mock.patch.object(g.pass_rules, 'report'),
                  mock.patch.object(g, 'target_comparison', return_value={}) as compared, mock.patch.object(g, 'grade_pass_rules') as grading):
                (Path(tmp) / 'native.json').touch()

                def verify(**graded):
                    grading.return_value = dict.fromkeys(names, good) | graded
                    return g.verify_child('adapter', document, Path(tmp), {}, {}, 'p', None, v3={})
                self.assertEqual(verify()['draft'], ['accepted'])
                self.assertEqual(set(compared.call_args.kwargs['graded']), set(names))
                for name in names:
                    for result, message in ((bad, 'refused under the v3 pass rules: ' + name), (none, 'no valid v3 limits')):
                        with self.subTest(scope=scope, name=name), self.assertRaisesRegex(ValueError, message):
                            verify(**{name: result})

    def test_receipts_are_not_accepted_and_name_the_check(self):
        for scope in SCOPES:
            for combined in (False, True):
                value = proof(scope, combined)
                document = dict(request=value, source=dict(revision=SOURCE), model=dict(revision=SOURCE, sha256={'config.json': 'c'*64}),
                                draft=dict(revision=SOURCE) if combined else None, adapter={})
                result = dict(draft=[], generation=dict(rollback={}), target=dict(bf16_transfer='refused', transfer_parity=False))
                receipt = g.acceptance('adapter', document, result, 1, 1, dict(actual_devices=['x'], body_completed=1))
                self.assertEqual((receipt['accepted'], receipt['target_parity'], receipt['whole_model_limits']['requires']), (False, False, tables.SCHEMA))


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with planning():
            cls.documents = {scope: json.loads(g.canonical(g.plan('adapter', request(scope), SOURCE))) for scope in SCOPES}

    def test_the_plan_binds_the_method_and_keeps_the_guard_of_the_ordinary_proof(self):
        for scope, document in self.documents.items():
            kind = tables.COMPONENTS[scope]
            with self.subTest(scope=scope):
                self.assertEqual(document[check.FIELD], dict(schema=tables.SCHEMA, lock_sha256=LOCK, adapters=dict(
                    fixture=check.fmt.FIXTURE_DIGESTS[kind.build], full=tables.FULL_DIGESTS[kind.build])))
                self.assertLessEqual({*tables.LOCKED, tables.LOCK, check.SCRIPT, *check.RUST}, set(document['native_files']))
                with planning():
                    normal = proof(scope)
                    if kind.backend == 'mlx':
                        normal['policy'] = 'glimmer-adapter-native-mlx-nax' + ('-bf16-adapter-v1' if kind.build == 'bf16' else '-packed-resident-v1')
                    bound = g.plan('adapter', normal, SOURCE)
                self.assertEqual((document['policy'], document['runner']), (bound['policy'], bound['runner']))
                self.assertNotIn(check.FIELD, bound)
                self.assertLessEqual({*tables.LOCKED, tables.LOCK}, set(bound['native_files']))
        # An adapter proof outside of the rule binds none of it.
        with planning(ValueError('not locked')):
            other = g.plan('adapter', ordinary('adapter', 'mlx', 'int4', 'w4a8-bf16kv', with_draft=False), SOURCE)
        self.assertNotIn(tables.LOCK, other['native_files'])

    def test_nothing_has_a_plan_before_the_lock(self):
        for scope in SCOPES:
            for value in (request(scope), proof(scope), proof(scope, True)):
                with self.subTest(scope=scope, policy=value['policy']), planning(ValueError('not locked')), self.assertRaisesRegex(ValueError, 'not locked'):
                    g.plan('adapter', value, SOURCE)

    def test_exact_requests(self):
        with planning():
            for scope in SCOPES:
                value, kind = request(scope), tables.COMPONENTS[scope]
                other = check.MLX + '-v1' if kind.backend == 'candle-cuda' else check.CUDA + '0-v1'
                changes = [dict(policy=other), dict(offload_policy='resident' if kind.offload == 'sequential' else 'sequential'), dict(layer_residency='sequential'),
                           dict(mode='w4a8-bf16kv' if kind.build == 'int4' else 'x'), dict(draft_tier=kind.build, draft_reference=COORD), dict(adapter_origin=None),
                           {g.variants.FIELD: COORD}, {g.pass_rules.FIELD: dict(input='first', limits=dict(adapter=COORD))}]
                for change in changes:
                    with self.subTest(scope=scope, change=change), self.assertRaises((ValueError, KeyError)):
                        g.plan('adapter', value | change, SOURCE)
                with self.assertRaises(ValueError):
                    check.route('draft', value)
        self.assertEqual({check.placement(request(SCOPES[0], policy=check.CUDA + f'{card}-v1'))[0]['cudaDeviceUuid'] for card in (0, 1)},
                         {g.quant_native.POLICIES[f'glimmer-quant-native-gpu{card}-v1']['cudaDeviceUuid'] for card in (0, 1)})

    def test_a_layer_check_is_never_an_adapter_proof(self):
        for document in (self.documents[SCOPES[0]], dict(request=dict(policy=next(iter(check.ROUTES)))), {check.FIELD: {}}):
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                check.refuse(document)
        check.refuse(dict(request=proof(SCOPES[0])))
        document = self.documents[SCOPES[0]]
        with self.assertRaisesRegex(ValueError, 'LoRA layer check cannot qualify'):
            g.verify_child('adapter', document, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, 'LoRA layer check cannot qualify'):
            g.verify_directory('adapter', None, document, None, 1, 1)

    def test_the_full_adapter_is_generated_for_the_check_only(self):
        document, env = self.documents[SCOPES[1]], {}
        with mock.patch.object(tables, 'generate') as generate:
            self.assertIsNone(check.prepare(dict(request=proof(SCOPES[1])), Path('/work'), env))
            self.assertEqual((env, generate.called), ({}, False))
            self.assertEqual(check.prepare(document, Path('/work'), env), Path('/work/full-adapter'))
            generate.assert_called_once_with('int4', Path('/work/full-adapter'))
        self.assertEqual(env, {check.FULL: str(Path('/work/full-adapter'))})

    def test_cuda_rows_take_the_paths_of_production(self):
        for name in ('candle-cuda BF16', 'candle-cuda W4A16'):
            kind, good = KINDS[name], paths(KINDS[name], 'fixture')
            check.verify_paths(kind, 'fixture', good)
            check.verify_paths(kind, 'full', paths(kind, 'full'))
            prompt = tables.nvfp4.prompt(tables.nvfp4.frozen('fixture')['short'])

            def change(edit):
                value = deepcopy(good)
                edit(value)
                with self.assertRaises(ValueError):
                    check.verify_paths(kind, 'fixture', value)
            change(lambda value: value.pop('short'))
            change(lambda value: value['short'].pop())
            change(lambda value: value['short'].pop(0))
            # The last prompt piece may not take a one-token row with it, and two one-token rows may not go together.
            change(lambda value: (value['short'][1].update(rows=prompt), value['short'].pop(2)))
            change(lambda value: (value['short'][2].update(rows=2), value['short'].pop(3)))
            for at, row in ((0, dict(products='fixed-order')), (-1, dict(products='ordinary')), (0, dict(attention='stored')), (-1, dict(attention='dense')),
                            (0, dict(packed_attention='stored')), (-1, dict(packed_attention='tiled' if kind.q4 else 'stored')), (-1, dict(rows=2)), (0, dict(rows=0)), (0, dict(rows=True))):
                change(lambda value, at=at, row=row: value['short'][at].update(row))
            if kind.q4:
                change(lambda value: value['short'][0].pop('packed_attention'))
            with self.assertRaises(ValueError):
                check.verify_paths(kind, 'fixture', None)

    def runtime(self, document):
        kind = tables.component(document['request'])
        return {adapter: dict(adapter_digest=document[check.FIELD]['adapters'][adapter], targets=len(tables.nvfp4.targets(adapter)),
                              capture_changed_output=False, **(dict(paths=paths(kind, adapter)) if kind.backend == 'candle-cuda' else {}))
                for adapter in tables.ADAPTERS}

    def test_both_adapters_were_loaded_and_the_capture_changed_nothing(self):
        for scope, document in self.documents.items():
            good = self.runtime(document)
            with self.subTest(scope=scope), mock.patch.object(g.quant_native, 'verify_identity') as identity:
                check.verify_runtime(document, good)
                self.assertEqual([call.args for call in identity.call_args_list], [(document, value) for value in good.values()])
                for bad in (None, {}, dict(fixture=good['fixture'])):
                    with self.assertRaisesRegex(ValueError, 'both adapters'):
                        check.verify_runtime(document, bad)
                for change in (dict(adapter_digest='sha256:' + '0'*64), dict(targets=1), dict(capture_changed_output=True), dict(capture_changed_output=None)):
                    with self.assertRaisesRegex(ValueError, 'another adapter'):
                        check.verify_runtime(document, good | dict(full=good['full'] | change))
                if scope[0] == 'candle-cuda':
                    with self.assertRaisesRegex(ValueError, 'path'):
                        check.verify_runtime(document, good | dict(full=good['full'] | dict(paths={})))
            with self.assertRaisesRegex(ValueError, 'wrong observed'):
                check.verify_runtime(document, good)

    def report(self, document):
        kind = tables.component(document['request'])
        return dict(schema=tables.SCHEMA, plan_sha256=hashlib.sha256(g.canonical(document)).hexdigest(), device=dict(torch=check.TORCH[kind.backend]),
                    files={adapter: dict.fromkeys(tables.sizes(kind, adapter), '1'*64) for adapter in tables.ADAPTERS}, places=passing(kind))

    def test_the_report_decides(self):
        for document in self.documents.values():
            kind, report = tables.component(document['request']), self.report(document)
            plan_sha = report['plan_sha256']
            self.assertTrue(check.judge(kind, report, plan_sha, kind.backend)['accepted'])
            files = report['files']
            for change in (dict(schema='x'), dict(plan_sha256='x'), dict(device=dict(torch='2.0')), dict(extra=1), dict(files=dict(full=files['full'])),
                           dict(files=files | dict(full=dict(list(files['full'].items())[1:]))), dict(files=files | dict(full=dict.fromkeys(files['full'], 'x')))):
                with self.subTest(change=sorted(change)), self.assertRaises(ValueError):
                    check.judge(kind, report | change, plan_sha, kind.backend)
            place, row = next((name, row) for name, row in report['places']['full'].items() if 'o.residual' in row['native'])
            row['native']['o.residual'][0] = 1
            verdict = check.judge(kind, report, plan_sha, kind.backend)
            self.assertEqual((verdict['accepted'], len(verdict['failures'])), (False, 1))
            self.assertIn(place + ' o.residual', verdict['failures'][0])

    def test_the_verdict_and_the_summary_list_a_kind_that_only_the_other_adapter_requires(self):
        document = next(value for value in self.documents.values() if value['request']['mode'] == 'w4a16-q4kv')
        kind, report = tables.component(document['request']), self.report(document)
        self.assertNotIn('exception of section 4', check.summary(document, check.judge(kind, report, report['plan_sha256'], kind.backend)))
        report['places']['full']['short head 0-1']['rounding']['head']['predicted']['scale-bf16'] = 0
        verdict = check.judge(kind, report, report['plan_sha256'], kind.backend)
        line = 'full scale-bf16 head prompt rows: refused at all 1 places, required only with the other adapter'
        self.assertEqual((verdict['accepted'], verdict['covered']), (True, [line]))
        self.assertIn(f'Covered only by the exception of section 4:\n\n- {line}\n', check.summary(document, verdict))

    def argv(self, document):
        if document['request']['backend'] == 'mlx':
            root, separator, python = '/t', '/', '/t/venv/bin/python'
        else:
            root, separator, python = 'D:\\t', '\\', 'D:\\t\\venv\\python.exe'
        name = 'glimmer-adapter-native-{}7-1'
        at = lambda *parts: separator.join((root, *parts))
        work = name.format('work-')
        return check.grading_argv(python, at(name.format('src-'), *check.SCRIPT.split('/')), at(name.format(''), 'plan.json'), at('model'),
                                  at(work, 'full-adapter'), at(work, 'rows'), at(work, 'report.json'))

    def test_the_grading_child_read_only_the_files_of_its_run(self):
        for document in self.documents.values():
            argv = self.argv(document)
            with self.subTest(argv[0]), mock.patch.object(g.quant_native, 'verify_supervision') as supervision:
                def verify(value, run=7):
                    check.verify_grading(document, dict(argv=value, supervision='s'), dict(model=argv[5]), run, 1)
                verify(argv)
                self.assertEqual(supervision.call_args.args, (dict(policy=dict(document['policy'], deadlineSeconds=check.DEADLINE)), 's', argv))
                with self.assertRaisesRegex(ValueError, 'another run'):
                    verify(argv, run=8)
                for at in range(len(argv)):
                    with self.assertRaises(ValueError):
                        verify([*argv[:at], 'x', *argv[at+1:]])
                    if at not in (0, 1, 2):
                        other = argv[at].replace('7-1', '6-1') if '7-1' in argv[at] else argv[at] + 'x'
                        with self.assertRaisesRegex(ValueError, 'another run'):
                            verify([*argv[:at], other, *argv[at+1:]])
                with self.assertRaisesRegex(ValueError, 'another run'):
                    verify([*argv[:3], argv[3].replace('lora_layers_native', 'lora_layers'), *argv[4:]])
                other = [value.replace('work-', 'other-') for value in argv]
                with self.assertRaisesRegex(ValueError, 'another run'):
                    verify(other)
                for value in (argv[:-1], [*argv, 'x'], None):
                    with self.assertRaisesRegex(ValueError, 'wrong grading command'):
                        verify(value)

    def result(self, document):
        proof, argv = document['proof'], self.argv(document)
        report, compiled = self.report(document), dict(executable='/x', features=proof['cargo_features'])
        verdict = check.judge(tables.component(document['request']), report, report['plan_sha256'], document['request']['backend'])
        return dict(schema=tables.SCHEMA, source=document['source'], request=document['request'], run_id=7, run_attempt=1, plan_sha256=report['plan_sha256'],
                    **verdict, bindings={}, paths=dict(model=argv[5], draft=None, adapter='/a'), runtime=self.runtime(document), report=report,
                    grading=dict(argv=argv, supervision={}), compiled=compiled, executable_sha256='1'*64,
                    toolchain=dict(declaration_sha256=document['native_files']['rust-toolchain.toml']), build_preparation={}, discovery={},
                    discovery_argv=g.native.command(proof, True), supervision={}, execution=dict(body_completed=1, actual_devices=proof['expected_devices']),
                    body_argv=['/x', proof['fqn'], '--exact', '--ignored', '--nocapture', '--test-threads=1'], input_assessment={})

    @contextlib.contextmanager
    def guards(self):
        quiet = dict.fromkeys(('verify_identity', 'verify_process', 'verify_supervision'), mock.DEFAULT)
        with mock.patch.multiple(g.quant_native, **quiet), mock.patch.object(g, 'verify_loaded') as loaded, mock.patch.object(tables, 'require_lock', return_value=LOCK):
            yield loaded

    def test_a_published_result_is_replayed(self):
        for scope, document in self.documents.items():
            good = self.result(document)
            with self.subTest(scope=scope), self.guards() as loaded:
                self.assertTrue(check.validate(document, good, 7, 1)['accepted'])
                self.assertEqual(loaded.call_args.kwargs, dict(generated=good['grading']['argv'][6]))
                for change in (dict(accepted=False), dict(accepted=1), dict(failures=['x']), dict(covered=['x']), dict(exempt=['x']), dict(run_id=8), dict(source={}), dict(extra=1),
                               dict(plan_sha256='0'), dict(executable_sha256='x'), dict(discovery_argv=[]), dict(body_argv=[]), dict(compiled=dict(executable='/x', features=[])),
                               dict(toolchain=dict(declaration_sha256='0')), dict(execution=dict(good['execution'], body_completed=0)),
                               dict(execution=dict(good['execution'], actual_devices=['cpu']))):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        check.validate(document, good | change, 7, 1)
                for key in good:
                    with self.subTest(missing=key), self.assertRaises((ValueError, KeyError)):
                        check.validate(document, {name: value for name, value in good.items() if name != key}, 7, 1)
                with self.assertRaisesRegex(ValueError, 'locked method'):
                    check.validate(document | {check.FIELD: document[check.FIELD] | dict(lock_sha256='0'*64)}, good, 7, 1)
                with self.assertRaisesRegex(ValueError, 'locked method'):
                    check.validate({key: value for key, value in document.items() if key != check.FIELD}, good, 7, 1)

    def seal(self, document, change=lambda report: None, marker=check.MARKER, plan=None):
        """The last step of the job with a stand-in for the guarded grading process."""
        good = self.result(document)
        report = deepcopy(good['report'])
        change(report)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, work = root / 'out', root / 'work'
            child = work / 'rows'
            for folder in (out, child / 'fixture', child / 'full'):
                folder.mkdir(parents=True)
            for name in ('short.3.o', 'short.3.up.h', 'short.37.o'):
                (child / 'full' / name).write_bytes(b'x')
            (child / 'runtime.json').write_bytes(g.canonical(good['runtime']))
            (out / 'plan.json').write_bytes(g.canonical(document))
            called = []

            def guarded(argv, backend, policy, folder, env, label):
                called.append((argv, backend, policy))
                (folder / 'grading.stdout.log').write_text(marker + '\n', encoding='utf-8')
                (folder / 'report.json').write_bytes(g.canonical(report))
                return dict(process=1)
            error, execution = None, {key: good[key] for key in check.EXECUTION}
            with (self.guards(), mock.patch.object(g, 'replay_execution') as replay, mock.patch.object(check, 'guarded', guarded), mock.patch.object(check, 'verify_grading'),
                  mock.patch.object(check, 'load_policy', side_effect=lambda path: json.loads(path.read_bytes())), mock.patch.object(check, 'grading_python', return_value='python'),
                  mock.patch.object(check, 'digest', return_value=good['plan_sha256']),
                  mock.patch.object(g, 'verify_source_bytes'), mock.patch.object(g, 'plan', return_value=plan or document),
                  mock.patch.object(tables.GENERATORS[document['request']['build']], 'verify_full') as full, contextlib.redirect_stdout(io.StringIO()) as printed,
                  mock.patch.dict('os.environ', GITHUB_STEP_SUMMARY=str(root / 'summary.md'))):
                try:
                    check.seal(out, work, child, document, 7, 1, generated=work / 'full-adapter', bindings={}, plan_sha=good['plan_sha256'], paths=good['paths'], **execution)
                except ValueError as caught:
                    error = str(caught)
                replay.assert_called_once_with(out, document, execution)
            if error is None:
                full.assert_called_once()
            self.assertEqual(called[0][1:], (document['request']['backend'], dict(document['policy'], deadlineSeconds=check.DEADLINE)))
            path = out / 'diagnostic.json'
            return (error, json.loads(path.read_bytes()) if path.exists() else None, sorted(p.relative_to(out).as_posix() for p in (out / 'refused').rglob('*') if p.is_file()),
                    printed.getvalue())

    def test_a_refused_check_is_published_and_fails_the_job(self):
        for scope, document in self.documents.items():
            place = next(name for name in tables.expected(tables.COMPONENTS[scope], 'full') if name.startswith('short 3 ') and 'pack' not in name)

            def refuse(report):
                report['places']['full'][place]['native']['up.h'][0] = 2

            def accept(report):
                report['places']['full'][place]['controls']['one-head.attention'][0] = 0
            with self.subTest(scope=scope):
                error, result, kept, printed = self.seal(document)
                self.assertEqual((error, result['accepted'], kept), (None, True, []))
                self.assertIn('passed', printed)
                error, result, kept, printed = self.seal(document, refuse)
                self.assertIn('failed 1 times', error)
                self.assertEqual((result['accepted'], kept), (False, ['refused/full/short.3.o', 'refused/full/short.3.up.h']))
                self.assertIn('up.h: 2 of', printed)
                # A broken version that passes fails the check as well.
                error, result, *_ = self.seal(document, accept)
                self.assertIn('accepted full short 3', error)
                self.assertFalse(result['accepted'])
        for options, message in ((dict(marker='x'), 'did not finish'), (dict(plan=dict(x=1)), 'changed during')):
            error, result, *_ = self.seal(document, **options)
            self.assertIn(message, error)
            self.assertIsNone(result)

    def test_the_release_gate_fetches_a_replayed_result(self):
        from scripts.ci import glimmer_nvfp4_lora_native as published
        document = self.documents[SCOPES[0]]
        members = {'plan.json': g.canonical(document), 'diagnostic.json': g.canonical(self.result(document))}
        coordinate = COORD | dict(run_id=7)

        def fetch(files=members, value=document['request'], source=SOURCE_IDENTITY, **change):
            with (self.guards(), mock.patch.object(g, 'plan', return_value=document) as plan,
                  mock.patch.object(published, 'download', return_value=files) as download):
                result = check.fetch_verified_receipt(coordinate | change, value, source)
            plan.assert_called_once_with('adapter', value, SOURCE, replay=True)
            download.assert_called_once_with(coordinate, check.ARTIFACT, {'plan.json', 'diagnostic.json'})
            return result
        result, sha = fetch()
        self.assertEqual((result['accepted'], sha), (True, hashlib.sha256(members['diagnostic.json']).hexdigest()))
        with self.assertRaisesRegex(ValueError, 'of its source'):
            fetch(source=dict(revision='b'*40))
        for change in (dict(value=proof(SCOPES[0])), dict(source=dict(SOURCE_IDENTITY, tree='d'*40)), dict(run_id=8),
                       dict(files=members | {'plan.json': b'{}'}), dict(files=members | {'diagnostic.json': g.canonical(self.result(document) | dict(accepted=False))})):
            with self.subTest(change=sorted(change)), self.assertRaises(ValueError):
                fetch(**change)

    def test_the_grading_python_is_the_locked_one(self):
        self.assertEqual(check.grading_python('mlx', Path('/t'), 7, 1), Path(sys.executable))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with self.assertRaises((ValueError, OSError)):
                check.grading_python('candle-cuda', root, 7, 1)
            python = root / 'glimmer-adapter-teacher-7-1/Scripts/python.exe'
            python.parent.mkdir(parents=True)
            python.write_bytes(b'')
            self.assertEqual(check.grading_python('candle-cuda', root, 7, 1), python)

    def test_the_workflow_prepares_and_publishes_the_check_only_when_it_is_selected(self):
        text = (tables.ROOT / '.github/workflows/glimmer-adapter-native.yml').read_text(encoding='utf-8')
        self.assertIn("lora_layers=' + str('lora_layers' in plan).lower()", text)
        self.assertIn("(needs.plan.outputs.w8_window == 'true' || needs.plan.outputs.lora_layers == 'true')", text)
        self.assertIn("if: always() && needs.plan.outputs.lora_layers == 'true'", text)
        self.assertIn("if: success() && needs.plan.outputs.lora_layers == 'false' && ", text)
        self.assertIn(check.ARTIFACT + '-${{ github.sha }}-${{ github.run_id }}-${{ github.run_attempt }}', text)
        self.assertIn('glimmer-adapter-teacher-', text)


if __name__ == '__main__':
    unittest.main()
