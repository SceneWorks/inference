"""Source, shape, admission and refusal checks. No model or accelerator imports."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_native_training as ctrl, glimmer_training_forward as forward


class ForwardComparisonTests(unittest.TestCase):
    def test_source_bound_manual_selection_only(self):
        source = ctrl.bridge.git(ctrl.ROOT, 'rev-parse', 'HEAD')
        request = dict(selection=ctrl.NAME, source_sha=source, mode=forward.MODE, policy='gpu1',
                       backend='candle-cuda', training_reference=ctrl.rms.REFERENCE, download_missing=True)
        self.assertEqual(ctrl.exact_request(request, source), ctrl.POLICIES['gpu1'])
        for change in (dict(policy='gpu0'), dict(policy='mlx-nax', backend='mlx'),
                       dict(training_reference=dict(ctrl.rms.REFERENCE, artifact_id=1)),
                       dict(training_reference=dict(ctrl.rms.REFERENCE, gpu=0)), dict(devworks_sha=source)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.exact_request(request | change, source)
        with patch.object(ctrl.native, 'repository_identity', return_value=dict(revision=source)), \
                patch.object(ctrl.rms, 'REFERENCE', dict(ctrl.rms.REFERENCE, source_sha=source)):
            req = dict(request, training_reference=ctrl.rms.REFERENCE)
            doc = ctrl.plan(req, source)
            stock = ctrl.plan(dict(req, mode='numerical'), source)
        self.assertTrue(set(forward.SOURCES) <= doc['native_files'].keys())
        self.assertNotIn(forward.TEACHER, stock['native_files'])
        self.assertEqual(doc['policy'], stock['policy'])
        self.assertIsNone(doc['draw'])
        workflow = (ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding='utf-8')
        self.assertIn("if: runner.os == 'Windows' && fromJSON(inputs.request).mode == 'forward-diagnostic'", workflow)
        self.assertIn('--require-hashes --python "%VENV%\\Scripts\\python.exe" -r '+forward.SOURCES[3], workflow)

    def test_private_inventory_bound_and_wrong_shapes(self):
        self.assertEqual(2*sum(sum(forward.elements(k).values()) for k in forward.CASES), 350_691_968)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root/'boundaries'
            trace.mkdir()
            with patch.object(forward.shutil, 'disk_usage') as usage:
                usage.return_value.free = 0
                with self.assertRaises(ValueError):
                    forward.preflight(root)
                usage.return_value.free = 2**31
                forward.preflight(root)
            sizes = {'base.0':2, 'base.l0.silu':2, 'base.l0.scores1':4}
            with patch.object(forward, '_members', return_value=sizes):
                for name, n in sizes.items():
                    (trace/name).write_bytes(bytes(n))
                self.assertEqual(len(forward.inventory(root)), 3)
                (trace/'extra').touch()
                with self.assertRaises(ValueError):
                    forward.inventory(root)
                (trace/'extra').unlink()
                (trace/'base.0').write_bytes(b'a')
                with self.assertRaises(ValueError):
                    forward.inventory(root)

    def test_frozen_layer_zero_bounds_and_refusals(self):
        sizes = forward._layer_zero()
        self.assertEqual(sum(forward._members().values()), 475_622_992)
        self.assertEqual(sum(sizes.values()), 409714560)
        self.assertEqual(len(sizes)-len(forward._original()), 29)
        for name, expected in [('mlp_gate', 159*19968*2), ('scores0', 32*128*128*4),
                               ('prob1', 32*31*159*4), ('pv1', 32*31*128*4)]:
            self.assertEqual(sizes['base.l0.'+name], expected)
        self.assertFalse(any(k.startswith(('grpo.l0.', 'sft.l0.')) for k in sizes))
        good = {k:[0,0,0.] for k in forward.BF16 | forward.FP32}
        good['output'] = [155481, 0, 0.]
        forward.check_layer_zero(good)
        for k,value in [('unknown',[0,0,0]), ('norm',[1,0,0]), ('o',[2,0,1]),
                        ('output',[155482,0,0]), ('pv1',[False,2,1]), ('gate',[0,0]),
                        ('prob0',[0,1,float('nan')]), ('down',[0,1,1.1]),
                        ('scores1',[0,32*31*159+1,1])]:
            with self.subTest(key=k), self.assertRaises(ValueError):
                forward.check_layer_zero({**good, k:value})
        del good['k_rope']
        with self.assertRaises(ValueError):
            forward.check_layer_zero(good)

    def test_native_primitive_stock_and_restoration(self):
        sizes = forward._members()
        self.assertEqual(sizes['base.gemm.workspace.single.gate'], 159*4096*2)
        self.assertEqual(sizes['base.gemm.stock.strided.k'], 159*256*2)
        self.assertEqual(sizes['base.rms.q_norm.stock.scale'], 159*32*4)
        self.assertEqual(sizes['base.rms.pre_ff.vector.weighted'], 159*6656*4)
        self.assertEqual(sizes['base.rms.k_norm.vector.bf16'], 159*256*2)
        hashes = dict.fromkeys(sizes, '0'*64)
        state = dict(config=':4096:8', tf32_override='0', math=16, stream='own', version=120900,
                     workspace_bytes=32 << 20, restored=True, proof_pool=False)
        with self.assertRaises(ValueError):
            forward.check_native(hashes, state)
        digest = forward.artifact.sha(forward.canonical({k: hashes[k] for k in forward._layer_zero()}))
        with patch.object(forward, 'LAYER_BOUNDARIES', digest):
            forward.check_native(hashes, state)
            for change in (dict(math=0), dict(version=130000), dict(config=None), dict(tf32_override=None),
                           dict(workspace_bytes=0), dict(stream='default'), dict(restored=False), dict(proof_pool=True)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    forward.check_native(hashes, state | change)
            for key in ('l0.norm','gemm.stock.strided.v','gemm.restored.single.gate','gemm.restored.strided.q'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    forward.check_native(hashes | {'base.'+key:'1'*64}, state)

    def test_primitive_comparison_requires_exact_original_and_bounded_metrics(self):
        layer = {k:[0,0,0.] for k in forward.BF16 | forward.FP32}
        layer['output'] = [155481,0,0.]
        values = {k:[0,0.] for k in forward.GEMM | forward.RMS32 | forward.RMS16
                  if not k.startswith('gemm.restored.')}
        self.assertEqual(len(values), 46)
        with self.assertRaises(ValueError):
            forward.check_comparison(layer, values)
        with patch.object(forward, 'LAYER_COMPARISONS', forward.artifact.sha(forward.canonical(layer))):
            forward.check_comparison(layer, values)
            for key, row in [('unknown',[0,0.]), ('gemm.stock.strided.q',[1,.1]),
                             ('gemm.workspace.single.v',[159*256+1,.1]), ('rms.q_norm.stock.scale',[159*32+1,.2]),
                             ('rms.norm.vector.bf16',[False,0.]), ('rms.norm.stock.weighted',[1,float('nan')])]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    forward.check_comparison(layer, values | {key:row})
            del values['gemm.stock.single.k']
            with self.assertRaises(ValueError):
                forward.check_comparison(layer, values)

    def test_raw_boundaries_removed_after_both_guards_or_terminal_failure(self):
        completed = dict(scope='supervisor-owned-windows-job', root_pid=17, root_returncode=0,
                         waited_returncode=0, job_member_pids=[], owned_pids=[])
        for mode in ('success','native-exit','teacher-exit','admission','verify','unknown'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                out = root/'training'
                out.mkdir()
                raw = out/'boundaries'/'base.l0.pv0'
                def run(prepare, stage):
                    if stage == 'teacher' and mode == 'admission':
                        raise ValueError('preflight')
                    self.assertEqual(prepare(None), [stage])
                    if stage == 'native':
                        raw.parent.mkdir()
                        raw.write_bytes(b'partial')
                        (out/'receipt.json').write_bytes(b'local claim')
                    self.assertTrue(raw.exists())
                    if mode == stage+'-exit' or mode == 'unknown':
                        error = ValueError('exit')
                        if mode != 'unknown':
                            error.owned_completion = dict(completed, root_returncode=1, waited_returncode=1)
                        raise error
                    return dict(device_claim=dict(owned_execution_completion=completed))
                def execute():
                    with patch.object(forward, 'guarded', run), forward.disposable(root, out) as guard:
                        guard(['native'], 'native')
                        guard(['teacher'], 'teacher')
                        self.assertTrue(raw.exists())
                        if mode == 'verify':
                            raise ValueError('verification failed')
                if mode == 'success':
                    execute()
                else:
                    with patch('builtins.print') as report, self.assertRaises(ValueError) as failure:
                        execute()
                    if mode == 'unknown':
                        message = 'forward boundaries=retained-completion-unverified'
                        self.assertEqual(failure.exception.__notes__, [message])
                        report.assert_called_once_with(message, file=forward.sys.stderr, flush=True)
                    else:
                        report.assert_not_called()
                self.assertEqual(raw.exists(), mode == 'unknown')
                self.assertEqual((out/'receipt.json').read_bytes(), b'local claim')

    def test_cleanup_error_preserves_original_rejection(self):
        for secondary in (ValueError('foreign'), OSError('private')):
            with self.subTest(error=type(secondary)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                out = root/'training'
                out.mkdir()
                primary = ValueError('original')
                with patch.object(forward, '_discard', side_effect=secondary), \
                        patch('builtins.print', side_effect=BrokenPipeError) as report:
                    with self.assertRaises(ValueError) as failure:
                        with forward.disposable(root, out):
                            raise primary
                    self.assertIs(failure.exception, primary)
                    message = 'forward boundaries=cleanup-refused-or-incomplete'
                    self.assertEqual(primary.__notes__, [message])
                    report.assert_called_once_with(message, file=forward.sys.stderr, flush=True)
                    with self.assertRaises(type(secondary)):
                        with forward.disposable(root, out):
                            pass

    def test_cleanup_refuses_linked_or_foreign_members(self):
        for mode in ('directory','file','foreign'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                out = root/'training'
                out.mkdir()
                foreign = root/'other'
                foreign.mkdir()
                target = foreign/'sft.0'
                target.write_bytes(b'unrelated')
                trace = out/'boundaries'
                with self.assertRaises((ValueError,OSError)):
                    with forward.disposable(root, out):
                        if mode == 'directory':
                            trace.symlink_to(foreign, target_is_directory=True)
                        else:
                            trace.mkdir()
                            if mode == 'file':
                                (trace/'sft.0').symlink_to(target)
                            else:
                                (trace/'other').write_bytes(b'foreign')
                self.assertEqual(target.read_bytes(), b'unrelated')
                if mode == 'foreign':
                    self.assertEqual((trace/'other').read_bytes(), b'foreign')

    def test_control_counts_and_identity_are_closed(self):
        targets, report = {}, {}
        for case, (_, _, key) in forward.CASES.items():
            targets[key] = memoryview(key.encode())
            report[case] = dict(teacher_logits_sha256=ctrl.artifact.sha(key.encode()),
                                comparisons={k:[0,0] for k in (*forward.elements(case), 'logits')})
        report['base']['comparisons']['46'] = [7, 7]
        report['base']['comparisons']['47'] = [6, 0]
        forward.check_controls(report, targets)
        for field, change in [('0', [2,1]), ('head', [-1, 0]), ('logits',[1,0]), ('1',[True, True]),
                              ('norm',[6657,6657]), ('extra','private')]:
            bad = deepcopy(report)
            bad['base']['comparisons'][field] = change
            with self.assertRaises(ValueError):
                forward.check_controls(bad, targets)
        report['grpo']['teacher_logits_sha256'] = report['sft']['teacher_logits_sha256']
        with self.assertRaises(ValueError):
            forward.check_controls(report, targets)

    def test_exact_native_failure_required_before_teacher(self):
        a = ctrl.artifact
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp)
            out = ref/'training'
            out.mkdir()
            (out/'boundaries').mkdir()
            (ref/'manifest.json').write_bytes(b'{}')
            (out/'native.f32le').write_bytes(b'abcd')
            context = dict(source='a'*40, manifest=ctrl.digest(ref/'manifest.json'), forward_diagnostic=True)
            child = dict(schema='native-glimmer-training-v1', mode='numerical', source=context['source'],
                         manifest=context['manifest'], details={'native':a.sha(b'abcd')})
            (out/'receipt.json').write_text(json.dumps(child), encoding='utf-8')
            summary = dict(matrix_rows=145, failed_rows=forward.FAILURES.copy(), ratios=[[0,0,0,0,0]]*145)
            def check():
                return forward.stock(out, context, ref, ctrl.rms.RECEIPT, lambda *args, **kwargs:summary)
            with patch.object(forward, 'STOCK', a.sha(b'abcd')), patch.object(a, 'WIDTH', 4), \
                    patch.object(a, 'verify_directory', return_value=ctrl.rms.RECEIPT), \
                    patch.object(a, 'checked_result') as compare:
                with self.assertRaises(ValueError):
                    check()
                compare.side_effect = ValueError('grpo.logprob: scalar error')
                with self.assertRaises(ValueError):
                    check()
                compare.side_effect = ValueError('grpo.reference: scalar error 1 exceeds 0.1')
                self.assertIs(check()['accepted'], False)
                summary['failed_rows'].pop()
                with self.assertRaises(ValueError):
                    check()
                (out/'native.f32le').write_bytes(b'wxyz')
                with self.assertRaisesRegex(ValueError,'stock numerical'):
                    check()
