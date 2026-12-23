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
        workflow = (ctrl.ROOT / ctrl.WORKFLOW).read_text()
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
            with patch.object(forward, 'elements', return_value={'0':1}):
                for case in forward.CASES:
                    (trace/(case+'.0')).write_bytes(b'ab')
                self.assertEqual(len(forward.inventory(root)), 3)
                (trace/'extra').touch()
                with self.assertRaises(ValueError):
                    forward.inventory(root)
                (trace/'extra').unlink()
                (trace/'base.0').write_bytes(b'a')
                with self.assertRaises(ValueError):
                    forward.inventory(root)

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
            (out/'receipt.json').write_text(json.dumps(child))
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
