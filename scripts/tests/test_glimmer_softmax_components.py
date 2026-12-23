"""Metadata, operand arithmetic and refusal only. No model or CUDA calls."""
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_native as native
from scripts.ci import glimmer_quant_native as quant
from scripts.ci import glimmer_softmax_components as softmax


class NativeSoftmaxDiagnostic(unittest.TestCase):
    def test_exact_frozen_selection_and_original_placement_only(self):
        source = 'a' * 40
        for build, gpu in (('bf16', 0), ('candle_q8', 1)):
            req = softmax.request(source, build)

            def validate(candidate):
                if gpu == 0:
                    return native.exact_request('adapter', candidate, source)[1]
                return quant.exact_request(candidate, source)[1]

            self.assertEqual(validate(req), quant.POLICIES[f'glimmer-quant-native-gpu{gpu}-v1'])
            for key in ('bf16_reference', 'adapter_reference' if gpu == 0 else 'quant_reference'):
                with self.assertRaises(ValueError):
                    validate(dict(req, **{key: dict(req[key], run_id=123)}))
            for key in ('layer_residency', 'offload_policy'):
                with self.assertRaises(ValueError):
                    validate(dict(req, **{key: 'sequential'}))
            with self.assertRaises(ValueError):
                validate(dict(req, backend='mlx'))
            with self.assertRaises(ValueError):
                validate(dict(req, mode='w8a8-bf16kv'))
            doc = dict(request=req)
            with self.assertRaisesRegex(ValueError, 'diagnostics cannot qualify'):
                if gpu == 0:
                    native.verify_child('adapter', doc, None, None, None, None, None)
                else:
                    quant.verify_child(doc, None, None, None, None, None)

    def test_bounded_actual_geometry_and_no_torch_install(self):
        self.assertNotIn('scripts/ci/glimmer_w4a8_components.py', softmax.SOURCES)
        self.assertEqual([chunks for _, chunks in softmax.cases()],
                         [[156]+[1]*5, [256,256,212]+[1]*5])
        self.assertEqual(sum(softmax.inventory().values()), 28656840)
        self.assertNotIn('receipt.json', softmax.names())
        self.assertIn('rows/tool.7.operands.f32le', softmax.names())
        self.assertIn('rows/tool.tap49.division.f32le', softmax.names())
        self.assertNotIn('rows/window.logits.division.f32le', softmax.names())
        with patch.object(softmax.schedule, 'geometry', return_value=dict(chunks=[256]*8+[1])):
            with self.assertRaisesRegex(ValueError, 'warp comparator'):
                softmax.inventory()

    def test_replay_same_fp32_sum_distinguishes_division_and_refuses_wrong_data(self):
        nums = [1., .5, .25] + [0.]*29
        total = sum(nums)
        stock = [softmax.f32(x*softmax.f32(1/total)) for x in nums]
        direct = [softmax.f32(x/total) for x in nums]
        self.assertEqual(softmax.operands(nums+[total], stock, direct), (0,0))
        nums = [1., .1875, .4375] + [0.]*29
        total = sum(nums)
        stock = [softmax.f32(x*softmax.f32(1/total)) for x in nums]
        direct = [softmax.f32(x/total) for x in nums]
        self.assertEqual(softmax.operands(nums+[total], stock, direct), (1,0))
        self.assertEqual(softmax.operands(nums+[total], direct, direct), (0,1))
        with self.assertRaisesRegex(ValueError, 'denominator'):
            softmax.operands(nums+[total+1], stock, direct)
        with self.assertRaisesRegex(ValueError, 'division'):
            softmax.operands(nums+[total], stock, stock)
