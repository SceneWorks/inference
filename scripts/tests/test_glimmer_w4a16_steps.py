"""INT4 W4A16 step rule: its bound, its controls and the parts it takes from the locked W4A8 rule."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_quant_native as ctrl, glimmer_w4a16_steps as w4a16, glimmer_w4a8_steps as locked
from scripts.tests import test_glimmer_w4a8_steps as cuda

rule = w4a16.rule


def passing(q4):
    """A clean report: no refused value, and every control refused."""
    cases = w4a16.expected_counts(q4)
    for blocks in cases.values():
        for block in blocks.values():
            for groups in block['spans'].values():
                for group in ('native', 'reference', 'controls'):
                    groups[group] = {step: [int(group == 'controls'), n] for step, n in groups[group].items()}
                if 'rounding' in groups:
                    groups['rounding'] = {step: dict(values=n, permitted=100, expected=1., native=0, reference=0,
                                                     controls=dict.fromkeys(w4a16.ROUNDING_CONTROLS, 101))
                                          for step, n in groups['rounding'].items()}
            if 'pack' in block:
                block['pack'] = {step: [0, n] for step, n in block['pack'].items()}
    return cases


class Protocol(unittest.TestCase):
    def test_the_rule_is_the_documented_version(self):
        # A change after a run needs a recorded reason in quant_native.md and a new run.
        self.assertEqual(hashlib.sha256((ctrl.ROOT / w4a16.SCRIPT).read_bytes()).hexdigest(),
                         'a1d0570d75bc65a3115e3826edfcb240e4560acc3f2234a00c6ef03650d08a72')

    def test_only_the_named_parts_differ_from_the_locked_file(self):
        self.assertEqual(rule.__file__, locked.__file__)
        self.assertIsNot(rule, locked)
        for name, value in vars(locked).items():
            other = vars(rule)[name]
            if name in w4a16.REPLACED:
                self.assertIs(other, getattr(w4a16, name))
                self.assertIsNot(value, other)
            elif callable(value) and getattr(value, '__module__', None) == locked.__name__:
                self.assertEqual(value.__code__, other.__code__, name)
            elif not name.startswith('__') and not callable(value):
                self.assertEqual(value, other, name)

    def test_the_capture_has_no_activation_codes_or_scales(self):
        for q4 in (False, True):
            files, old = rule.sizes(q4), locked.sizes(q4)
            removed = set(old) - set(files)
            layers = sum(len(locked.layers(name)) for name in locked.SPANS)
            self.assertEqual(len(removed), 2*8*layers + 2*len(locked.SPANS))
            self.assertTrue(all(name.endswith(('.codes', '.scale')) for name in removed))
            self.assertEqual({name: old[name] for name in files}, files)
            self.assertEqual(sum(files.values()), 748_817_856 if q4 else 734_821_376)
        self.assertEqual(set(rule.sample_sizes()), set(locked.SAMPLES) - {'k.codes', 'k.scale'})

    def test_every_control_is_required_where_it_applies(self):
        for q4 in (False, True):
            clean = passing(q4)
            self.assertEqual(rule.failures(clean, q4), [])
            for name, blocks in clean.items():
                for layer, block in blocks.items():
                    for span, groups in block['spans'].items():
                        if not layer.isdigit():
                            continue
                        wanted = {'gate-silu.o_in'}
                        if locked.layer_global(int(layer)):
                            wanted.add('kv-unquantized.attention' if q4 else 'kv-quantized.attention')
                        else:
                            wanted |= {'rope-bf16.q_rope', 'rope-bf16.k_rope'}
                        self.assertEqual(set(groups['controls']), wanted, (name, layer, span))
            for control in ('gate-silu.o_in', 'kv-unquantized.attention' if q4 else 'kv-quantized.attention'):
                broken = deepcopy(clean)
                broken['long']['51']['spans']['17135-17167']['controls'][control][0] = 0
                self.assertEqual(len(rule.failures(broken, q4)), 1)
                del broken['long']['51']['spans']['17135-17167']['controls'][control]
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    rule.failures(broken, q4)
            # One refused value refuses the source, and so does an accepted rounding control.
            broken = deepcopy(clean)
            broken['tool']['37']['spans']['697-729']['native']['down'][0] = 1
            self.assertEqual(len(rule.failures(broken, q4)), 1)
            for control in w4a16.ROUNDING_CONTROLS:
                for place in (('short', '20', '153-161', 'down'), ('long', 'head', 'predictors', 'head')):
                    broken = deepcopy(clean)
                    broken[place[0]][place[1]]['spans'][place[2]]['rounding'][place[3]]['controls'][control] = 100
                    self.assertEqual(len(rule.failures(broken, q4)), 1)
            with self.assertRaises(ValueError):
                rule.failures(cuda.passing(q4), q4)

    def test_the_scratch_of_another_mode_or_with_codes_is_refused(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(w4a16, 'sizes', return_value={'short.0.q': 2}):
            root = Path(root)
            (root / 'steps').mkdir()
            (root / 'steps/short.0.q').write_bytes(b'xy')

            def native(mode):
                (root / 'native.json').write_text(json.dumps(dict(request=dict(mode=mode), runtime={})))
            for mode in w4a16.MODES:
                native(mode)
                rule.verify_scratch(root)
            for mode in ('w4a8-bf16kv', 'w4a8-q4kv'):
                native(mode)
                with self.assertRaisesRegex(ValueError, 'wrong W4A16 step capture'):
                    rule.verify_scratch(root)
            native('w4a16-q4kv')
            (root / 'steps/short.0.q.codes').write_bytes(b'xy')
            with self.assertRaisesRegex(ValueError, 'incomplete or unexpected'):
                rule.verify_scratch(root)
            (root / 'steps/short.0.q.codes').unlink()
            (root / 'steps/short.0.q').write_bytes(b'xyz')
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                rule.verify_scratch(root)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "safetensors")), "needs PyTorch")
    def test_synthetic_arithmetic_in_its_own_process(self):
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_w4a16_steps.Synthetic'], cwd=ctrl.ROOT,
                                env=os.environ | {cuda.SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        self.assertNotIn('skipped', result.stderr)


# One name only, so that unittest does not also collect the tests of the parent class.
class Synthetic(cuda.Synthetic if cuda.SYNTHETIC in os.environ else unittest.TestCase):
    """Random operands of the W4A8 tests, multiplied without activation codes."""

    MODE = 'w4a16-q4kv'

    @classmethod
    def setUpClass(cls):
        if cuda.SYNTHETIC not in os.environ:
            raise unittest.SkipTest('runs in the child process of Protocol')
        super().setUpClass()

    def reference(self, layer):
        ref, other = super().reference(layer), super().reference((layer+1) % 52)
        ref.mode = self.MODE
        ref.weights.update({name: value for name, value in other.weights.items() if name not in ref.weights})
        ref.dense.update(other.dense)
        return ref

    def capture(self, ref, layer, start, rows=32, q4=False):
        return w4a16.without_codes(super().capture(ref, layer, start, rows, q4))

    def ends(self, vocabulary=2048):
        ref, x = super().ends(vocabulary)
        ref.mode, multiplier = self.MODE, ref.text['output_multiplier']
        x['logits'] = 20. * (ref.linear(x['norm'], 'lm_head').float() * multiplier / 20.).tanh()
        return ref, dict(tap=x['tap'], norm=x['norm'], logits=x['logits'])

    def check(self, ref, x, layer, start, rows=32):
        with self.torch.inference_mode():
            result = rule.check_layer(self.q, ref, x, layer, ((start, start+rows),))
        return result['spans'][f'{start}-{start+rows}'], result.get('pack', {})

    def clean(self, span, pack=()):
        self.assertEqual(self.wrong(span['native'] | span['reference'] | dict(pack)), set())
        self.assertEqual(self.wrong(span.get('controls', {})), set(span.get('controls', {})))
        for name, row in span['rounding'].items():
            self.assertLessEqual(max(row['native'], row['reference']), row['permitted'], name)
            self.assertEqual(set(row['controls']), set(w4a16.ROUNDING_CONTROLS))
            self.assertGreater(min(row['controls'].values()), row['permitted'], (name, row))

    def test_correct_steps_pass_and_every_control_is_refused_at_covered_positions(self):
        for layer, start, rows, q4 in ((0, 0, 32, False), (0, 2032, 32, True), (49, 17135, 32, True), (3, 0, 32, True), (3, 0, 32, False),
                                       (3, 2335, 32, False), (51, 17135, 32, True), (51, 17135, 32, False),
                                       (20, 153, 8, False), (23, 153, 8, True), (23, 153, 8, False)):
            with self.subTest(layer=layer, start=start, q4=q4):
                ref = self.reference(layer)
                x = self.capture(ref, layer, start, rows, q4=q4 and locked.layer_global(layer))
                span, pack = self.check(ref, x, layer, start, rows)
                self.clean(span, pack)
                self.assertEqual({name.split('.')[0] for name in span['controls']}, {'gate-silu', *(
                    ['kv-unquantized' if q4 else 'kv-quantized'] if locked.layer_global(layer) else ['rope-bf16'])})
                self.assertFalse([name for name in span['native'] if '.' in name])

    def test_a_defect_in_the_native_step_fails_that_step(self):
        torch, q = self.torch, self.q
        for q4 in (False, True):
            ref, start = self.reference(3), 129
            x = self.capture(ref, 3, start, q4=q4)
            # The W4A8 path, the next layer's weights and BF16 partial sums, in place of the native output.
            wrong = {}
            for key, (module, before) in locked.components.PROJECTIONS.items():
                name = f'model.language_model.layers.3.{module}'
                _, _, controls = w4a16.projection(torch, q, ref, name, x[before])
                ref.mode = 'w4a8-q4kv'
                self.assertTrue(torch.equal(controls['activation-int8'], ref.linear(x[before], name)))
                ref.mode = self.MODE
                other = w4a16.neighbour(name)
                self.assertEqual(other, f'model.language_model.layers.4.{module}')
                self.assertTrue(torch.equal(controls['weights-swapped'], ref.linear(x[before], other)))
                wrong[key] = controls
            for control in w4a16.ROUNDING_CONTROLS:
                for key in locked.INPUT:
                    row = self.check(ref, {**x, key: wrong[key][control]}, 3, start)[0]['rounding'][key] if key in ('q', 'o', 'down') else None
                    if row:
                        self.assertEqual(row['native'], row['controls'][control])
                        self.assertGreater(row['native'], row['permitted'], (control, key))
            # Q4 KV omitted where it is due, and applied where it is not.
            history = [x[key].reshape(-1, 2, 128) for key in locked.HISTORY]
            keys = history if q4 else list(map(q.fractional_cache, history))
            attention = locked.sealed_attention(q, ref, x, 3, start, *keys)
            self.assertIn('attention', self.wrong(self.check(ref, {**x, 'attention': attention}, 3, start)[0]['native']))
            gated = {**x, 'o_in': x['attention'] * q.F.silu(x['gate'])}
            self.assertIn('o_in', self.wrong(self.check(ref, gated, 3, start)[0]['native']))

    def test_the_head_multiplies_the_final_norm_and_each_defect_fails(self):
        torch, q = self.torch, self.q
        ref, x = self.ends()
        with torch.inference_mode(), mock.patch.object(rule, 'VOCABULARY', 2048):
            result = rule.check_head(q, ref, x)
            self.clean(result)
            self.assertEqual(set(result['native']), {'norm', 'head', 'logits'})
            self.assertEqual(set(result['controls']), {'norm-scaled.norm', 'multiplier-bf16.logits'})
            limit = result['rounding']['head']['permitted']
            for name, value in w4a16.projection(torch, q, ref, 'lm_head', x['norm'])[2].items():
                logits = 20. * (value.float() * ref.text['output_multiplier'] / 20.).tanh()
                self.assertGreater(rule.check_head(q, ref, x | dict(logits=logits))['rounding']['head']['native'], limit, name)
            self.assertEqual(w4a16.neighbour('lm_head'), 'model.language_model.embed_tokens')

    def test_the_projection_bound_holds_for_every_order_and_separates_defects_at_every_width(self):
        import numpy as np
        torch, q = self.torch, self.q
        for k in (4096, 6656, 19968):
            n, name = 256, 'model.language_model.layers.0.p'
            ref = self.q.QuantReference(dict(text_config={}, vision_config={}), {}, torch.bfloat16, 'int4', self.MODE, {})
            for matrix in (name, w4a16.neighbour(name)):
                ref.weights.update({
                    matrix + '.weight_packed': torch.randint(0, 256, (n, k//2), generator=self.random).byte(),
                    matrix + '.weight_scale': (torch.rand(n, k//256, generator=self.random)*.004 + .001).half(),
                    matrix + '.weight_offset': (torch.rand(n, k//256, generator=self.random) - 8).half()})
            ref.dense = {matrix + '.weight': ('BF16', (n, k)) for matrix in (name, w4a16.neighbour(name))}
            x = self.normal(32, k)
            weight = ref.matrix(name, slice(0, n))
            (exact, bound), norm, wrong = w4a16.projection(torch, q, ref, name, x)
            permitted, _ = locked.rounding_limit(torch, exact, norm, k)
            rounded = locked.bf16(torch, exact)
            products = (x.float()[:, None] * weight).numpy()
            # Each product of two BF16 values is exact in FP32, so only the additions round.
            self.assertTrue((products == x.double()[:, None].numpy() * weight.double().numpy()).all())
            total = np.add.accumulate
            lanes = total(products.reshape(32, n, -1, 32), 2)[:, :, -1]
            halves = products[..., :k//2].sum(-1) + products[..., k//2:].sum(-1)
            for order, value in dict(gemm=(x.float() @ weight.T).numpy(), forward=total(products, -1)[..., -1],
                                     backward=total(products[..., ::-1], -1)[..., -1], lanes=total(lanes, -1)[..., -1], halves=halves).items():
                value = torch.from_numpy(np.ascontiguousarray(value))
                with self.subTest(k=k, order=order):
                    self.assertTrue(((value.double() - exact).abs() <= bound).all())
                    self.assertFalse(locked.refused(torch, value.bfloat16(), (exact, bound)).any())
                    self.assertLessEqual(int(locked.differs(torch, value.bfloat16(), rounded).sum()), permitted)
            for control, value in wrong.items():
                with self.subTest(k=k, control=control):
                    self.assertGreater(int(locked.differs(torch, value, rounded).sum()), permitted)


if cuda.SYNTHETIC in os.environ:
    for _name in [name for name in dir(cuda.Synthetic) if name.startswith('test_') and name not in vars(Synthetic)]:
        setattr(Synthetic, _name, None)

if __name__ == '__main__':
    unittest.main()
