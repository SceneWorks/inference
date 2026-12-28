"""LoRA layer check on BF16 and INT4: tables, verdict, lock and synthetic arithmetic (SW-7687)."""
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_lora_layers as tables
from scripts.ci import glimmer_nvfp4_lora as nvfp4
from scripts.ci import glimmer_w4a8_steps as steps

SYNTHETIC = 'GLIMMER_LORA_LAYERS_SYNTHETIC'  # Set only in the child process that may import PyTorch.
ROOT = tables.ROOT
KINDS = {f'{row.backend} {row.product}': row for row in tables.COMPONENTS.values()}
CUDA, MLX = KINDS['candle-cuda W4A16'], KINDS['mlx W4A8']


def passing(kind):
    """A report in which nothing failed and every broken version was refused."""
    report = {}
    for adapter in tables.ADAPTERS:
        report[adapter] = {}
        for place, counts in tables.expected(kind, adapter).items():
            result = {side: {step: [0, total] for step, total in counts[side].items()} for side in ('native', 'reference')}
            result['controls'] = {name: [1, total] for name, total in counts['controls'].items()}
            result['moved'] = {name: [1, total, 1.5] for name, total in counts['moved'].items()}
            result['rounding'] = {}
            for key, total in counts['rounding'].items():
                names = tables.ROUNDING[kind.product] if key == 'head' else tables.rounding_controls(kind, adapter, int(place.split()[1]), key)
                result['rounding'][key] = dict(permitted=total//20, expected=total/250, native=1, reference=0,
                                               controls=dict.fromkeys(names, total//4), predicted=dict.fromkeys(names, .4))
            report[adapter][place] = result
    return report


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = {name: passing(kind) for name, kind in KINDS.items()}

    def verdict(self, kind, adapter=None, place=None, change=None):
        report = {name: dict(places) for name, places in self.reports[f'{kind.backend} {kind.product}'].items()}
        if place:
            row = report[adapter][place] = json.loads(json.dumps(report[adapter][place]))
            change(row)
        return tables.verdict(kind, report)[:2]

    def test_scope(self):
        self.assertEqual(sorted(tables.COMPONENTS), [
            ('candle-cuda', 'bf16', 'native-bf16kv'), ('candle-cuda', 'int4', 'w4a16-q4kv'),
            ('mlx', 'bf16', 'native-bf16kv'), ('mlx', 'int4', 'w4a8-q4kv')])
        self.assertEqual([row.limits for row in tables.COMPONENTS.values() if not row.v3], ['v1'])
        for row in (dict(backend='mlx', build='int4', mode='w4a16-q4kv'), dict(backend='candle-cuda', build='nvfp4', mode='mixed-bf16kv')):
            self.assertIsNone(tables.component(row))

    def test_every_component_passes_and_covers_all_layers(self):
        for name, kind in KINDS.items():
            with self.subTest(name):
                found, exempt = self.verdict(kind)
                self.assertEqual(found, [])
                hidden = {line.split(': ')[0].split()[-1].split('.')[0] for line in exempt}
                self.assertEqual(hidden, set(tables.PROMPT_HIDDEN) if kind.backend == 'mlx' else set())
                for adapter in tables.ADAPTERS:
                    places = tables.expected(kind, adapter)
                    self.assertEqual({int(place.split()[1]) for place in places if place.split()[1].isdigit()}, set(range(52)))
                self.assertIn('long 51 17135-17167'.split()[0], {place.split()[0] for place in tables.expected(kind, 'fixture')})

    def test_modes_have_their_own_cache_and_activation_controls(self):
        for kind in KINDS.values():
            names = {name.split('.')[0] for counts in tables.expected(kind, 'full').values() for name in counts['controls']}
            rounding = set(tables.ROUNDING[kind.product])
            self.assertEqual('kv-unquantized' in names, kind.q4)
            self.assertEqual('kv-quantized' in names, not kind.q4)
            self.assertEqual('codes-truncated' in names, kind.codes)
            self.assertEqual('activation-unquantized' in rounding, kind.codes)
            self.assertEqual('activation-int8' in rounding, not kind.codes)
            self.assertLessEqual({'scale-alpha-over-r', 'left-out', 'swapped-gate-up', 'next-layer', 'b-from-other-layer', 'rope-bf16',
                                  'packed-input', 'one-head', 'projection-skip'}, names)

    def test_a_missing_step_place_or_adapter_is_refused(self):
        place = 'short 30 156-161'
        for change in (lambda row: row['native'].pop('attention'), lambda row: row['controls'].pop('one-head.attention'),
                       lambda row: row['rounding'].pop('up'), lambda row: row['rounding']['up']['predicted'].popitem(),
                       lambda row: row['moved'].popitem()):
            with self.assertRaisesRegex(ValueError, 'incomplete report'):
                self.verdict(CUDA, 'full', place, change)
        with self.assertRaisesRegex(ValueError, 'wrong count'):
            self.verdict(CUDA, 'full', place, lambda row: row['native'].update(attention=[0, 1]))
        for report in ({'fixture': self.reports['candle-cuda W4A16']['fixture']},
                       {**self.reports['candle-cuda W4A16'], 'full': {key: row for key, row in self.reports['candle-cuda W4A16']['full'].items() if key != place}}):
            with self.assertRaisesRegex(ValueError, 'incomplete report'):
                tables.verdict(CUDA, report)

    def test_a_refused_step_and_an_accepted_broken_version_fail(self):
        place = 'short 30 156-161'
        for side in ('native', 'reference'):
            found, _ = self.verdict(MLX, 'full', place, lambda row: row[side]['q.residual'].__setitem__(0, 3))
            self.assertEqual(found, [f'{side} full {place} q.residual: 3 of 20480 values refused'])
            found, _ = self.verdict(MLX, 'full', place, lambda row: row['rounding']['up'].update({side: row['rounding']['up']['permitted']+1}))
            self.assertEqual(len(found), 1)
            self.assertIn(f'{side} full {place} rounding up', found[0])
        for name in tables.expected(MLX, 'full')[place]['controls']:
            found, _ = self.verdict(MLX, 'full', place, lambda row: row['controls'][name].__setitem__(0, 0))
            self.assertEqual(len(found), 1, name)
            self.assertIn(f'accepted full {place} {name}', found[0])
        for name in tables.ROUNDING['W4A8']:
            found, _ = self.verdict(MLX, 'full', place, lambda row: row['rounding']['up']['controls'].update({name: row['rounding']['up']['permitted']}))
            self.assertEqual(len(found), 1, name)

    def test_only_the_operands_exempt_a_rounding_control(self):
        place = 'short 30 156-161'

        def edit(share, count):
            def change(row):
                up = row['rounding']['up']
                up['predicted']['weight-fp32'], up['controls']['weight-fp32'] = share, count
            return self.verdict(CUDA, 'full', place, change)
        permitted = 5*19968//20
        self.assertTrue(edit(2*permitted/(5*19968)+1e-6, 0)[0])
        found, exempt = edit(2*permitted/(5*19968), 0)
        self.assertEqual((found, len(exempt)), ([], 1))
        self.assertTrue(exempt[0].endswith(', accepted'))
        self.assertEqual(tables.exemptions(exempt), {'full': {'weight-fp32': [0, 1]}})
        # Exempt and accepted everywhere: the kind itself was then never tested.
        report = json.loads(json.dumps(self.reports['candle-cuda W4A16']))
        for name, row in report['full'].items():
            if not name.endswith(' pack') and 'up' in row['rounding']:
                row['rounding']['up']['predicted']['weight-fp32'] = 0
                row['rounding']['up']['controls']['weight-fp32'] = 0
        found, _, _ = tables.verdict(CUDA, report)
        self.assertEqual({line.split(': ')[0] for line in found}, {nvfp4.UNMET.split(': ')[0]})
        self.assertEqual(len(found), 2)  # Prompt rows and one-token rows.

    def without(self, *cells, control='scale-bf16', key='head', group=tables.ROWS[0]):
        """A report whose operands require `control` nowhere, except as `cells` say: {(adapter, place): (share, count)}."""
        cells, report = dict(cells), json.loads(json.dumps(self.reports['candle-cuda W4A16']))
        prompts = {name: nvfp4.prompt(case) for name, case in steps.frozen().items()}
        for adapter, places in report.items():
            for place, row in places.items():
                if key in row['rounding'] and tables.row_group(place, prompts) == group:
                    share, count = cells.pop((adapter, place), (0, None))
                    row['rounding'][key]['predicted'][control] = share
                    if count is not None:
                        row['rounding'][key]['controls'][control] = count
        self.assertEqual(cells, {})
        return tables.verdict(CUDA, report)

    def test_a_kind_that_only_the_other_adapter_requires_is_covered_if_it_was_refused_everywhere(self):
        full, fixture, permitted = ('full', 'short head 0-1'), ('fixture', 'long head 0-1'), tables.VOCABULARY//20
        missing = [f'{nvfp4.UNMET}{adapter} scale-bf16 head prompt rows' for adapter in ('fixture', 'full')]
        required, exempt = (.4, None), (0, None)
        found, _, covered = self.without((fixture, required))
        self.assertEqual((found, covered), ([], ['full scale-bf16 head prompt rows: refused at all 1 places, required only with the other adapter']))
        # The other way round, with seven places.
        found, _, covered = self.without((full, required))
        self.assertEqual((found, covered), ([], ['fixture scale-bf16 head prompt rows: refused at all 7 places, required only with the other adapter']))
        # One exempt place accepted the broken version.
        self.assertEqual(self.without((fixture, required), (full, (0, permitted)))[::2], ([missing[1]], []))
        for place in ('short head 0-1', 'video head 0-1'):
            self.assertEqual(self.without((full, required), (('fixture', place), (0, permitted)))[::2], ([missing[0]], []))
        # The other adapter does not require it either.
        self.assertEqual(self.without((full, exempt))[::2], (missing, []))
        # A required place that accepts fails, although it is no reason to refuse the kind of the other adapter.
        found, _, _ = self.without((fixture, (.4, permitted)))
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith('accepted fixture long head 0-1 rounding head scale-bf16'))
        # Both adapters require it: nothing to cover.
        self.assertEqual(self.without((full, required), (fixture, required))[::2], ([], []))

    def test_only_the_same_defect_projection_and_row_group_covers_a_kind(self):
        required = {('fixture', 'weight-fp32', 'head', tables.ROWS[0]): True, ('fixture', 'scale-bf16', 'up', tables.ROWS[0]): True,
                    ('fixture', 'scale-bf16', 'head', tables.ROWS[1]): True}
        kind = ('full', 'scale-bf16', 'head', tables.ROWS[0])
        self.assertFalse(tables.elsewhere(kind, required | {kind: False}))
        other = ('full', 'weight-fp32', 'up', tables.ROWS[0])
        self.assertFalse(tables.elsewhere(other, required | {other: False}))
        self.assertTrue(tables.elsewhere(kind, required | {kind: False, ('fixture', *kind[1:]): True}))
        self.assertFalse(tables.elsewhere(kind, required | {kind: True, ('fixture', *kind[1:]): True}))
        # Only the fixture has the extra adapter, and only the full adapter the rounded factors.
        report = json.loads(json.dumps(self.reports['candle-cuda W4A16']))
        for row in report['fixture'].values():
            if 'extra-adapter' in row['rounding'].get('down', dict(predicted={}))['predicted']:
                row['rounding']['down']['predicted']['extra-adapter'] = 0
        for row in report['full'].values():
            for name in row['moved']:
                if name.startswith('a-bf16.'):
                    row['moved'][name][0], row['moved'][name][2] = 0, .5
        found, _, covered = tables.verdict(CUDA, report)
        self.assertEqual((found, covered), ([nvfp4.UNMET + name for name in (
            'fixture extra-adapter down one-token rows', 'fixture extra-adapter down prompt rows',
            'full a-bf16 one-token rows', 'full a-bf16 prompt rows')], []))
        # The factor roundings name no projection, so a required place elsewhere would not count.
        self.assertFalse(tables.elsewhere(('full', 'a-bf16', tables.ROWS[0]), {('full', 'a-bf16', tables.ROWS[0]): False, ('fixture', 'a-bf16', tables.ROWS[0]): True}))

    def test_mlx_prompt_rows_hide_only_the_named_factor_roundings(self):
        prompt, token = 'short 30 153-156', 'short 30 156-161'
        for name in ('b-bf16.up', 'packed-input.up', 'factors-bf16.up', 'left-out.up', 'residual-bf16.up'):
            for kind, place, refused in ((MLX, prompt, name.split('.')[0] not in tables.PROMPT_HIDDEN), (MLX, token, True), (CUDA, prompt, True)):
                found, _ = self.verdict(kind, 'full', place, lambda row: row['controls'][name].__setitem__(0, 0))
                self.assertEqual(bool(found), refused, (name, place, kind.backend))

    def test_factor_rounding_needs_moved_h(self):
        place = 'short 30 156-161'

        def edit(moved):
            def change(row):
                row['controls']['a-bf16.up'][0] = 0
                row['moved']['a-bf16.up'] = moved(row['moved']['a-bf16.up'][1])
            return self.verdict(CUDA, 'full', place, change)
        self.assertTrue(edit(lambda total: [1, total, 1.1])[0])
        self.assertEqual(edit(lambda total: [0, total, .9])[0], [])
        with self.assertRaisesRegex(ValueError, 'inconsistent movement'):
            edit(lambda total: [0, total, 1.1])

    def test_sizes_follow_the_mode(self):
        for kind in KINDS.values():
            files = tables.sizes(kind, 'full')
            self.assertEqual('short.3.kv_codes' in files, kind.q4)
            self.assertNotIn('short.2.kv_codes', files)
            self.assertEqual('short.2.q.codes' in files, kind.codes)
            self.assertEqual(files['short.51.down.residual'], 4*8*6656)
            self.assertNotIn('short.2.q.base', tables.sizes(kind, 'fixture'))
            self.assertIn('image.projection', tables.sizes(kind, 'fixture'))


class Files(unittest.TestCase):
    def test_full_adapter_is_fixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            for origin in tables.FULL_DIGESTS:
                folder = Path(tmp) / origin
                tables.generate(origin, folder)
                config = json.loads((folder / 'adapter_config.json').read_bytes())
                fixture = json.loads((ROOT / 'crates/llm/testdata/glimmer/peft' / origin / 'adapter_config.json').read_bytes())
                self.assertEqual([config[key] for key in ('base_model_name_or_path', 'revision')],
                                 [fixture[key] for key in ('base_model_name_or_path', 'revision')])
                self.assertTrue(config['use_rslora'])
                weights = folder / 'adapter_model.safetensors'
                data = bytearray(weights.read_bytes())
                data[-1] ^= 1
                weights.write_bytes(data)
                with self.assertRaises(ValueError):
                    tables.GENERATORS[origin].verify_full(folder)

    def test_lock_binds_every_listed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in tables.LOCKED:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            with self.assertRaisesRegex(ValueError, 'not locked'):
                tables.require_lock(root)
            (root / tables.LOCK).write_text(json.dumps(dict(files=tables.file_digests(root))), encoding='utf-8')
            tables.require_lock(root)
            for name in tables.LOCKED[:3]:
                before = (root / name).read_bytes()
                (root / name).write_bytes(before + b' ')
                with self.assertRaisesRegex(ValueError, 'differ from the lock: ' + name):
                    tables.require_lock(root)
                (root / name).write_bytes(before)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch', 'numpy', 'safetensors')), 'needs PyTorch')
    def test_synthetic_arithmetic_in_its_own_process(self):
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_lora_layers.Synthetic'], cwd=ROOT,
                                env=os.environ | {SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('skipped', result.stderr)


@unittest.skipUnless(SYNTHETIC in os.environ, 'runs in the child process of Files')
class Synthetic(unittest.TestCase):
    """The whole grader on a small random decoder: 12 layers, 512 hidden values, real head size. No model weights."""

    HIDDEN, MLP, DEPTH, VOCABULARY = 512, 1024, 12, 512

    @classmethod
    def setUpClass(cls):
        import torch
        from scripts.ci import glimmer_lora_layers_steps as check, glimmer_nvfp4_lora_model as child
        cls.torch, cls.check, cls.child, cls.q = torch, check, child, child.quant
        q, wide = cls.q, {6656: cls.HIDDEN, 19968: cls.MLP}
        widths = {key: wide.get(width, width) for key, width in tables.WIDTHS.items()}
        cls.cases = {
            'short': dict(name='short', input_ids=list(range(5, 41)), forced_ids=[7, 8, 9, 10], position_ids=list(range(40)), media=[]),
            'image': dict(name='image', input_ids=list(range(60, 96)), forced_ids=[3, 4], position_ids=list(range(38)),
                          media=[dict(kind='image', token_ranges=[[10, 25]])])}
        targets = {name.replace('51.', f'{cls.DEPTH-1}.'): value for name, value in nvfp4.fmt.TARGETS.items()}
        patch = mock.patch.dict(tables.WIDTHS, widths)
        patch.start()
        cls.addClassCleanup(patch.stop)
        dense = {f'{name}.weight': ('BF16', list(shape)) for name, shape in [
            ('lm_head', (cls.VOCABULARY, cls.HIDDEN)), ('model.language_model.embed_tokens', (cls.VOCABULARY, cls.HIDDEN)),
            *((nvfp4.name_of(layer, key), nvfp4.shape_of(key)) for layer in range(cls.DEPTH) for key in tables.MODULES)]}
        cpu = torch.device('cpu')
        for patch in (
                mock.patch.object(q, 'DEVICE', cpu), mock.patch.object(child.bf16, 'DEVICE', cpu),
                *(mock.patch.object(module, 'DECODER_LAYERS', cls.DEPTH) for module in (nvfp4, *tables.GENERATORS.values())),
                mock.patch.object(nvfp4, 'LAYERS', (0, 3, cls.DEPTH-1)), mock.patch.object(nvfp4, 'SPANS', {'short': ((0, 12), (24, 40)), 'image': ((20, 38),)}),
                mock.patch.object(nvfp4, 'EVERY_LAYER', {'short': ((32, 40),)}), mock.patch.object(nvfp4, 'SKIP', (6, 'down')), mock.patch.object(tables, 'SKIP', (6, 'down')),
                *(mock.patch.object(module, 'VOCABULARY', cls.VOCABULARY) for module in (nvfp4, steps, tables)),
                mock.patch.object(steps, 'frozen', lambda: cls.cases), mock.patch.object(nvfp4.fmt, 'TARGETS', targets),
                mock.patch.object(q.fmt, 'expand', lambda build: dense),
                mock.patch.object(child.adapted.AdaptedReference, 'project', child.random_media), mock.patch.object(nvfp4, 'PACKED', ())):
            patch.start()
            cls.addClassCleanup(patch.stop)
        random = torch.Generator().manual_seed(5)
        cls.slots = {}
        for adapter in tables.ADAPTERS:
            cls.slots[adapter] = {}
            for at, ((layer, key), (rank, alpha)) in enumerate(nvfp4.targets(adapter).items()):
                outputs, inputs = nvfp4.shape_of(key)
                a, b = ((torch.rand(shape, generator=random)*2 - 1)/16 for shape in ((rank, inputs), (outputs, rank)))
                cls.slots[adapter][layer, key] = a, b, nvfp4.scale(rank, alpha)
        cls.text = dict(rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87, head_dim=128, sliding_window=20,
                        output_multiplier=0.19611613513818404, final_logit_softcapping=20.,
                        layer_rope_theta=[0 if steps.layer_global(i) else 500000. for i in range(cls.DEPTH)],
                        layer_types=['full_attention' if steps.layer_global(i) else 'sliding_attention' for i in range(cls.DEPTH)])

    def model(self, kind):
        torch, random, weights = self.torch, self.torch.Generator().manual_seed(1), {}
        for name, (_, (n, k)) in self.q.fmt.expand('bf16').items():
            stem = name.removesuffix('.weight')
            size = (8. if 'embed' in name else .2 if name.startswith('lm_head') else .15)/k**.5
            if kind.build == 'bf16':
                weights[name] = (size*torch.randn((n, k), generator=random)).bfloat16()
                continue
            weights[stem + '.weight_packed'] = torch.randint(0, 256, (n, k//2), generator=random).byte()
            weights[stem + '.weight_scale'] = (size/4*(1 + torch.rand((n, k//256), generator=random))).half()
            weights[stem + '.weight_offset'] = (-7.5 + torch.rand((n, k//256), generator=random)).half()
        for layer in range(self.DEPTH):
            for part in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
                weights[f'model.language_model.layers.{layer}.{part}.weight'] = .1*torch.randn(self.HIDDEN, generator=random).bfloat16()
        weights['model.language_model.norm.weight'] = (1 + .1*torch.randn(self.HIDDEN, generator=random)).bfloat16()
        return dict(text_config=self.text, vision_config={}), weights, {}

    def capture(self, kind, adapter, folder):
        torch, q, model, names = self.torch, self.q, self.model(kind), {module: key for key, module in tables.MODULES.items()}
        base = self.check.reference(kind, q, *model)

        class Capture(self.child.Capture):
            """The sealed adapted reference. Its base products are those of the grader's reference."""

            def linear(self, value, name, bias=False):
                if kind.codes:
                    codes, scale = q.per_token_int8(value)
                    if name == 'lm_head':
                        self.store('head.codes', codes.bfloat16())
                        self.store('head.scale', scale)
                    else:
                        layer, module = name.removeprefix('model.language_model.layers.').split('.', 1)
                        self.save(int(layer), **{names[module] + '.codes': codes.bfloat16(), names[module] + '.scale': scale})
                return super().linear(value, name, bias)

            def save(self, layer, **tensors):
                super().save(layer, **tensors)
                if 'k_rope' in tensors and kind.q4 and steps.layer_global(layer) and self.rows(layer) is not None:
                    self.pack(layer)

            def pack(self, layer):
                k, v = (torch.frombuffer(bytearray((self.folder / f"{self.case['name']}.{layer}.{key}").read_bytes()),
                                         dtype=torch.bfloat16).reshape(-1, 2, 128) for key in tables.HISTORY)
                codes, scale, offset = q.fractional_quant(torch.cat((k, v), -1), 32)
                self.store(f'{layer}.kv_codes', (codes[:, ::2] | codes[:, 1::2] << 4).reshape(len(k), 256))
                self.store(f'{layer}.kv_meta', torch.cat((scale, offset), 1).reshape(len(k), 32))
        slots = {nvfp4.name_of(*place): slot for place, slot in self.slots[adapter].items()}
        run = Capture(model[0], model[1], torch.bfloat16, kind.build, kind.mode, {}, slots)
        folder.mkdir()
        attention = q.causal_attention

        def cached(query, k, v, positions, window):
            packed = kind.q4 and window is None
            return attention(query, *(map(q.fractional_cache, (k, v)) if packed else (k, v)), positions, window)
        with mock.patch.object(q, 'causal_attention', cached), mock.patch.object(q.QuantReference, 'linear', lambda this, value, name, bias=False: type(base).linear(base, value, name, bias)
                               if this is run else ORIGINAL(this, value, name, bias)):
            for case in nvfp4.frozen(adapter).values():
                run.begin(adapter, folder, case)
                run.finish(run.forward(case))
        return base

    def test_sealed_steps_pass_and_every_broken_version_is_refused(self):
        """Through the grading child, with the synthetic decoder and factors in place of the files that it loads."""
        from scripts.ci import glimmer_lora_layers_native as native
        for name, kind in KINDS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp, self.torch.inference_mode():
                captures = {adapter: Path(tmp) / adapter for adapter in tables.ADAPTERS}
                for adapter, folder in captures.items():
                    self.capture(kind, adapter, folder)
                cfg, weights, scalars = self.model(kind)
                document = dict(request=dict(backend=kind.backend, build=kind.build, mode=kind.mode), model={}, source=dict(revision='a'*40))
                with (mock.patch.object(self.q, 'checkpoint', return_value=(cfg, weights, scalars, None)), mock.patch.object(native, 'mapped', return_value=(cfg, weights)),
                      mock.patch.object(self.child.bf16, 'checkpoint', return_value=(cfg, weights)),
                      mock.patch.object(native, 'load_slots', side_effect=lambda q, origin, adapter, folder: self.slots[adapter])):
                    result = native.grade(self.q, self.child.bf16, self.check, document, None, dict.fromkeys(tables.ADAPTERS), captures)
                for adapter in tables.ADAPTERS:
                    self.assertEqual(set(result['files'][adapter]), set(tables.sizes(kind, adapter)))
                found, exempt, covered = tables.verdict(kind, json.loads(json.dumps(result['places'], allow_nan=False)))
                self.assertEqual(found, [], '\n'.join(found[:20]))
                self.assertEqual(covered, [])
                print(name, 'exempt', len(exempt), tables.exemptions(exempt), file=sys.stderr)

    def test_the_child_reads_adapter_factors_and_bf16_shards(self):
        from safetensors.torch import save_file
        from scripts.ci import glimmer_lora_layers_native as native
        torch, fmt = self.torch, nvfp4.fmt
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tables.GENERATORS['int4'], 'verify_full') as verify:
            folder = Path(tmp)
            header = {f'{fmt.PREFIX}{nvfp4.name_of(0, key)}.lora_{side}.weight': shape for key, side, shape in (('q', 'A', (2, 6)), ('q', 'B', (4, 2)))}
            factors = {key: torch.full(shape, 1. if 'lora_A' in key else 2.) for key, shape in header.items()}
            with mock.patch.object(tables.GENERATORS['int4'], 'header', return_value=header), mock.patch.object(nvfp4, 'targets', return_value={(0, 'q'): (2, 6)}):
                save_file(factors, folder / fmt.FILES[1])
                (a, b, scale), = native.load_slots(self.q, 'int4', 'full', folder).values()
                self.assertEqual((a.shape, b.shape, float(a[0, 0]), float(b[0, 0]), scale), ((2, 6), (4, 2), 1., 2., nvfp4.scale(2, 6)))
                verify.assert_called_once_with(folder)
                name = next(iter(factors))
                for bad in ({name: factors[name]}, factors | {name: factors[name].half()}, factors | {name: factors[name].T.contiguous()},
                            factors | {name: torch.full((2, 6), math.nan)}):
                    save_file(bad, folder / fmt.FILES[1])
                    with self.assertRaises(ValueError):
                        native.load_slots(self.q, 'int4', 'full', folder)
            model = dict(sha256={'a.safetensors': '', 'config.json': ''})
            (folder / 'config.json').write_text('{"x": 1}', encoding='utf-8')
            index = folder / 'model.safetensors.index.json'
            save_file(dict(w=torch.ones(2, 2).bfloat16()), folder / 'a.safetensors')
            index.write_text(json.dumps(dict(weight_map=dict(w='a.safetensors'))), encoding='utf-8')
            cfg, weights = native.mapped(torch, folder, model)
            self.assertEqual((cfg, weights['w'].dtype, float(weights['w'].sum())), (dict(x=1), torch.bfloat16, 4.))
            for names in (dict(w='b.safetensors'), dict(w='a.safetensors', v='a.safetensors')):
                index.write_text(json.dumps(dict(weight_map=names)), encoding='utf-8')
                with self.assertRaises(ValueError):
                    native.mapped(torch, folder, model)
            index.write_text(json.dumps(dict(weight_map=dict(w='a.safetensors'))), encoding='utf-8')
            save_file(dict(w=torch.ones(2, 2)), folder / 'a.safetensors')
            with self.assertRaisesRegex(ValueError, 'unexpected BF16 tensor'):
                native.mapped(torch, folder, model)

    def test_each_defect_in_a_capture_is_refused_at_its_own_step(self):
        torch, check = self.torch, self.check
        for name, kind in KINDS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
                folder = Path(tmp) / 'full'
                ref, slots, layer = self.capture(kind, 'full', folder), self.slots['full'], 3
                whole = check.load(kind, self.q, folder, 'full', 'short', layer)
                history = tuple(whole[key].reshape(40, -1, 128) for key in tables.HISTORY)
                parts = {start: {key: value[start:stop] if key in tables.HISTORY else value if key in tables.PACK else value[start-32:stop-32]
                                 for key, value in whole.items()} for start, stop in ((32, 36), (36, 40))}

                def native(start=36, loose=False, **change):
                    part = check.check_span(kind, self.q, ref, slots, 'full', {**parts[start], **change}, layer, start, history, loose)
                    return ({key for key, (count, _) in part['native'].items() if count}
                            | {f'{key}.count' for key, row in part['rounding'].items() if row['native'] > row['permitted']})
                x = parts[36]
                self.assertEqual(native(), set())
                a, b, scale = slots[layer, 'up']
                right = x['up.residual']
                wrong_scale = right/scale*(nvfp4.targets('full')[layer, 'up'][1]/nvfp4.targets('full')[layer, 'up'][0])
                changes = [
                    ({'up.residual', 'up.adapted'}, {'up.residual': wrong_scale}),
                    ({'up.residual'}, {'up.residual': torch.zeros_like(right)}),
                    ({'v.h.fp32'}, {'v.h': x['v.h'].bfloat16().float()}), ({'q.adapted', 'q.route'}, {'q.adapted': x['q.base']}),
                    ({'gate.route'}, {'gate': x['gate.base']}), ({'q.count'}, {'q.base': (x['q.base'].float()*1.004).bfloat16()}),
                    ({'tap'}, {'tap': x['residual']}), ({'attention'}, {'attention': x['attention'].roll(128, -1)})]
                far = x['q.base'].clone()
                far[1, 3] += 8
                changes.append(({'q.base'}, {'q.base': far}))
                if kind.codes:
                    codes = x['up.codes'].clone()
                    codes[1, 3] += 1
                    changes.append(({'up.codes'}, {'up.codes': codes}))
                    changes.append(({'o.scale'}, {'o.scale': x['o.scale']*2}))
                if kind.q4:
                    changes.append(({'attention'}, {'attention': steps.sealed_attention(self.q, ref, x, layer, 36, *history)}))
                for wanted, change in changes:
                    with self.subTest(change=sorted(change)):
                        self.assertLessEqual(wanted, native(**change))
                # A prompt row on MLX may read factors with 10 fraction bits. No other row may.
                x = parts[32]
                cut = lambda value: check.strict.reduced(torch, value)
                h = x['pre_ff'].float() @ cut(a).T
                residual = cut(h) @ cut(b).T * scale
                change = {'up.h': h, 'up.residual': residual, 'up.adapted': (x['up.base'].float()+residual).bfloat16()}
                change['up'] = change['up.adapted']
                bad = {'up.h', 'up.residual'}
                self.assertEqual(native(32, True, **change) & bad, set())
                self.assertEqual(native(32, False, **change) & bad, bad)

    def test_a_missing_or_nonfinite_file_is_refused(self):
        kind = MLX
        with tempfile.TemporaryDirectory() as tmp, self.torch.inference_mode():
            folder = Path(tmp) / 'full'
            self.capture(kind, 'full', folder)
            path = folder / 'short.3.up.h'
            data = path.read_bytes()
            path.write_bytes(self.child.raw(self.torch.tensor([math.inf])) + data[4:])
            with self.assertRaisesRegex(ValueError, 'nonfinite capture: short.3.up.h'):
                self.check.verify_finite(kind, self.q, folder, 'full')
            path.write_bytes(data)
            # The scale of the head is FP16. Its infinity is a finite BF16 value.
            scale = folder / 'short.head.scale'
            good, infinity = scale.read_bytes(), self.torch.tensor([math.inf], dtype=self.torch.float16)
            self.assertTrue(self.torch.frombuffer(bytearray(self.child.raw(infinity)), dtype=self.torch.bfloat16).isfinite().all())
            scale.write_bytes(self.child.raw(infinity) + good[2:])
            with self.assertRaisesRegex(ValueError, 'nonfinite capture: short.head.scale'):
                self.check.verify_finite(kind, self.q, folder, 'full')
            scale.write_bytes(good)
            self.check.verify_finite(kind, self.q, folder, 'full')
            path.write_bytes(data[:-4])
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                self.check.verify_files(kind, folder, 'full')
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                self.check.verify_files(kind, folder, 'full')


if SYNTHETIC in os.environ:
    from scripts.ci import glimmer_quant_reference_model
    ORIGINAL = glimmer_quant_reference_model.QuantReference.linear


if __name__ == '__main__':
    unittest.main()
