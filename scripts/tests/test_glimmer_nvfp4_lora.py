"""NVFP4 LoRA layer check: tables, adapter file, verdict, request, and synthetic arithmetic (SW-7687)."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.ci import glimmer_nvfp4_lora as tables
from scripts.ci import glimmer_nvfp4_lora_reference as controller
from scripts.ci import glimmer_w4a8_steps as steps
from scripts.ci.glimmer_w4a8_steps import U, bf16

SYNTHETIC = 'GLIMMER_NVFP4_LORA_SYNTHETIC'  # Set only in the child process that may import PyTorch.
SOURCE = 'a' * 40
ROOT = Path(tables.__file__).resolve().parents[2]


def passing():
    """A report in which nothing failed and every broken version was refused."""
    report = {}
    for adapter in (*tables.ADAPTERS, 'probe'):
        report[adapter] = {}
        for place, counts in tables.expected(adapter).items():
            result = {side: {step: [0, total] for step, total in counts[side].items()} for side in ('native', 'reference')}
            result['controls'] = {name: [1, total] for name, total in counts['controls'].items()}
            result['rounding'] = {}
            for key, total in counts['rounding'].items():
                names = tables.ROUNDING[:2] if key == 'head' else tables.rounding_controls(adapter, int(place.split()[1]), key)
                result['rounding'][key] = dict(permitted=total//20, expected=total/250, factor=.3, native=1, reference=0,
                                               controls=dict.fromkeys(names, total//4))
            if 'moved' in counts:
                result['moved'] = {name: [1, total, 1.5] for name, total in counts['moved'].items()}
            result.update({name: [counts[name]]*2 for name in ('spread', 'focus') if name in counts})
            report[adapter][place] = result
    return report


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = passing()

    def verdict(self, change):
        report = {adapter: dict(places) for adapter, places in self.report.items()}
        change(report)
        return tables.verdict(report)

    def edited(self, adapter, place, change):
        def apply(report):
            report[adapter][place] = deepcopy(report[adapter][place])
            change(report[adapter][place])
        return self.verdict(apply)

    def test_no_wrong_scale_equals_the_right_one_in_the_full_adapter(self):
        for rank, alpha in tables.CLASSES:
            values = [alpha/math.sqrt(rank), alpha/rank, math.sqrt(rank), math.sqrt(alpha), alpha, 1.]
            for i, value in enumerate(values):
                self.assertTrue(all(abs(value/other - 1) > .03 for other in values[:i]), (rank, alpha))
        full = tables.targets('full')
        self.assertEqual(len(full), 416)
        for key in tables.MODULES:
            self.assertEqual({full[layer, key] for layer in range(52)}, set(tables.CLASSES))
            for layer in range(52):
                other = tables.far(layer)
                self.assertTrue(0 <= other < 52 and other != layer and full[other, key] == full[layer, key])
                # Both attention kinds see every rank.
        for kind in (True, False):
            self.assertEqual({full[layer, 'q'] for layer in range(52) if steps.layer_global(layer) is kind}, set(tables.CLASSES))

    def test_fixture_targets_and_the_controls_it_cannot_show(self):
        fixture = tables.targets('fixture')
        self.assertEqual(len(fixture), 8)
        self.assertEqual(fixture[0, 'gate'], (2, 2))
        names = tables.adapter_controls('fixture', 51, 'up')
        self.assertNotIn('scale-alpha-over-r', names)
        self.assertNotIn('a-bf16', names)
        gate = tables.adapter_controls('fixture', 0, 'gate')
        self.assertIn('scale-alpha-over-r', gate)
        self.assertNotIn('scale-sqrt-r', gate)
        for (layer, key) in tables.targets('full'):
            self.assertLessEqual({'scale-alpha-over-r', 'scale-sqrt-r', 'scale-sqrt-alpha', 'next-layer', 'a-bf16'},
                                 set(tables.adapter_controls('full', layer, key)))

    def test_adapter_file_is_deterministic_and_has_the_registered_config(self):
        def value(n):
            return (n/2**23 - 1)*15/1024
        key = 'base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_B.weight'
        data = hashlib.shake_256(f'glimmer-nvfp4-lora-layers-v1/{key}'.encode()).digest(6)
        expected = struct.pack('<2f', *(value(int.from_bytes(data[i:i+3], 'little')) for i in (0, 3)))
        self.assertEqual(tables.factor_values(key, 2), expected)
        config = json.loads(tables.config())
        self.assertIs(config['use_rslora'], True)
        modules = {tables.name_of(layer, k): pair for (layer, k), pair in tables.targets('full').items()}
        for name, (rank, alpha) in modules.items():
            self.assertTrue(re.fullmatch(config['target_modules'], name))
            for field, wanted in (('rank_pattern', rank), ('alpha_pattern', alpha)):
                self.assertEqual([v for p, v in config[field].items() if re.fullmatch(rf'(.*\.)?({p})', name)], [wanted])
        for other in ('model.language_model.layers.52.mlp.up_proj', 'model.language_model.layers.1.input_layernorm',
                      'model.vision_tower.layers.1.mlp.up_proj', 'model.language_model.layers.1.mlp'):
            self.assertIsNone(re.fullmatch(config['target_modules'], other))
        self.assertEqual(len(tables.header()), 832)
        self.assertRegex(tables.FULL_DIGEST, '^sha256:[0-9a-f]{64}$')

    def test_every_capture_fits_one_test_and_prompt_and_one_token_rows_are_apart(self):
        for adapter in tables.ADAPTERS:
            self.assertLess(sum(tables.sizes(adapter).values()), tables.CAP)
            for name, case in tables.frozen(adapter).items():
                for layer in tables.layers(adapter, name):
                    wanted = tables.spans(adapter, name, layer)
                    parts = tables.groups(case, wanted)
                    self.assertEqual([r for a, b in parts for r in range(a, b)], [r for a, b in wanted for r in range(a, b)])
                    self.assertFalse(any(a < tables.prompt(case) < b for a, b in parts))
        count = sum(len(p['rounding']) for a in tables.ADAPTERS for p in tables.expected(a).values())
        text = (ROOT / tables.DOCUMENT).read_text(encoding='utf-8')
        self.assertIn(f'{count:,} rounding counts', text)
        self.assertIn(tables.FULL_DIGEST[7:], text)

    def test_document_defines_every_broken_version(self):
        text = (ROOT / tables.DOCUMENT).read_text(encoding='utf-8')
        names = {control.split('.')[0] for a in (*tables.ADAPTERS, 'probe') for p in tables.expected(a).values() for control in p['controls']}
        for name in names | set(tables.ROUNDING):
            self.assertIn(f'| `{name}` |', text)

    def test_clean_report_passes_and_each_refusal_fails_alone(self):
        self.assertEqual(tables.verdict(self.report), ([], []))
        place = 'short 26 156-161'
        for message, adapter, where, change in (
                ('native full short 26 156-161 q.h:', 'full', place, lambda r: r['native']['q.h'].__setitem__(0, 1)),
                ('reference full', 'full', place, lambda r: r['reference']['tap'].__setitem__(0, 1)),
                ('native probe', 'probe', 'exact-2048 8', lambda r: r['native']['exact'].__setitem__(0, 1)),
                ('accepted probe', 'probe', 'uneven-17167 1', lambda r: r['controls']['mass-bf16'].__setitem__(0, 0)),
                ('accepted full', 'full', place, lambda r: r['controls']['scale-alpha-over-r.q'].__setitem__(0, 0)),
                ('accepted full', 'full', place, lambda r: r['controls']['rope-bf16.k_rope'].__setitem__(0, 0)),
                ('accepted full', 'full', place, lambda r: r['controls']['projection-skip.down'].__setitem__(0, 0)),
                ('accepted fixture', 'fixture', 'short head 0-1', lambda r: r['controls']['norm-scaled.norm'].__setitem__(0, 0)),
                ('native fixture', 'fixture', 'long 3 8192-8224', lambda r: r['rounding']['q'].update(native=r['rounding']['q']['permitted']+1)),
                ('accepted fixture', 'fixture', 'long 3 8192-8224', lambda r: r['rounding']['q']['controls'].update({'sum-bf16': 1}))):
            with self.subTest(message, where=where):
                found, _ = self.edited(adapter, where, change)
                self.assertEqual(len(found), 1)
                self.assertIn(message, found[0])

    def test_incomplete_or_inconsistent_reports_raise(self):
        place = 'short 26 156-161'
        for change in (lambda r: r['native'].pop('tap'), lambda r: r['native']['tap'].__setitem__(1, 7), lambda r: r['controls'].popitem(),
                       lambda r: r['rounding'].pop('q'), lambda r: r['rounding']['q'].update(expected=1e9), lambda r: r.pop('spread'),
                       lambda r: r.pop('focus'), lambda r: r['moved'].popitem(), lambda r: r['moved']['a-tf32.q'].__setitem__(1, 7),
                       lambda r: r['moved']['a-tf32.q'].__setitem__(2, .5), lambda r: r['moved']['a-tf32.q'].pop(), lambda r: r['rounding']['q'].update(factor=0.), lambda r: r['rounding']['q'].pop('factor'),
                       lambda r: r['native']['tap'].__setitem__(0, True), lambda r: r['rounding']['q']['controls'].popitem()):
            with self.assertRaisesRegex(ValueError, 'layer check'):
                self.edited('full', place, change)
        for change in (lambda r: r.pop('probe'), lambda r: r['full'].pop(place)):
            with self.assertRaisesRegex(ValueError, 'layer check'):
                self.verdict(change)

    def test_exempt_places_are_listed_and_one_place_of_each_kind_stays_required(self):
        place = 'short 26 156-161'
        total = tables.expected('full')[place]['rounding']['q']

        def cancel(row, share):
            row['rounding']['q'].update(permitted=int(share*total), controls={'sum-bf16': 1, 'partial-bf16': int(share*total)+1})
        found, exempt = self.edited('full', place, lambda r: cancel(r, .15))
        self.assertEqual((found, len(exempt)), ([], 1))
        self.assertIn('sum-bf16', exempt[0])
        self.assertEqual(len(self.edited('full', place, lambda r: cancel(r, .12))[0]), 1)

        def concentrate(row, many, names=tables.SPREAD):
            row['spread'][0] = row['focus'][0] = many
            for name in names:
                row['controls'][name + '.attention'][0] = 0

        def diffuse(row, many):
            concentrate(row, many, tables.FOCUS)
            row['spread'][0] = row['spread'][1]
        found, exempt = self.edited('full', place, lambda r: concentrate(r, 7))
        self.assertEqual((found, len(exempt)), ([], 6))
        self.assertEqual(len(self.edited('full', place, lambda r: concentrate(r, 8))[0]), 6)
        # Weights spread over very many keys hide the three versions with one rounding, and no other.
        found, exempt = self.edited('full', place, lambda r: diffuse(r, 7))
        self.assertEqual((found, len(exempt)), ([], 3))
        self.assertEqual(len(self.edited('full', place, lambda r: diffuse(r, 8))[0]), 3)
        self.assertEqual(len(self.edited('full', place, lambda r: (diffuse(r, 0), r['controls']['mass-bf16.attention'].__setitem__(0, 0)))[0]), 1)

        def everywhere(report):
            for name, row in report['full'].items():
                if 'spread' in row:
                    report['full'][name] = row = deepcopy(row)
                    concentrate(row, 0)
        found, _ = self.verdict(everywhere)
        self.assertEqual(len(found), 24)  # Six versions, two attention kinds, two row groups.
        self.assertTrue(all(line.startswith('no required place') for line in found))

    def test_a_factor_hides_the_rounded_sum_only_near_a_power_of_two(self):
        for factor, share in ((1., 0.), (4., 0.), (1.0003, .058), (1.9995, .049), (1.5, .2765), (.3, .247)):
            self.assertAlmostEqual(tables.factor_share(factor), share, places=3)
        place = 'short 26 156-161'
        total = tables.expected('full')[place]['rounding']['q']

        def near(row, factor):
            row['rounding']['q'].update(factor=factor, permitted=int(.064*total), controls={'sum-bf16': int(.057*total), 'partial-bf16': total//2})
        found, exempt = self.edited('full', place, lambda r: near(r, 1.0003))
        self.assertEqual((found, len(exempt)), ([], 1))
        self.assertEqual(len(self.edited('full', place, lambda r: near(r, 1.3))[0]), 1)

        def everywhere(report):
            for name, row in report['full'].items():
                if 'q' in row['rounding']:
                    report['full'][name] = row = deepcopy(row)
                    row['rounding']['q']['factor'] = 1.
        self.assertEqual(self.verdict(everywhere)[0], [f'no required place: full sum-bf16 q {group}' for group in ('one-token rows', 'prompt rows')])

    def test_the_operands_alone_name_every_kind_without_a_required_place(self):
        def facts(change=lambda report: None):
            """The numbers of the operands in a report. Any other entry would raise a KeyError in `missing`."""
            report = {adapter: dict(self.report[adapter]) for adapter in tables.ADAPTERS}
            change(report)
            return {adapter: {place: dict(
                {name: row[name] for name in ('spread', 'focus', 'moved') if name in row},
                rounding={key: {name: count[name] for name in ('permitted', 'factor')} for key, count in row['rounding'].items()})
                for place, row in places.items() if ' embedding ' not in place} for adapter, places in report.items()}

        def everywhere(adapter, change):
            def apply(report):
                for place, row in report[adapter].items():
                    report[adapter][place] = row = deepcopy(row)
                    change(place, row)
            return apply

        def head(place, row):
            if ' head ' in place:
                row['rounding']['head']['factor'] = 1.
        cases = (
            (everywhere('fixture', head), ['fixture sum-bf16 head one-token rows', 'fixture sum-bf16 head prompt rows']),
            (everywhere('full', lambda place, row: 'k' in row['rounding'] and row['rounding']['k'].update(
                permitted=tables.expected('full')[place]['rounding']['k']//5+1)),
             ['full sum-bf16 k one-token rows', 'full sum-bf16 k prompt rows']),
            (everywhere('full', lambda place, row: 'moved' in row and row['moved'].update({'a-tf32.q': [0, row['moved']['a-tf32.q'][1], .5]})),
             ['full a-tf32.q one-token rows', 'full a-tf32.q prompt rows']),
            (everywhere('full', lambda place, row: 'focus' in row and row['focus'].__setitem__(0, 7)),
             [f'full {name}.attention {kind} {rows}' for name in sorted(tables.FOCUS) for kind in ('global', 'local')
              for rows in ('one-token rows', 'prompt rows')]),
            (everywhere('fixture', lambda place, row: place.split()[1] == '1' and row['rounding']['down'].update(
                permitted=tables.expected('fixture')[place]['rounding']['down']//2)),
             ['fixture extra-adapter down one-token rows', 'fixture extra-adapter down prompt rows']))
        self.assertEqual(tables.missing(facts()), [])
        for change, wanted in cases:
            with self.subTest(wanted[0]):
                self.assertEqual(tables.missing(facts(change)), wanted)
                # The verdict names the same kinds.
                self.assertEqual([line for line in self.verdict(change)[0] if line.startswith(tables.UNMET)], [tables.UNMET + kind for kind in wanted])
        broken = facts()
        broken['full'].popitem()
        with self.assertRaisesRegex(ValueError, 'missing'):
            tables.missing(broken)
        with self.assertRaisesRegex(ValueError, 'missing'):
            tables.missing(dict(full=facts()['full']))

    def test_exempt_places_are_counted_for_each_broken_version(self):
        def change(report):
            for place in ('short 4 153-156', 'short 9 156-161'):
                report['full'][place] = row = deepcopy(report['full'][place])
                row['focus'][0] = 7
                row['moved'].update({name: [0, row['moved'][name][1], .5] for name in ('a-tf32.down', 'a-bf16.down')})
                row['controls']['a-tf32.down'][0] = 0
            row['rounding']['q'].update(factor=1.)
        found, exempt = self.verdict(change)
        self.assertEqual((found, len(exempt)), ([], 2*3 + 4 + 1))
        counts = tables.exemptions(exempt)
        places = 2*tables.DECODER_LAYERS
        self.assertEqual(counts['full'], {
            **{name: [places-2, 2, 0] if name in tables.FOCUS else [places, 0, 0] for name in tables.SPREAD},
            'a-bf16': [8*places-2, 2, 0], 'a-tf32': [8*places-2, 0, 2], 'sum-bf16': [8*places+1, 1, 0], 'partial-bf16': [8*places+2, 0, 0]})
        self.assertFalse(any(row[1] or row[2] for row in counts['fixture'].values()))
        self.assertIn('extra-adapter', counts['fixture'])
        self.assertIn(f'| full | a-tf32 | {8*places-2} | 0 | 2 |', controller.summary(request(), found, exempt))

    def test_a_place_that_permits_every_change_is_exempt_and_not_an_error(self):
        place = 'short 26 156-161'
        total = tables.expected('full')[place]['rounding']['q']
        found, exempt = self.edited('full', place, lambda r: r['rounding']['q'].update(permitted=total, expected=.95*total))
        self.assertEqual((found, len(exempt)), ([], 2))
        with self.assertRaisesRegex(ValueError, 'wrong count'):
            self.edited('full', place, lambda r: r['rounding']['q'].update(permitted=total-1, expected=.95*total))

    def test_only_the_movement_of_h_exempts_a_rounded_factor(self):
        place = 'short 4 153-156'
        for control in ('a-tf32.down', 'a-bf16.down'):
            def put(row, far, refused):
                row['moved'][control] = [far, row['moved'][control][1], .5+far]
                row['controls'][control][0] = refused
            # One value beyond both bounds: the place must refuse, and a count of 0 fails the run.
            why = 'h moves by at most {:.3f} of both bounds'.format
            self.assertEqual(self.edited('full', place, lambda r: put(r, 1, 0)), ([f'accepted full {place} {control}: 0 of 19968, {why(1.5)}'], []))
            self.assertEqual(self.edited('full', place, lambda r: put(r, 1, 5)), ([], []))
            # No such value: the place is exempt whatever the count is.
            for refused, end in ((0, 'accepted'), (5, 'refused anyway')):
                self.assertEqual(self.edited('full', place, lambda r: put(r, 0, refused)), ([], [f'full {place} {control}: {refused} of 19968, {why(.5)}, {end}']))

            def still(report, keep, refused):
                for name, row in report['full'].items():
                    if control in row['controls'] and name not in keep:
                        report['full'][name] = row = deepcopy(row)
                        put(row, 0, refused)
            keep = place, 'short 9 156-161'
            self.assertEqual(self.verdict(lambda r: still(r, keep, 5))[0], [])
            for refused in (0, 5):
                self.assertEqual(self.verdict(lambda r: still(r, keep[:1], refused))[0], [f'no required place: full {control} one-token rows'])
        self.assertEqual(len(self.edited('full', place, lambda r: r['controls']['factors-bf16.down'].__setitem__(0, 0))[0]), 1)


def request(**change):
    return dict(selection=controller.SELECTION, source_sha=SOURCE, gpu=1, download_missing=True, rehearsal=False) | change


class Request(unittest.TestCase):
    def test_exact_request(self):
        self.assertEqual(controller.exact_request(request(), SOURCE)['deadlineSeconds'], controller.DEADLINE)
        controller.exact_request(request(gpu=0, rehearsal=True), SOURCE)
        for change in (dict(gpu=2), dict(gpu=True), dict(rehearsal=1), dict(source_sha='b'*40), dict(download_missing=False),
                       dict(extra=1), dict(selection='glimmer-pass-rules')):
            with self.subTest(change), self.assertRaises(ValueError):
                controller.exact_request(request(**change), SOURCE)

    def test_the_reference_run_needs_the_lock_and_happens_once(self):
        files = controller.closure()
        with tempfile.TemporaryDirectory() as tmp:
            lock, ledger = Path(tmp) / 'lock.json', Path(tmp)
            with mock.patch.object(controller, 'LOCK', lock):
                controller.require_lock(request(rehearsal=True), files)
                with self.assertRaisesRegex(ValueError, 'locked'):
                    controller.require_lock(request(), files)
                lock.write_text(json.dumps(dict(files=files)))
                controller.require_lock(request(), files)
                with self.assertRaisesRegex(ValueError, 'locked'):
                    controller.require_lock(request(), files | {tables.DOCUMENT: '0'*64})
            marker = controller.marker_path(ledger, files)
            work, run = ledger / 'work', dict(source=SOURCE, run_id=1, run_attempt=1)
            self.assertEqual(controller.unused(request(rehearsal=True), ledger, files, work).parent, work)
            self.assertEqual(controller.unused(request(), ledger, files, work), marker)
            self.assertFalse(controller.used_up(None, run) or controller.used_up(marker, run))
            marker.write_text(json.dumps(run))
            self.assertTrue(controller.used_up(marker, run))
            self.assertFalse(controller.used_up(marker, run | dict(run_id=2)))
            with self.assertRaisesRegex(ValueError, 'used up'):
                controller.unused(request(), ledger, files, work)
            # Changed code does not give a second run of the same document.
            with self.assertRaisesRegex(ValueError, 'used up'):
                controller.unused(request(), ledger, files | {controller.CHILD: '0'*64}, work)

    def test_a_stop_for_a_missing_kind_publishes_names_only_and_may_not_be_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, files = Path(tmp), controller.closure()

            def repeat(**change):
                return controller.repeat(request(**change), out, out, files, None, dict(run_id=1))
            controller.require_every_kind(out)
            self.assertTrue(repeat()['may_repeat'])
            (out / 'missing.json').write_text(json.dumps(['full sum-bf16 k prompt rows', 'full sum-bf16 v prompt rows']))
            with self.assertRaisesRegex(ValueError, '^no required place, nothing was graded: full sum-bf16 k prompt rows; full sum-bf16 v prompt rows$'):
                controller.require_every_kind(out)
            self.assertEqual(repeat(), dict(rehearsal=False, marker_created=False, marker_exists=False, kinds_missing=True, may_repeat=False))
            self.assertTrue(repeat(rehearsal=True)['may_repeat'])

    def test_the_marker_of_any_run_forbids_another_one(self):
        files, first, second = controller.closure(), dict(run_id=1), dict(run_id=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = ledger = Path(tmp)
            path = controller.marker_path(ledger, files)
            path.write_text(json.dumps(first))
            # An earlier run left the marker, so the second stops before it has a path. Or it loses the race for the file.
            with self.assertRaisesRegex(ValueError, 'used up'):
                controller.unused(request(), ledger, files, ledger / 'work')
            for run, marker, created in ((second, None, False), (second, path, False), (first, path, True)):
                self.assertEqual(controller.repeat(request(), out, ledger, files, marker, run), dict(
                    rehearsal=False, marker_created=created, marker_exists=True, kinds_missing=False, may_repeat=False))
            self.assertTrue(controller.repeat(request(rehearsal=True), out, ledger, files, None, second)['may_repeat'])

    def test_the_job_stops_grades_and_publishes_as_the_document_says(self):
        """The whole job with a stand-in for the guarded child."""
        def run(rehearsal=False, rehearsed=True, missing=None, report=None, mark=True):
            document = dict(request=request(rehearsal=rehearsal), source=dict(revision=SOURCE), files=controller.closure(), policy={}, model={})
            with tempfile.TemporaryDirectory() as tmp:
                temp = Path(tmp)
                ledger = temp / 'ledger'
                ledger.mkdir()
                passed = controller.rehearsal_path(ledger, document['files'])
                if rehearsed:
                    passed.write_text('{}')

                def child(argv, *args, **kwargs):
                    paths, out = json.loads(Path(argv[-2]).read_bytes()), Path(argv[-1])
                    if missing:
                        (out / 'missing.json').write_text(json.dumps(missing))
                        return {}
                    if mark:
                        Path(paths['marker']).write_text(json.dumps(paths['run']))
                    (out / 'device.json').write_text('{}')
                    (out / 'report.json').write_text(json.dumps(report or dict(places=passing(), missing=[])))
                    return {}
                environment = {'RUNNER_TEMP': tmp, 'GITHUB_STEP_SUMMARY': str(temp / 'summary.md'),
                               'GLIMMER_NVFP4_LORA_PLAN_SHA256': controller.quant.plan_sha256(document)}
                with (mock.patch.object(controller, 'os', SimpleNamespace(name='nt', environ=environment)),
                      mock.patch.multiple(controller, require_caller=mock.DEFAULT, verify_execution=mock.DEFAULT, runner_hub_cache=mock.DEFAULT,
                                          load_policy=mock.DEFAULT, checkout=lambda *args: (7, 1), offline_environment=dict,
                                          plan=lambda *args: document, guarded=mock.DEFAULT) as fakes,
                      mock.patch.object(controller.custody, 'parent', return_value=ledger), mock.patch.object(controller.quant, 'stage', return_value=temp),
                      mock.patch.object(controller.quant, 'verify_source_bytes')):
                    fakes['guarded'].side_effect = child
                    try:
                        controller.execute(document)
                        error = None
                    except ValueError as caught:
                        error = str(caught)
                    out = temp / f'{controller.SELECTION}-7-1'
                    result = {path.name: json.loads(path.read_bytes()) for path in out.glob('*.json')}
                    return error, result, fakes['guarded'].called, passed.exists()
        error, files, _, _ = run()
        self.assertEqual((error, files['receipt.json']['accepted'], files['receipt.json']['failures']), (None, True, []))
        # Without a passed rehearsal the child never starts.
        error, files, started, _ = run(rehearsed=False)
        self.assertRegex(error, 'needs a passed rehearsal')
        self.assertEqual((started, files['repeat.json']['may_repeat']), (False, True))
        error, files, _, _ = run(missing=['full sum-bf16 k prompt rows'])
        self.assertEqual(error, 'no required place, nothing was graded: full sum-bf16 k prompt rows')
        self.assertNotIn('receipt.json', files)
        self.assertEqual((files['repeat.json']['kinds_missing'], files['repeat.json']['may_repeat']), (True, False))
        # The operands named a kind that the verdict finds required.
        error, files, _, _ = run(report=dict(places=passing(), missing=['full sum-bf16 k prompt rows']))
        self.assertRegex(error, 'disagree')
        self.assertNotIn('receipt.json', files)
        error, files, _, _ = run(mark=False)
        self.assertRegex(error, 'without its marker')
        refused = passing()
        place = next(name for name, row in refused['full'].items() if 'o.residual' in row['reference'])
        refused['full'][place]['reference']['o.residual'][0] = 1
        for rehearsal in (False, True):
            error, files, _, passed = run(rehearsal=rehearsal, report=dict(places=refused, missing=[]))
            self.assertRegex(error, 'the check failed 1 times: reference full')
            self.assertEqual((files['receipt.json']['accepted'], files['repeat.json']['may_repeat'], passed), (False, rehearsal, not rehearsal))
        error, files, _, passed = run(rehearsal=True, rehearsed=False)
        self.assertEqual((error, files['receipt.json']['accepted'], passed), (None, True, True))

    def test_only_a_refused_correct_step_fails_a_rehearsal(self):
        found = ['native full x: 1 of 2 values refused', 'reference full x: 1 of 2 values refused', 'accepted full x: 0 of 2', 'no required place: full']
        self.assertEqual(controller.blockers(request(rehearsal=True), found), found[:2])
        self.assertEqual(controller.blockers(request(), found), found)

    def test_the_lock_holds_every_direct_helper_and_every_file_read(self):
        files, names = controller.closure(), 'glimmer_w4a8_steps glimmer_w4a8_components glimmer_quant_reference_model glimmer_adapter_reference_model glimmer_reference_model'
        users = [name for name in controller.OWN if name.startswith('scripts/ci/')] + [f'scripts/ci/{name}.py' for name in names.split()]
        needed = set(users)
        for user in users:
            for node in ast.walk(ast.parse((ROOT / user).read_text(encoding='utf-8'))):
                modules = [f'{node.module}.{alias.name}' for alias in node.names] + [node.module] if isinstance(node, ast.ImportFrom) else []
                needed |= {path for path in (module.replace('.', '/') + '.py' for module in modules) if (ROOT / path).is_file()}
        self.assertEqual(needed - set(files), set())
        # The data files that planning and the tables open.
        code = ('import json, os, sys\nopened = set()\n'
                'sys.addaudithook(lambda event, args: opened.add(str(args[0])) if event == "open" else None)\n'
                'from scripts.ci import glimmer_nvfp4_lora_reference as c\n'
                'c.repository_identity = lambda source: source\n'
                f'c.plan({request(rehearsal=True)!r}, {SOURCE!r})\nc.tables.frozen("fixture")\n'
                'names = {os.path.relpath(name).replace(os.sep, "/") for name in opened if os.path.isabs(name) and name.startswith(os.getcwd() + os.sep)}\n'
                'print(json.dumps(sorted(name for name in names if not name.endswith((".py", ".pyc")))))')
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        opened = set(json.loads(result.stdout)) - {controller.CALLER}  # The lock holds only the registered blocks of this one.
        self.assertIn('crates/llm/testdata/glimmer/reference_inputs.json', opened)
        self.assertEqual(opened - set(files), set())
        for name in ('.github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt',
                     'crates/llm/testdata/glimmer/geometry_image_patches.bin', 'crates/llm/testdata/glimmer/geometry_video_patches.bin',
                     'crates/llm/candle-llm/tests/nvfp4_gemv.rs', 'scripts/tests/test_glimmer_nvfp4_lora.py', tables.DOCUMENT,
                     '.github/workflows/glimmer-nvfp4-lora-reference.yml'):
            self.assertIn(name, files)

    def test_registered_caller(self):
        text = (ROOT / controller.CALLER).read_text(encoding='utf-8')
        controller.caller_route(text)
        for old, new in ((f'uses: ./{controller.WORKFLOW}', 'uses: ./other.yml'), (f', {controller.SELECTION},', ',')):
            with self.assertRaises(ValueError):
                controller.caller_route(text.replace(old, new))

    def test_no_new_file_is_in_the_closure_of_a_sealed_reference(self):
        from scripts.ci import glimmer_adapter_reference, glimmer_draft_reference, glimmer_quant_reference, glimmer_training_reference
        from scripts.ci import glimmer_pass_rules_artifact as v3
        sealed = set().union(glimmer_adapter_reference.CLOSURE, glimmer_quant_reference.CLOSURE, v3.CLOSURE,
                             glimmer_draft_reference.CLOSURE, glimmer_training_reference.CLOSURE)
        self.assertFalse({name for name in controller.OWN if name in sealed})

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch', 'numpy', 'safetensors')), 'needs PyTorch')
    def test_synthetic_arithmetic_in_its_own_process(self):
        result = subprocess.run([sys.executable, '-m', 'unittest', 'scripts.tests.test_glimmer_nvfp4_lora.Synthetic'], cwd=ROOT,
                                env=os.environ | {SYNTHETIC: '1'}, capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('skipped', result.stderr)


@unittest.skipUnless(SYNTHETIC in os.environ, 'runs in the child process of Request')
class Synthetic(unittest.TestCase):
    """The whole child on a small random decoder: 12 layers, 512 hidden values, real head size. No model weights."""

    HIDDEN, MLP, LAYERS, VOCABULARY = 512, 1024, 12, 512

    @classmethod
    def setUpClass(cls):
        import torch
        from scripts.ci import glimmer_nvfp4_lora_model as child, glimmer_nvfp4_lora_steps as check
        cls.torch, cls.child, cls.check = torch, child, check
        cls.q = child.quant
        wide = {6656: cls.HIDDEN, 19968: cls.MLP}
        widths = {key: wide.get(width, width) for key, width in tables.WIDTHS.items()}
        cases = {'short': dict(name='short', input_ids=list(range(5, 41)), forced_ids=[7, 8, 9, 10], position_ids=list(range(40)), media=[]),
                 'image': dict(name='image', input_ids=list(range(60, 96)), forced_ids=[3, 4], position_ids=list(range(38)),
                               media=[dict(kind='image', token_ranges=[[10, 25]])])}
        cls.cases = cases
        spans = {'short': ((0, 12), (24, 40)), 'image': ((20, 38),)}
        targets = {name.replace('51.', f'{cls.LAYERS-1}.'): value for name, value in tables.fmt.TARGETS.items()}
        patches = [
            mock.patch.object(child.quant, 'DEVICE', torch.device('cpu')), mock.patch.object(child.bf16, 'DEVICE', torch.device('cpu')),
            mock.patch.dict(tables.WIDTHS, widths), mock.patch.object(tables, 'DECODER_LAYERS', cls.LAYERS),
            mock.patch.object(tables, 'LAYERS', (0, 3, cls.LAYERS-1)), mock.patch.object(tables, 'SPANS', spans),
            mock.patch.object(tables, 'EVERY_LAYER', {'short': ((32, 40),)}), mock.patch.object(tables, 'SKIP', (6, 'down')),
            mock.patch.object(tables, 'VOCABULARY', cls.VOCABULARY), mock.patch.object(steps, 'VOCABULARY', cls.VOCABULARY),
            mock.patch.object(steps, 'frozen', lambda: cases), mock.patch.object(tables.fmt, 'TARGETS', targets),
            mock.patch.object(child.adapted.AdaptedReference, 'project', child.random_media),
            mock.patch.object(tables, 'PROBE', {name: value for name, value in tables.PROBE.items() if value[1] <= 2048}),
            mock.patch.object(tables, 'PROBE_ROWS', (1, 8))]
        for patch in patches:
            patch.start()
            cls.addClassCleanup(patch.stop)
        dense = {f'{name}.weight': ('BF16', list(shape)) for name, shape in [
            ('lm_head', (cls.VOCABULARY, cls.HIDDEN)), ('model.language_model.embed_tokens', (cls.VOCABULARY, cls.HIDDEN)),
            *((tables.name_of(layer, key), tables.shape_of(key)) for layer in range(cls.LAYERS) for key in tables.MODULES)]}
        patch = mock.patch.object(child.quant.fmt, 'expand', lambda build: dense)
        patch.start()
        cls.addClassCleanup(patch.stop)
        shapes = {}
        for (layer, key), (rank, _) in tables.targets('fixture').items():
            outputs, inputs = tables.shape_of(key)
            prefix = tables.fmt.PREFIX + tables.name_of(layer, key)
            shapes |= {f'{prefix}.lora_A.weight': ['F32', [rank, inputs]], f'{prefix}.lora_B.weight': ['F32', [outputs, rank]]}
        patch = mock.patch.object(tables.fmt, 'expected_header', lambda: shapes)
        patch.start()
        cls.addClassCleanup(patch.stop)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        from safetensors.torch import save_file
        random = torch.Generator().manual_seed(5)
        (cls.root / 'fixture').mkdir()
        save_file({key: torch.randint(-15, 16, shape, generator=random).float()/1024 for key, (_, shape) in shapes.items()},
                  str(cls.root / 'fixture/adapter_model.safetensors'))
        digest = tables.generate(cls.root / 'full')
        patch = mock.patch.object(tables, 'FULL_DIGEST', digest)
        patch.start()
        cls.addClassCleanup(patch.stop)
        text = dict(rms_norm_eps=1e-5, post_norm_eps=1e-8, qk_scale_factor=3.87, head_dim=128, sliding_window=20,
                    output_multiplier=0.19611613513818404, final_logit_softcapping=20.,
                    layer_rope_theta=[0 if steps.layer_global(i) else 500000. for i in range(cls.LAYERS)],
                    layer_types=['full_attention' if steps.layer_global(i) else 'sliding_attention' for i in range(cls.LAYERS)])
        cls.model = child.random_model(text, torch.Generator().manual_seed(1))
        cls.folders = dict(fixture=cls.root / 'fixture', full=cls.root / 'full')

    def run_child(self):
        # Each finished place is on disk, the probe comes before the marker and no model value does.
        events, places = [], {}
        with tempfile.TemporaryDirectory() as tmp, self.torch.inference_mode():
            log = Path(tmp) / 'places.jsonl'
            publish = self.child.publisher(log, places)

            def record(adapter, *place):
                events.append(adapter)
                publish(adapter, *place)
            result = self.child.grade(*self.model, self.folders, Path(tmp), lambda: events.append('marker'), record, stop=True)
            lines = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(events.count('marker'), 1)
        self.assertEqual(set(events[:events.index('marker')]), {'probe'})
        self.assertNotIn('probe', events[events.index('marker'):])
        self.assertEqual({(line['adapter'], line['place']): line['result'] for line in lines},
                         {(adapter, place): row for adapter, rows in places.items() for place, row in rows.items()})
        return result | dict(places=places)

    def test_a_missing_kind_stops_the_reference_run_before_anything_is_graded(self):
        names, check, tables_ = ['full sum-bf16 k prompt rows'], self.check, self.child.tables
        def forbidden(*args, **kwargs):
            raise AssertionError('graded or published something')
        def grade(stop, **replaced):
            with (tempfile.TemporaryDirectory() as tmp, self.torch.inference_mode(), mock.patch.object(tables_, 'missing', return_value=names),
                  mock.patch.multiple(check, **replaced)):
                return self.child.grade(*self.model, self.folders, Path(tmp), forbidden if stop else lambda: None,
                                        forbidden if stop else lambda *place: None, stop=stop)
        # Nothing that compares a result or computes a broken version may run before the stop.
        graders = ('check_probe', 'check_capture', 'check_span', 'check_head', 'check_adapter', 'projection', 'rounding', 'broken_attention',
                   'broken_packs', 'broken_adapters', 'refused', 'differs', 'outside', 'not_fp32', 'residual_limit')
        self.assertEqual(grade(True, **dict.fromkeys(graders, forbidden)), dict(missing=names))
        # A rehearsal goes on, and reports the same names.
        calls = []
        result = grade(False, check_probe=lambda *args: None, check_capture=lambda *args: calls.append(args[3]))
        self.assertEqual((result['missing'], calls), (names, list(tables.ADAPTERS)))

    def test_only_the_reference_run_is_told_to_stop(self):
        child, plan = self.child, dict(policy=dict(cudaDeviceUuid='GPU-' + '0'*8 + '-0000-0000-0000-' + '0'*12, childGpuCapBytes=1),
                                       model=dict(live_tensor_bytes=0), bf16_model={}, source=dict(revision=SOURCE))
        fake = mock.MagicMock(__version__='2.11.0+cu130')
        fake.cuda.device_count.return_value, fake.cuda.get_allocator_backend.return_value = 1, 'native'
        fake.cuda.get_device_properties.return_value = SimpleNamespace(uuid=SimpleNamespace(bytes=bytes(16)), total_memory=1, name='x')
        fake.cuda.get_device_capability.return_value, fake.cuda.memory_allocated.return_value = (12, 0), 0
        environment = dict(GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_ACTIONS='true', CUDA_VISIBLE_DEVICES=plan['policy']['cudaDeviceUuid'])
        for rehearsal in (False, True):
            with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(child, 'os', SimpleNamespace(name='nt', environ=environment)),
                  mock.patch.object(child, 'torch', fake), mock.patch.object(child.tables, 'generate', return_value=tables.FULL_DIGEST),
                  mock.patch.object(child, 'random_model', return_value=(1, 2, 3)), mock.patch.object(child.quant, 'checkpoint', return_value=(1, 2, 3, 4, 5)),
                  mock.patch.object(child.Capture, 'project', create=True), mock.patch.object(child.adapted.AdaptedReference, 'project'),
                  mock.patch.object(child, 'grade', return_value=dict(missing=['kind'])) as grade):
                out = Path(tmp)
                (out / 'plan').write_text(json.dumps(plan | dict(request=dict(rehearsal=rehearsal))))
                (out / 'paths').write_text(json.dumps(dict(snapshot=tmp, marker=tmp, run={})))
                child.main(out / 'plan', out / 'paths', out)
                self.assertIs(grade.call_args.kwargs['stop'], not rehearsal)
                self.assertEqual(json.loads((out / 'missing.json').read_bytes()), ['kind'])
                self.assertFalse((out / 'report.json').exists())

    def test_the_operands_decide_as_the_graded_run_does(self):
        seen, missing = [], self.child.tables.missing
        with mock.patch.object(self.child.tables, 'missing', lambda facts: seen.append(facts) or missing(facts)):
            result = self.run_child()
        self.assertEqual(result['missing'], [])
        for adapter in tables.ADAPTERS:
            for place, facts in seen[0][adapter].items():
                row = result['places'][adapter][place]
                self.assertEqual({key: dict(permitted=count['permitted'], factor=count['factor']) for key, count in row['rounding'].items()}, facts['rounding'])
                self.assertEqual([row.get(name) for name in ('spread', 'focus', 'moved')], [facts.get(name) for name in ('spread', 'focus', 'moved')])

    def test_only_one_process_can_use_up_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'marker.json'
            self.child.mark(marker, dict(run_id=1))
            with self.assertRaises(FileExistsError):
                self.child.mark(marker, dict(run_id=2))
            self.assertEqual(json.loads(marker.read_bytes()), dict(run_id=1))

    def test_every_layer_has_its_own_storage(self):
        tensors = [value for name, value in self.model[1].items() if value.dim() > 1]
        self.assertEqual(len({value.data_ptr() for value in tensors}), len(tensors))

    def test_a_nonfinite_broken_version_counts_as_refused(self):
        torch, check = self.torch, self.check
        exact, bad = torch.ones(3, 4, dtype=torch.float64), torch.tensor([math.nan, math.inf, -math.inf, 5.]).expand(3, 4)
        self.assertEqual(steps.tally(steps.refused(torch, bad, (exact, exact*0))), [12, 12])
        a, b = torch.ones(2, 6)*.1, torch.ones(4, 2)*.1
        x = torch.ones(3, 6).bfloat16()
        self.assertEqual(check.judge(torch, x, (a, b, 1.), torch.full((3, 2), math.nan), torch.full((3, 4), math.nan)), [12, 12])
        row = check.rounding(torch, (exact, exact*0), exact, 6, check.W4A16, 1.5, exact.bfloat16(), exact.bfloat16(), {'sum-bf16': bad})
        self.assertEqual(row['controls']['sum-bf16'], 12)

    def test_sealed_steps_pass_and_every_broken_version_is_refused(self):
        result = self.run_child()
        found, exempt = tables.verdict(json.loads(json.dumps(result['places'])))
        self.assertEqual(found, [], '\n'.join(found[:20]))
        self.assertEqual(result['passes'], 6)
        self.assertEqual(set(result['files']['full']), set(tables.sizes('full')))
        self.assertTrue(all(1e-4 < ratio < 10 for table in result['residual_to_base'].values() for ratio in table.values()))
        print('exempt', len(exempt), file=sys.stderr)

    def capture(self, adapter, folder):
        parts = *self.model[:2], self.torch.bfloat16, tables.BUILD, tables.MODE, self.model[2]
        slots = self.child.load_slots(self.folders[adapter], adapter)
        capture = self.child.Capture(*parts, slots)
        for case in tables.frozen(adapter).values():
            capture.begin(adapter, folder, case)
            capture.finish(capture.forward(case))
        short = {place: slots[tables.name_of(*place)] for place in tables.targets(adapter)}
        return self.q.QuantReference(*parts), short

    def test_each_defect_in_a_capture_is_refused_at_its_own_step(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            folder = Path(tmp)
            ref, slots = self.capture('full', folder)
            case, layer = self.cases['short'], 4
            whole = self.check.load(self.q, folder, 'full', 'short', layer)
            history = tuple(whole[key].reshape(40, -1, 128) for key in tables.HISTORY)
            start, stop = tables.groups(case, tables.spans('full', 'short', layer))[1]
            self.assertEqual((start, stop), (36, 40))
            x = {key: value[start:stop] if key in tables.HISTORY else value if key.endswith('.globals') else value[4:]
                 for key, value in whole.items()}

            def native(**change):
                part = self.check.check_span(self.q, ref, slots, 'full', {**x, **change}, layer, start, history)
                bad = {key for key, (count, _) in part['native'].items() if count}
                return bad | {f'{key}.count' for key, row in part['rounding'].items() if row['native'] > row['permitted']}
            self.assertEqual(native(), set())
            changed = x['o.residual'].clone()
            changed[2, 5] *= 1 + 2**-12
            codes = x['up.codes'].clone()
            codes[1, 3] ^= 1
            swapped = x['attention'].clone()
            swapped[:, :128] = x['attention'][:, 128:256]
            for wanted, change in (
                    ({'o.residual'}, {'o.residual': changed}), ({'k.h', 'k.residual'}, {'k.h': x['k.h'] * (1 + 2**-10)}),
                    ({'v.h.fp32'}, {'v.h': x['v.h'].bfloat16().float()}), ({'q.adapted', 'q.route'}, {'q.adapted': x['q.base']}),
                    ({'gate.route'}, {'gate': x['gate.base']}), ({'up.codes'}, {'up.codes': codes}), ({'attention'}, {'attention': swapped}),
                    ({'down.globals'}, {'down.globals': x['down.globals'] * 2}),
                    ({'mlp_gate.scales'}, {'mlp_gate.scales': x['mlp_gate.scales'].roll(1, -1)}),
                    ({'q.count'}, {'q.base': (x['q.base'].float() * 1.004).bfloat16()})):
                with self.subTest(change=sorted(change)):
                    result = native(**change)
                    self.assertLessEqual(wanted, result)

    def test_capture_binding(self):
        with tempfile.TemporaryDirectory() as tmp, self.torch.inference_mode():
            folder = Path(tmp)
            self.capture('fixture', folder)
            self.check.verify_files(folder, 'fixture')
            self.check.verify_chain(folder, 'fixture')
            for name, message in (('short.5.input', 'layer 5 is not the output'), ('image.projection', 'vision tower')):
                data = (folder / name).read_bytes()
                (folder / name).write_bytes(bytes(b ^ 1 for b in data))
                with self.assertRaisesRegex(ValueError, message):
                    self.check.verify_chain(folder, 'fixture')
                (folder / name).write_bytes(data)
            self.check.verify_finite(self.q, folder, 'fixture')
            for name, value in (('short.5.residual', 'bfloat16'), ('short.0.gate.residual', 'float32'), ('image.head.norm', 'bfloat16')):
                data = (folder / name).read_bytes()
                raw = self.child.raw(self.torch.tensor([math.inf], dtype=getattr(self.torch, value)))
                (folder / name).write_bytes(raw + data[len(raw):])
                with self.assertRaisesRegex(ValueError, 'nonfinite capture: ' + name):
                    self.check.verify_finite(self.q, folder, 'fixture')
                (folder / name).write_bytes(data)
            (folder / 'short.5.input').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'wrong-sized'):
                self.check.verify_files(folder, 'fixture')
            (folder / 'short.5.input').unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                self.check.verify_files(folder, 'fixture')

    def test_h_bound_separates_reduced_factors_at_the_real_widths(self):
        torch, check = self.torch, self.check
        random = torch.Generator().manual_seed(9)
        for inputs in (4096, 6656, 19968):
            a = (torch.rand((16, inputs), generator=random)*2 - 1)*tables.AMPLITUDE
            x = torch.randn((5, inputs), generator=random).bfloat16()
            limit = check.h_limit(torch, x, a)
            h = x.float() @ a.T
            self.assertFalse(check.outside(h, limit).any())
            for wrong in (a.bfloat16().float(), check.reduced(torch, a)):
                self.assertTrue(check.outside(x.float() @ wrong.T, limit).any())
            self.assertEqual(check.not_fp32(torch, h)[0], 0)
            self.assertEqual(check.not_fp32(torch, h.bfloat16().float())[0], h.numel())
        self.assertEqual(check.not_fp32(torch, torch.zeros(4, 4))[0], 0)

    def test_the_movement_of_h_uses_both_bounds_and_forces_a_refusal(self):
        torch, check = self.torch, self.check
        # One input, one rank: the bound of h is 9*u*sqrt(2)*(abs(y) + norm(p)) = 18*sqrt(2)*u*y, so 1.52e-6 for y = 1.
        x, a = torch.ones(1, 1).bfloat16(), torch.ones(1, 1)
        for wrong, far in ((1 + 2.9e-6, 0), (1 + 3.2e-6, 1), (1 - 3.2e-6, 1)):
            with mock.patch.object(check, 'rounded_a', lambda torch, a: {'a-tf32': torch.full((1, 1), wrong), 'a-bf16': a}):
                self.assertEqual([check.moved(torch, x, a, name)[:2] for name in ('a-tf32', 'a-bf16')], [[far, 1], [0, 1]])
        random, seen = torch.Generator().manual_seed(3), {name: set() for name in tables.RARE}
        for _ in range(60):
            a = (torch.rand((2, 19968), generator=random)*2 - 1)*tables.AMPLITUDE
            b = (torch.rand((4, 2), generator=random)*2 - 1)*tables.AMPLITUDE
            x = torch.randn((3, 19968), generator=random).bfloat16()
            for name, wrong in check.rounded_a(torch, a).items():
                far = check.moved(torch, x, a, name)[0]
                seen[name].add(far > 0)
                if far:
                    self.assertTrue(check.outside(x.float() @ wrong.T, check.h_limit(torch, x, a)).any())
        self.assertEqual(seen, {'a-bf16': {True}, 'a-tf32': {True, False}})

    def test_lean_limit_against_hand_computed_chains(self):
        torch, u = self.torch, 2.**-24
        size, norm = torch.tensor([3., 0.], dtype=torch.float64), torch.tensor([0., 2.], dtype=torch.float64)
        # Two chains of two instructions: shares 1/4 and 1/2, so squares 5/32 and s*(1-s) 7/32.
        got = self.check.lean_limit(size, norm, 64, (16, 2))
        wanted = [2*u*4*3*math.sqrt(5/32), 2*u*4*2*math.sqrt(7/32*64/63)]
        for value, limit in zip(got.tolist(), wanted):
            self.assertAlmostEqual(value/limit, 1, places=12)
        self.assertEqual((self.check.W4A16, self.check.W4A4), ((16, 8), (64, 1)))

    def test_reach_includes_the_lean(self):
        # At y = norm = 1 and 6,656 inputs: 4*sqrt(6655)*2 + 6 = 659 without the lean, 869 with it, in units of 2^-24.
        torch, midpoint = self.torch, 1 + 2**-8
        exact = torch.tensor([midpoint - far*U for far in (640, 760, 840, 890)], dtype=torch.float64)
        with mock.patch.object(steps, 'REFUSAL', 1.):  # No allowance beyond the values within reach.
            self.assertEqual(self.check.rounding_limit(torch, exact, torch.ones_like(exact), 6656, self.check.W4A16)[0], 3)

    def test_the_expected_count_uses_both_root_mean_squares(self):
        # By hand, in units of u = 2^-24, for K = 19968, norm(p) = 1 and y = 1 + 2^-8 - 6006u, so y^2 = 1.007109:
        #   rest: sqrt(19967*1.007109 + 19968/4) = 158.43, distance to the midpoint 1 + 2^-8: 6006 - 6*1.00355 = 5999.98
        #   lean, W4A4: 312 instructions in one sum, mean(t^2) = 0.334938, mean(t*(1-t)) = 0.166665,
        #     2*312*sqrt(0.334938*1.007109 + 0.166665*19968/19967) = 442.99, and ((158.43 + 442.99)/5999.98)^2 = 0.010048
        #   lean, W4A16: 156 instructions in each of 8 sums, 0.0052585 and 0.0576421,
        #     2*1248*sqrt(0.0052585*1.007109 + 0.0576421*19968/19967) = 626.2, and ((158.43 + 626.2)/5999.98)^2 = 0.01710
        # Without the lean both would be 0.00070.
        torch, y = self.torch, self.torch.tensor([1 + 2**-8 - 6006*U], dtype=self.torch.float64)
        for chains, wanted, delta in ((self.check.W4A4, .010048, 1e-6), (self.check.W4A16, .01710, 1e-5)):
            self.assertAlmostEqual(self.check.rounding_limit(torch, y, torch.ones_like(y), 19968, chains)[1], wanted, delta=delta)

    def test_the_worst_case_counts_two_units_for_each_rounding(self):
        # 512 products of 1 and the factor 0.5: n = 2*(512+4) = 1032 roundings of 2^-24, and
        # 0.5 * 512 * 1032*2^-24/(1 - 1032*2^-24) = 0.01574804.
        torch, weight = self.torch, self.torch.ones(2, 512)
        ref = mock.Mock(dense={'x.weight': ('BF16', [2, 512])}, matrix=lambda name, rows: weight[rows])
        (exact, bound), norm, _, _ = self.check.projection(torch, ref, 'x', torch.ones(3, 512), .5)
        self.assertEqual(exact.unique().tolist(), [256.])
        self.assertAlmostEqual(float(norm[0, 0]), 11.3137085, places=6)
        self.assertAlmostEqual(float(bound[0, 0]), .01574804, places=8)

    def test_every_product_is_judged_with_the_chains_of_its_kernel(self):
        torch, check, u = self.torch, self.check, 2.**-24
        one, zero = torch.ones(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)
        # By hand, for y = 1 and norm(p) = 0. W4A4, 19,968 inputs: 312 instructions, 2*312*sqrt(313*625/(6*312^2)) = 361.13.
        # W4A16, 6,656 inputs: 52 in each of 8 sums, 2*416*sqrt(53*105/(6*416^2)) = 60.91.
        for key, k, wanted in (('down', 19968, 361.13), ('q', 6656, 60.91)):
            self.assertAlmostEqual(float(check.lean_limit(one, zero, k, check.chains_of(key)))/u, wanted, delta=.01)
        self.assertEqual({key: check.chains_of(key) for key in tables.MODULES}, dict(
            q=(16, 8), k=(16, 8), v=(16, 8), gate=(16, 8), o=(16, 8), mlp_gate=(64, 1), up=(64, 1), down=(64, 1)))
        seen, limit = [], check.rounding_limit
        with (tempfile.TemporaryDirectory() as tmp, torch.inference_mode(),
              mock.patch.object(check, 'rounding_limit', lambda *args: seen.append(args[-1]) or limit(*args))):
            folder = Path(tmp)
            ref, slots = self.capture('full', folder)
            _, x, start, history = next(check.layer_places(self.q, 'full', folder, 'short', self.cases['short'], 4))
            for call in (check.span_facts, check.check_span):
                seen.clear()
                call(self.q, ref, slots, 'full', x, 4, start, history)
                # q, k, v, gate and o use our own kernel, the three MLP projections cuBLASLt.
                self.assertEqual(seen, [(16, 8)]*5 + [(64, 1)]*3)

    def test_the_permitted_count_stops_at_the_number_of_values(self):
        torch = self.torch
        exact = torch.randn(768, generator=torch.Generator().manual_seed(2), dtype=torch.float64)*1e-3
        permitted, expected = self.check.rounding_limit(torch, exact, torch.ones_like(exact), 19968, self.check.W4A4)
        self.assertEqual(permitted, 768)
        self.assertLessEqual(expected, 768)

    def test_truncating_chains_stay_inside_the_count_and_a_rounded_sum_does_not(self):
        torch, check = self.torch, self.check
        random = torch.Generator().manual_seed(17)

        def cut(value):
            mantissa, exponent = torch.frexp(value)
            return torch.ldexp((mantissa*2**24).trunc()/2**24, exponent)
        for k, chains in ((4096, check.W4A16), (6656, check.W4A16), (6656, check.W4A4), (19968, check.W4A4)):
            products, lanes = chains
            # Products with a common sign lean most: nothing cancels.
            for shift in (0., .5):
                p = (torch.rand((3, 256, k), generator=random, dtype=torch.float64)-.5+shift).float().double()
                p *= torch.exp2(torch.randint(-6, 3, (3, 256, k), generator=random).double())
                exact, norm = p.sum(-1), p.square().sum(-1).sqrt()
                groups = p.reshape(3, 256, -1, lanes, products).sum(-1)
                lane = torch.zeros(3, 256, lanes, dtype=torch.float64)
                for step in range(groups.shape[2]):
                    lane = cut(lane + groups[:, :, step])
                total = torch.zeros(3, 256, dtype=torch.float64)
                for value in lane.unbind(-1):
                    total = cut(total + value)
                self.assertTrue(((total - exact).abs() <= U*4*math.sqrt(k-1)*(exact.abs()+norm)
                                 + check.lean_limit(exact.abs(), norm, k, chains)).all())
                scale = .0123
                target = exact*scale
                bound = target, target.abs()
                native, wrong = bf16(torch, cut(total*scale)), bf16(torch, bf16(torch, total)*scale)
                row = check.rounding(torch, bound, norm*scale, k, chains, scale, native, native, {'sum-bf16': wrong})
                self.assertLessEqual(row['native'], row['permitted'])
                if shift:
                    self.assertLess(((total-exact)/exact).mean(), 0)
                    self.assertGreater(row['controls']['sum-bf16'], row['permitted'])

    def test_attention_accepts_flushed_weights_and_counts_spread_queries(self):
        torch, check = self.torch, self.check
        k = torch.zeros(4, 2, 128)
        k[:, :, 0] = torch.tensor([20., 20., -20., -20.])[:, None]
        q = torch.zeros(1, 32, 128)
        q[..., 0] = 100.
        v = torch.arange(4*2*128).reshape(4, 2, 128).float()
        operands = q.bfloat16(), k.bfloat16(), v.bfloat16(), 3, None
        limit, spread = check.attention_limit(torch, *operands)
        self.assertEqual(spread, dict(spread=[32, 32], focus=[32, 32]))
        self.assertFalse(steps.refused(torch, check.sealed_probe(self.q, *operands), limit).any())
        q[..., 0], k[1] = 100., k[2]
        self.assertEqual(check.attention_limit(torch, q.bfloat16(), k.bfloat16(), v.bfloat16(), 3, None)[1], dict(spread=[0, 32], focus=[0, 32]))
        many = torch.zeros(1, 32, 128).bfloat16(), torch.zeros(65, 2, 128).bfloat16(), torch.ones(65, 2, 128).bfloat16(), 64
        self.assertEqual(check.attention_limit(torch, *many, None)[1], dict(spread=[32, 32], focus=[0, 32]))
        self.assertEqual(check.attention_limit(torch, *many, 64)[1], dict(spread=[32, 32], focus=[32, 32]))


if __name__ == '__main__':
    unittest.main()
