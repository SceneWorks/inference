"""Synthetic dispatch, provenance and two-row evidence only."""
import copy
import unittest
from unittest import mock

from scripts.ci import glimmer_mlx_q8_geometry as geo, glimmer_mlx_q8_parity as q, glimmer_native as g
from scripts.tests import test_glimmer_mlx_q8_parity as old
from scripts.media_campaign_supervisor import canonical


def selected(paired):
    request = dict(old.selected(paired)['request'], policy=geo.POLICY)
    return dict(request=request, mlx_q8_parity=q.route('draft', request))


def fixture(paired):
    video = old.video(paired)
    delta = dict(batch=old.SHA, serial=old.SHA, changed=0, max_abs=0., rmse=0.)
    records = []
    for base in (q.PROMPT, geo.PRIOR[paired]['focus']):
        for site in range(len(geo.WIDTHS)):
            peft = paired and site in (0, 1, 4, 461, 464, 465, 466, 467)
            row = dict(base=base, site=site, peft=peft, input_sha256=old.SHA, stock=delta, vector=delta)
            if site % 9 == 3:
                row.update(kv_sha256=[old.SHA, old.SHA])
            records.append(row)
    arm = dict(video['batch'], probes=[])
    pairs = arm['pairs']
    calls = dict(pairs=pairs, sites=pairs*469, adapted=pairs*(8 if paired else 0), records=[])
    row = dict(off_ns=15, elapsed_ns=13, arm=arm, calls=calls, difference=q.PRIOR[paired]['index'])
    results = dict(metal_generation=17, stock=dict(calls, records=records),
                   arms={key: copy.deepcopy(row) for key in geo.ARMS})
    return video, results


class Geometry(unittest.TestCase):
    def test_exact_dispatch_and_no_admission(self):
        for paired in (True, False):
            doc = selected(paired)
            req = doc['request']
            self.assertEqual(doc[q.FIELD]['geometry'], geo.PRIOR[paired])
            self.assertNotIn('geometry', old.selected(paired)[q.FIELD])
            _, policy, runner = g.exact_request('draft', req, req['source_sha'])
            self.assertEqual(policy, g.quant_native.MLX_Q8_POLICY)
            self.assertIn('cv-validation', runner)
            with self.assertRaisesRegex(ValueError, 'cannot qualify'):
                g.verify_directory('draft', None, doc, None, 1, 1)
            with self.assertRaises(ValueError):
                q.route('draft', dict(req, draft_tier='int4'))
            with mock.patch.object(q.mlx, 'diagnostic_archive', return_value=(
                    dict(schema=q.SCHEMA, accepted=True), {})):
                with self.assertRaisesRegex(ValueError, 'original'):
                    geo.authenticate(doc, {})

    def test_geometry_guard_and_stock_identity(self):
        for paired in (True, False):
            video, controls = fixture(paired)
            doc = selected(paired)
            previous = dict(video=video, bindings={})
            def check(value):
                return geo.verify(doc, value, video, {}, previous)
            self.assertTrue(all(not r['exact'] for r in check(controls).values()))
            self.assertLess(len(canonical(controls)), 2 << 20)
            with self.assertRaisesRegex(ValueError, 'singleton replay'):
                geo.verify(doc, controls, dict(video, serial_difference=1), {}, previous)
            for change in (
                lambda v: v.update(metal_generation=14),
                lambda v: v['stock']['records'].pop(),
                lambda v: v['stock']['records'][0].update(peft=not paired),
                lambda v: v['stock']['records'][1].update(input_sha256='c'*64),
                lambda v: v['stock']['records'][3].pop('kv_sha256'),
                lambda v: v['stock']['records'][1].update(vector=dict(v['stock']['records'][1]['vector'], serial='b'*64)),
                lambda v: v['arms'].pop('all'),
                lambda v: v['arms']['dense'].update(elapsed_ns=True),
                lambda v: v['arms']['dense'].update(difference=None),
                lambda v: v['arms']['dense']['arm'].update(target_forwards=2),
                lambda v: v['arms']['dense']['calls'].update(sites=468),
                lambda v: v['arms']['attention'].update(text='never echo'),
            ):
                altered = copy.deepcopy(controls)
                change(altered)
                with self.assertRaises(ValueError) as caught:
                    check(altered)
                self.assertNotIn('never echo', str(caught.exception))
