"""SW-6062: the torch-free half of scripts/ci/refmod_upstream_exchange.py (parse, compare, fetch, gate)."""
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'ci/refmod_upstream_exchange.py'
spec = importlib.util.spec_from_file_location('refmod_upstream_exchange', SOURCE)
exchange = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exchange)

UPSTREAM_META = {'name': 'ada', 'kind': 'image', 'latent_h': 4, 'latent_w': 4, 'latent_t': 1, 'mode': 'encode',
                 'source': 'image', 'source_shape': '1x4x4', 'pool': 'full-res', 'optimize_steps': 0,
                 'tags': ['a'], 'description': 'd', 'concept_type': 'identity', '_format_version': 2}


def write_refmod(path: Path, meta, payload: bytes = b'\x01\x02' * 384, dtype='F16', shape=(1, 24, 1, 4, 4)):
    header = {'latent': {'dtype': dtype, 'shape': list(shape), 'data_offsets': [0, len(payload)]}}
    if meta is not None:
        header['__metadata__'] = {'refmod_meta': json.dumps(meta)}
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + payload)


def upstream_resave(source: Path, destination: Path):
    """What upstream H3RefMod.load + save does to the metadata: keep its fourteen keys, normalize mode."""
    view = exchange.read_safetensors(source)
    meta = json.loads(view['metadata']['refmod_meta'])
    kept = {key: meta.get(key) for key in exchange.UPSTREAM_META_KEYS}
    kept['mode'] = exchange.normalize_mode(kept['mode'])
    latent = view['tensors']['latent']
    write_refmod(destination, kept, latent['bytes'], latent['dtype'], latent['shape'])


class ParseAndCompare(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_view_reads_meta_and_latent_digest_without_torch(self):
        write_refmod(self.root / 'a.safetensors', UPSTREAM_META)
        view = exchange.refmod_view(self.root / 'a.safetensors')
        self.assertEqual(view['meta'], UPSTREAM_META)
        self.assertEqual(view['dtype'], 'F16')
        self.assertEqual(view['latent_sha256'], exchange.sha256_bytes(b'\x01\x02' * 384))

    def test_a_truncated_header_is_refused(self):
        (self.root / 'bad.safetensors').write_bytes(struct.pack('<Q', 999) + b'{}')
        with self.assertRaises(exchange.ExchangeError):
            exchange.read_safetensors(self.root / 'bad.safetensors')

    def test_a_kept_provenance_export_matches_on_upstream_keys(self):
        keep = dict(UPSTREAM_META, sceneworks={'backend': 'mlx'}, note='x')
        write_refmod(self.root / 'e_keep.safetensors', keep)
        upstream_resave(self.root / 'e_keep.safetensors', self.root / 'r.safetensors')
        problems = exchange.compare_export_to_resave(exchange.refmod_view(self.root / 'e_keep.safetensors'),
                                                     exchange.refmod_view(self.root / 'r.safetensors'), stripped=False)
        self.assertEqual(problems, [])

    def test_a_stripped_export_must_be_key_for_key(self):
        write_refmod(self.root / 'e.safetensors', dict(UPSTREAM_META, sceneworks={}))
        upstream_resave(self.root / 'e.safetensors', self.root / 'r.safetensors')
        problems = exchange.compare_export_to_resave(exchange.refmod_view(self.root / 'e.safetensors'),
                                                     exchange.refmod_view(self.root / 'r.safetensors'), stripped=True)
        self.assertTrue(any('non-upstream keys' in p for p in problems), problems)

    def test_a_changed_tensor_byte_or_field_is_reported(self):
        write_refmod(self.root / 'e.safetensors', UPSTREAM_META)
        write_refmod(self.root / 'r.safetensors', dict(UPSTREAM_META, description='other'), b'\x01\x03' * 384)
        problems = exchange.compare_export_to_resave(exchange.refmod_view(self.root / 'e.safetensors'),
                                                     exchange.refmod_view(self.root / 'r.safetensors'), stripped=True)
        self.assertTrue(any(p.startswith('latent_sha256') for p in problems))
        self.assertTrue(any(p.startswith('meta.description') for p in problems))

    def test_the_legacy_mode_alias_is_compared_normalized(self):
        write_refmod(self.root / 'e.safetensors', dict(UPSTREAM_META, mode='full'))
        upstream_resave(self.root / 'e.safetensors', self.root / 'r.safetensors')
        problems = exchange.compare_export_to_resave(exchange.refmod_view(self.root / 'e.safetensors'),
                                                     exchange.refmod_view(self.root / 'r.safetensors'), stripped=True)
        self.assertEqual(problems, [])


class FetchAndGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fetch_pins_the_frozen_commit_and_every_community_file(self):
        seen = []

        def opener(url, sha, size, destination):
            seen.append((url, sha, size))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b'')
            return {'url': url, 'sha256': sha, 'bytes': size, 'path': destination.name}

        record = exchange.phase_fetch(self.work, opener=opener)
        self.assertIn(exchange.UPSTREAM_COMMIT, seen[0][0])
        self.assertEqual(seen[0][1], exchange.UPSTREAM_CORE_SHA256)
        self.assertTrue(all(exchange.COMMUNITY_REVISION in url for url, _, _ in seen[1:]))
        self.assertEqual({c['expect'] for c in record['community']}, {'load', 'refuse'})
        self.assertTrue((self.work / 'fetch.json').is_file())

    def test_load_upstream_core_registers_dataclasses(self):
        core = self.work / 'upstream' / 'core.py'
        core.parent.mkdir()
        core.write_text(
            'from __future__ import annotations\n'
            'from dataclasses import dataclass\n'
            '@dataclass\n'
            'class RefMod:\n'
            '    name: str\n',
            encoding='utf-8',
        )
        module_name = 'h3refmod_upstream_core'
        self.addCleanup(sys.modules.pop, module_name, None)
        with patch.object(exchange, 'UPSTREAM_CORE_SHA256', exchange.sha256_file(core)):
            module = exchange.load_upstream_core(self.work)
        self.assertIs(sys.modules[module_name], module)
        self.assertEqual(module.RefMod('reference').name, 'reference')

    def test_fetch_refuses_a_digest_mismatch(self):
        source = self.work / 'core.py'
        source.write_bytes(b'not the frozen core')
        with self.assertRaises(exchange.ExchangeError):
            exchange.fetch(source.as_uri(), exchange.UPSTREAM_CORE_SHA256, None, self.work / 'out' / 'core.py')
        self.assertFalse((self.work / 'out' / 'core.py').exists())

    def _scenario(self, *, sceneworks_no_kind_kind='video'):
        write_refmod(self.work / 'sceneworks_export' / 'sw_strip.safetensors', UPSTREAM_META)
        upstream_resave(self.work / 'sceneworks_export' / 'sw_strip.safetensors',
                        self.work / 'upstream_resaved' / 'sw_strip.safetensors')
        load = {'verdict': 'load', 'object': {'mode': 'training', 'name': 'x'}}
        manifest = {'fixtures': [{'dir': 'legacy', 'stem': 'legacy_full_alias', 'expect': 'load', 'upstream': load},
                                 {'dir': 'legacy', 'stem': 'legacy_no_kind_multi_frame', 'expect': 'load',
                                  'upstream': load, 'sceneworks_object': {'kind': 'video', 'latent_t': 3}}],
                    'community': [{'file': 'minimaxh3_aaliyah_v1_reflora.safetensors', 'expect': 'refuse',
                                   'upstream': {'verdict': 'refuse', 'error': "KeyError: 'latent'"}}]}
        report = {'resaved': [{'stem': 'sw_strip', 'ok': True, 'problems': []}],
                  'files': [{'stem': 'legacy_full_alias', 'verdict': 'load'},
                            {'stem': 'legacy_no_kind_multi_frame', 'verdict': 'load',
                             'object': {'kind': sceneworks_no_kind_kind, 'latent_t': 3}},
                            {'stem': 'minimaxh3_aaliyah_v1_reflora', 'verdict': 'refuse',
                             'error': 'unsupported RefMod kind "bundle" — this is a RefLoRA bundle'}]}
        (self.work / 'upstream_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        (self.work / 'sceneworks_import_report.json').write_text(json.dumps(report), encoding='utf-8')
        (self.work / 'upstream_verify.json').write_text(json.dumps(
            [{'stem': 'legacy_full_alias', 'verdict': 'load', 'identical': True, 'error': None}]), encoding='utf-8')

    def test_the_gate_passes_when_every_verdict_matches_its_expectation(self):
        self._scenario()
        summary = exchange.phase_compare(self.work)
        self.assertEqual(summary['failures'], [])
        self.assertEqual(summary['status'], 'passed')

    def test_the_gate_fails_when_the_no_kind_multi_frame_file_is_misread_as_an_image(self):
        self._scenario(sceneworks_no_kind_kind='image')
        summary = exchange.phase_compare(self.work)
        self.assertEqual(summary['status'], 'failed')
        self.assertTrue(any('legacy_no_kind_multi_frame' in f for f in summary['failures']))
        self.assertEqual(exchange.main(['compare', '--work', str(self.work)]), 1)


if __name__ == '__main__':
    unittest.main()
