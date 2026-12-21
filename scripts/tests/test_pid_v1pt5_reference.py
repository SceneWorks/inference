"""Verify PiD reference fixture identity and deterministic inputs without Torch or model weights."""
import hashlib
import json
import math
from pathlib import Path
import struct
import tomllib
import unittest

from scripts.reference import pid_v1pt5_reference as reference
from scripts.reference.pid_v1pt5_reference_environment import reference_packages

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'crates/media/mlx-gen/mlx-gen-pid/tests/fixtures/v1pt5_flux_forward.safetensors'


class PidV1pt5ReferenceTests(unittest.TestCase):
    def test_fixture_binds_every_deterministic_input_and_exact_source(self):
        raw = FIXTURE.read_bytes()
        header_size = struct.unpack('<Q', raw[:8])[0]
        header = json.loads(raw[8:8 + header_size])
        contents = raw[8 + header_size:]
        metadata = json.loads(header.pop('__metadata__')['provenance'])
        self.assertEqual(metadata, {
            'upstream_commit': reference.UPSTREAM_COMMIT,
            'model_repository': reference.MODEL_REPOSITORY,
            'model_revision': reference.MODEL_REVISION,
            'model_file': reference.MODEL_FILE,
            'model_sha256': reference.MODEL_SHA256,
            'converted_pin': reference.CONVERTED_PIN,
            'converted_sha256': reference.CONVERTED_SHA256,
            'reference_packages': reference_packages(),
            'reference_dtype': 'cpu-float32',
        })
        self.assertEqual(set(header), set(reference.INPUTS) | {'out'})
        for name, (shape, _) in reference.INPUTS.items():
            row = header[name]
            self.assertEqual(row['dtype'], 'F32')
            self.assertEqual(row['shape'], shape)
            lo, hi = row['data_offsets']
            self.assertEqual(contents[lo:hi], reference.input_bytes(name), name)
        row = header['out']
        self.assertEqual(row['dtype'], 'F32')
        self.assertEqual(row['shape'], reference.INPUTS['x'][0])
        lo, hi = row['data_offsets']
        output = struct.unpack(f'<{math.prod(row["shape"])}f', contents[lo:hi])
        self.assertTrue(all(map(math.isfinite, output)))
        self.assertGreater(max(map(abs, output)), 1e-6)

    def test_explicit_proofs_and_manifest_use_same_converted_pin(self):
        manifest = tomllib.loads((ROOT / 'release/real-weight-models.toml').read_text(encoding='utf-8'))
        model = next(row for row in manifest['models'] if row['key'] == 'pid-flux-v1pt5')
        file, = model['expected_files']
        self.assertEqual(f'{model["repository"]}@{model["revision"]}/{file}', reference.CONVERTED_PIN)
        registry = json.loads((ROOT / 'scripts/ci/model-inference-proofs.json').read_text(encoding='utf-8'))
        cases = [row for row in registry if row.get('package') == 'mlx-gen-pid' and row.get('fqn', '').startswith('v1pt5_real_weights::v1pt5_flux_')]
        self.assertEqual(len(cases), 2)
        for row in cases:
            self.assertEqual(row['hub_snapshots'], [{'environment': 'PID_V1PT5_CKPT', 'pin': reference.CONVERTED_PIN}])
            self.assertEqual(row['required_environment'], ['PID_V1PT5_CKPT'])
            digest = hashlib.sha256((ROOT / row['source']).read_bytes()).hexdigest()
            self.assertTrue(row['input_contract']['source_identity'].endswith('@' + digest))

    def test_every_reference_package_is_hash_locked(self):
        lock = (ROOT / 'scripts/reference/pid_v1pt5_requirements-oracles.txt').read_text(encoding='utf-8')
        for package, version in reference_packages().items():
            self.assertIn(f'{package}=={version} \\\n    --hash=sha256:', lock)


if __name__ == '__main__':
    unittest.main()
