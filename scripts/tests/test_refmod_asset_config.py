"""SW-6062: the private RefMod asset config is masked before export and never printed."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / 'ci/refmod_asset_config.py'
spec = importlib.util.spec_from_file_location('refmod_asset_config', SOURCE)
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


class AssetConfig(unittest.TestCase):
    def run_main(self, argv, env):
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(out):
            code = config.main(argv)
        return code, out.getvalue()

    def test_values_are_masked_exported_and_never_printed_in_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'private_assets'
            root.mkdir()
            (root / 'selection.json').write_text('{}', encoding='utf-8')
            cfg = Path(tmp) / 'cfg.json'
            cfg.write_text(json.dumps({'asset_root': str(root)}), encoding='utf-8')
            github_env = Path(tmp) / 'env'
            code, printed = self.run_main([str(cfg)], {'GITHUB_ENV': str(github_env), 'RUNNER_NAME': 'r'})
            self.assertEqual(code, 0)
            lines = printed.splitlines()
            masks = [l for l in lines if l.startswith('::add-mask::')]
            self.assertEqual(len(masks), 2)
            self.assertFalse(any(str(root) in l for l in lines if not l.startswith('::add-mask::')))
            exported = github_env.read_text(encoding='utf-8')
            self.assertIn(f'MINIMAX_H3_REFMOD_ASSETS={root}', exported)
            self.assertIn(f"MINIMAX_H3_REFMOD_SELECTION={root / 'selection.json'}", exported)

    def test_absent_config_is_synthetic_unless_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / 'absent.json')
            self.assertEqual(self.run_main([missing], {'GITHUB_ENV': str(Path(tmp) / 'e')})[0], 0)
            code, printed = self.run_main([missing, '--require'], {'GITHUB_ENV': str(Path(tmp) / 'e')})
            self.assertEqual(code, 1)
            self.assertIn('::error::', printed)


if __name__ == '__main__':
    unittest.main()
