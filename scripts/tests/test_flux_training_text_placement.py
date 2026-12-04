"""Source-only native input placement regressions; no tensor/device/model work."""
from pathlib import Path
import re
import unittest

from scripts.check_model_inference_policy import matching_brace, rust_mask


def raw_training_branch(source):
    mask = rust_mask(source)
    start = mask.index('fn project_text_tokens(')
    gate = mask.index('else if mode == OpMode::Composable', start)
    opening = mask.index('{', gate)
    return source[opening:matching_brace(mask, opening)]


def has_native_placement(source):
    try:
        branch = rust_mask(raw_training_branch(source))
    except ValueError:
        return False
    normalized = re.sub(r'\s+', '', branch)
    return ('letx=to(x,txt_in.dtype())?.to_device(device)?;' in normalized
            and normalized.index('to_device(device)') < normalized.index('txt_in.forward(&x)')
            and all(x not in normalized for x in ('cache_enabled', 'projection_enabled', 'Workflow::')))


class FluxTrainingTextPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[2]
        cls.source = (cls.root / 'crates/media/candle-gen/candle-gen-flux3/src/dit.rs').read_text(encoding='utf-8')
        cls.shared_dit = (cls.root / 'crates/media/gen-model-flux3/src/dit.rs').read_text(encoding='utf-8')

    def test_raw_training_placement_is_before_unpacked_projection_for_both_workflows(self):
        self.assertTrue(has_native_placement(self.source))
        prepared = self.source.index('if mode == OpMode::Composable && state.training_text_prepared {')
        raw = self.source.index('else if mode == OpMode::Composable {', prepared)
        inference = self.source.index('} else {\n            txt_in.forward(x)', raw)
        self.assertLess(prepared, raw)
        self.assertLess(raw, inference)
        self.assertIn('x.to_device(device)?', self.source[prepared:raw])
        self.assertIn('b.project_text_tokens(&self.state, &self.txt_in, &x, &self.device)?', self.shared_dit)
        self.assertIn('with_op_mode(OpMode::Composable', self.shared_dit)
        runner = (self.root / 'crates/media/candle-gen/candle-gen-flux3/src/training/runner.rs').read_text(encoding='utf-8')
        self.assertIn('CaptionChoice::Original => &example.text', runner)
        self.assertIn('CaptionChoice::EmptyAtWindow', runner)
        self.assertIn('text,\n                    text_ids:', runner)
        # The raw training arm has no Captioned/PairedEdit or projection-pack
        # gate: both modes, original/empty text and E3 on/off reach placement.
        self.assertNotIn('Workflow::', raw_training_branch(self.source))

    def test_old_missing_transfer_wrong_device_dtype_and_dead_branch_are_rejected(self):
        for changed in (
            self.source.replace('to(x, txt_in.dtype())?.to_device(device)?', 'to(x, txt_in.dtype())?'),
            self.source.replace('to(x, txt_in.dtype())?.to_device(device)?', 'to(x, txt_in.dtype())?.to_device(&Device::Cpu)?'),
            self.source.replace('to(x, txt_in.dtype())?.to_device(device)?', 'x.to_device(device)?'),
            self.source.replace('else if mode == OpMode::Composable', 'else if false'),
        ):
            with self.subTest(mutation=changed != self.source):
                self.assertNotEqual(changed, self.source)
                self.assertFalse(has_native_placement(changed))


if __name__ == '__main__':
    unittest.main()
