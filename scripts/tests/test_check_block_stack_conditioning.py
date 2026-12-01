"""Self-tests and negative controls for `scripts/check_block_stack_conditioning.py`
(SW-7010 / ENG-12 / COMP-3 / COMP-5 / MEM-4 / DEC-6 / TOOL-4)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_block_stack_conditioning.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_block_stack_conditioning", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


VALID_FEATURE_RS = """
pub struct BoundedAttentionFeature;
impl FeatureSpec for BoundedAttentionFeature {
    fn class(&self) -> FeatureClass {
        FeatureClass::Equivalent
    }
}
pub struct BlockResidencyFeature;
impl FeatureSpec for BlockResidencyFeature {
    fn class(&self) -> FeatureClass {
        FeatureClass::Equivalent
    }
}
"""

VALID_PRICING_RS = """
pub fn qualify_r3_attention_candidate() {
    let _ = (
        FeatureClass::Equivalent,
        changes_quantization_tier,
        alters_recipe_trajectory,
        MemoryStrategySupport::Implemented,
    );
}
pub fn select_equivalent_r3_admission() {
    let _ = (
        MemoryStrategy::BoundedAttention,
        MemoryStrategySupport::Implemented,
        qualify_r3_attention_candidate(),
    );
}
pub fn qualify_r4_block_window_candidate() {
    let _ = (
        FeatureClass::Equivalent,
        changes_quantization_tier,
        alters_recipe_trajectory,
        layout.is_streamable(),
        MemoryStrategySupport::Implemented,
    );
}
pub fn select_equivalent_r4_admission() {
    let _ = (
        layout.is_streamable(),
        MemoryStrategy::BoundedTransformerResidency,
        MemoryStrategySupport::Implemented,
        qualify_r4_block_window_candidate(),
    );
}
"""


class BlockStackConditioningGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertEqual(list((guard.ROOT / "crates/media").rglob("block_stream.rs")), [])
        self.assertTrue((guard.ROOT / "crates/contracts/gen-core/src/block_stack.rs").is_file())
        self.assertTrue((guard.ROOT / "crates/layers/mlx-layers/src/block_stack.rs").is_file())
        self.assertTrue((guard.ROOT / "crates/layers/candle-layers/src/block_stack.rs").is_file())
        self.assertEqual(guard.check(), [])

    def test_reintroducing_family_block_stream_file_or_mod_fails(self) -> None:
        root_file = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/block_stream.rs": "pub struct DemoStream;\n",
                "crates/media/mlx-gen/mlx-gen-demo/src/lib.rs": "mod block_stream;\n",
            }
        )
        violations = guard.check(root_file)
        self.assertEqual(len(violations), 2, violations)
        self.assertTrue(
            all("[no-family-block-stream-file]" in msg for msg in violations),
            violations,
        )

    def test_duplicate_block_stack_or_conditioning_owner_fails(self) -> None:
        cases = (
            ("crates/media/mlx-gen/mlx-gen-demo/src/stack.rs", "pub struct BlockStack;\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/stack.rs", "pub struct MlxBlockStack;\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/stack.rs", "pub struct CandleBlockStack;\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/cond.rs", "pub struct RefBundle<G, F>(G, F);\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/cond.rs", "pub struct ControlNetResidualInjector;\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/cond.rs", "pub struct VaceHintInjector;\n"),
            ("crates/media/mlx-gen/mlx-gen-demo/src/cond.rs", "pub struct DecoupledExtraKvInjector;\n"),
            ("crates/media/candle-gen/candle-gen-demo/src/cond.rs", "pub struct ReferenceTokenConcatenator;\n"),
        )
        for rel, body in cases:
            root = self.tree({rel: body})
            violations = guard.check(root)
            self.assertEqual(len(violations), 1, (rel, body, violations))
            self.assertIn("[single-owner-block-stack-and-conditioning]", violations[0])

    def test_canonical_owners_and_allowed_seams_pass(self) -> None:
        root = self.tree(
            {
                "crates/contracts/gen-core/src/block_stack.rs": (
                    "pub struct BlockStack;\nfn run() { run_windowed(1); }\n"
                ),
                "crates/layers/mlx-layers/src/block_stack.rs": "pub struct MlxBlockStack;\n",
                "crates/layers/candle-layers/src/block_stack.rs": "pub struct CandleBlockStack;\n",
                "crates/contracts/gen-core/src/conditioning_module.rs": "pub struct RefBundle<G, F>(G, F);\n",
                "crates/media/mlx-gen/src/conditioning.rs": (
                    "pub struct ControlNetResidualInjector;\n"
                    "pub struct VaceHintInjector;\n"
                    "pub struct DecoupledExtraKvInjector;\n"
                    "pub struct ReferenceTokenConcatenator;\n"
                ),
                "crates/media/candle-gen/candle-gen/src/conditioning.rs": (
                    "pub struct ControlNetResidualInjector;\n"
                    "pub struct VaceHintInjector;\n"
                    "pub struct DecoupledExtraKvInjector;\n"
                    "pub struct ReferenceTokenConcatenator;\n"
                ),
                # Documented non-DiT / auxiliary allowlist seams pass.
                "crates/media/mlx-gen/src/towers/t5.rs": "fn f() { crate::block_residency::run_windowed(1); }\n",
                "crates/media/mlx-gen/mlx-gen-sensenova/src/qwen3.rs": "fn f() { mlx_gen::block_residency::run_windowed(1); }\n",
                "crates/media/mlx-gen/mlx-gen-z-image/src/control_transformer.rs": "fn f() { mlx_gen::block_residency::run_windowed(1); }\n",
                "crates/media/candle-gen/candle-gen-z-image/src/control.rs": "fn f() { candle_gen::block_window::run_windowed(1); }\n",
                # Comments and #[cfg(test)] calls in family crates pass.
                "crates/media/mlx-gen/mlx-gen-demo/src/residency.rs": """
                // Formerly called run_windowed( directly; now owned by BlockStack.
                pub struct DemoResidency;
                #[cfg(test)]
                mod tests {
                    fn t() { let _ = run_windowed(1); }
                }
                """,
                "crates/contracts/gen-core/src/feature.rs": VALID_FEATURE_RS,
                "crates/contracts/gen-core/src/memory_strategy/pricing.rs": VALID_PRICING_RS,
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_raw_family_run_windowed_loop_fails(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/transformer.rs": (
                    "pub fn forward() { mlx_gen::block_residency::run_windowed(1); }\n"
                )
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[no-raw-family-block-window-loop]", violations[0])

    def test_weakened_r3_r4_equivalent_admission_fails(self) -> None:
        # 1. BoundedAttentionFeature returning Recipe instead of Equivalent fails.
        root_r3_class = self.tree(
            {
                "crates/contracts/gen-core/src/feature.rs": VALID_FEATURE_RS.replace(
                    "FeatureClass::Equivalent", "FeatureClass::Recipe", 1
                ),
                "crates/contracts/gen-core/src/memory_strategy/pricing.rs": VALID_PRICING_RS,
            }
        )
        v_r3 = guard.check(root_r3_class)
        self.assertEqual(len(v_r3), 1, v_r3)
        self.assertIn("[equivalent-r3-r4-admission]", v_r3[0])

        # 2. BlockResidencyFeature returning Recipe instead of Equivalent fails.
        root_r4_class = self.tree(
            {
                "crates/contracts/gen-core/src/feature.rs": VALID_FEATURE_RS.replace(
                    "impl FeatureSpec for BlockResidencyFeature {\n    fn class(&self) -> FeatureClass {\n        FeatureClass::Equivalent",
                    "impl FeatureSpec for BlockResidencyFeature {\n    fn class(&self) -> FeatureClass {\n        FeatureClass::Recipe",
                ),
                "crates/contracts/gen-core/src/memory_strategy/pricing.rs": VALID_PRICING_RS,
            }
        )
        v_r4 = guard.check(root_r4_class)
        self.assertEqual(len(v_r4), 1, v_r4)
        self.assertIn("[equivalent-r3-r4-admission]", v_r4[0])

        # 3. Weakening select_equivalent_r3_admission / select_equivalent_r4_admission fails.
        root_pricing = self.tree(
            {
                "crates/contracts/gen-core/src/feature.rs": VALID_FEATURE_RS,
                "crates/contracts/gen-core/src/memory_strategy/pricing.rs": VALID_PRICING_RS.replace(
                    "        qualify_r4_block_window_candidate(),",
                    "        Ok::<(), ()>(()),",
                ),
            }
        )
        v_p = guard.check(root_pricing)
        self.assertEqual(len(v_p), 1, v_p)
        self.assertIn("[equivalent-r3-r4-admission]", v_p[0])

        root_pricing_r3 = self.tree(
            {
                "crates/contracts/gen-core/src/feature.rs": VALID_FEATURE_RS,
                "crates/contracts/gen-core/src/memory_strategy/pricing.rs": VALID_PRICING_RS.replace(
                    "        qualify_r3_attention_candidate(),",
                    "        Ok::<(), ()>(()),",
                ),
            }
        )
        v_p3 = guard.check(root_pricing_r3)
        self.assertEqual(len(v_p3), 1, v_p3)
        self.assertIn("[equivalent-r3-r4-admission]", v_p3[0])


if __name__ == "__main__":
    unittest.main()
