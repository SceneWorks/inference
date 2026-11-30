"""Self-tests and negative controls for `scripts/check_latent_codecs.py` (SW-7000 / DEC-6)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_latent_codecs.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_latent_codecs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


class LatentCodecGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertTrue((guard.ROOT / "crates/contracts/gen-core/src/feature.rs").is_file())
        self.assertEqual(guard.check(), [])

    def test_deleted_duplicate_files_and_legacy_symbols_fail(self) -> None:
        root_bounded = self.tree(
            {
                "crates/media/candle-gen/candle-gen/src/bounded_decode.rs": "pub struct KlDecoderShape;\n"
            }
        )
        v = guard.check(root_bounded)
        self.assertTrue(any("[deleted-duplicate-codec]" in msg for msg in v), v)

        root_wan = self.tree(
            {"crates/media/mlx-gen/mlx-gen-wan/src/vae_common.rs": "// stale shim\n"}
        )
        v_wan = guard.check(root_wan)
        self.assertTrue(any("[deleted-duplicate-codec]" in msg for msg in v_wan), v_wan)

        root_z = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-z-image/src/vae/mid_block.rs": (
                    "pub struct UNetMidBlock;\n"
                )
            }
        )
        v_z = guard.check(root_z)
        self.assertTrue(any("[deleted-duplicate-codec]" in msg for msg in v_z), v_z)

        root_blocks = self.tree(
            {
                "crates/media/candle-gen/candle-gen/src/codecs/wan_causal3d/blocks.rs": (
                    "fn row_chunked_conv2d() {}\n"
                )
            }
        )
        v_blocks = guard.check(root_blocks)
        self.assertTrue(any("[deleted-duplicate-codec]" in msg for msg in v_blocks), v_blocks)

    def test_duplicate_codec_impl_and_conv3d_fail_outside_canonical_owners(self) -> None:
        root_impl = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/vae.rs": (
                    "struct DemoVae;\nimpl LatentCodec for DemoVae {}\n"
                )
            }
        )
        v_impl = guard.check(root_impl)
        self.assertEqual(len(v_impl), 1, v_impl)
        self.assertIn("[duplicate-codec-impl]", v_impl[0])

        root_c3 = self.tree(
            {
                "crates/media/candle-gen/candle-gen-demo/src/conv3d.rs": (
                    "pub struct DemoConv3d;\n"
                )
            }
        )
        v_c3 = guard.check(root_c3)
        self.assertEqual(len(v_c3), 1, v_c3)
        self.assertIn("[duplicate-conv3d]", v_c3[0])

    def test_migrated_delegate_dropping_shared_owner_fails(self) -> None:
        root = self.tree(
            {
                "crates/media/candle-gen/candle-gen-sd3/src/vae.rs": (
                    "pub struct AutoEncoderKL;\nimpl LatentCodec for AutoEncoderKL {}\n"
                )
            }
        )
        v = guard.check(root)
        self.assertEqual(len(v), 1, v)
        self.assertIn("[duplicate-codec-impl]", v[0])

    def test_codec_declaration_missing_tiling_law_fails(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/model.rs": """
                fn route() -> LatentCodecDeclaration {
                    LatentCodecDeclaration {
                        codec_id: Some("demo_vae"),
                        tiling_law: None,
                        ..Default::default()
                    }
                }
                """
            }
        )
        v = guard.check(root)
        self.assertEqual(len(v), 1, v)
        self.assertIn("[missing-tiling-law]", v[0])

    def test_codec_declaration_with_tiling_law_in_production_and_missing_in_cfg_test_passes(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/model.rs": """
                fn route() -> LatentCodecDeclaration {
                    LatentCodecDeclaration {
                        codec_id: Some("demo_vae"),
                        ..Default::default()
                    }
                    .with_tiling_law(&KL2D_16CH_TILING_LAW)
                }

                #[cfg(test)]
                mod tests {
                    fn negative_fixture() -> LatentCodecDeclaration {
                        LatentCodecDeclaration {
                            codec_id: Some("demo_vae"),
                            ..Default::default()
                        }
                    }
                }
                """
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_non_equivalent_r2_admission_guard_fails_if_weakened(self) -> None:
        root = self.tree(
            {
                "crates/contracts/gen-core/src/feature.rs": """
                impl FeatureSpec for BoundedDecodeFeature {
                    fn class(&self) -> FeatureClass { FeatureClass::QualityAffecting }
                }
                """,
                "crates/contracts/gen-core/src/memory_strategy/pricing.rs": """
                pub fn validate_equivalent_admission_candidate() {}
                pub fn select_equivalent_only_admission() {}
                pub fn qualify_r2_tile_candidate() {}
                pub fn select_equivalent_r2_admission() {}
                """,
            }
        )
        v = guard.check(root)
        self.assertGreaterEqual(len(v), 5, v)
        self.assertTrue(all("[non-equivalent-r2-admission]" in msg for msg in v), v)


if __name__ == "__main__":
    unittest.main()
