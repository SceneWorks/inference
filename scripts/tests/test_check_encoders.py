"""Self-tests and negative controls for `scripts/check_encoders.py` (SW-7005 / ENG-11 / DEC-6)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_encoders.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_encoders", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


class EncoderGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertTrue((guard.ROOT / "crates/contracts/core-llm/src/tap.rs").is_file())
        self.assertTrue((guard.ROOT / "crates/llm/mlx-llm/src/models/llama.rs").is_file())
        self.assertTrue((guard.ROOT / "crates/llm/candle-llm/src/models/llama.rs").is_file())
        self.assertFalse((guard.ROOT / "crates/media/mlx-gen/src/text_decoder.rs").exists())
        self.assertEqual(guard.check(), [])

    def test_deleted_duplicate_files_and_legacy_symbols_fail(self) -> None:
        root_td = self.tree(
            {
                "crates/media/mlx-gen/src/text_decoder.rs": (
                    "pub struct Qwen3TextDecoderLayer;\npub struct Qwen3TextAttention;\n"
                )
            }
        )
        v_td = guard.check(root_td)
        self.assertTrue(any("[deleted-duplicate-encoder]" in msg for msg in v_td), v_td)
        self.assertGreaterEqual(len(v_td), 3, v_td)

        root_qwen3vl = self.tree(
            {"crates/media/mlx-gen/src/qwen3_vl/mod.rs": "pub struct Stub;\n"}
        )
        v_q3vl = guard.check(root_qwen3vl)
        self.assertTrue(any("[deleted-duplicate-encoder]" in msg for msg in v_q3vl), v_q3vl)

        root_family_layer = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/text_encoder/layer.rs": (
                    "pub struct DemoLayer;\n"
                )
            }
        )
        v_fl = guard.check(root_family_layer)
        self.assertTrue(any("[deleted-duplicate-encoder]" in msg for msg in v_fl), v_fl)

        root_family_vis = self.tree(
            {
                "crates/media/candle-gen/candle-gen-demo/src/text_encoder/vision/transformer.rs": (
                    "pub struct DemoVis;\n"
                )
            }
        )
        v_fv = guard.check(root_family_vis)
        self.assertTrue(any("[deleted-duplicate-encoder]" in msg for msg in v_fv), v_fv)

        root_streamed = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-iris/src/text_encoder.rs": (
                    "use mlx_llm::{CausalLm, DecoderLayer};\nstruct StreamedLayer;\n"
                )
            }
        )
        v_sl = guard.check(root_streamed)
        self.assertTrue(any("[deleted-duplicate-encoder]" in msg for msg in v_sl), v_sl)

        root_mod = self.tree({"crates/media/mlx-gen/src/lib.rs": "pub mod text_decoder;\n"})
        v_mod = guard.check(root_mod)
        self.assertTrue(any("[deleted-duplicate-encoder]" in msg for msg in v_mod), v_mod)

    def test_duplicate_encoder_block_outside_canonical_owners_fails(self) -> None:
        for rel, body in (
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/text.rs",
                "pub struct T5Block;\n",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/clip.rs",
                "struct ClipTextLayer;\n",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/qwen.rs",
                "pub struct Qwen3DecoderLayer;\n",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/vis.rs",
                "struct VisionBlock;\n",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/gemma.rs",
                "pub struct GemmaLayer;\n",
            ),
        ):
            root = self.tree({rel: body})
            v = guard.check(root)
            self.assertEqual(len(v), 1, (rel, v))
            self.assertIn("[duplicate-encoder-block]", v[0])

    def test_migrated_delegate_dropping_owner_or_adding_block_fails(self) -> None:
        root_drop = self.tree(
            {
                "crates/media/candle-gen/candle-gen-z-image/src/text_encoder.rs": (
                    "pub struct ZImageTextEncoder;\n"
                )
            }
        )
        v_drop = guard.check(root_drop)
        self.assertEqual(len(v_drop), 1, v_drop)
        self.assertIn("[duplicate-encoder-block]", v_drop[0])

        root_local_blk = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-wan/src/text_encoder.rs": (
                    "use mlx_gen::towers::t5::T5TextEncoder;\n"
                    "pub struct Umt5Encoder;\n"
                    "struct LocalAttention;\n"
                )
            }
        )
        v_blk = guard.check(root_local_blk)
        self.assertEqual(len(v_blk), 1, v_blk)
        self.assertIn("[duplicate-encoder-block]", v_blk[0])

    def test_legitimate_thin_wrappers_and_essential_exceptions_pass(self) -> None:
        root = self.tree(
            {
                # Canonical owners are allowed to define encoder blocks.
                "crates/media/mlx-gen/src/towers/t5.rs": "pub struct T5Block;\npub struct T5TextEncoder;\n",
                "crates/media/candle-gen/candle-gen/src/towers/clip_text.rs": "pub struct ClipLayer;\npub struct ClipTextTower;\n",
                # Thin migrated delegates pass.
                "crates/media/mlx-gen/mlx-gen-z-image/src/text_encoder/encoder.rs": (
                    "use mlx_llm::CausalLm;\npub struct TextEncoder(CausalLm);\n"
                ),
                "crates/media/candle-gen/candle-gen-wan/src/text_encoder.rs": (
                    "use candle_gen::towers::t5::T5Encoder;\npub struct Umt5Encoder(T5Encoder);\n"
                ),
                # Documented essential exceptions pass.
                "crates/media/mlx-gen/mlx-gen-sensenova/src/qwen3.rs": (
                    "pub struct Layer;\npub struct GenLayer;\npub struct Mlp;\n"
                ),
                "crates/media/mlx-gen/mlx-gen-flux2/src/vision/block.rs": "pub struct PixtralBlock;\n",
                "crates/media/candle-gen/candle-gen-pulid/src/eva_clip/block.rs": "pub struct Block;\n",
                "crates/media/mlx-gen/mlx-gen-depth/src/backbone.rs": "pub struct Dinov2Layer;\n",
                "crates/media/candle-gen/candle-gen-body/src/vitpose.rs": "pub struct Layer;\n",
                "crates/media/mlx-gen/mlx-gen-sam3/src/vision.rs": "pub struct ViTLayer;\n",
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_production_candle_transformers_t5_clip_imports_fail_and_cfg_test_passes(self) -> None:
        for snippet in (
            "use candle_transformers::models::t5::T5EncoderModel;\n",
            "use candle_transformers::models::clip::text_model::ClipTextTransformer;\n",
            "use candle_transformers::models::stable_diffusion::clip::ClipTextTransformer;\n",
            "use candle_transformers::models::{flux, t5};\n",
            "use candle_transformers::models::stable_diffusion::{vae, clip};\n",
        ):
            root = self.tree({"crates/media/candle-gen/candle-gen-demo/src/enc.rs": snippet})
            v = guard.check(root)
            self.assertGreaterEqual(len(v), 1, (snippet, v))
            self.assertTrue(
                all("[forbidden-candle-transformers-encoder]" in msg for msg in v),
                (snippet, v),
            )

        # Comments and #[cfg(test)] parity checks against stock candle_transformers must pass.
        ok_root = self.tree(
            {
                "crates/media/candle-gen/candle-gen-demo/src/enc.rs": """
                // Formerly used candle_transformers::models::t5::T5EncoderModel
                use candle_transformers::models::flux::sampling::get_schedule;

                #[cfg(test)]
                mod tests {
                    use candle_transformers::models::t5::T5EncoderModel;
                    use candle_transformers::models::clip::text_model::ClipTextTransformer;
                    use candle_transformers::models::stable_diffusion::clip as stock;
                }
                """
            }
        )
        self.assertEqual(guard.check(ok_root), [])

    def test_weakened_tap_policy_or_encode_taps_contract_fails(self) -> None:
        root = self.tree(
            {
                "crates/contracts/core-llm/src/tap.rs": "pub struct TapPolicy;\n",
                "crates/llm/mlx-llm/src/models/llama.rs": "pub struct CausalLm;\n",
                "crates/llm/candle-llm/src/models/llama.rs": "pub fn encode_taps() {}\n",
            }
        )
        v = guard.check(root)
        joined = "\n".join(v)
        self.assertTrue(all("[missing-tap-policy-contract]" in msg for msg in v), v)
        for expected in (
            "pub enum TapLayers",
            "pub enum FinalNormPolicy",
            "pub enum TapCombine",
            "pub enum TapMaskMode",
            "pub struct ResolvedTapPlan",
            "pub struct EncoderLoadOptions",
            "pub fn resolve",
            "crates/llm/mlx-llm/src/models/llama.rs",
            "pub fn encode_taps_at",
            "pub fn encode_taps_from_embeds",
        ):
            self.assertIn(expected, joined, v)


if __name__ == "__main__":
    unittest.main()
