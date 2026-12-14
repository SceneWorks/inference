"""Self-tests and negative controls for `scripts/check_attention_op.py` (SW-6986 / DEC-6)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_attention_op.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_attention_op", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


class AttentionOpGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertEqual(guard.check(), [])

    def test_raw_mlx_scaled_dot_product_attention_in_family_crate_fails(self) -> None:
        src = """
        use mlx_rs::Array;
        fn attend(q: &Array, k: &Array, v: &Array) -> mlx_rs::error::Result<Array> {
            scaled_dot_product_attention(q, k, v, 0.125, None, None)
        }
        """
        root = self.tree({"crates/media/mlx-gen/mlx-gen-demo/src/attn.rs": src})
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[mlx-raw-sdpa]", violations[0])
        self.assertIn("mlx-gen-demo/src/attn.rs", violations[0])

    def test_raw_mlx_sdpa_mask_import_fails(self) -> None:
        src = """
        use mlx_rs::fast::ScaledDotProductAttentionMask;
        fn mask() -> ScaledDotProductAttentionMask<'static> {
            ScaledDotProductAttentionMask::Causal
        }
        """
        root = self.tree({"crates/llm/mlx-llm/src/models/demo.rs": src})
        violations = guard.check(root)
        self.assertTrue(violations, "ScaledDotProductAttentionMask must fail")
        self.assertTrue(all("[mlx-raw-sdpa]" in v for v in violations), violations)

    def test_raw_candle_sdpa_flash_sol_sage_and_decode_attention_fail(self) -> None:
        cases = [
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "fn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = candle_nn::ops::sdpa(q, k, v, 1.0, false, None, None); }\n",
                "ops::sdpa(",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "fn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = ops::sdpa(q, k, v, 1.0, false, None, None); }\n",
                "ops::sdpa(",
            ),
            (
                "crates/llm/candle-llm/src/models/demo.rs",
                "fn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = candle_flash_attn::flash_attn(q, k, v, 0.1, true); }\n",
                "candle_flash_attn::flash_attn",
            ),
            (
                "crates/llm/candle-llm/src/models/demo.rs",
                "fn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = candle_quant_kernels::decode_attention(q, k, v, s, spec); }\n",
                "decode_attention",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "fn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = sol_attention::sol_attention(q, k, v, 0.1, &cfg); }\n",
                "sol_attention::sol_attention",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "fn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = sage_attention::sage_attention(q, k, v, 0.1, &cfg); }\n",
                "sage_attention::sage_attention",
            ),
        ]
        for rel, src, expected in cases:
            with self.subTest(rel=rel, expected=expected):
                violations = guard.check(self.tree({rel: src}))
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[candle-raw-sdpa]", violations[0])
                self.assertIn(expected, violations[0])

    def test_use_imported_candle_raw_sdpa_bypasses_fail(self) -> None:
        cases = [
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_nn::ops::sdpa;\nfn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = sdpa(q, k, v, None, false, 1.0, 1.0); }\n",
                "use candle_nn::ops::sdpa",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_nn::ops::{softmax, sdpa};\nfn f(q: &Tensor, k: &Tensor, v: &Tensor) { let _ = sdpa(q, k, v, None, false, 1.0, 1.0); }\n",
                "use candle_nn::ops::sdpa",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_nn::{ops::{sdpa, softmax}};\nfn f() {}\n",
                "use candle_nn::ops::sdpa",
            ),
            (
                "crates/llm/candle-llm/src/models/demo.rs",
                "use candle_flash_attn::{flash_attn, flash_attn_varlen};\nfn f() {}\n",
                "candle_flash_attn::flash_attn",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_quant_kernels::sol_attention::sol_attention;\nfn f() {}\n",
                "sol_attention::sol_attention",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_quant_kernels::sol_attention::{SolConfig, sol_attention};\nfn f() {}\n",
                "sol_attention::sol_attention",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_quant_kernels::sage_attention::sage_attention;\nfn f() {}\n",
                "sage_attention::sage_attention",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/attn.rs",
                "use candle_quant_kernels::sage_attention::{KCentering, sage_attention};\nfn f() {}\n",
                "sage_attention::sage_attention",
            ),
            (
                "crates/llm/candle-llm/src/models/demo.rs",
                "use candle_quant_kernels::decode_attention;\nfn f() {}\n",
                "decode_attention",
            ),
            (
                "crates/llm/candle-llm/src/models/demo.rs",
                "use candle_quant_kernels::{decode_attention, decode_attention_workspace_bytes};\nfn f() {}\n",
                "decode_attention",
            ),
            (
                "crates/llm/candle-llm/src/models/demo.rs",
                "use candle_quant_kernels::decode_attention::{DecodeAttnSpec, decode_attention};\nfn f() {}\n",
                "decode_attention",
            ),
        ]
        for rel, src, expected in cases:
            with self.subTest(rel=rel, src=src.splitlines()[0]):
                violations = guard.check(self.tree({rel: src}))
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[candle-raw-sdpa]", violations[0])
                self.assertIn(expected, violations[0])

    def test_manual_qkt_softmax_v_attention_in_family_crate_fails(self) -> None:
        mlx_manual = """
        fn attend(q: &Array, k: &Array, v: &Array) -> Result<Array> {
            let scores = multiply(&matmul(q, &k.transpose_axes(&[0, 1, 3, 2])?)?, &scale)?;
            let probs = softmax_axis(&scores, -1, true)?;
            Ok(matmul(&probs, v)?)
        }
        """
        candle_manual = """
        fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
            let scores = (q.matmul(&k.t()?)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            probs.matmul(v)
        }
        """
        candle_bare_softmax_manual = """
        use candle_nn::ops::softmax;
        fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
            let scores = (q.matmul(&k.t()?)? * scale)?;
            let probs = softmax(&scores, D::Minus1)?;
            probs.matmul(v)
        }
        """
        closure_manual = """
        fn forward(q: &Array, k: &Array, v: &Array) -> Result<Array> {
            let sdpa = |query: &Array| -> Result<Array> {
                let scores = k.expand_dims(2)?.matmul(&query.expand_dims(-1)?)?.squeeze_axes(&[-1])?;
                let probs = softmax_axis(&scores, -1, true)?;
                Ok(v.transpose_axes(&[0, 1, 3, 2])?.expand_dims(2)?.matmul(&probs.expand_dims(-1)?)?.squeeze_axes(&[-1])?)
            };
            sdpa(q)
        }
        """
        for rel, src in [
            ("crates/media/mlx-gen/mlx-gen-demo/src/attn.rs", mlx_manual),
            ("crates/media/candle-gen/candle-gen-demo/src/attn.rs", candle_manual),
            (
                "crates/media/candle-gen/candle-gen-demo/src/bare_softmax.rs",
                candle_bare_softmax_manual,
            ),
            ("crates/media/mlx-gen/mlx-gen-demo/src/transformer.rs", closure_manual),
        ]:
            with self.subTest(rel=rel):
                violations = guard.check(self.tree({rel: src}))
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[manual-sdpa]", violations[0])

    def test_legitimate_moe_relu_linear_and_attention_op_calls_pass(self) -> None:
        moe_router = """
        fn route(&self, x: &Tensor) -> Result<Tensor> {
            let logits = x.matmul(&self.gate_w)?;
            let probs = candle_nn::ops::softmax_last_dim(&logits.to_dtype(DType::F32)?)?;
            Ok(probs)
        }
        """
        relu_linear_attn = """
        fn linear_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
            let q = q.relu()?;
            let k = k.relu()?;
            let kv = k.t()?.matmul(v)?;
            q.matmul(&kv)
        }
        """
        attention_op_caller_with_matmul_and_softmax_callback = """
        use candle_nn::ops::softmax;
        use candle_quant_kernels::decode_attention::DecodeAttnSpec;
        use candle_quant_kernels::decode_attention_workspace_bytes;
        use candle_quant_kernels::sol_attention::SolConfig;
        fn block_forward(&self, x: &Tensor) -> Result<Tensor> {
            let q = x.matmul(&self.wq)?;
            let out = AttentionOp::attend_bhsd(
                &q,
                &self.k,
                &self.v,
                0.125,
                None,
                |s| softmax(&s.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(s.dtype()),
                plan,
            )?;
            out.matmul(&self.wo)
        }
        """
        mlx_attention_op_caller = """
        fn forward(&self, q: &Array, k: &Array, v: &Array, mask: &Array) -> Result<Array> {
            AttentionOp::attend_softcap_f32_softmax_bhsd(q, k, v, 0.0625, 50.0, mask)
        }
        """
        root = self.tree(
            {
                "crates/llm/candle-llm/src/primitives/moe.rs": moe_router,
                "crates/media/candle-gen/candle-gen-sana/src/linear_attn.rs": relu_linear_attn,
                "crates/media/candle-gen/candle-gen-demo/src/block.rs": attention_op_caller_with_matmul_and_softmax_callback,
                "crates/media/mlx-gen/mlx-gen-demo/src/gemma.rs": mlx_attention_op_caller,
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_comments_strings_tests_and_canonical_owners_are_exempt(self) -> None:
        comment_and_test = """
        // scaled_dot_product_attention(q, k, v, scale, None, None)
        // candle_nn::ops::sdpa(q, k, v, 1.0, false, None, None)
        const DOC: &str = "candle_flash_attn::flash_attn(q, k, v, s, true)";

        #[cfg(test)]
        mod tests {
            fn check_oracle(q: &Array, k: &Array, v: &Array) {
                let _ = scaled_dot_product_attention(q, k, v, 0.1, None, None);
                let scores = matmul(q, k).unwrap();
                let probs = softmax_axis(&scores, -1, true).unwrap();
                let _ = matmul(&probs, v).unwrap();
            }
        }
        """
        canonical_mlx = """
        use mlx_rs::fast::{scaled_dot_product_attention, ScaledDotProductAttentionMask};
        pub fn run(q: &Array, k: &Array, v: &Array) {
            let _ = scaled_dot_product_attention(q, k, v, 0.1, Some(ScaledDotProductAttentionMask::Causal), None);
        }
        """
        canonical_candle = """
        pub fn run(q: &Tensor, k: &Tensor, v: &Tensor) {
            let _ = candle_nn::ops::sdpa(q, k, v, 1.0, false, None, None);
            let _ = candle_flash_attn::flash_attn(q, k, v, 1.0, true);
        }
        """
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/lib.rs": comment_and_test,
                "crates/media/mlx-gen/mlx-gen-demo/tests/parity.rs": canonical_mlx,
                "crates/layers/mlx-layers/src/attention.rs": canonical_mlx,
                "crates/layers/candle-layers/src/attention.rs": canonical_candle,
            }
        )
        self.assertEqual(guard.check(root), [])

    MLX_FAMILY = "crates/media/mlx-gen/mlx-gen-demo/src/block.rs"
    CANDLE_FAMILY = "crates/media/candle-gen/candle-gen-demo/src/block.rs"
    MLX_NAG = "crates/layers/mlx-layers/src/nag.rs"
    CANDLE_NAG = "crates/layers/candle-layers/src/nag.rs"
    MLX_NAG_RECEIPT = "crates/media/mlx-gen/src/nag.rs"

    def assert_private_nag(self, rel: str, src: str, *labels: str) -> None:
        violations = guard.check(self.tree({rel: src}))
        self.assertEqual(len(violations), len(labels), violations)
        for violation, label in zip(violations, labels):
            self.assertIn(f"[private-nag] forbidden `{label}`", violation)
            self.assertTrue(violation.startswith(f"{rel}:"), violation)
            self.assertIn("crates/contracts/gen-core/src/nag.rs", violation)

    def test_private_nag_reducer_call_in_family_crate_fails(self) -> None:
        src = """
        fn guide(pos: &T, neg: &T, config: &NagConfig) -> Result<T> {
            gen_core::nag::normalized_attention_guidance(&Ops, pos, neg, &[1, 2, 3], config)
        }
        """
        for rel in (self.MLX_FAMILY, self.CANDLE_FAMILY):
            with self.subTest(rel=rel):
                self.assert_private_nag(rel, src, "normalized_attention_guidance")
        helper = "pub fn normalized_attention_guidance_bhsd(pos: &Tensor) {}\n"
        self.assert_private_nag(
            "crates/media/candle-gen/candle-gen/src/sampler.rs",
            helper,
            "normalized_attention_guidance",
        )
        strips = "fn f() { let _ = mlx_gen::nag::guided_target(&q, kv, neg, 0.1, plan, config); }\n"
        self.assert_private_nag(self.MLX_FAMILY, strips, "guided_target")

    def test_private_nag_ops_impl_fails(self) -> None:
        src = "impl gen_core::nag::NagOps for DemoOps { type Tensor = Tensor; }\n"
        self.assert_private_nag(self.CANDLE_FAMILY, src, "NagOps")

    def test_inline_two_call_split_reading_phi_fails(self) -> None:
        # The shape of Z-Image's former match arm: no banned type or function name.
        split = """
        fn guided(&self, q: &Tensor, k: &Tensor, v: &Tensor, nag: &PreparedNag) -> Result<Tensor> {
            let pos = self.attention_dispatch(&q.narrow(2, 0, end)?, &k.narrow(2, 0, end)?, v)?;
            let neg = self.attention_dispatch(&branch(q)?, &branch(k)?, &branch(v)?)?;
            BODY
            (&pos + ((&pos - &neg)? * strength as f64)?)
        }
        """
        for body, label in (
            ("let strength = nag.config.phi;", ".phi"),
            ("let strength = nag.config\n                .phi;", ".phi"),
            ("let NagConfig { phi, .. } = nag.config; let strength = phi;", "NagConfig { phi }"),
            (
                "let NagConfig { tau: limit, phi: strength, .. } = &nag.config;",
                "let NagConfig { phi: .. }",
            ),
        ):
            with self.subTest(body=body):
                violations = guard.check(
                    self.tree({self.CANDLE_FAMILY: split.replace("BODY", body)})
                )
                self.assertTrue(violations)
                self.assertTrue(all("[private-nag]" in v for v in violations), violations)
                self.assertTrue(any(f"`{label}`" in v for v in violations), violations)

    def test_family_use_of_nag_branch_ranges_fails(self) -> None:
        for name in ("NagBranch", "NagOutput"):
            with self.subTest(name=name):
                src = f"fn f(l: &NagLayout) {{ let _ = l.key_ranges({name}::Positive); }}\n"
                self.assert_private_nag(self.MLX_FAMILY, src, "NAG branch ranges")

    def test_phi_in_receipt_wrapper_and_constructor_pass(self) -> None:
        receipt = """
        pub fn attend(inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> Result<Array> {
            let guided = AttentionOp::attend(inputs, policy)?;
            crate::image_execution::scalar("nag.attention.phi", nag.config.phi);
            Ok(guided)
        }
        """
        constructor = """
        fn probe_config(strength: f32) -> NagConfig {
            NagConfig { negative_prompt: String::new(), phi: strength, ..Default::default() }
        }
        """
        files = {self.MLX_NAG_RECEIPT: receipt, self.CANDLE_FAMILY: constructor}
        self.assertEqual(guard.check(self.tree(files)), [])
        reducer = receipt + "impl NagOps for MlxLatentOps {}\n"
        self.assert_private_nag(self.MLX_NAG_RECEIPT, reducer, "NagOps")

    def test_private_nag_layout_struct_fails(self) -> None:
        for item in (
            "pub(crate) struct NagLayout<'a> { real: i32 }",
            "struct NagTokenLayout { image_start: usize }",
            "enum NagRowLayout { Joint }",
        ):
            with self.subTest(item=item):
                self.assert_private_nag(self.CANDLE_FAMILY, item, "private NAG layout type")

    def test_nag_reducer_in_attention_rs_fails(self) -> None:
        src = "fn f() { let _ = normalized_attention_guidance(&ops, &p, &n, &shape, config); }\n"
        for rel in (guard.MLX_OWNER, guard.CANDLE_OWNER):
            with self.subTest(rel=rel):
                self.assert_private_nag(rel, src, "normalized_attention_guidance")

    def test_raw_sdpa_in_nag_owner_fails(self) -> None:
        for rel, call, label in (
            (self.MLX_NAG, "scaled_dot_product_attention(q, k, v, s, None, None)", "mlx-raw-sdpa"),
            (
                self.CANDLE_NAG,
                "candle_nn::ops::sdpa(q, k, v, None, false, 1.0, 1.0)",
                "candle-raw-sdpa",
            ),
        ):
            with self.subTest(rel=rel):
                violations = guard.check(self.tree({rel: f"fn f() {{ let _ = {call}; }}\n"}))
                self.assertEqual(len(violations), 1, violations)
                self.assertIn(f"[{label}]", violations[0])

    def test_nag_owner_may_call_the_reducer(self) -> None:
        src = """
        use gen_core::nag::{normalized_attention_guidance, NagBranch, NagOps, NagOutput};
        impl NagOps for TensorNagOps {}
        fn combine(nag: AttnNag<'_>) -> Result<Tensor> {
            let keys = nag.layout.key_ranges(NagBranch::Negative);
            normalized_attention_guidance(&TensorNagOps, &p, &n, &shape, nag.config)
        }
        """
        root = self.tree({self.MLX_NAG: src, self.CANDLE_NAG: src})
        self.assertEqual(guard.check(root), [])

    def test_declaring_shared_layout_passes(self) -> None:
        src = """
        use gen_core::nag::{AttnNag, NagLayout, NagSpan, NagTextShift};
        struct PreparedNag { config: NagConfig, layout: NagLayout }
        fn bind(config: &NagConfig, text: usize, image: usize) -> Result<PreparedNag> {
            let shift = NagTextShift::later_origin(text, text);
            let spans = [NagSpan::positive(text), NagSpan::target(image), NagSpan::negative(text)];
            Ok(PreparedNag { config: config.clone(), layout: NagLayout::joint(spans)? })
        }
        fn attend(nag: &PreparedNag, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
            let nag = AttnNag { layout: &nag.layout, config: &nag.config };
            attend_nag("demo", AttnInputs::new(q, k, v).with_nag(nag), AttnPolicy::dense())
        }
        """
        root = self.tree({self.CANDLE_FAMILY: src, self.MLX_FAMILY: src})
        self.assertEqual(guard.check(root), [])

    def test_private_pag_split_is_not_nag(self) -> None:
        src = """
        struct PagTokenLayout { image_start: usize }
        fn pag(q: &Array, k: &Array, v: &Array, split: PagTokenLayout) -> Result<Array> {
            let caption = sdpa_budgeted_bhsd(&q.narrow(split.image_start), k, v, 0.1, None, plan)?;
            Ok(concatenate_axis(&[&caption, &v.narrow(split.image_start)], 2)?)
        }
        """
        self.assertEqual(guard.check(self.tree({self.MLX_FAMILY: src})), [])

    def test_nag_names_in_comments_strings_and_cfg_test_pass(self) -> None:
        src = """
        // normalized_attention_guidance(&ops, pos, neg) used config.phi here.
        const KEY: &str = "NagOps guided_target NagBranch nag.config.phi";

        #[cfg(test)]
        mod tests {
            use gen_core::nag::{NagBranch, NagOutput};
            struct NagTokenLayout;
            fn oracle(config: &NagConfig) -> f32 { config.phi }
        }
        """
        root = self.tree(
            {self.MLX_FAMILY: src, self.CANDLE_FAMILY.replace("/src/", "/tests/"): "struct NagLayout;"}
        )
        self.assertEqual(guard.check(root), [])


if __name__ == "__main__":
    unittest.main()
