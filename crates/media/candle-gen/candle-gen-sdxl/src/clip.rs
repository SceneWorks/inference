//! SDXL CLIP text-encoder facade backed by the shared L2
//! [`candle_gen::towers::clip_text::ClipTextTower`] (`SW-7004`).

use candle_core::{Device, Result, Tensor};
use candle_nn::{Module, VarBuilder};

use candle_gen::quant::MLX_GROUP_SIZE;
use candle_gen::towers::clip_text::{ClipStorage, ClipTextConfig, ClipTextTower, CLIP_LN_EPS};

pub use candle_gen::towers::clip_text::{text_projection, ClipActivation as Activation};

/// The CLIP text config preserving SDXL's public field layout.
#[derive(Debug, Clone)]
pub struct Config {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub activation: Activation,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub pad_with: Option<String>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub projection_dim: usize,
}

impl Config {
    /// CLIP-L / ViT-L (`text_encoder/`).
    pub fn sdxl() -> Self {
        Self {
            vocab_size: 49408,
            embed_dim: 768,
            intermediate_size: 3072,
            max_position_embeddings: 77,
            pad_with: Some("!".to_string()),
            num_hidden_layers: 12,
            num_attention_heads: 12,
            projection_dim: 768,
            activation: Activation::QuickGelu,
        }
    }

    /// OpenCLIP bigG (`text_encoder_2/`).
    pub fn sdxl2() -> Self {
        Self {
            vocab_size: 49408,
            embed_dim: 1280,
            intermediate_size: 5120,
            max_position_embeddings: 77,
            pad_with: Some("!".to_string()),
            num_hidden_layers: 32,
            num_attention_heads: 20,
            projection_dim: 1280,
            activation: Activation::Gelu,
        }
    }

    fn to_shared(&self) -> ClipTextConfig {
        ClipTextConfig {
            vocab_size: self.vocab_size,
            embed_dim: self.embed_dim,
            activation: self.activation,
            intermediate_size: self.intermediate_size,
            max_position_embeddings: self.max_position_embeddings,
            pad_with: self.pad_with.clone(),
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            projection_dim: self.projection_dim,
            layer_norm_eps: CLIP_LN_EPS,
        }
    }
}

/// Packed-detecting CLIP text transformer backed by [`candle_gen::towers::clip_text::ClipTextTower`].
#[derive(Debug)]
pub struct ClipTextTransformer {
    tower: ClipTextTower,
}

impl ClipTextTransformer {
    /// Build at the default MLX group size (64).
    pub fn new(vs: VarBuilder, c: &Config) -> Result<Self> {
        Self::new_gs(vs, c, MLX_GROUP_SIZE)
    }

    /// Build at an explicit MLX packed `group_size`.
    pub fn new_gs(vs: VarBuilder, c: &Config, group_size: usize) -> Result<Self> {
        let tower = ClipTextTower::from_var_builder_root(
            &c.to_shared(),
            vs,
            ClipStorage::PackedLinears { group_size },
        )?;
        Ok(Self { tower })
    }

    /// CPU-stage a fused CLIP tower, fold each projection directly onto `device`, and move only the
    /// dense embeddings/norms.
    pub(crate) fn quantize_onto(
        &mut self,
        quant: candle_gen::gen_core::Quant,
        device: &Device,
    ) -> Result<()> {
        self.tower.quantize_onto(quant, device)
    }

    /// Last-hidden-state forward (post-`final_layer_norm`).
    pub fn forward_with_mask(&self, xs: &Tensor, mask_after: usize) -> Result<Tensor> {
        self.tower.forward_with_mask(xs, mask_after)
    }

    /// Returns `(final_layer_norm(last), hidden_states[until_layer])`.
    pub fn forward_until_encoder_layer(
        &self,
        xs: &Tensor,
        mask_after: usize,
        until_layer: isize,
    ) -> Result<(Tensor, Tensor)> {
        self.tower
            .forward_until_encoder_layer(xs, mask_after, until_layer)
    }

    /// Test-only: whether every projection on the transformer's Linear surface loaded packed.
    #[cfg(test)]
    pub(crate) fn all_projections_packed(&self) -> bool {
        self.tower.all_projections_packed()
    }
}

impl Module for ClipTextTransformer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.tower.forward(xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::safetensors::MmapedSafetensors;
    use candle_core::DType;
    use candle_gen::testkit::tensor_cosine;
    use candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::stable_diffusion::clip as stock;
    use std::collections::HashMap;

    const GS: usize = 64;

    fn tiny_cfg() -> Config {
        Config {
            vocab_size: 64,
            embed_dim: 64,
            intermediate_size: 128,
            max_position_embeddings: 16,
            pad_with: Some("!".to_string()),
            num_hidden_layers: 2,
            num_attention_heads: 4,
            projection_dim: 64,
            activation: Activation::QuickGelu,
        }
    }

    fn stock_cfg_l() -> stock::Config {
        stock::Config::sdxl()
    }

    fn stock_cfg_g() -> stock::Config {
        stock::Config::sdxl2()
    }

    fn pack(map: &mut HashMap<String, Tensor>, base: &str, out_f: usize, in_f: usize, bias: bool) {
        let dev = Device::Cpu;
        let codes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 5 + 3) % 16) as u8)
            .collect();
        let words: Vec<u32> = codes
            .chunks_exact(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &q)| acc | ((q as u32 & 0xF) << (4 * i)))
            })
            .collect();
        let groups = out_f * in_f / GS;
        let scales: Vec<f32> = (0..groups).map(|g| 0.03125 * (g as f32 + 1.0)).collect();
        let biases: Vec<f32> = (0..groups).map(|g| -0.25 - 0.1 * g as f32).collect();
        let gpr = in_f / GS;
        map.insert(
            format!("{base}.weight"),
            Tensor::from_vec(words, (out_f, in_f / 8), &dev).unwrap(),
        );
        map.insert(
            format!("{base}.scales"),
            Tensor::from_vec(scales, (out_f, gpr), &dev).unwrap(),
        );
        map.insert(
            format!("{base}.biases"),
            Tensor::from_vec(biases, (out_f, gpr), &dev).unwrap(),
        );
        if bias {
            map.insert(
                format!("{base}.bias"),
                Tensor::zeros((out_f,), DType::F32, &dev).unwrap(),
            );
        }
    }

    fn grid(out_f: usize, in_f: usize) -> Vec<f32> {
        let codes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 5 + 3) % 16) as u8)
            .collect();
        let groups_per_row = in_f / GS;
        let scale = |g: usize| 0.03125 * (g as f32 + 1.0);
        let bias = |g: usize| -0.25 - 0.1 * g as f32;
        (0..out_f * in_f)
            .map(|i| {
                let (row, col) = (i / in_f, i % in_f);
                let g = row * groups_per_row + col / GS;
                scale(g) * codes[i] as f32 + bias(g)
            })
            .collect()
    }

    fn dense_lin(
        map: &mut HashMap<String, Tensor>,
        base: &str,
        out_f: usize,
        in_f: usize,
        bias: bool,
    ) {
        map.insert(
            format!("{base}.weight"),
            Tensor::from_vec(grid(out_f, in_f), (out_f, in_f), &Device::Cpu).unwrap(),
        );
        if bias {
            map.insert(
                format!("{base}.bias"),
                Tensor::zeros((out_f,), DType::F32, &Device::Cpu).unwrap(),
            );
        }
    }

    fn layer_linears(map: &mut HashMap<String, Tensor>, prefix: &str, c: &Config, packed: bool) {
        let e = c.embed_dim;
        let put = |map: &mut HashMap<String, Tensor>, base: &str, o: usize, i: usize| {
            if packed {
                pack(map, base, o, i, true);
            } else {
                dense_lin(map, base, o, i, true);
            }
        };
        for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            put(map, &format!("{prefix}.self_attn.{p}"), e, e);
        }
        put(map, &format!("{prefix}.mlp.fc1"), c.intermediate_size, e);
        put(map, &format!("{prefix}.mlp.fc2"), e, c.intermediate_size);
    }

    fn norms_and_embeds(map: &mut HashMap<String, Tensor>, c: &Config) {
        let dev = Device::Cpu;
        map.insert(
            "text_model.embeddings.token_embedding.weight".into(),
            Tensor::from_vec(
                grid(c.vocab_size, c.embed_dim),
                (c.vocab_size, c.embed_dim),
                &dev,
            )
            .unwrap(),
        );
        map.insert(
            "text_model.embeddings.position_embedding.weight".into(),
            Tensor::from_vec(
                grid(c.max_position_embeddings, c.embed_dim),
                (c.max_position_embeddings, c.embed_dim),
                &dev,
            )
            .unwrap(),
        );
        let ln = |map: &mut HashMap<String, Tensor>, base: &str| {
            map.insert(
                format!("{base}.weight"),
                Tensor::ones((c.embed_dim,), DType::F32, &dev).unwrap(),
            );
            map.insert(
                format!("{base}.bias"),
                Tensor::zeros((c.embed_dim,), DType::F32, &dev).unwrap(),
            );
        };
        for l in 0..c.num_hidden_layers {
            ln(map, &format!("text_model.encoder.layers.{l}.layer_norm1"));
            ln(map, &format!("text_model.encoder.layers.{l}.layer_norm2"));
        }
        ln(map, "text_model.final_layer_norm");
    }

    fn build_checkpoint(c: &Config, packed: bool) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        norms_and_embeds(&mut map, c);
        for l in 0..c.num_hidden_layers {
            layer_linears(
                &mut map,
                &format!("text_model.encoder.layers.{l}"),
                c,
                packed,
            );
        }
        map
    }

    fn vb_from_map(
        tmp: &tempfile::TempDir,
        map: HashMap<String, Tensor>,
        tag: &str,
    ) -> (VarBuilder<'static>, std::path::PathBuf) {
        let tmp = tmp.path().join(format!("sc9527_clip_{tag}.safetensors"));
        candle_core::safetensors::save(&map, &tmp).unwrap();
        // SAFETY: we just wrote this file and nothing else touches it during the test.
        let st = unsafe { MmapedSafetensors::new(&tmp).unwrap() };
        let vb = VarBuilder::from_backend(Box::new(st), DType::F32, Device::Cpu);
        (vb, tmp)
    }

    #[test]
    fn packed_detect_fires_on_clip_layout() -> Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let bigg = Config {
            num_attention_heads: 8,
            num_hidden_layers: 3,
            activation: Activation::Gelu,
            ..tiny_cfg()
        };
        for c in [tiny_cfg(), bigg] {
            let (vb_p, tmp_p) = vb_from_map(&tmp, build_checkpoint(&c, true), "detect_packed");
            let packed = ClipTextTransformer::new_gs(vb_p, &c, GS)?;
            assert!(
                packed.all_projections_packed(),
                "every CLIP Linear must load packed on a `.scales` checkpoint"
            );

            let (vb_d, tmp_d) = vb_from_map(&tmp, build_checkpoint(&c, false), "detect_dense");
            let dense = ClipTextTransformer::new_gs(vb_d, &c, GS)?;
            assert!(
                !dense.all_projections_packed(),
                "a dense (no `.scales`) checkpoint must fall back to dense Linears"
            );
            std::fs::remove_file(&tmp_p).ok();
            std::fs::remove_file(&tmp_d).ok();
        }
        Ok(())
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn packed_vs_dense_encode_parity() -> Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let c = tiny_cfg();
        let (vb_p, tmp_p) = vb_from_map(&tmp, build_checkpoint(&c, true), "parity_packed");
        let (vb_d, tmp_d) = vb_from_map(&tmp, build_checkpoint(&c, false), "parity_dense");
        let packed = ClipTextTransformer::new_gs(vb_p, &c, GS)?;
        let dense = ClipTextTransformer::new_gs(vb_d, &c, GS)?;
        assert!(packed.all_projections_packed());
        assert!(!dense.all_projections_packed());

        let ids = Tensor::from_vec(
            (0..c.max_position_embeddings as u32).collect::<Vec<_>>(),
            (1, c.max_position_embeddings),
            &Device::Cpu,
        )?;

        let y_p = packed.forward_with_mask(&ids, usize::MAX)?;
        let y_d = dense.forward_with_mask(&ids, usize::MAX)?;
        let cos = tensor_cosine(&y_p, &y_d) as f32;
        assert!(cos > 0.99999, "packed vs dense last-hidden cosine {cos:.6}");

        let (_, penult_p) = packed.forward_until_encoder_layer(&ids, usize::MAX, -2)?;
        let (_, penult_d) = dense.forward_until_encoder_layer(&ids, usize::MAX, -2)?;
        let cos2 = tensor_cosine(&penult_p, &penult_d) as f32;
        assert!(
            cos2 > 0.99999,
            "packed vs dense penultimate cosine {cos2:.6}"
        );

        std::fs::remove_file(&tmp_p).ok();
        std::fs::remove_file(&tmp_d).ok();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED clip::tests::packed_vs_dense_encode_parity");
        Ok(())
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn packed_text_projection_matches_dense() -> Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let dim = 64usize;
        let mut mp = HashMap::new();
        pack(&mut mp, "text_projection", dim, dim, false);
        let (vb_p, tmp_p) = vb_from_map(&tmp, mp, "tp_packed");
        let mut md = HashMap::new();
        dense_lin(&mut md, "text_projection", dim, dim, false);
        let (vb_d, tmp_d) = vb_from_map(&tmp, md, "tp_dense");

        let tp_p = text_projection(&vb_p, dim, GS)?;
        let tp_d = text_projection(&vb_d, dim, GS)?;
        assert!(
            tp_p.is_quantized(),
            "packed text_projection must load packed"
        );
        assert!(!tp_d.is_quantized(), "dense text_projection falls back");

        // A random draw produced cosine 0.999972 in CI despite unchanged code. Use two
        // deterministic, nonconstant input rows so near-cancellation cannot vary by run.
        let values = (0..2 * dim)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0)
            .collect::<Vec<_>>();
        let x = Tensor::from_vec(values, (2, dim), &Device::Cpu)?;
        let packed = tp_p.forward(&x)?;
        let dense = tp_d.forward(&x)?;
        let cos = tensor_cosine(&packed, &dense) as f32;
        assert!(
            cos > 0.99999,
            "packed vs dense text_projection cosine {cos:.6}"
        );
        // Cosine alone accepts uniform gain changes. Normalize the maximum absolute
        // difference by the dense output peak rather than unstable near-zero elements.
        let peak = dense.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(peak.is_finite() && peak > 0.0);
        let relative_error = (&packed - &dense)?.abs()?.max_all()?.to_scalar::<f32>()? / peak;
        assert!(
            relative_error < 0.002,
            "packed vs dense text_projection relative max error {relative_error:.6}"
        );
        println!("packed projection cosine={cos:.8}, relative max error={relative_error:.8}");
        std::fs::remove_file(&tmp_p).ok();
        std::fs::remove_file(&tmp_d).ok();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED clip::tests::packed_text_projection_matches_dense"
        );
        Ok(())
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vendored_dense_matches_stock() -> Result<()> {
        fn assert_arm(vendored_cfg: &Config, stock_cfg: &stock::Config) -> Result<(f32, f32)> {
            let dev = Device::Cpu;
            let vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
            let vendored = ClipTextTransformer::new(vb.clone(), vendored_cfg)?;
            let stock_model = stock::ClipTextTransformer::new(vb, stock_cfg)?;

            let ids = Tensor::from_vec((0..77u32).collect::<Vec<_>>(), (1, 77), &dev)?;

            let y_v = vendored.forward(&ids)?;
            let y_s = stock_model.forward(&ids)?;
            assert_eq!(y_v.dims(), y_s.dims());
            let diff_last = (y_v - y_s)?.abs()?.max_all()?.to_scalar::<f32>()?;

            let (_, penult_v) = vendored.forward_until_encoder_layer(&ids, usize::MAX, -2)?;
            let (_, penult_s) = stock_model.forward_until_encoder_layer(&ids, usize::MAX, -2)?;
            assert_eq!(penult_v.dims(), penult_s.dims());
            let diff_penult = (penult_v - penult_s)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;

            Ok((diff_last, diff_penult))
        }

        let (l_last, l_penult) = assert_arm(&Config::sdxl(), &stock_cfg_l())?;
        assert!(
            l_last < 1e-4,
            "vendored CLIP-L last-hidden diverged from stock by {l_last}"
        );
        assert!(
            l_penult < 1e-4,
            "vendored CLIP-L penultimate diverged from stock by {l_penult}"
        );

        let (g_last, g_penult) = assert_arm(&Config::sdxl2(), &stock_cfg_g())?;
        assert!(
            g_last < 1e-4,
            "vendored bigG last-hidden diverged from stock by {g_last}"
        );
        assert!(
            g_penult < 1e-4,
            "vendored bigG penultimate diverged from stock by {g_penult}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED clip::tests::vendored_dense_matches_stock");
        Ok(())
    }
}
