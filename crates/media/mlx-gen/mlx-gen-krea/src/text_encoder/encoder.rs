//! The Krea Qwen3-VL-4B text encoder forward: token embedding → causal Qwen3 decoder layers via
//! [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`], capturing the hidden states at `select_hidden`
//! and **stacking** them on axis 2 → `[B, L, num_select, hidden]`, then dropping the leading
//! template-prefix tokens. This is the exact `context` the DiT's `TextFusionTransformer` consumes
//! (sc-7568) — the aggregation happens there, not here.
//!
//! HF `hidden_states` indexing: `hidden_states[i]` is the state after running `i` decoder layers
//! (`hidden_states[0]` = the raw embedding). So the reference's `select_hidden = [2,5,…,35]`
//! capture the OUTPUT of 0-indexed layers `[1,4,…,34]`. The final `language_model.norm` is never
//! applied (`FinalNormPolicy::None`), and only `max+1` layers are loaded and run.

use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};

use mlx_gen::nn::build_mask;
use mlx_gen::weights::{join, Weights};
use mlx_gen::{Error, Result};
use mlx_llm::config::Architecture;
use mlx_llm::core_llm::ComputePrecision;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::QuantSpec;
use mlx_llm::{
    CausalLm, DeepStackFeatures, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine,
    TapMaskMode, TapPolicy, TapPositions,
};

use super::KreaTeConfig;

/// Qwen3-VL spatial merge factor (`spatial_merge_size`); a `merge×merge` block of ViT patches
/// collapses to one LM image token. Fixed at 2 across the family.
const SPATIAL_MERGE: i32 = 2;

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("krea te: {other}")),
    }
}

pub struct KreaTextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
    /// Image-grounded (edit) encoding params (epic 10871 P2): the `<|image_pad|>` id whose
    /// positions the vision features replace, and the interleaved-MRoPE section widths.
    image_token_id: i32,
    mrope_section: [usize; 3],
}

impl KreaTextEncoder {
    /// Load from the `text_encoder` weights under `prefix` (`"language_model"`):
    /// `{prefix}.embed_tokens.weight`, `{prefix}.layers.{i}.…`. The final `{prefix}.norm.weight`
    /// is intentionally not loaded.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &KreaTeConfig) -> Result<Self> {
        let out_layers: Vec<usize> = cfg
            .select_hidden
            .iter()
            .map(|&s| {
                s.checked_sub(1).ok_or_else(|| {
                    Error::Msg("krea te: select_hidden index 0 has no layer output".into())
                })
            })
            .collect::<Result<_>>()?;
        let max_layer = *out_layers.iter().max().unwrap_or(&0);
        if max_layer as i32 >= cfg.num_layers {
            return Err(Error::Msg(format!(
                "krea te: select_hidden needs layer {max_layer} but the encoder has {} layers",
                cfg.num_layers
            )));
        }

        let vocab_size = w.require(&join(prefix, "embed_tokens.weight"))?.shape()[0];
        let policy = TapPolicy::blocks(out_layers)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Stack { axis: 2 })
            .with_mask_mode(TapMaskMode::CausalWithPadding)
            .with_drop_prefix(cfg.prefix_tokens);
        let model_cfg = ModelConfig {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_layers: cfg.num_layers as usize,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen3Vl,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: Some(cfg.mrope_section),
            uniform_sliding: None,
            gemma4: None,
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LlmDecode,
        };
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers as usize)
            .map_err(|e| Error::Msg(format!("krea te: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32);
        let prefix_dot = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let llm_weights = w
            .select_renamed(|k| {
                if prefix_dot.is_empty() || k.starts_with(&prefix_dot) {
                    Some(k.to_string())
                } else {
                    None
                }
            })
            .into_language_weights();
        let lm =
            CausalLm::from_weights_with_options(&llm_weights, prefix, model_cfg, None, &options)
                .map_err(from_llm)?;

        Ok(Self {
            lm,
            policy,
            image_token_id: cfg.image_token_id,
            mrope_section: [
                cfg.mrope_section[0] as usize,
                cfg.mrope_section[1] as usize,
                cfg.mrope_section[2] as usize,
            ],
        })
    }

    /// Quantize only the decoder-layer projections in place (group-wise affine Q4/Q8). The token
    /// table stays dense, matching this provider's offline converter and `pack_embedding=false`
    /// encoder contract; norms stay dense as well.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.lm
            .quantize_in_place(
                QuantSpec {
                    group_size: 64,
                    bits,
                    grid: Default::default(),
                },
                false,
                false,
            )
            .map_err(from_llm)
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        self.lm.materialize_weights().map_err(from_llm)
    }

    /// `input_ids` / `attention_mask`: `[b, s]` int32. Returns the stacked conditioning
    /// `[b, s - prefix_tokens, num_select, hidden]` (the DiT's `context`). The final norm is never
    /// applied; only layers up to `max(out_layers)` are run.
    pub fn forward(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        if (s as usize) <= self.policy.drop_prefix {
            return Err(Error::Msg(format!(
                "krea text encoder: prompt has {s} token(s), must exceed the {} dropped template-prefix tokens",
                self.policy.drop_prefix
            )));
        }
        let mask = build_mask(attention_mask, b, s)?;
        self.lm
            .encode_taps(input_ids, AttnMask::Additive(&mask), &self.policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    /// **Image-grounded** condition encoding (epic 10871 P2.1) — the Qwen3-VL "dual conditioning"
    /// text half. Delegates to [`Self::forward_with_images`].
    pub fn forward_with_image(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        image_embeds: &Array,
        deepstack: &[Array],
        grid_thw: [i32; 3],
    ) -> Result<Array> {
        self.forward_with_images(
            input_ids,
            attention_mask,
            std::slice::from_ref(image_embeds),
            std::slice::from_ref(&deepstack.to_vec()),
            &[grid_thw],
        )
    }

    /// **Multi-image-grounded** condition encoding (epic 10871 P1.3/P2.3, F-071) — splices each
    /// reference's `image_embeds[j]` (`[nⱼ, hidden]`) at its own contiguous `<|image_pad|>` run,
    /// runs the shared [`CausalLm`] under 3-D interleaved M-RoPE, and fuses each image's
    /// `deepstack[j][i]` feature at its run via [`DeepStackFeatures`].
    pub fn forward_with_images(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        image_embeds: &[Array],
        deepstack: &[Vec<Array>],
        grids: &[[i32; 3]],
    ) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        if (s as usize) <= self.policy.drop_prefix {
            return Err(Error::Msg(format!(
                "krea text encoder: prompt has {s} token(s), must exceed the {} dropped template-prefix tokens",
                self.policy.drop_prefix
            )));
        }
        let ids_arr = input_ids.as_dtype(Dtype::Int32)?;
        let ids: Vec<i32> = ids_arr.as_slice::<i32>().to_vec();

        // One contiguous <|image_pad|> run per reference image, in sequence order.
        let runs = image_token_runs(&ids, self.image_token_id, s);
        if runs.is_empty() {
            return Err(Error::Msg(
                "krea te (grounded): prompt has no <|image_pad|> tokens".into(),
            ));
        }
        if runs.len() != image_embeds.len() || runs.len() != grids.len() {
            return Err(Error::Msg(format!(
                "krea te (grounded): {} <|image_pad|> run(s) but {} embeds / {} grids",
                runs.len(),
                image_embeds.len(),
                grids.len()
            )));
        }

        // Embed tokens, then splice each image's vision features over its <|image_pad|> block.
        let mut hidden = self.lm.embed(input_ids).map_err(from_llm)?; // [1, s, hidden]
        let dt = hidden.dtype();
        for (&(start, end), emb) in runs.iter().zip(image_embeds) {
            let img = emb.expand_dims(0)?.as_dtype(dt)?; // [1, nⱼ, hidden]
            hidden = replace_seq(&hidden, &img, start, end, s)?;
        }

        // 3-D interleaved MRoPE positions.
        let (pt, ph, pw) = mrope_positions_multi(&ids, self.image_token_id, grids);
        let mask = build_mask(attention_mask, b, s)?;

        // DeepStack features: concatenate per-image taps along axis 0 in sequence order, matching
        // `visual_pos_mask` (true on every `<|image_pad|>` run).
        let visual_pos_mask: Vec<bool> = ids.iter().map(|&id| id == self.image_token_id).collect();
        let max_ds_depth = deepstack.iter().map(Vec::len).max().unwrap_or(0);
        let mut ds_layers = Vec::with_capacity(max_ds_depth);
        for layer_idx in 0..max_ds_depth {
            let mut parts: Vec<Array> = Vec::with_capacity(runs.len());
            for (&(start, end), ds_img) in runs.iter().zip(deepstack) {
                if let Some(feat) = ds_img.get(layer_idx) {
                    parts.push(feat.as_dtype(dt)?);
                } else {
                    let zeros =
                        mlx_rs::ops::zeros::<f32>(&[end - start, self.lm.config().hidden_size])?
                            .as_dtype(dt)?;
                    parts.push(zeros);
                }
            }
            let refs: Vec<&Array> = parts.iter().collect();
            ds_layers.push(concatenate_axis(&refs, 0)?);
        }
        let ds_opt = (!ds_layers.is_empty()).then_some(DeepStackFeatures {
            visual_pos_mask: &visual_pos_mask,
            features: &ds_layers,
        });

        self.lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::MropeInterleaved {
                    positions: [&pt, &ph, &pw],
                    sections: Some(self.mrope_section),
                },
                AttnMask::Additive(&mask),
                ds_opt,
                None,
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }
}

// ── Image-grounded helpers (ported from `mlx-gen-boogu`'s Qwen3-VL text encoder) ─────────────────

#[cfg(test)]
fn slice_seq(x: &Array, start: i32, end: i32) -> Result<Array> {
    Ok(x.split_axis(&[start, end], 1)?.swap_remove(1))
}

/// Replace `x[:, start:end, :]` with `repl` (`[b, end-start, d]`) via concat of the surrounding
/// (contiguous-split) slices — the masked-replace splice (no in-place scatter).
fn replace_seq(x: &Array, repl: &Array, start: i32, end: i32, _s: i32) -> Result<Array> {
    let mut parts = x.split_axis(&[start, end], 1)?;
    let after = parts.swap_remove(2);
    let before = parts.swap_remove(0);
    Ok(concatenate_axis(&[&before, repl, &after], 1)?)
}

/// Contiguous runs of `image_token_id` in `ids` (`[start, end)` per run), in sequence order.
fn image_token_runs(ids: &[i32], image_token_id: i32, s: i32) -> Vec<(i32, i32)> {
    let mut runs = Vec::new();
    let mut i = 0i32;
    while i < s {
        if ids[i as usize] == image_token_id {
            let start = i;
            while i < s && ids[i as usize] == image_token_id {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    runs
}

#[cfg(test)]
fn mrope_positions(
    ids: &[i32],
    image_token_id: i32,
    grid_h: i32,
    grid_w: i32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let (llm_h, llm_w) = (grid_h / SPATIAL_MERGE, grid_w / SPATIAL_MERGE);
    let step = grid_h.max(grid_w) / SPATIAL_MERGE;
    let (mut pt, mut ph, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    let mut cur = 0i32;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] == image_token_id {
            for idx in 0..(llm_h * llm_w) {
                pt.push(cur);
                ph.push(cur + idx / llm_w);
                pw.push(cur + idx % llm_w);
            }
            cur += step;
            i += (llm_h * llm_w) as usize;
        } else {
            pt.push(cur);
            ph.push(cur);
            pw.push(cur);
            cur += 1;
            i += 1;
        }
    }
    (pt, ph, pw)
}

/// Multi-image 3-D MRoPE positions (F-071; mirrors Qwen3-VL `get_rope_index` over `image_grid_thw`).
fn mrope_positions_multi(
    ids: &[i32],
    image_token_id: i32,
    grids: &[[i32; 3]],
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let (mut pt, mut ph, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    let mut cur = 0i32;
    let mut img_i = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] == image_token_id {
            let g = grids[img_i];
            let (llm_h, llm_w) = (g[1] / SPATIAL_MERGE, g[2] / SPATIAL_MERGE);
            let step = g[1].max(g[2]) / SPATIAL_MERGE;
            for idx in 0..(llm_h * llm_w) {
                pt.push(cur);
                ph.push(cur + idx / llm_w);
                pw.push(cur + idx % llm_w);
            }
            cur += step;
            i += (llm_h * llm_w) as usize;
            img_i += 1;
        } else {
            pt.push(cur);
            ph.push(cur);
            pw.push(cur);
            cur += 1;
            i += 1;
        }
    }
    (pt, ph, pw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_positions_lays_out_text_then_image_grid() {
        let img = 99;
        let ids = vec![1, 2, img, img, img, img, 3];
        let (pt, ph, pw) = mrope_positions(&ids, img, 4, 4);
        assert_eq!(pt, vec![0, 1, 2, 2, 2, 2, 4]);
        assert_eq!(ph, vec![0, 1, 2, 2, 3, 3, 4]);
        assert_eq!(pw, vec![0, 1, 2, 3, 2, 3, 4]);
    }

    #[test]
    fn mrope_positions_text_only_is_sequential() {
        let (pt, ph, pw) = mrope_positions(&[10, 11, 12, 13], 99, 4, 4);
        assert_eq!(pt, vec![0, 1, 2, 3]);
        assert_eq!(pt, ph);
        assert_eq!(pt, pw);
    }

    #[test]
    fn mrope_multi_matches_single_for_one_image() {
        let img = 99;
        let ids = vec![1, 2, img, img, img, img, 3];
        let single = mrope_positions(&ids, img, 4, 4);
        let multi = mrope_positions_multi(&ids, img, &[[1, 4, 4]]);
        assert_eq!(single, multi);
    }

    #[test]
    fn mrope_multi_lays_out_two_image_blocks() {
        let img = 99;
        let ids = vec![1, img, img, img, img, img, img, img, img, 2];
        let (pt, ph, pw) = mrope_positions_multi(&ids, img, &[[1, 4, 4], [1, 4, 4]]);
        assert_eq!(pt, vec![0, 1, 1, 1, 1, 3, 3, 3, 3, 5]);
        assert_eq!(ph, vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5]);
        assert_eq!(pw, vec![0, 1, 2, 1, 2, 3, 4, 3, 4, 5]);
    }

    #[test]
    fn split_slice_and_replace_match_arange_gather() {
        let x = Array::from_slice(&[0.0f32, 1., 2., 3., 4., 5., 6., 7., 8., 9.], &[1, 5, 2]);
        let (start, end, s) = (1i32, 4i32, 5i32);

        let idx: Vec<i32> = (start..end).collect();
        let gathered = x
            .take_axis(Array::from_slice(&idx, &[idx.len() as i32]), 1)
            .unwrap();
        let split = slice_seq(&x, start, end).unwrap();
        assert_eq!(
            split.as_slice::<f32>(),
            gathered.as_slice::<f32>(),
            "slice_seq split must equal the arange-gather"
        );

        let repl = Array::from_slice(&[-1.0f32, -2., -3., -4., -5., -6.], &[1, 3, 2]);
        let before_idx: Vec<i32> = (0..start).collect();
        let after_idx: Vec<i32> = (end..s).collect();
        let before = x
            .take_axis(
                Array::from_slice(&before_idx, &[before_idx.len() as i32]),
                1,
            )
            .unwrap();
        let after = x
            .take_axis(Array::from_slice(&after_idx, &[after_idx.len() as i32]), 1)
            .unwrap();
        let gather_ref = concatenate_axis(&[&before, &repl, &after], 1).unwrap();
        let via_split = replace_seq(&x, &repl, start, end, s).unwrap();
        assert_eq!(via_split.shape(), gather_ref.shape());
        assert_eq!(
            via_split.as_slice::<f32>(),
            gather_ref.as_slice::<f32>(),
            "replace_seq split must equal the arange-gather splice"
        );
    }
}
