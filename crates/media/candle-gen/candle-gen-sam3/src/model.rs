//! SAM3 still-image concept segmenter — candle port of `mlx-gen-sam3`'s `model.rs`, assembling the
//! PE vision encoder (sc-6240) + CLIP text encoder (sc-6241) + DETR detector (sc-6242) + mask head
//! (sc-6243) + geometry encoder (sc-6244) into the end-to-end `Sam3Model` image path (epic 5482,
//! under sc-5062).
//!
//! `pixel_values[1,3,1008,1008] + "person" → per-instance masks`. Covers both the **text-only PCS**
//! path ([`Sam3ImageSegmenter::forward`] / [`segment`](Sam3ImageSegmenter::segment)) and the
//! box-prompted **PVS** path ([`forward_with_boxes`](Sam3ImageSegmenter::forward_with_boxes) /
//! [`segment_with_boxes`](Sam3ImageSegmenter::segment_with_boxes), sc-6244) — the latter prepends
//! geometry prompt tokens to the text features as the reference's `combined_prompt_features`.

use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::Quant;
use candle_gen::Result;

use crate::config::{Sam3DetrConfig, Sam3GeometryConfig, Sam3TextConfig, Sam3VisionConfig};
use crate::detr::sine_position_embedding_flat;
use crate::mask::{post_process_instances, Instance, Sam3MaskHead};
use crate::precision::Sam3Precision;
use crate::vision::Backbone;
use crate::{Sam3Detector, Sam3GeometryEncoder, Sam3TextEncoder, Sam3VisionEncoder};

/// Full raw outputs of the image segmenter (pre-post-process).
pub struct SegmentationOutput {
    /// `[1, Q]` concept logits.
    pub pred_logits: Tensor,
    /// `[1, Q, 4]` boxes xyxy ∈ [0, 1].
    pub pred_boxes: Tensor,
    /// `[1, 1]` presence logit.
    pub presence_logits: Tensor,
    /// `[1, Q, 288, 288]` per-query mask logits.
    pub pred_masks: Tensor,
    /// `[1, 288, 288, 1]` semantic-segmentation logits.
    pub semantic_seg: Tensor,
}

/// End-to-end SAM3 still-image concept segmenter (PCS + PVS).
pub struct Sam3ImageSegmenter {
    vision: Sam3VisionEncoder,
    text: Sam3TextEncoder,
    geometry: Sam3GeometryEncoder,
    detector: Sam3Detector,
    mask_head: Sam3MaskHead,
    geo_hidden_size: usize,
}

impl Sam3ImageSegmenter {
    /// Load every stage from a `facebook/sam3` weight map.
    pub fn from_weights(w: &crate::Weights) -> Result<Self> {
        Self::from_weights_with_configs(
            w,
            &Sam3VisionConfig::sam3(),
            &Sam3TextConfig::sam3(),
            &Sam3GeometryConfig::sam3(),
            &Sam3DetrConfig::sam3(),
        )
    }

    /// Load the segmenter with an explicit [`Sam3Precision`] policy (OPT-24 / SW-7451): verifies
    /// `w.dtype()` matches either `precision.effective_for_device(dev).compute_dtype()` (paired
    /// `Weights::from_*_with_precision` fallback on CPU/Metal) or `precision.compute_dtype()`
    /// (explicit CPU BF16 weights), builds the model, and selectively folds non-backbone heads
    /// (CLIP text tower, DETR detector, geometry encoder, mask head) to `Q8_0` when `precision`
    /// requests selective Q8 (never quantizing the `sc-6361` PE ViT vision backbone).
    pub fn from_weights_with_precision(
        w: &crate::Weights,
        precision: Sam3Precision,
    ) -> Result<Self> {
        let effective =
            crate::common::validate_weights_for_precision(w, precision, "sam3 segmenter")?;
        let mut seg = Self::from_weights(w)?;
        if let Some(quant) = effective.heads_quant() {
            seg.quantize_selective(quant)?;
        }
        Ok(seg)
    }

    /// Load every stage with explicit per-module configs (used by [`Self::from_weights`] with the
    /// shipped `facebook/sam3` configs and by synthetic tiny-architecture parity proofs).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_weights_with_configs(
        w: &crate::Weights,
        vision_cfg: &Sam3VisionConfig,
        text_cfg: &Sam3TextConfig,
        geo_cfg: &Sam3GeometryConfig,
        detr_cfg: &Sam3DetrConfig,
    ) -> Result<Self> {
        Ok(Self {
            vision: Sam3VisionEncoder::from_weights(
                w,
                "detector_model.vision_encoder",
                vision_cfg,
            )?,
            text: Sam3TextEncoder::from_weights(
                w,
                "detector_model.text_encoder.text_model",
                "detector_model.text_projection",
                text_cfg,
            )?,
            geometry: Sam3GeometryEncoder::from_weights(
                w,
                "detector_model.geometry_encoder",
                geo_cfg,
            )?,
            detector: Sam3Detector::from_weights(w, "detector_model", detr_cfg)?,
            mask_head: Sam3MaskHead::from_weights(w, "detector_model", detr_cfg)?,
            geo_hidden_size: geo_cfg.hidden_size,
        })
    }

    /// Load the segmenter reusing an already-loaded (and possibly shared) PE [`Backbone`]. Lets the
    /// video model (sc-6245) share **one** backbone between the detector segmenter and the tracker
    /// rather than holding two identical ~445M-param copies (F-028).
    pub(crate) fn from_weights_with_backbone(
        w: &crate::Weights,
        backbone: Arc<Backbone>,
    ) -> Result<Self> {
        Self::from_weights_with_backbone_and_configs(
            w,
            backbone,
            &Sam3VisionConfig::sam3(),
            &Sam3TextConfig::sam3(),
            &Sam3GeometryConfig::sam3(),
            &Sam3DetrConfig::sam3(),
        )
    }

    /// Load the segmenter reusing an already-loaded PE [`Backbone`] with explicit per-module
    /// configs (used by [`Self::from_weights_with_backbone`] and synthetic tiny-architecture
    /// video-model parity proofs).
    pub(crate) fn from_weights_with_backbone_and_configs(
        w: &crate::Weights,
        backbone: Arc<Backbone>,
        vision_cfg: &Sam3VisionConfig,
        text_cfg: &Sam3TextConfig,
        geo_cfg: &Sam3GeometryConfig,
        detr_cfg: &Sam3DetrConfig,
    ) -> Result<Self> {
        Ok(Self {
            vision: Sam3VisionEncoder::from_weights_with_backbone(
                w,
                "detector_model.vision_encoder",
                vision_cfg,
                backbone,
            )?,
            text: Sam3TextEncoder::from_weights(
                w,
                "detector_model.text_encoder.text_model",
                "detector_model.text_projection",
                text_cfg,
            )?,
            geometry: Sam3GeometryEncoder::from_weights(
                w,
                "detector_model.geometry_encoder",
                geo_cfg,
            )?,
            detector: Sam3Detector::from_weights(w, "detector_model", detr_cfg)?,
            mask_head: Sam3MaskHead::from_weights(w, "detector_model", detr_cfg)?,
            geo_hidden_size: geo_cfg.hidden_size,
        })
    }

    /// The shared PE [`Backbone`] handle (clone of the `Arc`) — used by the video model to reinstall a
    /// once-quantized backbone into the tracker, and by the F-028 shared-backbone parity check.
    pub(crate) fn vision_backbone_arc(&self) -> Arc<Backbone> {
        self.vision.backbone_arc()
    }

    /// Affine-quantize the whole still-image segmenter to Q4/Q8 (the PE backbone + text/detr/geometry/
    /// mask projections). Convs, GroupNorms, embeddings, and sub-block-width projections stay dense.
    ///
    /// Note: quantizing the PE ViT backbone can trigger `sc-6361` GGUF f16 block-scale overflow on
    /// real SAM3 checkpoints; prefer [`Self::quantize_selective`] or
    /// [`Self::from_weights_with_precision`].
    pub fn quantize(&mut self, quant: Quant) -> Result<()> {
        self.vision.quantize_backbone(quant)?;
        self.quantize_heads(quant)
    }

    /// Selective quantization (`sc-6361`-safe): quantizes the text encoder, DETR encoder/decoder
    /// and scoring, geometry encoder, and mask head while keeping the scale-sensitive PE ViT vision
    /// backbone dense (`BF16` or `F32`) and tiny DETR box/presence/BoxRPB regression heads dense F32.
    pub fn quantize_selective(&mut self, quant: Quant) -> Result<()> {
        self.text.quantize(quant)?;
        self.detector.quantize_selective(quant)?;
        self.geometry.quantize(quant)?;
        self.mask_head.quantize(quant)
    }

    /// Quantize everything **except** the PE backbone (text/detr/geometry/mask). The video model calls
    /// this after the single shared backbone has been quantized once and reinstalled (F-028), so the
    /// backbone is not quantized twice.
    pub(crate) fn quantize_heads(&mut self, quant: Quant) -> Result<()> {
        self.text.quantize(quant)?;
        self.detector.quantize(quant)?;
        self.geometry.quantize(quant)?;
        self.mask_head.quantize(quant)
    }

    /// Compute dtype of this segmenter (`DType::F32` or `DType::BF16`).
    pub fn compute_dtype(&self) -> DType {
        self.vision.compute_dtype()
    }

    /// Total resident weight bytes across vision, text, geometry, detector, and mask head.
    pub fn resident_weight_bytes(&self) -> u64 {
        (self.vision.resident_weight_bytes()
            + self.text.resident_weight_bytes()
            + self.geometry.resident_weight_bytes()
            + self.detector.resident_weight_bytes()
            + self.mask_head.resident_weight_bytes()) as u64
    }

    #[cfg(test)]
    pub(crate) fn vision_backbone_any_quantized(&self) -> bool {
        self.vision.backbone_any_quantized()
    }

    #[cfg(test)]
    pub(crate) fn text_all_quantized(&self) -> bool {
        self.text.all_projections_quantized()
    }

    #[cfg(test)]
    pub(crate) fn detector_any_quantized(&self) -> bool {
        self.detector.any_quantized()
    }

    /// `pixel_values`: NCHW `[1, 3, 1008, 1008]`; `input_ids`: `[1, 32]`; `text_mask`: per-token
    /// validity (`1`/`0`). Text-only PCS — runs the full detector + mask head.
    pub fn forward(
        &self,
        pixel_values: &Tensor,
        input_ids: &Tensor,
        text_mask: &[i32],
    ) -> Result<SegmentationOutput> {
        let features = self.vision.backbone_features(pixel_values)?;
        let fpn = self.vision.fpn_detect_from_backbone(&features)?; // NHWC [288²,144²,72²] (F-016)
        let text = self.text.forward(input_ids, text_mask)?; // [1,32,256]
        self.detect_and_segment(&fpn, &text, text_mask)
    }

    /// Run **only** the shared PE backbone over the frame's pixels, returning the raw NHWC
    /// `[1, 72, 72, C]` feature map. Lets a caller reuse one backbone pass (the video pipeline,
    /// sc-6245) instead of running the 32-layer ViT twice.
    pub fn backbone_features(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.vision.backbone_features(pixel_values)
    }

    /// [`Self::forward`] over already-computed backbone features (see [`Self::backbone_features`]):
    /// runs the FPN neck on `features` then the full detector + mask head, skipping the ViT pass.
    pub fn forward_from_backbone(
        &self,
        features: &Tensor,
        input_ids: &Tensor,
        text_mask: &[i32],
    ) -> Result<SegmentationOutput> {
        let text = self.text.forward(input_ids, text_mask)?; // [1,32,256]
        self.forward_from_backbone_with_text(features, &text, text_mask)
    }

    /// Encode the (fixed, per-session) concept prompt through the 24-layer CLIP text tower **once**,
    /// returning the projected text features `[1, N, 256]`. The video pipeline caches this and reuses
    /// it across every frame via [`Self::forward_from_backbone_with_text`] instead of re-running the
    /// tower per frame (F-016).
    pub fn encode_text(&self, input_ids: &Tensor, text_mask: &[i32]) -> Result<Tensor> {
        self.text.forward(input_ids, text_mask)
    }

    /// [`Self::forward_from_backbone`] with an already-encoded text prompt (see [`Self::encode_text`]),
    /// so a caller running many frames against one fixed prompt pays the CLIP text tower cost once
    /// rather than per frame (F-016).
    pub fn forward_from_backbone_with_text(
        &self,
        features: &Tensor,
        text: &Tensor,
        text_mask: &[i32],
    ) -> Result<SegmentationOutput> {
        let fpn = self.vision.fpn_detect_from_backbone(features)?; // NHWC [288²,144²,72²] (F-016)
        self.detect_and_segment(&fpn, text, text_mask)
    }

    /// Box-prompted **PVS** path: the geometry encoder turns `boxes` (normalized cxcywh `[1, N, 4]`)
    /// plus `box_labels` (length `N`, `1` = positive / `0` = negative) into `N + 1` prompt tokens,
    /// which are concatenated *after* the text features as the reference's `combined_prompt_features`
    /// and drive the detector + mask head.
    pub fn forward_with_boxes(
        &self,
        pixel_values: &Tensor,
        input_ids: &Tensor,
        text_mask: &[i32],
        boxes: &Tensor,
        box_labels: &[i32],
    ) -> Result<SegmentationOutput> {
        let features = self.vision.backbone_features(pixel_values)?;
        let fpn = self.vision.fpn_detect_from_backbone(&features)?; // [288²,144²,72²] (F-016)
        let text = self.text.forward(input_ids, text_mask)?; // [1,32,256]

        // geometry prompt tokens cross-attend to the 72² feature (fpn[2]) + its sine pos embed.
        let (_, h, w, _) = fpn[2].dims4()?;
        let c = self.geo_hidden_size;
        let vision_pos =
            sine_position_embedding_flat(h, w, c, fpn[2].device())?.to_dtype(fpn[2].dtype())?; // [1, H·W, C]
        let geo = self
            .geometry
            .forward(boxes, box_labels, &fpn[2], &vision_pos)?; // [1, N+1, C]
        let n_geo = geo.dim(1)?;

        let combined = Tensor::cat(&[&text, &geo], 1)?;
        let mut combined_mask = text_mask.to_vec();
        combined_mask.extend(std::iter::repeat_n(1, n_geo));

        self.detect_and_segment(&fpn, &combined, &combined_mask)
    }

    /// Shared detector + mask-head tail. `prompt`/`prompt_mask` are the text features (PCS) or the
    /// text⊕geometry `combined_prompt_features` (PVS).
    fn detect_and_segment(
        &self,
        fpn: &[Tensor],
        prompt: &Tensor,
        prompt_mask: &[i32],
    ) -> Result<SegmentationOutput> {
        let det = self.detector.forward(&fpn[2], prompt, prompt_mask)?;
        let backbone = [fpn[0].clone(), fpn[1].clone(), fpn[2].clone()];
        let key_mask = prompt_key_mask(prompt_mask, prompt.device())?;
        let masks = self.mask_head.forward(
            &det.query_hidden,
            &backbone,
            &det.encoder_hidden_states,
            prompt,
            &key_mask,
        )?;
        Ok(SegmentationOutput {
            pred_logits: det.pred_logits,
            pred_boxes: det.pred_boxes,
            presence_logits: det.presence_logits,
            pred_masks: masks.pred_masks,
            semantic_seg: masks.semantic_seg,
        })
    }

    /// Convenience: full forward + instance post-process. `target_wh` is the original image size
    /// (for box scaling); masks come back at the native 288² resolution.
    #[allow(clippy::too_many_arguments)]
    pub fn segment(
        &self,
        pixel_values: &Tensor,
        input_ids: &Tensor,
        text_mask: &[i32],
        target_wh: (f32, f32),
        threshold: f32,
        mask_threshold: f32,
    ) -> Result<Vec<Instance>> {
        let out = self.forward(pixel_values, input_ids, text_mask)?;
        post_process_instances(
            &out.pred_logits,
            &out.pred_boxes,
            &out.presence_logits,
            &out.pred_masks,
            target_wh,
            threshold,
            mask_threshold,
        )
    }

    /// Box-prompted PVS convenience: [`Self::forward_with_boxes`] + instance post-process.
    #[allow(clippy::too_many_arguments)]
    pub fn segment_with_boxes(
        &self,
        pixel_values: &Tensor,
        input_ids: &Tensor,
        text_mask: &[i32],
        boxes: &Tensor,
        box_labels: &[i32],
        target_wh: (f32, f32),
        threshold: f32,
        mask_threshold: f32,
    ) -> Result<Vec<Instance>> {
        let out = self.forward_with_boxes(pixel_values, input_ids, text_mask, boxes, box_labels)?;
        post_process_instances(
            &out.pred_logits,
            &out.pred_boxes,
            &out.presence_logits,
            &out.pred_masks,
            target_wh,
            threshold,
            mask_threshold,
        )
    }
}

/// Additive key-padding mask `[1, 1, 1, L]` (0 valid, −1e9 padded) for the mask head's prompt attn.
fn prompt_key_mask(text_mask: &[i32], device: &Device) -> Result<Tensor> {
    let row: Vec<f32> = text_mask
        .iter()
        .map(|&m| if m == 1 { 0.0 } else { -1e9 })
        .collect();
    let l = row.len();
    Ok(Tensor::from_vec(row, (1, 1, 1, l), device)?)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::Path;

    use candle_gen::candle_core::safetensors;
    use candle_gen::default_device;
    use candle_gen::testkit::{tensor_cosine, tensor_iou};

    use super::*;
    use crate::Weights;
    use candle_gen::CandleError;

    fn tiny_configs() -> (
        Sam3VisionConfig,
        Sam3TextConfig,
        Sam3GeometryConfig,
        Sam3DetrConfig,
    ) {
        let vision = Sam3VisionConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_channels: 3,
            image_size: 16,
            patch_size: 4,
            pretrain_image_size: 8,
            window_size: 2,
            global_attn_indexes: vec![1],
            rope_theta: 10000.0,
            layer_norm_eps: 1e-6,
            fpn_hidden_size: 64,
            scale_factors: vec![4.0, 2.0, 1.0, 0.5],
        };
        let text = Sam3TextConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            vocab_size: 32,
            max_position_embeddings: 8,
            layer_norm_eps: 1e-5,
            projection_dim: 64,
            pad_token_id: 0,
        };
        let geo = Sam3GeometryConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 1,
            num_attention_heads: 4,
            roi_size: 3,
            layer_norm_eps: 1e-6,
        };
        let detr = Sam3DetrConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_encoder_layers: 2,
            num_decoder_layers: 2,
            num_queries: 8,
            layer_norm_eps: 1e-5,
            presence_clamp: 10.0,
            score_clamp: 12.0,
        };
        (vision, text, geo, detr)
    }

    fn det_tensor(shape: &[usize], seed: u64, scale: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
                (u * 2.0 - 1.0) * scale
            })
            .collect();
        Tensor::from_vec(vals, shape, &Device::Cpu).unwrap()
    }

    struct TinyCkpt {
        map: HashMap<String, Tensor>,
        seed: u64,
    }

    impl TinyCkpt {
        fn new() -> Self {
            Self {
                map: HashMap::new(),
                seed: 1,
            }
        }
        fn put(&mut self, k: String, shape: &[usize], scale: f32) {
            self.seed += 1;
            self.map.insert(k, det_tensor(shape, self.seed, scale));
        }
        fn put_const(&mut self, k: String, shape: &[usize], val: f32) {
            let n: usize = shape.iter().product();
            self.map.insert(
                k,
                Tensor::from_vec(vec![val; n], shape, &Device::Cpu).unwrap(),
            );
        }
        fn put_ln(&mut self, prefix: &str, dim: usize) {
            self.put_const(format!("{prefix}.weight"), &[dim], 1.0);
            self.put_const(format!("{prefix}.bias"), &[dim], 0.0);
        }
        fn put_lin(&mut self, prefix: &str, out_d: usize, in_d: usize, scale: f32) {
            self.put(format!("{prefix}.weight"), &[out_d, in_d], scale);
            self.put(format!("{prefix}.bias"), &[out_d], scale * 0.1);
        }
    }

    fn write_tiny_sam3_checkpoint(
        path: &Path,
        v: &Sam3VisionConfig,
        t: &Sam3TextConfig,
        g: &Sam3GeometryConfig,
        d: &Sam3DetrConfig,
    ) {
        let mut ck = TinyCkpt::new();

        // --- Vision backbone ---
        let vb = "detector_model.vision_encoder.backbone";
        ck.put(
            format!("{vb}.embeddings.patch_embeddings.projection.weight"),
            &[v.hidden_size, v.num_channels, v.patch_size, v.patch_size],
            0.08,
        );
        ck.put(
            format!("{vb}.embeddings.position_embeddings"),
            &[1, v.pretrain_grid() * v.pretrain_grid(), v.hidden_size],
            0.05,
        );
        ck.put_ln(&format!("{vb}.layer_norm"), v.hidden_size);
        for i in 0..v.num_hidden_layers {
            let lp = format!("{vb}.layers.{i}");
            ck.put_ln(&format!("{lp}.layer_norm1"), v.hidden_size);
            ck.put_ln(&format!("{lp}.layer_norm2"), v.hidden_size);
            for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                ck.put_lin(
                    &format!("{lp}.attention.{p}"),
                    v.hidden_size,
                    v.hidden_size,
                    0.06,
                );
            }
            ck.put_lin(
                &format!("{lp}.mlp.fc1"),
                v.intermediate_size,
                v.hidden_size,
                0.06,
            );
            ck.put_lin(
                &format!("{lp}.mlp.fc2"),
                v.hidden_size,
                v.intermediate_size,
                0.06,
            );
        }

        // --- Vision FPN neck ---
        let vn = "detector_model.vision_encoder.neck";
        for (i, &scale) in v.scale_factors.iter().enumerate() {
            let fp = format!("{vn}.fpn_layers.{i}");
            let code = (scale * 2.0).round() as i32;
            let in_c = match code {
                8 => {
                    ck.put(
                        format!("{fp}.scale_layers.0.weight"),
                        &[v.hidden_size, v.hidden_size / 2, 2, 2],
                        0.08,
                    );
                    ck.put_const(
                        format!("{fp}.scale_layers.0.bias"),
                        &[v.hidden_size / 2],
                        0.0,
                    );
                    ck.put(
                        format!("{fp}.scale_layers.2.weight"),
                        &[v.hidden_size / 2, v.hidden_size / 4, 2, 2],
                        0.08,
                    );
                    ck.put_const(
                        format!("{fp}.scale_layers.2.bias"),
                        &[v.hidden_size / 4],
                        0.0,
                    );
                    v.hidden_size / 4
                }
                4 => {
                    ck.put(
                        format!("{fp}.scale_layers.0.weight"),
                        &[v.hidden_size, v.hidden_size / 2, 2, 2],
                        0.08,
                    );
                    ck.put_const(
                        format!("{fp}.scale_layers.0.bias"),
                        &[v.hidden_size / 2],
                        0.0,
                    );
                    v.hidden_size / 2
                }
                _ => v.hidden_size,
            };
            ck.put(
                format!("{fp}.proj1.weight"),
                &[v.fpn_hidden_size, in_c, 1, 1],
                0.08,
            );
            ck.put_const(format!("{fp}.proj1.bias"), &[v.fpn_hidden_size], 0.0);
            ck.put(
                format!("{fp}.proj2.weight"),
                &[v.fpn_hidden_size, v.fpn_hidden_size, 3, 3],
                0.05,
            );
            ck.put_const(format!("{fp}.proj2.bias"), &[v.fpn_hidden_size], 0.0);
        }

        // --- CLIP text encoder + text_projection ---
        let tp = "detector_model.text_encoder.text_model";
        ck.put(
            format!("{tp}.embeddings.token_embedding.weight"),
            &[t.vocab_size, t.hidden_size],
            0.08,
        );
        ck.put(
            format!("{tp}.embeddings.position_embedding.weight"),
            &[t.max_position_embeddings, t.hidden_size],
            0.05,
        );
        for i in 0..t.num_hidden_layers {
            let lp = format!("{tp}.encoder.layers.{i}");
            ck.put_ln(&format!("{lp}.layer_norm1"), t.hidden_size);
            ck.put_ln(&format!("{lp}.layer_norm2"), t.hidden_size);
            for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                ck.put_lin(
                    &format!("{lp}.self_attn.{p}"),
                    t.hidden_size,
                    t.hidden_size,
                    0.06,
                );
            }
            ck.put_lin(
                &format!("{lp}.mlp.fc1"),
                t.intermediate_size,
                t.hidden_size,
                0.06,
            );
            ck.put_lin(
                &format!("{lp}.mlp.fc2"),
                t.hidden_size,
                t.intermediate_size,
                0.06,
            );
        }
        ck.put_ln(&format!("{tp}.final_layer_norm"), t.hidden_size);
        ck.put_lin(
            "detector_model.text_projection",
            t.projection_dim,
            t.hidden_size,
            0.08,
        );

        // --- Geometry encoder ---
        let gp = "detector_model.geometry_encoder";
        ck.put(
            format!("{gp}.label_embed.weight"),
            &[2, g.hidden_size],
            0.05,
        );
        ck.put(format!("{gp}.cls_embed.weight"), &[1, g.hidden_size], 0.05);
        ck.put_lin(
            &format!("{gp}.boxes_direct_project"),
            g.hidden_size,
            4,
            0.08,
        );
        ck.put(
            format!("{gp}.boxes_pool_project.weight"),
            &[g.hidden_size, g.hidden_size, g.roi_size, g.roi_size],
            0.04,
        );
        ck.put_const(
            format!("{gp}.boxes_pool_project.bias"),
            &[g.hidden_size],
            0.0,
        );
        ck.put_lin(
            &format!("{gp}.boxes_pos_enc_project"),
            g.hidden_size,
            g.hidden_size + 2,
            0.05,
        );
        ck.put_ln(&format!("{gp}.vision_layer_norm"), g.hidden_size);
        ck.put_lin(
            &format!("{gp}.final_proj"),
            g.hidden_size,
            g.hidden_size,
            0.06,
        );
        ck.put_ln(&format!("{gp}.prompt_layer_norm"), g.hidden_size);
        ck.put_ln(&format!("{gp}.output_layer_norm"), g.hidden_size);
        for i in 0..g.num_layers {
            let lp = format!("{gp}.layers.{i}");
            ck.put_ln(&format!("{lp}.layer_norm1"), g.hidden_size);
            ck.put_ln(&format!("{lp}.layer_norm2"), g.hidden_size);
            ck.put_ln(&format!("{lp}.layer_norm3"), g.hidden_size);
            for attn in ["self_attn", "cross_attn"] {
                for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    ck.put_lin(
                        &format!("{lp}.{attn}.{p}"),
                        g.hidden_size,
                        g.hidden_size,
                        0.06,
                    );
                }
            }
            ck.put_lin(
                &format!("{lp}.mlp.fc1"),
                g.intermediate_size,
                g.hidden_size,
                0.06,
            );
            ck.put_lin(
                &format!("{lp}.mlp.fc2"),
                g.hidden_size,
                g.intermediate_size,
                0.06,
            );
        }

        // --- DETR encoder + decoder + scoring ---
        let dep = "detector_model.detr_encoder";
        for i in 0..d.num_encoder_layers {
            let lp = format!("{dep}.layers.{i}");
            ck.put_ln(&format!("{lp}.layer_norm1"), d.hidden_size);
            ck.put_ln(&format!("{lp}.layer_norm2"), d.hidden_size);
            ck.put_ln(&format!("{lp}.layer_norm3"), d.hidden_size);
            for attn in ["self_attn", "cross_attn"] {
                for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    ck.put_lin(
                        &format!("{lp}.{attn}.{p}"),
                        d.hidden_size,
                        d.hidden_size,
                        0.06,
                    );
                }
            }
            ck.put_lin(
                &format!("{lp}.mlp.fc1"),
                d.intermediate_size,
                d.hidden_size,
                0.06,
            );
            ck.put_lin(
                &format!("{lp}.mlp.fc2"),
                d.hidden_size,
                d.intermediate_size,
                0.06,
            );
        }
        let ddp = "detector_model.detr_decoder";
        for i in 0..d.num_decoder_layers {
            let lp = format!("{ddp}.layers.{i}");
            ck.put_ln(&format!("{lp}.self_attn_layer_norm"), d.hidden_size);
            ck.put_ln(&format!("{lp}.text_cross_attn_layer_norm"), d.hidden_size);
            ck.put_ln(&format!("{lp}.vision_cross_attn_layer_norm"), d.hidden_size);
            ck.put_ln(&format!("{lp}.mlp_layer_norm"), d.hidden_size);
            for attn in ["self_attn", "text_cross_attn", "vision_cross_attn"] {
                for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    ck.put_lin(
                        &format!("{lp}.{attn}.{p}"),
                        d.hidden_size,
                        d.hidden_size,
                        0.06,
                    );
                }
            }
            ck.put_lin(
                &format!("{lp}.mlp.fc1"),
                d.intermediate_size,
                d.hidden_size,
                0.06,
            );
            ck.put_lin(
                &format!("{lp}.mlp.fc2"),
                d.hidden_size,
                d.intermediate_size,
                0.06,
            );
        }
        ck.put_ln(&format!("{ddp}.output_layer_norm"), d.hidden_size);
        ck.put_ln(&format!("{ddp}.presence_layer_norm"), d.hidden_size);
        ck.put(
            format!("{ddp}.query_embed.weight"),
            &[d.num_queries, d.hidden_size],
            0.15,
        );
        // Well-separated reference boxes inside (0.15..0.85) so box IoU is meaningful.
        let mut ref_pts = Vec::with_capacity(d.num_queries * 4);
        for qi in 0..d.num_queries {
            let cx = -0.6 + (qi as f32) * 0.18;
            let cy = -0.4 + ((qi % 4) as f32) * 0.25;
            ref_pts.extend_from_slice(&[cx, cy, -0.5, -0.4]);
        }
        ck.map.insert(
            format!("{ddp}.reference_points.weight"),
            Tensor::from_vec(ref_pts, &[d.num_queries, 4], &Device::Cpu).unwrap(),
        );
        ck.put(
            format!("{ddp}.presence_token.weight"),
            &[1, d.hidden_size],
            0.1,
        );
        ck.put_lin(
            &format!("{ddp}.box_head.layer1"),
            d.hidden_size,
            d.hidden_size,
            0.04,
        );
        ck.put_lin(
            &format!("{ddp}.box_head.layer2"),
            d.hidden_size,
            d.hidden_size,
            0.04,
        );
        ck.put_lin(&format!("{ddp}.box_head.layer3"), 4, d.hidden_size, 0.02);
        // Bias presence_head strongly positive so sigma(presence) ~ 0.99.
        ck.put_lin(
            &format!("{ddp}.presence_head.layer1"),
            d.hidden_size,
            d.hidden_size,
            0.04,
        );
        ck.put_lin(
            &format!("{ddp}.presence_head.layer2"),
            d.hidden_size,
            d.hidden_size,
            0.04,
        );
        ck.put(
            format!("{ddp}.presence_head.layer3.weight"),
            &[1, d.hidden_size],
            0.02,
        );
        ck.put_const(format!("{ddp}.presence_head.layer3.bias"), &[1], 5.0);
        ck.put_lin(
            &format!("{ddp}.ref_point_head.layer1"),
            d.hidden_size,
            4 * (d.hidden_size / 2),
            0.04,
        );
        ck.put_lin(
            &format!("{ddp}.ref_point_head.layer2"),
            d.hidden_size,
            d.hidden_size,
            0.04,
        );
        for axis in ["box_rpb_embed_x", "box_rpb_embed_y"] {
            ck.put_lin(&format!("{ddp}.{axis}.layer1"), d.hidden_size, 2, 0.04);
            ck.put_lin(
                &format!("{ddp}.{axis}.layer2"),
                d.num_attention_heads,
                d.hidden_size,
                0.04,
            );
        }
        // Dot-product scoring: bias query_proj and text_proj positively so multiple queries
        // clearly pass threshold with high margin (not sitting on a knife-edge decision boundary).
        let sp = "detector_model.dot_product_scoring";
        ck.put_lin(
            &format!("{sp}.text_mlp.layer1"),
            d.intermediate_size,
            d.hidden_size,
            0.04,
        );
        ck.put_lin(
            &format!("{sp}.text_mlp.layer2"),
            d.hidden_size,
            d.intermediate_size,
            0.04,
        );
        ck.put_ln(&format!("{sp}.text_mlp_out_norm"), d.hidden_size);
        ck.put(
            format!("{sp}.text_proj.weight"),
            &[d.hidden_size, d.hidden_size],
            0.04,
        );
        ck.put_const(format!("{sp}.text_proj.bias"), &[d.hidden_size], 1.5);
        ck.put(
            format!("{sp}.query_proj.weight"),
            &[d.hidden_size, d.hidden_size],
            0.04,
        );
        ck.put_const(format!("{sp}.query_proj.bias"), &[d.hidden_size], 1.5);

        // --- Mask head ---
        let mp = "detector_model.mask_decoder";
        for i in 0..3 {
            ck.put(
                format!("{mp}.pixel_decoder.conv_layers.{i}.weight"),
                &[d.hidden_size, d.hidden_size, 3, 3],
                0.05,
            );
            ck.put_const(
                format!("{mp}.pixel_decoder.conv_layers.{i}.bias"),
                &[d.hidden_size],
                0.0,
            );
            ck.put_ln(&format!("{mp}.pixel_decoder.norms.{i}"), d.hidden_size);
        }
        for i in 0..3 {
            ck.put(
                format!("{mp}.mask_embedder.layers.{i}.weight"),
                &[d.hidden_size, d.hidden_size],
                0.05,
            );
            let bval = if i == 2 { 0.8 } else { 0.1 };
            ck.put_const(
                format!("{mp}.mask_embedder.layers.{i}.bias"),
                &[d.hidden_size],
                bval,
            );
        }
        ck.put(
            format!("{mp}.instance_projection.weight"),
            &[d.hidden_size, d.hidden_size, 1, 1],
            0.08,
        );
        ck.put_const(
            format!("{mp}.instance_projection.bias"),
            &[d.hidden_size],
            0.25,
        );
        ck.put(
            format!("{mp}.semantic_projection.weight"),
            &[1, d.hidden_size, 1, 1],
            0.05,
        );
        ck.put_const(format!("{mp}.semantic_projection.bias"), &[1], 0.0);
        for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            ck.put_lin(
                &format!("{mp}.prompt_cross_attn.{p}"),
                d.hidden_size,
                d.hidden_size,
                0.05,
            );
        }
        ck.put_ln(&format!("{mp}.prompt_cross_attn_norm"), d.hidden_size);

        // --- Tracker neck + tracker model (for Sam3Tracker / Sam3VideoModel parity) ---
        append_tiny_tracker_weights(&mut ck, v);

        safetensors::save(&ck.map, path).unwrap();
    }

    fn append_tiny_tracker_weights(ck: &mut TinyCkpt, v: &Sam3VisionConfig) {
        const TRK_HIDDEN: usize = 256;
        const TRK_MEM_CH: usize = 64;

        // Tracker FPN neck (same scale_factors as detector neck, 256-channel tracker hidden).
        for (i, &scale) in v.scale_factors.iter().enumerate() {
            let fp = format!("tracker_neck.fpn_layers.{i}");
            let code = (scale * 2.0).round() as i32;
            let in_c = match code {
                8 => {
                    ck.put(
                        format!("{fp}.scale_layers.0.weight"),
                        &[v.hidden_size, v.hidden_size / 2, 2, 2],
                        0.08,
                    );
                    ck.put_const(
                        format!("{fp}.scale_layers.0.bias"),
                        &[v.hidden_size / 2],
                        0.0,
                    );
                    ck.put(
                        format!("{fp}.scale_layers.2.weight"),
                        &[v.hidden_size / 2, v.hidden_size / 4, 2, 2],
                        0.08,
                    );
                    ck.put_const(
                        format!("{fp}.scale_layers.2.bias"),
                        &[v.hidden_size / 4],
                        0.0,
                    );
                    v.hidden_size / 4
                }
                4 => {
                    ck.put(
                        format!("{fp}.scale_layers.0.weight"),
                        &[v.hidden_size, v.hidden_size / 2, 2, 2],
                        0.08,
                    );
                    ck.put_const(
                        format!("{fp}.scale_layers.0.bias"),
                        &[v.hidden_size / 2],
                        0.0,
                    );
                    v.hidden_size / 2
                }
                _ => v.hidden_size,
            };
            ck.put(
                format!("{fp}.proj1.weight"),
                &[TRK_HIDDEN, in_c, 1, 1],
                0.08,
            );
            ck.put_const(format!("{fp}.proj1.bias"), &[TRK_HIDDEN], 0.0);
            ck.put(
                format!("{fp}.proj2.weight"),
                &[TRK_HIDDEN, TRK_HIDDEN, 3, 3],
                0.05,
            );
            ck.put_const(format!("{fp}.proj2.bias"), &[TRK_HIDDEN], 0.0);
        }

        let tm = "tracker_model";
        let md = format!("{tm}.mask_decoder");
        ck.put(
            format!("{md}.conv_s0.weight"),
            &[32, TRK_HIDDEN, 1, 1],
            0.05,
        );
        ck.put_const(format!("{md}.conv_s0.bias"), &[32], 0.0);
        ck.put(
            format!("{md}.conv_s1.weight"),
            &[64, TRK_HIDDEN, 1, 1],
            0.05,
        );
        ck.put_const(format!("{md}.conv_s1.bias"), &[64], 0.0);

        // Prompt encoder.
        let pe = format!("{tm}.prompt_encoder");
        ck.put(
            format!("{pe}.shared_embedding.positional_embedding"),
            &[2, TRK_HIDDEN / 2],
            0.5,
        );
        ck.put(format!("{pe}.point_embed.weight"), &[4, TRK_HIDDEN], 0.08);
        ck.put(
            format!("{pe}.not_a_point_embed.weight"),
            &[1, TRK_HIDDEN],
            0.08,
        );
        ck.put(format!("{pe}.no_mask_embed.weight"), &[1, TRK_HIDDEN], 0.08);
        let me = format!("{pe}.mask_embed");
        ck.put(format!("{me}.conv1.weight"), &[4, 1, 2, 2], 0.08);
        ck.put_const(format!("{me}.conv1.bias"), &[4], 0.0);
        ck.put_ln(&format!("{me}.layer_norm1"), 4);
        ck.put(format!("{me}.conv2.weight"), &[16, 4, 2, 2], 0.08);
        ck.put_const(format!("{me}.conv2.bias"), &[16], 0.0);
        ck.put_ln(&format!("{me}.layer_norm2"), 16);
        ck.put(format!("{me}.conv3.weight"), &[TRK_HIDDEN, 16, 1, 1], 0.08);
        ck.put_const(format!("{me}.conv3.bias"), &[TRK_HIDDEN], 0.0);

        // Two-way mask decoder.
        let tr = format!("{md}.transformer");
        for i in 0..2 {
            let lp = format!("{tr}.layers.{i}");
            for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                ck.put_lin(&format!("{lp}.self_attn.{p}"), TRK_HIDDEN, TRK_HIDDEN, 0.05);
            }
            for attn in ["cross_attn_token_to_image", "cross_attn_image_to_token"] {
                for p in ["q_proj", "k_proj", "v_proj"] {
                    ck.put_lin(&format!("{lp}.{attn}.{p}"), 128, TRK_HIDDEN, 0.05);
                }
                ck.put_lin(&format!("{lp}.{attn}.o_proj"), TRK_HIDDEN, 128, 0.05);
            }
            ck.put_lin(&format!("{lp}.mlp.proj_in"), 128, TRK_HIDDEN, 0.05);
            ck.put_lin(&format!("{lp}.mlp.proj_out"), TRK_HIDDEN, 128, 0.05);
            for n in 1..=4 {
                ck.put_ln(&format!("{lp}.layer_norm{n}"), TRK_HIDDEN);
            }
        }
        for p in ["q_proj", "k_proj", "v_proj"] {
            ck.put_lin(
                &format!("{tr}.final_attn_token_to_image.{p}"),
                128,
                TRK_HIDDEN,
                0.05,
            );
        }
        ck.put_lin(
            &format!("{tr}.final_attn_token_to_image.o_proj"),
            TRK_HIDDEN,
            128,
            0.05,
        );
        ck.put_ln(&format!("{tr}.layer_norm_final_attn"), TRK_HIDDEN);

        ck.put(format!("{md}.iou_token.weight"), &[1, TRK_HIDDEN], 0.08);
        ck.put(format!("{md}.mask_tokens.weight"), &[4, TRK_HIDDEN], 0.08);
        ck.put(
            format!("{md}.obj_score_token.weight"),
            &[1, TRK_HIDDEN],
            0.08,
        );
        // Transposed convs use IOHW layout [in_c, out_c, kh, kw].
        ck.put(
            format!("{md}.upscale_conv1.weight"),
            &[TRK_HIDDEN, 64, 2, 2],
            0.05,
        );
        ck.put_const(format!("{md}.upscale_conv1.bias"), &[64], 0.0);
        ck.put_ln(&format!("{md}.upscale_layer_norm"), 64);
        ck.put(format!("{md}.upscale_conv2.weight"), &[64, 32, 2, 2], 0.05);
        ck.put_const(format!("{md}.upscale_conv2.bias"), &[32], 0.15);

        for i in 0..4 {
            let hp = format!("{md}.output_hypernetworks_mlps.{i}");
            ck.put_lin(&format!("{hp}.proj_in"), 64, TRK_HIDDEN, 0.05);
            ck.put_lin(&format!("{hp}.layers.0"), 64, 64, 0.05);
            ck.put(format!("{hp}.proj_out.weight"), &[32, 64], 0.05);
            // Positive bias keeps foreground mask logits well above zero so binary mask IoU is
            // non-trivial and away from sign-flip boundaries.
            ck.put_const(format!("{hp}.proj_out.bias"), &[32], 0.35);
        }
        let ip = format!("{md}.iou_prediction_head");
        ck.put_lin(&format!("{ip}.proj_in"), 64, TRK_HIDDEN, 0.04);
        ck.put_lin(&format!("{ip}.layers.0"), 64, 64, 0.04);
        ck.put(format!("{ip}.proj_out.weight"), &[4, 64], 0.02);
        ck.map.insert(
            format!("{ip}.proj_out.bias"),
            Tensor::from_vec(vec![0.1f32, 0.2, 2.5, 0.3], &[4], &Device::Cpu).unwrap(),
        );
        let op = format!("{md}.pred_obj_score_head");
        ck.put_lin(&format!("{op}.proj_in"), 64, TRK_HIDDEN, 0.04);
        ck.put_lin(&format!("{op}.layers.0"), 64, 64, 0.04);
        ck.put(format!("{op}.proj_out.weight"), &[1, 64], 0.02);
        ck.put_const(format!("{op}.proj_out.bias"), &[1], 3.0);

        // Shared image embedding & memory encoder.
        ck.put(
            format!("{tm}.shared_image_embedding.positional_embedding"),
            &[2, TRK_HIDDEN / 2],
            0.5,
        );
        ck.put(
            format!("{tm}.no_memory_embedding"),
            &[1, 1, TRK_HIDDEN],
            0.05,
        );
        let menc = format!("{tm}.memory_encoder");
        let ds_ch = [(1usize, 4usize), (4, 16), (16, 64), (64, TRK_HIDDEN)];
        for (i, (ic, oc)) in ds_ch.into_iter().enumerate() {
            let lp = format!("{menc}.mask_downsampler.layers.{i}");
            ck.put(format!("{lp}.conv.weight"), &[oc, ic, 3, 3], 0.05);
            ck.put_const(format!("{lp}.conv.bias"), &[oc], 0.0);
            ck.put_ln(&format!("{lp}.layer_norm"), oc);
        }
        ck.put(
            format!("{menc}.mask_downsampler.final_conv.weight"),
            &[TRK_HIDDEN, TRK_HIDDEN, 1, 1],
            0.05,
        );
        ck.put_const(
            format!("{menc}.mask_downsampler.final_conv.bias"),
            &[TRK_HIDDEN],
            0.0,
        );
        ck.put(
            format!("{menc}.feature_projection.weight"),
            &[TRK_HIDDEN, TRK_HIDDEN, 1, 1],
            0.05,
        );
        ck.put_const(
            format!("{menc}.feature_projection.bias"),
            &[TRK_HIDDEN],
            0.0,
        );
        for i in 0..2 {
            let lp = format!("{menc}.memory_fuser.layers.{i}");
            ck.put(
                format!("{lp}.depthwise_conv.weight"),
                &[TRK_HIDDEN, 1, 7, 7],
                0.04,
            );
            ck.put_const(format!("{lp}.depthwise_conv.bias"), &[TRK_HIDDEN], 0.0);
            ck.put_ln(&format!("{lp}.layer_norm"), TRK_HIDDEN);
            ck.put_lin(&format!("{lp}.pointwise_conv1"), 64, TRK_HIDDEN, 0.05);
            ck.put_lin(&format!("{lp}.pointwise_conv2"), TRK_HIDDEN, 64, 0.05);
            ck.put_const(format!("{lp}.scale"), &[TRK_HIDDEN], 1.0);
        }
        ck.put(
            format!("{menc}.projection.weight"),
            &[TRK_MEM_CH, TRK_HIDDEN, 1, 1],
            0.05,
        );
        ck.put_const(format!("{menc}.projection.bias"), &[TRK_MEM_CH], 0.0);
        ck.put(
            format!("{tm}.occlusion_spatial_embedding_parameter"),
            &[1, TRK_MEM_CH],
            0.05,
        );

        // Memory attention (4 layers, head_dim = 256, kv_in = 64 for cross_attn_image).
        let ma = format!("{tm}.memory_attention");
        for i in 0..4 {
            let lp = format!("{ma}.layers.{i}");
            for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                ck.put_lin(&format!("{lp}.self_attn.{p}"), TRK_HIDDEN, TRK_HIDDEN, 0.05);
            }
            ck.put_lin(
                &format!("{lp}.cross_attn_image.q_proj"),
                TRK_HIDDEN,
                TRK_HIDDEN,
                0.05,
            );
            ck.put_lin(
                &format!("{lp}.cross_attn_image.k_proj"),
                TRK_HIDDEN,
                TRK_MEM_CH,
                0.05,
            );
            ck.put_lin(
                &format!("{lp}.cross_attn_image.v_proj"),
                TRK_HIDDEN,
                TRK_MEM_CH,
                0.05,
            );
            ck.put_lin(
                &format!("{lp}.cross_attn_image.o_proj"),
                TRK_HIDDEN,
                TRK_HIDDEN,
                0.05,
            );
            for n in 1..=3 {
                ck.put_ln(&format!("{lp}.layer_norm{n}"), TRK_HIDDEN);
            }
            ck.put_lin(&format!("{lp}.linear1"), 64, TRK_HIDDEN, 0.05);
            ck.put_lin(&format!("{lp}.linear2"), TRK_HIDDEN, 64, 0.05);
        }
        ck.put_ln(&format!("{ma}.layer_norm"), TRK_HIDDEN);

        // Object pointer + temporal pos projections + mask downsample.
        let opp = format!("{tm}.object_pointer_proj");
        ck.put_lin(&format!("{opp}.proj_in"), 64, TRK_HIDDEN, 0.05);
        ck.put_lin(&format!("{opp}.layers.0"), 64, 64, 0.05);
        ck.put_lin(&format!("{opp}.proj_out"), TRK_HIDDEN, 64, 0.05);
        ck.put(format!("{tm}.no_object_pointer"), &[1, TRK_HIDDEN], 0.05);
        ck.put(
            format!("{tm}.memory_temporal_positional_encoding"),
            &[7, 1, 1, TRK_MEM_CH],
            0.05,
        );
        ck.put_lin(
            &format!("{tm}.temporal_positional_encoding_projection_layer"),
            TRK_MEM_CH,
            TRK_HIDDEN,
            0.05,
        );
        ck.put(format!("{tm}.mask_downsample.weight"), &[1, 1, 4, 4], 0.05);
        ck.put_const(format!("{tm}.mask_downsample.bias"), &[1], 0.0);
    }

    fn box_iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
        let ix1 = a[0].max(b[0]);
        let iy1 = a[1].max(b[1]);
        let ix2 = a[2].min(b[2]);
        let iy2 = a[3].min(b[3]);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
        let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
        let uni = area_a + area_b - inter;
        if uni <= 0.0 {
            1.0
        } else {
            inter / uni
        }
    }

    fn build_tiny_segmenter(
        path: &Path,
        device: &Device,
        precision: Sam3Precision,
    ) -> Sam3ImageSegmenter {
        let (v, t, g, d) = tiny_configs();
        let w = Weights::from_file_dtype(path, device, precision.compute_dtype()).unwrap();
        let mut seg = Sam3ImageSegmenter::from_weights_with_configs(&w, &v, &t, &g, &d).unwrap();
        if let Some(q) = precision.heads_quant() {
            seg.quantize_selective(q).unwrap();
        }
        seg
    }

    fn build_tiny_video_model(
        path: &Path,
        device: &Device,
        precision: Sam3Precision,
    ) -> crate::Sam3VideoModel {
        let (v, t, g, d) = tiny_configs();
        let w = Weights::from_file_dtype(path, device, precision.compute_dtype()).unwrap();
        let mut vid = crate::Sam3VideoModel::from_weights_with_configs(&w, &v, &t, &g, &d).unwrap();
        if let Some(q) = precision.heads_quant() {
            vid.quantize_selective(q).unwrap();
        }
        vid
    }

    fn assert_all_finite(t: &Tensor, label: &str) {
        let vals = t
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{label} produced non-finite values"
        );
    }

    #[test]
    fn from_weights_with_precision_accepts_cpu_fallback_and_rejects_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("sam3_mismatch.safetensors");
        let mut map = HashMap::new();
        map.insert(
            "dummy.weight".to_string(),
            Tensor::from_vec(vec![1.0f32], (1,), &Device::Cpu).unwrap(),
        );
        safetensors::save(&map, &path).unwrap();

        // 1. Genuine mismatch: BF16 weights passed with F32 / F32SelectiveQ8 must be rejected.
        let w_bf16 = Weights::from_file_dtype(&path, &Device::Cpu, DType::BF16).unwrap();
        for precision in [Sam3Precision::F32, Sam3Precision::F32SelectiveQ8] {
            match Sam3ImageSegmenter::from_weights_with_precision(&w_bf16, precision) {
                Err(CandleError::Msg(msg)) => {
                    assert!(
                        msg.contains("expects weights in F32") && msg.contains("got BF16"),
                        "segmenter {precision:?}: got {msg}"
                    );
                }
                Err(other) => panic!("expected segmenter dtype mismatch Msg, got {other:?}"),
                Ok(_) => panic!("expected segmenter dtype mismatch error"),
            }
            match crate::Sam3Tracker::from_weights_with_precision(&w_bf16, precision) {
                Err(CandleError::Msg(msg)) => {
                    assert!(
                        msg.contains("expects weights in F32") && msg.contains("got BF16"),
                        "tracker {precision:?}: got {msg}"
                    );
                }
                Err(other) => panic!("expected tracker dtype mismatch Msg, got {other:?}"),
                Ok(_) => panic!("expected tracker dtype mismatch error"),
            }
            match crate::Sam3VideoModel::from_weights_with_precision(&w_bf16, precision) {
                Err(CandleError::Msg(msg)) => {
                    assert!(
                        msg.contains("expects weights in F32") && msg.contains("got BF16"),
                        "video {precision:?}: got {msg}"
                    );
                }
                Err(other) => panic!("expected video dtype mismatch Msg, got {other:?}"),
                Ok(_) => panic!("expected video dtype mismatch error"),
            }
        }

        // 2. Paired CPU fallback (`Weights::from_file_with_precision` loads F32 on CPU for Bf16 /
        // Bf16SelectiveQ8) and explicit CPU BF16 weights must both pass the precision gate (failing
        // later on missing checkpoint keys rather than dtype mismatch).
        for precision in [Sam3Precision::Bf16, Sam3Precision::Bf16SelectiveQ8] {
            let w_paired =
                Weights::from_file_with_precision(&path, &Device::Cpu, precision).unwrap();
            assert_eq!(w_paired.dtype(), DType::F32);
            for (tag, w) in [
                ("paired_cpu_fallback", &w_paired),
                ("explicit_cpu_bf16", &w_bf16),
            ] {
                let seg_err = Sam3ImageSegmenter::from_weights_with_precision(w, precision)
                    .err()
                    .expect("dummy 1-key checkpoint fails later on missing keys");
                assert!(
                    !seg_err.to_string().contains("expects weights in"),
                    "segmenter {tag} {precision:?} unexpectedly rejected precision: {seg_err}"
                );
                let trk_err = crate::Sam3Tracker::from_weights_with_precision(w, precision)
                    .err()
                    .expect("dummy 1-key checkpoint fails later on missing keys");
                assert!(
                    !trk_err.to_string().contains("expects weights in"),
                    "tracker {tag} {precision:?} unexpectedly rejected precision: {trk_err}"
                );
                let vid_err = crate::Sam3VideoModel::from_weights_with_precision(w, precision)
                    .err()
                    .expect("dummy 1-key checkpoint fails later on missing keys");
                assert!(
                    !vid_err.to_string().contains("expects weights in"),
                    "video {tag} {precision:?} unexpectedly rejected precision: {vid_err}"
                );
            }
        }
    }

    /// OPT-24 / SW-7451 end-to-end synthetic parity proof: verifies BF16 and selective-Q8
    /// (`Bf16SelectiveQ8` / `F32SelectiveQ8`, skipping the `sc-6361` PE ViT backbone) match dense
    /// F32 with box & mask IoU >= 0.998 across both PCS and box-prompted PVS paths, cut resident
    /// weight bytes by ~2x+, and remain completely finite under `sc-6361`-scale massive ViT
    /// activations.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn synthetic_sam3_bf16_and_selective_q8_match_f32_iou_and_halve_weights() {
        let device = default_device().expect("default device");
        let (v, t, g, d) = tiny_configs();
        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("tiny_sam3.safetensors");
        write_tiny_sam3_checkpoint(&ckpt, &v, &t, &g, &d);

        let f32_seg = build_tiny_segmenter(&ckpt, &device, Sam3Precision::F32);
        let bf16_seg = build_tiny_segmenter(&ckpt, &device, Sam3Precision::Bf16);
        let bf16_sq8_seg = build_tiny_segmenter(&ckpt, &device, Sam3Precision::Bf16SelectiveQ8);
        let f32_sq8_seg = build_tiny_segmenter(&ckpt, &device, Sam3Precision::F32SelectiveQ8);

        // Weight-residency & sc-6361 backbone invariants.
        let f32_bytes = f32_seg.resident_weight_bytes();
        let bf16_bytes = bf16_seg.resident_weight_bytes();
        let bf16_sq8_bytes = bf16_sq8_seg.resident_weight_bytes();
        let f32_sq8_bytes = f32_sq8_seg.resident_weight_bytes();
        assert!(
            bf16_bytes * 100 <= f32_bytes * 58,
            "BF16 weights ({bf16_bytes}) must be ~0.5x of F32 ({f32_bytes})"
        );
        assert!(
            bf16_sq8_bytes < bf16_bytes,
            "Bf16SelectiveQ8 ({bf16_sq8_bytes}) must shrink further vs dense BF16 ({bf16_bytes})"
        );
        assert!(
            f32_sq8_bytes < f32_bytes,
            "F32SelectiveQ8 ({f32_sq8_bytes}) must shrink vs dense F32 ({f32_bytes})"
        );
        assert!(
            !bf16_sq8_seg.vision_backbone_any_quantized(),
            "sc-6361: selective Q8 must NOT quantize the PE ViT vision backbone"
        );
        assert!(
            bf16_sq8_seg.text_all_quantized() && bf16_sq8_seg.detector_any_quantized(),
            "selective Q8 must quantize text encoder and DETR projections"
        );

        // Spatially structured synthetic image (bright foreground quadrant vs dark background) so
        // binary masks have non-trivial foreground/background regions.
        let mut px_vals = Vec::with_capacity(3 * 16 * 16);
        for c in 0..3 {
            for y in 0..16 {
                for x in 0..16 {
                    let fg = (4..12).contains(&y) && (4..12).contains(&x);
                    let val = if fg {
                        0.9 - 0.1 * c as f32
                    } else {
                        -0.8 + 0.05 * ((x + y) % 3) as f32
                    };
                    px_vals.push(val);
                }
            }
        }
        let pixels = Tensor::from_vec(px_vals, (1, 3, 16, 16), &device).unwrap();
        let input_ids = Tensor::from_vec(vec![1u32, 4, 7, 2, 0, 0, 0, 0], (1, 8), &device).unwrap();
        let text_mask = [1i32, 1, 1, 1, 0, 0, 0, 0];
        let boxes = Tensor::from_vec(vec![0.5f32, 0.5, 0.5, 0.5], (1, 1, 4), &device).unwrap();
        let box_labels = [1i32];

        let f32_pcs = f32_seg.forward(&pixels, &input_ids, &text_mask).unwrap();
        let f32_pcs_inst = post_process_instances(
            &f32_pcs.pred_logits,
            &f32_pcs.pred_boxes,
            &f32_pcs.presence_logits,
            &f32_pcs.pred_masks,
            (100.0, 100.0),
            0.5,
            0.5,
        )
        .unwrap();
        assert!(
            !f32_pcs_inst.is_empty(),
            "synthetic F32 PCS must detect at least one instance"
        );

        let f32_pvs = f32_seg
            .forward_with_boxes(&pixels, &input_ids, &text_mask, &boxes, &box_labels)
            .unwrap();
        let f32_pvs_inst = post_process_instances(
            &f32_pvs.pred_logits,
            &f32_pvs.pred_boxes,
            &f32_pvs.presence_logits,
            &f32_pvs.pred_masks,
            (100.0, 100.0),
            0.5,
            0.5,
        )
        .unwrap();
        assert!(
            !f32_pvs_inst.is_empty(),
            "synthetic F32 PVS must detect at least one instance"
        );

        for (label, seg) in [
            ("bf16", &bf16_seg),
            ("bf16_selective_q8", &bf16_sq8_seg),
            ("f32_selective_q8", &f32_sq8_seg),
        ] {
            let pcs = seg.forward(&pixels, &input_ids, &text_mask).unwrap();
            assert_all_finite(&pcs.pred_logits, label);
            assert_all_finite(&pcs.pred_boxes, label);
            assert_all_finite(&pcs.pred_masks, label);
            let mask_cos = tensor_cosine(
                &f32_pcs.pred_masks.to_dtype(DType::F32).unwrap(),
                &pcs.pred_masks.to_dtype(DType::F32).unwrap(),
            );
            assert!(
                mask_cos >= 0.999,
                "{label} PCS mask logit cosine {mask_cos:.5} < 0.999"
            );
            let pcs_inst = post_process_instances(
                &pcs.pred_logits,
                &pcs.pred_boxes,
                &pcs.presence_logits,
                &pcs.pred_masks,
                (100.0, 100.0),
                0.5,
                0.5,
            )
            .unwrap();
            assert_eq!(pcs_inst.len(), f32_pcs_inst.len(), "{label} PCS count");
            for (ref_i, got_i) in f32_pcs_inst.iter().zip(&pcs_inst) {
                assert_eq!(got_i.query, ref_i.query, "{label} PCS query index");
                let b_iou = box_iou_xyxy(ref_i.box_xyxy, got_i.box_xyxy);
                let m_iou = tensor_iou(&ref_i.mask, &got_i.mask);
                assert!(
                    b_iou >= 0.998,
                    "{label} PCS query {} box IoU {b_iou:.5} < 0.998",
                    ref_i.query
                );
                assert!(
                    m_iou >= 0.998,
                    "{label} PCS query {} mask IoU {m_iou:.5} < 0.998",
                    ref_i.query
                );
            }

            let pvs = seg
                .forward_with_boxes(&pixels, &input_ids, &text_mask, &boxes, &box_labels)
                .unwrap();
            assert_all_finite(&pvs.pred_masks, label);
            let pvs_inst = post_process_instances(
                &pvs.pred_logits,
                &pvs.pred_boxes,
                &pvs.presence_logits,
                &pvs.pred_masks,
                (100.0, 100.0),
                0.5,
                0.5,
            )
            .unwrap();
            assert_eq!(pvs_inst.len(), f32_pvs_inst.len(), "{label} PVS count");
            for (ref_i, got_i) in f32_pvs_inst.iter().zip(&pvs_inst) {
                let b_iou = box_iou_xyxy(ref_i.box_xyxy, got_i.box_xyxy);
                let m_iou = tensor_iou(&ref_i.mask, &got_i.mask);
                assert!(
                    b_iou >= 0.998,
                    "{label} PVS query {} box IoU {b_iou:.5} < 0.998",
                    ref_i.query
                );
                assert!(
                    m_iou >= 0.998,
                    "{label} PVS query {} mask IoU {m_iou:.5} < 0.998",
                    ref_i.query
                );
            }
        }

        // sc-6361 massive-activation stress test: scale=1e4 input spikes that would overflow
        // GGUF f16 q8_1 block scales in a quantized ViT backbone remain finite and >= 0.998 IoU
        // in both Bf16 and Bf16SelectiveQ8 because BF16 preserves F32's 8-bit exponent range and
        // selective Q8 leaves the ViT backbone dense.
        let massive_pixels = pixels.affine(10_000.0, 0.0).unwrap();
        let f32_massive = f32_seg
            .segment(
                &massive_pixels,
                &input_ids,
                &text_mask,
                (100.0, 100.0),
                0.5,
                0.5,
            )
            .unwrap();
        assert!(
            !f32_massive.is_empty(),
            "synthetic F32 massive-activation stress test must detect at least one instance"
        );
        for (label, seg) in [("bf16", &bf16_seg), ("bf16_selective_q8", &bf16_sq8_seg)] {
            let got = seg
                .segment(
                    &massive_pixels,
                    &input_ids,
                    &text_mask,
                    (100.0, 100.0),
                    0.5,
                    0.5,
                )
                .unwrap();
            assert_eq!(got.len(), f32_massive.len(), "{label} massive-act count");
            for (r, g_inst) in f32_massive.iter().zip(&got) {
                let b_iou = box_iou_xyxy(r.box_xyxy, g_inst.box_xyxy);
                let m_iou = tensor_iou(&r.mask, &g_inst.mask);
                assert!(
                    b_iou >= 0.998 && m_iou >= 0.998,
                    "{label} massive-act parity failed: box_iou={b_iou:.5} mask_iou={m_iou:.5}"
                );
            }
        }

        // Sam3Tracker & Sam3VideoModel BF16 + Bf16SelectiveQ8 forward parity and shared-backbone
        // non-double-counting resident_weight_bytes() verification.
        let f32_vid = build_tiny_video_model(&ckpt, &device, Sam3Precision::F32);
        let bf16_vid = build_tiny_video_model(&ckpt, &device, Sam3Precision::Bf16);
        let bf16_sq8_vid = build_tiny_video_model(&ckpt, &device, Sam3Precision::Bf16SelectiveQ8);

        for (label, vid, expected_dtype) in [
            ("f32", &f32_vid, DType::F32),
            ("bf16", &bf16_vid, DType::BF16),
            ("bf16_selective_q8", &bf16_sq8_vid, DType::BF16),
        ] {
            assert_eq!(vid.compute_dtype(), expected_dtype, "{label} video dtype");
            assert_eq!(
                vid.tracker().compute_dtype(),
                expected_dtype,
                "{label} tracker dtype"
            );
            let seg_bb = vid.segmenter().vision_backbone_arc();
            let trk_bb = vid.tracker().backbone_arc();
            assert!(
                Arc::ptr_eq(&seg_bb, &trk_bb),
                "{label} video model must share one PE backbone Arc between segmenter and tracker"
            );
            let bb_bytes = seg_bb.resident_weight_bytes() as u64;
            assert!(bb_bytes > 0, "{label} backbone bytes must be non-zero");
            assert_eq!(
                vid.resident_weight_bytes() + bb_bytes,
                vid.segmenter().resident_weight_bytes() + vid.tracker().resident_weight_bytes(),
                "{label} video resident_weight_bytes() must count shared backbone exactly once"
            );
        }

        let f32_vid_bytes = f32_vid.resident_weight_bytes();
        let bf16_vid_bytes = bf16_vid.resident_weight_bytes();
        let bf16_sq8_vid_bytes = bf16_sq8_vid.resident_weight_bytes();
        assert!(
            bf16_vid_bytes * 100 <= f32_vid_bytes * 58,
            "BF16 video weights ({bf16_vid_bytes}) must be ~0.5x of F32 ({f32_vid_bytes})"
        );
        assert!(
            bf16_sq8_vid_bytes < bf16_vid_bytes,
            "Bf16SelectiveQ8 video weights ({bf16_sq8_vid_bytes}) must shrink vs dense BF16 ({bf16_vid_bytes})"
        );
        assert!(
            bf16_vid.tracker().resident_weight_bytes() * 100
                <= f32_vid.tracker().resident_weight_bytes() * 58,
            "BF16 tracker weights must be ~0.5x of F32"
        );
        assert!(
            bf16_sq8_vid.tracker().resident_weight_bytes()
                < bf16_vid.tracker().resident_weight_bytes(),
            "Bf16SelectiveQ8 tracker weights must shrink vs dense BF16"
        );
        assert!(
            !bf16_sq8_vid.segmenter().vision_backbone_any_quantized(),
            "sc-6361: video Bf16SelectiveQ8 must NOT quantize the shared PE ViT backbone"
        );
        assert!(
            bf16_sq8_vid.tracker().heads_quantized(),
            "video Bf16SelectiveQ8 must quantize tracker head projections"
        );

        let trk_box = [252.0f32, 252.0, 756.0, 756.0];
        let f32_trk_mask = f32_vid.tracker().segment(&pixels, trk_box).unwrap();
        assert_all_finite(&f32_trk_mask.low_res, "f32_tracker");
        let f32_trk_bin = f32_trk_mask
            .low_res
            .gt(0f64)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let f32_trk_fg = f32_trk_bin.sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(
            f32_trk_fg > 0.0,
            "synthetic F32 tracker mask must have non-empty foreground"
        );

        let (f32_emb, _) = f32_vid.tracker().encode_frame(&pixels).unwrap();
        let g_sz = f32_emb.dim(1).unwrap();
        let seq = g_sz * g_sz;
        let mem_feat_f32 = det_tensor(&[seq, 1, 64], 901, 0.2)
            .to_device(&device)
            .unwrap();
        let mem_pos_f32 = det_tensor(&[seq, 1, 64], 902, 0.2)
            .to_device(&device)
            .unwrap();
        let obj_ptr_f32 = det_tensor(&[1, 256], 903, 0.2).to_device(&device).unwrap();
        let f32_pos = f32_vid.tracker().frame_position_encoding(g_sz).unwrap();
        let f32_cond = f32_vid
            .tracker()
            .prepare_memory_conditioned_features(
                &f32_emb.reshape((seq, 1, 256)).unwrap(),
                &f32_pos,
                &[(0, mem_feat_f32.clone(), mem_pos_f32.clone())],
                &[(1, obj_ptr_f32.clone())],
                16,
            )
            .unwrap();
        let f32_ptr = f32_vid
            .tracker()
            .compute_object_pointer(&obj_ptr_f32, 1.0)
            .unwrap();
        assert_all_finite(&f32_cond, "f32_tracker_mem_attn");
        assert_all_finite(&f32_ptr, "f32_tracker_obj_ptr");

        for (label, vid) in [("bf16", &bf16_vid), ("bf16_selective_q8", &bf16_sq8_vid)] {
            let trk = vid.tracker();
            let got_mask = trk.segment(&pixels, trk_box).unwrap();
            assert_all_finite(&got_mask.low_res, label);
            assert!(
                got_mask.iou.is_finite() && got_mask.object_score.is_finite(),
                "{label} tracker scalar outputs must be finite"
            );
            let trk_cos = tensor_cosine(&f32_trk_mask.low_res, &got_mask.low_res);
            let got_bin = got_mask
                .low_res
                .gt(0f64)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            let trk_iou = tensor_iou(&f32_trk_bin, &got_bin);
            assert!(
                trk_cos >= 0.999 && trk_iou >= 0.998,
                "{label} tracker segment parity failed: cos={trk_cos:.5} iou={trk_iou:.5}"
            );

            let (emb, _) = trk.encode_frame(&pixels).unwrap();
            let pos = trk.frame_position_encoding(g_sz).unwrap();
            let dtype = trk.compute_dtype();
            let cond = trk
                .prepare_memory_conditioned_features(
                    &emb.reshape((seq, 1, 256)).unwrap(),
                    &pos,
                    &[(
                        0,
                        mem_feat_f32.to_dtype(dtype).unwrap(),
                        mem_pos_f32.to_dtype(dtype).unwrap(),
                    )],
                    &[(1, obj_ptr_f32.to_dtype(dtype).unwrap())],
                    16,
                )
                .unwrap();
            let ptr = trk
                .compute_object_pointer(&obj_ptr_f32.to_dtype(dtype).unwrap(), 1.0)
                .unwrap();
            assert_all_finite(&cond, label);
            assert_all_finite(&ptr, label);
            let cond_cos = tensor_cosine(&f32_cond, &cond.to_dtype(DType::F32).unwrap());
            let ptr_cos = tensor_cosine(&f32_ptr, &ptr.to_dtype(DType::F32).unwrap());
            assert!(
                cond_cos >= 0.999 && ptr_cos >= 0.999,
                "{label} tracker memory/pointer parity failed: cond_cos={cond_cos:.5} ptr_cos={ptr_cos:.5}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED model::tests::synthetic_sam3_bf16_and_selective_q8_match_f32_iou_and_halve_weights"
        );
    }
}
