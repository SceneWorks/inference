//! CLIP ViT vision tower facade backed by the shared L2
//! [`candle_gen::towers::clip_vision::ClipVisionTower`] (`SW-7004`).

use candle_core::{DType, Tensor};

use candle_gen::towers::clip_vision::{
    check_layer_count as shared_check_layer_count, ClipVisionConfig, ClipVisionHead,
    ClipVisionLayout, ClipVisionTower, CLIP_VISION_LN_EPS,
};
use candle_gen::Result;

use crate::weights::Weights;

/// CLIP vision tower config preserving SDXL's public field layout.
#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub patch: usize,
    pub image_size: usize,
    pub num_channels: usize,
    pub quick_gelu: bool,
}

impl VisionConfig {
    pub fn vit_h_14() -> Self {
        Self {
            hidden: 1280,
            num_layers: 32,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            quick_gelu: false,
        }
    }

    pub fn vit_l_14() -> Self {
        Self {
            hidden: 1024,
            num_layers: 24,
            num_heads: 16,
            patch: 14,
            image_size: 224,
            num_channels: 3,
            quick_gelu: true,
        }
    }

    pub fn vit_l_14_336() -> Self {
        Self {
            hidden: 1024,
            num_layers: 24,
            num_heads: 16,
            patch: 14,
            image_size: 336,
            num_channels: 3,
            quick_gelu: true,
        }
    }

    pub fn num_positions(&self) -> usize {
        let grid = self.image_size / self.patch;
        grid * grid + 1
    }

    fn to_shared(&self) -> ClipVisionConfig {
        ClipVisionConfig {
            hidden: self.hidden,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            patch: self.patch,
            image_size: self.image_size,
            num_channels: self.num_channels,
            mlp_dim: None,
            ln_eps: CLIP_VISION_LN_EPS,
            quick_gelu: self.quick_gelu,
            n_layers_used: None,
            layout: ClipVisionLayout::Hf,
            head: ClipVisionHead::None,
            attn_f32: true,
        }
    }
}

/// A loaded CLIP ViT vision tower backed by [`candle_gen::towers::clip_vision::ClipVisionTower`].
pub struct ClipVisionEncoder {
    tower: ClipVisionTower,
}

impl ClipVisionEncoder {
    pub fn from_weights(w: &Weights, cfg: &VisionConfig) -> Result<Self> {
        Ok(Self {
            tower: ClipVisionTower::from_weights(w, &cfg.to_shared())?,
        })
    }

    pub fn penultimate(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.tower.penultimate(pixel_values)
    }

    pub fn last_hidden(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.tower.last_hidden(pixel_values)
    }

    pub fn dtype(&self) -> DType {
        self.tower.dtype()
    }
}

/// Reject a vision-encoder checkpoint whose `vision_model.encoder.layers.{n}` count disagrees with `cfg`.
pub fn check_layer_count(w: &Weights, cfg: &VisionConfig) -> Result<()> {
    shared_check_layer_count(w, &cfg.to_shared())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    fn tiny_weights(cfg: &VisionConfig, dev: &Device) -> Weights {
        let mut m: HashMap<String, Tensor> = HashMap::new();
        let randn = |shape: &[usize]| Tensor::randn(0f32, 1f32, shape, dev).unwrap();
        let p = "vision_model";
        m.insert(
            format!("{p}.embeddings.patch_embedding.weight"),
            randn(&[cfg.hidden, cfg.num_channels, cfg.patch, cfg.patch]),
        );
        m.insert(
            format!("{p}.embeddings.class_embedding"),
            randn(&[cfg.hidden]),
        );
        m.insert(
            format!("{p}.embeddings.position_embedding.weight"),
            randn(&[cfg.num_positions(), cfg.hidden]),
        );
        m.insert(format!("{p}.pre_layrnorm.weight"), randn(&[cfg.hidden]));
        m.insert(format!("{p}.pre_layrnorm.bias"), randn(&[cfg.hidden]));
        let inner = cfg.hidden;
        let mlp = cfg.hidden * 4;
        for i in 0..cfg.num_layers {
            let l = format!("{p}.encoder.layers.{i}");
            for ln in ["layer_norm1", "layer_norm2"] {
                m.insert(format!("{l}.{ln}.weight"), randn(&[cfg.hidden]));
                m.insert(format!("{l}.{ln}.bias"), randn(&[cfg.hidden]));
            }
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                m.insert(
                    format!("{l}.self_attn.{proj}.weight"),
                    randn(&[inner, cfg.hidden]),
                );
                m.insert(format!("{l}.self_attn.{proj}.bias"), randn(&[inner]));
            }
            m.insert(format!("{l}.mlp.fc1.weight"), randn(&[mlp, cfg.hidden]));
            m.insert(format!("{l}.mlp.fc1.bias"), randn(&[mlp]));
            m.insert(format!("{l}.mlp.fc2.weight"), randn(&[cfg.hidden, mlp]));
            m.insert(format!("{l}.mlp.fc2.bias"), randn(&[cfg.hidden]));
        }
        Weights::from_map(m)
    }

    #[test]
    fn num_positions_matches_grid() {
        assert_eq!(VisionConfig::vit_h_14().num_positions(), 257);
        assert_eq!(VisionConfig::vit_l_14().num_positions(), 257);
        assert_eq!(VisionConfig::vit_l_14_336().num_positions(), 577);
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn penultimate_shape_and_finite() {
        let dev = Device::Cpu;
        let cfg = VisionConfig {
            hidden: 32,
            num_layers: 3,
            num_heads: 4,
            patch: 2,
            image_size: 8,
            num_channels: 3,
            quick_gelu: false,
        };
        let w = tiny_weights(&cfg, &dev);
        check_layer_count(&w, &cfg).unwrap();
        let enc = ClipVisionEncoder::from_weights(&w, &cfg).unwrap();
        let px = Tensor::randn(0f32, 1f32, (2, 3, 8, 8), &dev).unwrap();
        let out = enc.penultimate(&px).unwrap();
        assert_eq!(out.dims(), &[2, cfg.num_positions(), cfg.hidden]);
        let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "penultimate not finite");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vision_encoder::tests::penultimate_shape_and_finite"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn last_hidden_runs_full_tower() {
        let dev = Device::Cpu;
        let cfg = VisionConfig {
            hidden: 32,
            num_layers: 3,
            num_heads: 4,
            patch: 2,
            image_size: 8,
            num_channels: 3,
            quick_gelu: true,
        };
        let w = tiny_weights(&cfg, &dev);
        let enc = ClipVisionEncoder::from_weights(&w, &cfg).unwrap();
        let px = Tensor::randn(0f32, 1f32, (1, 3, 8, 8), &dev).unwrap();
        let last = enc.last_hidden(&px).unwrap();
        assert_eq!(last.dims(), &[1, cfg.num_positions(), cfg.hidden]);
        let lv = last.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(lv.iter().all(|v| v.is_finite()), "last_hidden not finite");
        let penult = enc.penultimate(&px).unwrap();
        let pv = penult.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let max_diff = lv
            .iter()
            .zip(&pv)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "last_hidden should differ from penultimate"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vision_encoder::tests::last_hidden_runs_full_tower"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn quick_gelu_variant_forwards() {
        let dev = Device::Cpu;
        let cfg = VisionConfig {
            hidden: 16,
            num_layers: 2,
            num_heads: 2,
            patch: 2,
            image_size: 4,
            num_channels: 3,
            quick_gelu: true,
        };
        let w = tiny_weights(&cfg, &dev);
        let enc = ClipVisionEncoder::from_weights(&w, &cfg).unwrap();
        let px = Tensor::randn(0f32, 1f32, (1, 3, 4, 4), &dev).unwrap();
        let out = enc.penultimate(&px).unwrap();
        assert_eq!(out.dims(), &[1, cfg.num_positions(), cfg.hidden]);
        assert!(out
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED vision_encoder::tests::quick_gelu_variant_forwards"
        );
    }

    #[test]
    fn check_layer_count_rejects_mismatch() {
        let dev = Device::Cpu;
        let cfg = VisionConfig {
            hidden: 8,
            num_layers: 2,
            num_heads: 2,
            patch: 2,
            image_size: 4,
            num_channels: 3,
            quick_gelu: false,
        };
        let w = tiny_weights(&cfg, &dev);
        let wrong = VisionConfig {
            num_layers: 4,
            ..cfg.clone()
        };
        assert!(check_layer_count(&w, &wrong).is_err());
        assert!(check_layer_count(&w, &cfg).is_ok());
    }
}
