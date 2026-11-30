//! Qwen-Image causal-Conv3d VAE — thin facade delegating to the shared
//! [`mlx_gen::codecs::WanCausal3d`] codec (`ENG-10` / `COMP-2` / `MEM-1` / `DEC-7`).
//!
//! Preserves inherent / [`LatentDecoder`] NCTHW I/O (returning 5-D `[B, 3, 1, 8·H, 8·W]` from
//! decode and `[B, 16, 1, H/8, W/8]` from encode), pre-upsample / upsample-tail split (`sc-11747` /
//! `sc-19753`), iOS execution quanta, and rank-preserving [`LatentCodec`] delegation (`BACK-4`).

pub mod blocks;

use mlx_rs::Array;

use mlx_gen::codecs::wan_causal3d::{WanCausal3d, WanCausal3dConfig};
use mlx_gen::codecs::LatentCodec;
use mlx_gen::gen_core::latent_codec::TilingLaw;
use mlx_gen::gen_core::LatentSpace;
use mlx_gen::tiling::TilingConfig;
#[cfg(test)]
use mlx_gen::tiling::VaeTiling;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, LatentDecoder, Result};

pub use mlx_gen::codecs::wan_causal3d::{
    final_normalize_bytes, tile_fold_bytes, WanDecoder as Decoder3D, WanEncoder as Encoder3D,
    DECODE_FINAL_NORMALIZE_QUANTUM, DECODE_HEAD_QUANTUM, DECODE_OUTPUT_QUANTUM,
    DECODE_TILE_FOLD_QUANTUM,
};
#[cfg(test)]
use mlx_gen::codecs::wan_causal3d::{ncthw, DeadStageBuffers};

/// The Qwen-Image VAE: `encode` (image → scaled 16-ch latent) and `decode` (latent → image),
/// backed by [`WanCausal3d`].
pub struct QwenVae {
    codec: WanCausal3d,
}

impl QwenVae {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        Ok(Self {
            codec: WanCausal3d::from_weights(w, WanCausal3dConfig::qwen_image())?,
        })
    }

    /// Access the underlying shared [`WanCausal3d`] codec.
    pub fn codec(&self) -> &WanCausal3d {
        &self.codec
    }

    /// 16-ch latent (NCHW or NCTHW) → image `(B, 3, 1, H, W)`. Denormalizes by `std`/`mean`.
    pub fn decode(&self, latents: &Array) -> Result<Array> {
        self.codec.decode_ncthw(latents)
    }

    /// The decode **head** at LATENT resolution: denormalize (`·std + mean`) → `post_quant_conv` →
    /// decoder `conv_in` → mid-block.
    pub fn decode_pre_upsample(&self, latents: &Array) -> Result<Array> {
        self.codec.decode_pre_upsample(latents)
    }

    /// The decode head quantum's body over a 5-D latent.
    #[cfg(test)]
    pub(super) fn decode_head(&self, l: &Array) -> Result<Array> {
        self.codec.decode_head_qwen(l)
    }

    /// Bytes [`Self::decode_head`] allocates over an `[B, 16, T, H, W]` latent.
    #[cfg(test)]
    pub(super) fn head_quantum_bytes(&self, l: [u64; 5], eb: u64) -> u64 {
        self.codec.head_quantum_bytes(l, eb)
    }

    /// The decode **upsample tail**: `up_blocks → norm_out → SiLU → conv_out`.
    pub fn decode_upsample_tail(&self, head: &Array) -> Result<Array> {
        self.codec.decode_upsample_tail(head)
    }

    /// **Tiled** decode for a memory-bounded large-image decode (`sc-11747` / `sc-19753`).
    pub fn decode_tiled(
        &self,
        latents: &Array,
        cfg: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        self.codec.decode_ncthw_tiled(latents, cfg, cancel)
    }

    /// Image `(B, 3, H, W)` (or NCTHW) → scaled 16-ch latent `(B, 16, 1, H/8, W/8)`.
    pub fn encode(&self, image: &Array) -> Result<Array> {
        self.codec.encode_qwen_ncthw(image)
    }

    /// Every decode quantum's counted scratch for a `[B, 16, F, H, W]` latent at `element_bytes`.
    pub fn decode_quanta(
        &self,
        latent: [u64; 5],
        tiling: Option<&TilingConfig>,
        attention: mlx_gen::attention::AttentionPlan<'_>,
        element_bytes: u64,
    ) -> Vec<(&'static str, u64)> {
        self.codec
            .decode_quanta(latent, tiling, attention, element_bytes)
    }

    /// The attention plan an iOS decode runs the mid-block attention under.
    pub fn ios_decode_attention_plan() -> mlx_gen::attention::AttentionPlan<'static> {
        WanCausal3d::ios_decode_attention_plan()
    }
}

impl AsRef<WanCausal3d> for QwenVae {
    fn as_ref(&self) -> &WanCausal3d {
        &self.codec
    }
}

impl LatentCodec for QwenVae {
    fn latent_space(&self) -> Option<&LatentSpace> {
        self.codec.latent_space()
    }

    fn tiling_law(&self) -> &TilingLaw {
        self.codec.tiling_law()
    }

    fn supports_encode(&self) -> bool {
        self.codec.supports_encode()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        LatentCodec::decode(&self.codec, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::decode_tiled(&self.codec, latents, tiling, cancel)
    }

    fn encode(&self, image: &Array) -> Result<Array> {
        LatentCodec::encode(&self.codec, image)
    }

    fn encode_tiled(
        &self,
        image: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        LatentCodec::encode_tiled(&self.codec, image, tiling, cancel)
    }
}

/// The native decoder for the Qwen-Image latent space (the behavior-preserving default of the
/// PiD decode seam, sc-7844). Returns 5-D `[B, 3, 1, 8·H, 8·W]` matching [`QwenVae::decode`].
impl LatentDecoder for QwenVae {
    fn input_latent_space(&self) -> Option<&LatentSpace> {
        self.latent_space()
    }

    fn decode(&self, latents: &Array) -> Result<Array> {
        QwenVae::decode(self, latents)
    }

    fn decode_tiled(
        &self,
        latents: &Array,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        QwenVae::decode_tiled(self, latents, tiling, cancel)
    }
}

#[cfg(test)]
mod tiled_cancel_tests {
    use super::*;

    #[test]
    fn pre_cancel_wins_for_firing_and_non_firing_plans_before_validation() {
        let malformed = Array::from_slice(&[1.0f32], &[1]);
        let cancel = CancelFlag::new();
        cancel.cancel();
        for cfg in [
            TilingConfig::spatial_only(8, 2),
            TilingConfig::spatial_only(4096, 64),
        ] {
            let plan = cfg.plan(VaeTiling::QWEN_IMAGE, 1, 8, 8);
            assert!(matches!(
                mlx_gen::vae_tiling::tiled_decode(
                    &malformed,
                    &plan,
                    [2, 3, 4],
                    Some(&cancel),
                    |_| unreachable!()
                ),
                Err(mlx_gen::Error::Canceled)
            ));
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "../../../mlx-gen-iris/tests/common/metal_guard.rs"]
mod quantum_metal_guard;

/// iOS bounded-quantum guards on the Qwen-Image VAE decode (the Anima/Qwen/Krea decode path), on a
/// structurally faithful synthetic VAE (the real 4 up-blocks × 3 resnets, 3 upsamplers, mid
/// resnet/attention/resnet) at a narrow width, through the CPU diagnostic fixture. Every test
/// re-executes itself in a CPU-pinned child with Metal made fatal.
#[cfg(all(test, target_os = "macos"))]
mod quantum_tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    use mlx_gen::ios_quantum::{
        take_refusal, with_cpu_diagnostic_headroom, with_cpu_diagnostic_observer, QuantumEvent,
        PROCESS_RESERVE_BYTES,
    };

    use super::blocks::{DECODE_ATTENTION_QUANTUM, DECODE_RESNET_QUANTUM, DECODE_UPSAMPLE_QUANTUM};
    use super::*;

    const CHILD: &str = "QWEN_VAE_IOS_QUANTUM_CPU_CHILD";
    const AMPLE: u64 = 1 << 34;

    fn in_cpu_child(name: &str) -> bool {
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!("vae::quantum_tests::{name}"),
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("IOS_CAPTURE_IN_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success(), "CPU child for {name} failed");
            return false;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(super::quantum_metal_guard::forbid_metal());
        assert!(super::quantum_metal_guard::metal_forbidden());
        true
    }

    fn values(shape: &[i32], phase: f32, scale: f32) -> Array {
        let count = shape.iter().product::<i32>();
        let data = (0..count)
            .map(|i| ((i as f32 + phase) * 0.071).sin() * scale)
            .collect::<Vec<_>>();
        Array::from_slice(&data, shape)
    }

    /// A synthetic Qwen-Image VAE at decoder width `c` (the encoder half is required by
    /// `QwenVae::from_weights` but unused).
    fn vae(c: i32) -> QwenVae {
        let mut t: HashMap<String, Array> = HashMap::new();
        let phase = std::cell::Cell::new(0.0f32);
        let next = || {
            phase.set(phase.get() + 1.0);
            phase.get()
        };
        let conv3d = |t: &mut HashMap<String, Array>, p: &str, i: i32, o: i32, k: i32| {
            let ph = next();
            t.insert(
                format!("{p}.conv3d.weight"),
                values(&[o, k, k, k, i], ph, 0.09),
            );
            t.insert(format!("{p}.conv3d.bias"), values(&[o], ph + 0.5, 0.01));
        };
        let norm = |t: &mut HashMap<String, Array>, key: String| {
            t.insert(key, Array::from_slice(&vec![1.0f32; c as usize], &[c]));
        };
        let resnet = |t: &mut HashMap<String, Array>, p: &str| {
            norm(t, format!("{p}.norm1.weight"));
            conv3d(t, &format!("{p}.conv1"), c, c, 3);
            norm(t, format!("{p}.norm2.weight"));
            conv3d(t, &format!("{p}.conv2"), c, c, 3);
        };
        let resample = |t: &mut HashMap<String, Array>, p: &str, ph: f32| {
            t.insert(
                format!("{p}.resample_conv.weight"),
                values(&[c, 3, 3, c], ph, 0.09),
            );
            t.insert(format!("{p}.resample_conv.bias"), values(&[c], ph, 0.01));
        };
        let attn = |t: &mut HashMap<String, Array>, p: &str| {
            norm(t, format!("{p}.norm.weight"));
            t.insert(
                format!("{p}.to_qkv.weight"),
                values(&[3 * c, 1, 1, c], 11.0, 0.25),
            );
            t.insert(format!("{p}.to_qkv.bias"), values(&[3 * c], 12.0, 0.02));
            t.insert(
                format!("{p}.proj.weight"),
                values(&[c, 1, 1, c], 13.0, 0.25),
            );
            t.insert(format!("{p}.proj.bias"), values(&[c], 14.0, 0.02));
        };
        for side in ["decoder", "encoder"] {
            resnet(&mut t, &format!("{side}.mid_block.resnets.0"));
            attn(&mut t, &format!("{side}.mid_block.attentions.0"));
            resnet(&mut t, &format!("{side}.mid_block.resnets.1"));
            norm(&mut t, format!("{side}.norm_out.weight"));
        }
        conv3d(&mut t, "decoder.conv_in", 16, c, 3);
        for block in 0..4 {
            for r in 0..3 {
                resnet(&mut t, &format!("decoder.up_block{block}.resnets.{r}"));
            }
            if block < 3 {
                resample(
                    &mut t,
                    &format!("decoder.up_block{block}.upsamplers.0"),
                    80.0,
                );
            }
        }
        conv3d(&mut t, "decoder.conv_out", c, 3, 3);
        conv3d(&mut t, "encoder.conv_in", 3, c, 3);
        for block in 0..4 {
            for r in 0..2 {
                resnet(&mut t, &format!("encoder.down_blocks.{block}.resnets.{r}"));
            }
            if block < 3 {
                resample(
                    &mut t,
                    &format!("encoder.down_blocks.{block}.downsamplers.0"),
                    150.0,
                );
            }
        }
        conv3d(&mut t, "encoder.conv_out", c, 32, 3);
        conv3d(&mut t, "quant_conv", 32, 32, 1);
        conv3d(&mut t, "post_quant_conv", 16, 16, 1);
        QwenVae::from_weights(&Weights::from_map(t)).unwrap()
    }

    fn latents(hw: i32) -> Array {
        values(&[1, 16, 1, hw, hw], 0.3, 1.0)
    }

    fn observed(
        headroom: u64,
        body: impl FnOnce() -> Result<Array>,
    ) -> (Result<Array>, Vec<QuantumEvent>) {
        let events = Rc::new(RefCell::new(Vec::new()));
        let sink = events.clone();
        let result = with_cpu_diagnostic_headroom(headroom, || {
            with_cpu_diagnostic_observer(move |e| sink.borrow_mut().push(e.clone()), body)
        });
        let events = events.borrow().clone();
        (result, events)
    }

    fn assert_checked_before_synchronized(events: &[QuantumEvent]) {
        assert!(
            events.len().is_multiple_of(2),
            "unpaired quantum events: {events:?}"
        );
        for pair in events.chunks(2) {
            match pair {
                [QuantumEvent::Checked { label: c, .. }, QuantumEvent::Synchronized { label: s, .. }] =>
                {
                    assert_eq!(c, s, "{events:?}")
                }
                _ => panic!("a quantum was not checked before it synchronized: {events:?}"),
            }
        }
    }

    fn checks(events: &[QuantumEvent]) -> Vec<(String, u64)> {
        events
            .iter()
            .filter_map(|e| match e {
                QuantumEvent::Checked { label, scratch } => Some((label.clone(), *scratch)),
                QuantumEvent::Synchronized { .. } => None,
            })
            .collect()
    }

    fn count(events: &[QuantumEvent], label: &str) -> usize {
        checks(events).iter().filter(|(l, _)| l == label).count()
    }

    fn bytes(a: &Array) -> Vec<f32> {
        a.eval().unwrap();
        a.as_slice::<f32>().to_vec()
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn decode_stages_are_guarded_quanta() {
        if !in_cpu_child("decode_stages_are_guarded_quanta") {
            return;
        }
        let vae = vae(8);
        let latent = latents(4);
        let run = || vae.decode(&latent);

        let host = bytes(&run().unwrap());
        let (guarded, events) = observed(AMPLE, run);
        let guarded = guarded.unwrap();
        assert_eq!(guarded.shape(), &[1, 3, 1, 32, 32]);
        assert_eq!(bytes(&guarded), host, "guards changed numerics");
        assert_checked_before_synchronized(&events);
        assert_eq!(count(&events, DECODE_HEAD_QUANTUM), 1);
        assert_eq!(count(&events, DECODE_RESNET_QUANTUM), 2 + 4 * 3);
        assert_eq!(count(&events, DECODE_ATTENTION_QUANTUM), 1);
        assert_eq!(count(&events, DECODE_UPSAMPLE_QUANTUM), 3);
        assert_eq!(count(&events, DECODE_OUTPUT_QUANTUM), 1);
        assert_eq!(
            checks(&events).len(),
            20,
            "one check per decode stage: {events:?}"
        );

        // Refusal before construction at the first quantum.
        take_refusal();
        let (refused, refused_events) = observed(0, run);
        assert!(refused.is_err());
        assert_eq!(take_refusal().unwrap().label, DECODE_HEAD_QUANTUM);
        assert!(refused_events.is_empty(), "{refused_events:?}");

        // Admit every quantum before the first one whose scratch exceeds all earlier ones; that one
        // refuses and nothing at or past it runs.
        let all = checks(&events);
        let index = (1..all.len())
            .find(|&i| all[i].1 > all[..i].iter().map(|c| c.1).max().unwrap())
            .unwrap();
        let admitted = all[..index].iter().map(|c| c.1).max().unwrap();
        let (refused, partial) = observed(admitted + PROCESS_RESERVE_BYTES, run);
        assert!(refused.is_err());
        let refusal = take_refusal().unwrap();
        assert_eq!((refusal.label, refusal.scratch_bytes), all[index].clone());
        assert_checked_before_synchronized(&partial);
        assert_eq!(partial.len(), 2 * index, "{partial:?}");
        crate::model_inference_device::record_model_inference_device();
        println!(
            "MODEL_INFERENCE_BODY_COMPLETED vae::quantum_tests::decode_stages_are_guarded_quanta"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiled_decode_tiles_are_guarded_quanta() {
        if !in_cpu_child("tiled_decode_tiles_are_guarded_quanta") {
            return;
        }
        let vae = vae(8);
        let latent = latents(8);
        let tiling = TilingConfig::spatial_only(32, 8);
        assert!(tiling.needs_tiling(VaeTiling::QWEN_IMAGE, 1, 8, 8));
        let plan = tiling.plan(VaeTiling::QWEN_IMAGE, 1, 8, 8);
        let tiles = plan.t.len() * plan.h.len() * plan.w.len();
        assert!(tiles > 1, "fixture must genuinely tile");
        let run = || vae.decode_tiled(&latent, &tiling, None);

        let host = bytes(&run().unwrap());
        let (guarded, events) = observed(AMPLE, run);
        let guarded = guarded.unwrap();
        assert_eq!(guarded.shape(), &[1, 3, 1, 64, 64]);
        assert_eq!(bytes(&guarded), host, "guards changed numerics");
        assert_checked_before_synchronized(&events);
        assert_eq!(count(&events, DECODE_TILE_FOLD_QUANTUM), tiles);
        // The tail's stages run once per tile; the head and mid-block once.
        assert_eq!(count(&events, DECODE_UPSAMPLE_QUANTUM), 3 * tiles);
        assert_eq!(count(&events, DECODE_OUTPUT_QUANTUM), tiles);
        assert_eq!(count(&events, DECODE_HEAD_QUANTUM), 1);
        assert_eq!(count(&events, DECODE_ATTENTION_QUANTUM), 1);
        let all = checks(&events);
        assert_eq!(
            all.last().map(|c| c.0.as_str()),
            Some(DECODE_FINAL_NORMALIZE_QUANTUM),
            "finalization is checked after the last fold: {events:?}"
        );
        assert_eq!(count(&events, DECODE_FINAL_NORMALIZE_QUANTUM), 1);

        take_refusal();
        let (refused, refused_events) = observed(0, run);
        assert!(refused.is_err());
        assert_eq!(take_refusal().unwrap().label, DECODE_HEAD_QUANTUM);
        assert!(refused_events.is_empty(), "{refused_events:?}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::quantum_tests::tiled_decode_tiles_are_guarded_quanta");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn decode_scratch_grows_with_latent_extent_and_loaded_width() {
        if !in_cpu_child("decode_scratch_grows_with_latent_extent_and_loaded_width") {
            return;
        }
        let first = |c: i32, hw: i32, label: &str| {
            let vae = vae(c);
            let latent = latents(hw);
            let (result, events) = observed(AMPLE, || vae.decode(&latent));
            result.unwrap();
            checks(&events)
                .into_iter()
                .find(|(l, _)| l == label)
                .unwrap()
                .1
        };
        // The first mid-block resnet at latent extent: exactly its counted bytes.
        let vae8 = vae(8);
        let (resnet, _, _) = vae8.codec().decoder().mid_block().parts();
        assert_eq!(
            first(8, 4, DECODE_RESNET_QUANTUM),
            resnet.quantum_bytes([1, 8, 1, 4, 4], 4)
        );
        assert!(first(8, 8, DECODE_RESNET_QUANTUM) > first(8, 4, DECODE_RESNET_QUANTUM));
        assert!(first(12, 4, DECODE_RESNET_QUANTUM) > first(8, 4, DECODE_RESNET_QUANTUM));
        // An upsampler is priced at its doubled output extent.
        let up = vae8.codec().decoder().stages()[0]
            .upsample
            .as_ref()
            .unwrap();
        assert_eq!(
            first(8, 4, DECODE_UPSAMPLE_QUANTUM),
            up.quantum_bytes([1, 8, 1, 4, 4], 4)
        );
        assert!(first(8, 8, DECODE_ATTENTION_QUANTUM) > first(8, 4, DECODE_ATTENTION_QUANTUM));
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::quantum_tests::decode_scratch_grows_with_latent_extent_and_loaded_width");
    }

    /// The shape-only decode-quantum predictor matches what a decode actually checks: the exact
    /// sequence for a single-pass decode, and every label's largest check for a tiled one.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn decode_quanta_predicts_the_checked_scratch() {
        if !in_cpu_child("decode_quanta_predicts_the_checked_scratch") {
            return;
        }
        let vae = vae(8);
        let plan = QwenVae::ios_decode_attention_plan();
        let latent = latents(8);
        let (result, events) = observed(AMPLE, || vae.decode(&latent));
        result.unwrap();
        let predicted = vae.decode_quanta([1, 16, 1, 8, 8], None, plan, 4);
        let predicted: Vec<(String, u64)> = predicted
            .into_iter()
            .map(|(l, b)| (l.to_string(), b))
            .collect();
        assert_eq!(checks(&events), predicted);

        let tiling = TilingConfig::spatial_only(32, 8);
        let (result, events) = observed(AMPLE, || vae.decode_tiled(&latent, &tiling, None));
        result.unwrap();
        let predicted = vae.decode_quanta([1, 16, 1, 8, 8], Some(&tiling), plan, 4);
        let largest = |list: &[(String, u64)], label: &str| {
            list.iter().filter(|(l, _)| l == label).map(|c| c.1).max()
        };
        let predicted: Vec<(String, u64)> = predicted
            .into_iter()
            .map(|(l, b)| (l.to_string(), b))
            .collect();
        let observed_checks = checks(&events);
        for label in [
            DECODE_HEAD_QUANTUM,
            DECODE_RESNET_QUANTUM,
            DECODE_ATTENTION_QUANTUM,
            DECODE_UPSAMPLE_QUANTUM,
            DECODE_OUTPUT_QUANTUM,
            DECODE_TILE_FOLD_QUANTUM,
            DECODE_FINAL_NORMALIZE_QUANTUM,
        ] {
            assert_eq!(
                largest(&observed_checks, label),
                largest(&predicted, label),
                "{label}"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::quantum_tests::decode_quanta_predicts_the_checked_scratch");
    }

    /// MLX's peak while `body` runs, above what was live before it (inputs pre-materialized):
    /// the worst of three runs, since MLX's CPU stream retires buffers asynchronously and one
    /// quantum's peak varies run to run.
    fn measured(body: impl Fn() -> Result<Array>) -> u64 {
        (0..MEASURE_RUNS)
            .map(|_| mlx_gen::ios_quantum::measured_peak_bytes(|| Ok(vec![body()?])).unwrap())
            .max()
            .unwrap()
    }

    /// Runs per measurement; each proof takes the worst (largest) peak.
    const MEASURE_RUNS: usize = 3;

    /// The largest ratio any counted VAE formula may hold over its measured peak.
    const MAX_RATIO: f64 = 1.5;

    /// Every decode quantum type's counted formula, proven against MLX's measured peak on the REAL
    /// stage modules at a shape where activations dominate the (pre-materialized, used-in-place)
    /// weights: head, resnet, attention (unchunked and query-chunked), upsample and output.
    #[test]
    #[ignore = "expensive fixture capture; run through the selected iOS capture workflow"]
    fn decode_stage_formulas_track_the_measured_peak() {
        if !in_cpu_child("decode_stage_formulas_track_the_measured_peak") {
            return;
        }
        let c = 32;
        let vae = vae(c);
        let hw = 16;
        let latent = latents(hw);
        let x = values(&[1, c, 1, hw, hw], 0.7, 1.0);
        let shape = [1, c as u64, 1, hw as u64, hw as u64];
        let ratios = std::cell::RefCell::new(Vec::new());
        let prove = |label: &str, formula: u64, measured: u64| {
            println!(
                "{label}: formula {formula} B, measured {measured} B, ratio {:.3}",
                formula as f64 / measured as f64
            );
            mlx_gen::ios_quantum::assert_tracks_measured(label, formula, measured, MAX_RATIO);
            ratios.borrow_mut().push(label.to_string());
        };

        prove(
            DECODE_HEAD_QUANTUM,
            vae.head_quantum_bytes(ncthw(&latent), 4),
            measured(|| vae.decode_head(&latent)),
        );
        let (resnet, attn, _) = vae.codec().decoder().mid_block().parts();
        prove(
            DECODE_RESNET_QUANTUM,
            resnet.quantum_bytes(shape, 4),
            measured(|| resnet.forward(&x, vae.codec().config(), DeadStageBuffers::Keep)),
        );
        let unbounded = mlx_gen::attention::AttentionPlan::UNBOUNDED;
        prove(
            "Qwen VAE decode attention (unchunked)",
            mlx_gen::ios_quantum::attention_block_bytes(attn.quantum_geometry(shape, 4, unbounded)),
            measured(|| attn.forward_bounded(&x, unbounded)),
        );
        let tokens = (hw * hw) as u64;
        let chunked = mlx_gen::attention::AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(tokens * tokens / 4, true),
        );
        let geometry = attn.quantum_geometry(shape, 4, chunked);
        assert_eq!(
            geometry.query_rows,
            tokens / 4,
            "the fixture must genuinely chunk"
        );
        prove(
            "Qwen VAE decode attention (chunked)",
            mlx_gen::ios_quantum::attention_block_bytes(geometry),
            measured(|| attn.forward_bounded(&x, chunked)),
        );
        let up = vae.codec().decoder().stages()[0].upsample.as_ref().unwrap();
        prove(
            DECODE_UPSAMPLE_QUANTUM,
            up.quantum_bytes(shape, 4),
            measured(|| up.forward_upsample(&x, true, false, vae.codec().config())),
        );
        prove(
            DECODE_OUTPUT_QUANTUM,
            vae.codec().decoder().output_quantum_bytes(shape, 4),
            measured(|| {
                vae.codec()
                    .decoder()
                    .forward_output(&x, vae.codec().config())
            }),
        );
        // The causal 3-D convolution every stage formula sums, on its own: a narrow (3-channel)
        // and a full-width (C-channel) conv, whose padded staging copy and im2col buffer are each
        // one page-rounded allocation (`allocated_tensor_bytes`); the exact byte count
        // under-prices them at these extents.
        let act = values(&[1, c, 1, hw, hw], 0.3, 1.0);
        act.eval().unwrap();
        prove(
            "Qwen VAE causal conv (3 channels out)",
            vae.codec().decoder().head().conv().quantum_bytes(shape, 4),
            measured(|| vae.codec().decoder().head().conv().forward(&act, None)),
        );
        prove(
            "Qwen VAE causal conv (C channels out)",
            resnet.conv1().quantum_bytes(shape, 4),
            measured(|| resnet.conv1().forward(&act, None)),
        );
        assert_eq!(ratios.borrow().len(), 8);
        eprintln!("IOS_CAPTURE_BODY_COMPLETED vae::quantum_tests::decode_stage_formulas_track_the_measured_peak");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::quantum_tests::decode_stage_formulas_track_the_measured_peak");
    }

    /// The query-chunked mid-block attention computes the same attention as the historical single
    /// call (each query row's softmax is over every key either way), checked on CPU; the unbounded
    /// plan IS the historical single call, and a decode off device takes it.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn chunked_decode_attention_matches_the_single_call() {
        if !in_cpu_child("chunked_decode_attention_matches_the_single_call") {
            return;
        }
        let c = 16;
        let vae = vae(c);
        let (_, attn, _) = vae.codec().decoder().mid_block().parts();
        let x = values(&[1, c, 1, 12, 12], 0.4, 1.5);
        // The historical path is one SDPA call: `forward` is `forward_bounded(UNBOUNDED)`, whose
        // unbounded branch is that single `scaled_dot_product_attention` (no chunk loop).
        mlx_gen::attention::reset_chunk_count();
        let single = bytes(&attn.forward(&x).unwrap());
        assert_eq!(mlx_gen::attention::last_chunk_count(), 1);
        // 144 tokens, 1000 scores per chunk -> 6 query rows per chunk, 24 chunks.
        let chunked_plan = mlx_gen::attention::AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(1000, true),
        );
        let chunked = bytes(&attn.forward_bounded(&x, chunked_plan).unwrap());
        assert_eq!(mlx_gen::attention::last_chunk_count(), 24);
        let max_abs = single
            .iter()
            .zip(&chunked)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = single.iter().map(|a| a.abs()).fold(0f32, f32::max);
        println!("chunked vs single: max |delta| {max_abs:e} over max |x| {scale}");
        assert!(max_abs <= 1e-5 * scale.max(1.0), "max |delta| {max_abs}");

        // The decode routes through the chunked plan exactly when the iOS quanta are live: a 72 x 72
        // latent (5184 tokens) chunks at DECODE_ATTENTION_SCORE_ELEMENTS, and the decode under the
        // fixture still matches the host (single-call) decode.
        let vae = self::vae(4);
        let big = latents(72);
        mlx_gen::attention::reset_chunk_count();
        let host = bytes(&vae.decode(&big).unwrap());
        assert_eq!(
            mlx_gen::attention::last_chunk_count(),
            1,
            "off device the decode attention is the single historical call"
        );
        let (guarded, events) = observed(AMPLE, || vae.decode(&big));
        let guarded = bytes(&guarded.unwrap());
        assert!(
            mlx_gen::attention::last_chunk_count() > 1,
            "under the iOS quanta the decode attention is query-chunked"
        );
        assert_eq!(count(&events, DECODE_ATTENTION_QUANTUM), 1);
        // ... and is priced per chunk: the checked scratch is the chunked geometry's.
        let (_, attn, _) = vae.codec().decoder().mid_block().parts();
        let plan = mlx_gen::attention::AttentionPlan::budgeted(
            mlx_gen::attention::AttentionBudget::from_score_elements(
                super::blocks::DECODE_ATTENTION_SCORE_ELEMENTS,
                true,
            ),
        );
        let geometry = attn.quantum_geometry([1, 4, 1, 72, 72], 4, plan);
        assert!(geometry.query_rows < 5184, "{geometry:?}");
        let attention_scratch = checks(&events)
            .into_iter()
            .find(|(l, _)| l == DECODE_ATTENTION_QUANTUM)
            .unwrap()
            .1;
        assert_eq!(
            attention_scratch,
            mlx_gen::ios_quantum::attention_block_bytes(geometry)
        );
        let max_abs = host
            .iter()
            .zip(&guarded)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("iOS (chunked) vs host decode at 72x72 latent: max |delta| {max_abs:e}");
        assert!(max_abs <= 1e-4, "max |delta| {max_abs}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED vae::quantum_tests::chunked_decode_attention_matches_the_single_call");
    }

    /// The tile fold and the final normalization are the shared tiling loop's own quanta: each is
    /// measured in situ, between its pre-construction check and its synchronization, and its
    /// counted formula proven against that peak.
    #[test]
    #[ignore = "expensive fixture capture; run through the selected iOS capture workflow"]
    fn tile_fold_formula_tracks_the_measured_peak() {
        if !in_cpu_child("tile_fold_formula_tracks_the_measured_peak") {
            return;
        }
        let vae = vae(4);
        let latent = latents(16);
        let tiling = TilingConfig::spatial_only(64, 16);
        assert!(tiling.needs_tiling(VaeTiling::QWEN_IMAGE, 1, 16, 16));
        // One in-situ decode per run; each fold's peak is the worst of the runs (MLX's CPU stream
        // retires buffers asynchronously, so one quantum's peak varies run to run).
        let run_once = || {
            let peaks: Rc<RefCell<Vec<(String, u64, u64)>>> = Rc::new(RefCell::new(Vec::new()));
            let sink = peaks.clone();
            let baseline = std::cell::Cell::new(0u64);
            let result = with_cpu_diagnostic_headroom(AMPLE, || {
                with_cpu_diagnostic_observer(
                    move |e| match e {
                        QuantumEvent::Checked { label, scratch }
                            if label == DECODE_TILE_FOLD_QUANTUM
                                || label == DECODE_FINAL_NORMALIZE_QUANTUM =>
                        {
                            mlx_rs::memory::clear_cache();
                            baseline.set(mlx_rs::memory::get_active_memory() as u64);
                            mlx_rs::memory::reset_peak_memory();
                            sink.borrow_mut().push((label.clone(), *scratch, 0));
                        }
                        QuantumEvent::Synchronized { label, .. }
                            if label == DECODE_TILE_FOLD_QUANTUM
                                || label == DECODE_FINAL_NORMALIZE_QUANTUM =>
                        {
                            let peak = mlx_rs::memory::get_peak_memory() as u64;
                            if let Some(last) = sink.borrow_mut().last_mut() {
                                last.2 = peak.saturating_sub(baseline.get());
                            }
                        }
                        _ => {}
                    },
                    || vae.decode_tiled(&latent, &tiling, None),
                )
            });
            result.unwrap();
            peaks.take()
        };
        let mut peaks = run_once();
        for _ in 1..MEASURE_RUNS {
            let again = run_once();
            assert_eq!(again.len(), peaks.len(), "every run folds the same tiles");
            for (worst, p) in peaks.iter_mut().zip(again) {
                assert_eq!(
                    (&worst.0, worst.1),
                    (&p.0, p.1),
                    "same quantum, same formula"
                );
                worst.2 = worst.2.max(p.2);
            }
        }
        assert!(
            peaks.len() > 2,
            "the fixture must fold several tiles: {peaks:?}"
        );
        for (label, formula, measured) in peaks.iter() {
            println!(
                "{label}: formula {formula} B, measured {measured} B, ratio {:.3}",
                *formula as f64 / (*measured).max(1) as f64
            );
        }
        let largest = |label: &str| {
            peaks
                .iter()
                .filter(|p| p.0 == label)
                .max_by_key(|p| p.2)
                .cloned()
                .unwrap()
        };
        for label in [DECODE_TILE_FOLD_QUANTUM, DECODE_FINAL_NORMALIZE_QUANTUM] {
            let (_, formula, measured) = largest(label);
            // Every fold must stay under its formula; the largest must be tracked within MAX_RATIO.
            for p in peaks.iter().filter(|p| p.0 == label) {
                assert!(
                    p.1 >= p.2,
                    "{label}: formula {} below measured {}",
                    p.1,
                    p.2
                );
            }
            mlx_gen::ios_quantum::assert_tracks_measured(label, formula, measured, MAX_RATIO);
        }
        eprintln!("IOS_CAPTURE_BODY_COMPLETED vae::quantum_tests::tile_fold_formula_tracks_the_measured_peak");
    }
}
