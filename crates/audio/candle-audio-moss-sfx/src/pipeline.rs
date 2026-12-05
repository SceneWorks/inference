//! The assembled MOSS-SoundEffect synthesis pipeline (sc-12841): Qwen3 text encode →
//! flow-matching DiT denoise (CFG) → continuous DAC VAE decode — the reference
//! `MossSoundEffectPipeline.__call__` / `WanAudioPipeline.__call__` flow.
//!
//! ## Duration and the denoise window
//!
//! The reference **always** denoises a fixed window of `max_inference_seconds` (30 s) latents and
//! crops the decoded waveform to the requested `seconds`:
//!
//! ```text
//!   full_seconds     = int(max_inference_seconds or self.max_inference_seconds)   # → 30
//!   num_samples_full = sample_rate * full_seconds                                 # denoised
//!   audio            = audio[:, :, :int(sample_rate * seconds)]                   # cropped
//! ```
//!
//! `max_inference_seconds` is a per-call *override* that defaults to `None`, so the shipped
//! default window is the model's full 30 s regardless of the requested duration. The duration
//! conditioning is purely textual (the `" duration: {seconds:.1}s"` prompt suffix).
//!
//! This port previously shortened the window to `ceil(seconds)` so a 4-second clip cost a
//! 4-second denoise. That is **not** the reference default, and it is not a safe optimization:
//! the DiT is trained on the full-length latent sequence, so a short window puts it far out of
//! distribution. The velocity field it then predicts is wrong, CFG multiplies that error by
//! `cfg_scale` (`v = v_neg + s·(v_pos − v_neg)`, so 4.0 triples the unconditional term's
//! contribution), and an accurate solve converges onto a degenerate solution that the VAE decodes
//! to a −74 dBFS residual floor. A *coarse* solve accidentally stepped over the degeneracy, which
//! is why the 30-step conformance test passed while the shipped default of 100 steps produced
//! silence. Measured, 3 s request: crest 11.2 dB at a 3 s window vs 26.7 dB at the full window.
//!
//! The window is therefore always the model's `max_inference_seconds`. This costs a full-length
//! denoise for every clip — the price the reference pays for correctness.
//!
//! ## Determinism
//!
//! The only stochastic input is the initial noise, drawn host-side from a seeded `StdRng`
//! (standard-normal), so the same request + seed re-synthesizes byte-identically on the same
//! backend (the gen-core seed law). Cross-framework noise parity with torch's Philox is not a
//! goal.

use std::path::{Path, PathBuf};

use candle_audio::candle_core::{DType, Device, Tensor};
use candle_audio::gen_core::safetensors_shards::{
    resolve_safetensors_shards, snapshot_shard_roots,
};
use candle_audio::gen_core::{CancelFlag, Progress};
use candle_audio::runner::{run_tensor_flow_euler, EulerUpdateOp};
use candle_audio::{AudioError, Result};
use candle_nn::VarBuilder;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use tokenizers::Tokenizer;

use crate::config::SnapshotConfig;
use crate::dit::DiT;
use crate::qwen3::Qwen3Encoder;
use crate::sampler::FlowMatchSchedule;
use crate::text::{clean_prompt, tokenize, with_duration_suffix, TEXT_LEN};
use crate::vae::{DacDecoder, HOP_LENGTH, VAE_FILE};

/// Sampling knobs of one synthesis request (defaults are the reference call defaults).
#[derive(Debug, Clone)]
pub struct SynthesisParams {
    /// Requested output duration in seconds (reference default 10.0), rounded to 0.1 s.
    pub seconds: f32,
    /// Flow-matching solver steps (reference default 100).
    pub steps: usize,
    /// Classifier-free guidance scale (reference default 4.0; 1.0 disables the negative pass).
    pub cfg_scale: f32,
    /// Flow-match sigma shift (reference default 5.0 — the scheduler config value).
    pub sigma_shift: Option<f64>,
    /// Negative prompt ("" — the reference default — encodes to the all-zero context).
    pub negative_prompt: String,
    /// Noise seed.
    pub seed: u64,
}

pub const DEFAULT_SECONDS: f32 = 10.0;
pub const DEFAULT_STEPS: usize = 100;
pub const DEFAULT_CFG_SCALE: f32 = 4.0;

fn configured_full_window_seconds(max_inference_seconds: u32) -> u32 {
    max_inference_seconds.max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SynthesisGeometry {
    denoise_seconds: u32,
    requested_samples: usize,
}

fn synthesis_geometry(
    denoise_seconds: u32,
    sample_rate: u32,
    requested_seconds: f32,
) -> SynthesisGeometry {
    SynthesisGeometry {
        denoise_seconds,
        requested_samples: ((sample_rate as f64) * requested_seconds as f64).round() as usize,
    }
}

fn crop_decoded_audio(mut samples: Vec<f32>, requested_samples: usize) -> Vec<f32> {
    samples.truncate(requested_samples);
    samples
}

/// The loaded pipeline (all components resident, f32).
pub struct MossSfxPipeline {
    pub config: SnapshotConfig,
    tokenizer: Tokenizer,
    text_encoder: Qwen3Encoder,
    dit: DiT,
    vae: DacDecoder,
    device: Device,
}

/// Enumerate the text-encoder safetensors shards via `model.safetensors.index.json` (falling
/// back to the single-file layout when no index exists).
fn text_encoder_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let roots = snapshot_shard_roots(dir).map_err(|e| AudioError::Msg(e.to_string()))?;
    resolve_safetensors_shards(dir, "model", &roots).map_err(|e| AudioError::Msg(e.to_string()))
}

fn mmap_text_encoder_shards(shards: &[PathBuf], device: &Device) -> Result<VarBuilder<'static>> {
    let plan = crate::weight_plan::moss_sfx_weight_plan();
    let cancel = candle_audio::gen_core::CancelFlag::new();
    let mut hooks = candle_audio::weight_plan::NoopLifecycleHooks;
    let (vb, _receipt) = candle_audio::weight_plan::execute_audio_checkpoint_lifecycle(
        &plan,
        "text_encoder",
        shards,
        None,
        &cancel,
        &mut hooks,
        || {
            candle_audio::weights::mmap_var_builder(shards, DType::F32, device)
                .map_err(AudioError::from)
        },
    )
    .map_err(|e| AudioError::Msg(format!("mmap text encoder shards: {e}")))?;
    Ok(vb)
}

impl MossSfxPipeline {
    /// Load every component from a pinned snapshot directory. All weights are converted to
    /// f32 (the compute dtype of the CPU-first audio lane; the bf16 text encoder and f32 DiT
    /// both land on the same dtype).
    pub fn from_snapshot(root: &Path, device: &Device) -> Result<Self> {
        let config = SnapshotConfig::from_snapshot(root)?;

        let tokenizer_path = root.join("tokenizer/tokenizer.json");
        let tokenizer = candle_audio::gen_core::__model_input_reader!(
            Tokenizer::from_file(&tokenizer_path),
            "candle-audio-moss-sfx::pipeline::MossSfxPipeline::from_snapshot/tokenizer",
            Tokenizer,
            &tokenizer_path,
            |path| Tokenizer::from_file(path)
        )
        .map_err(|e| AudioError::Msg(format!("load {}: {e}", tokenizer_path.display())))?;

        let shards = text_encoder_shards(&root.join("text_encoder"))?;
        let vb = mmap_text_encoder_shards(&shards, device)?;
        let text_encoder = crate::qwen3::load(&config.text_encoder, vb)
            .map_err(|e| AudioError::Msg(format!("build qwen3 text encoder: {e}")))?;

        let dit_path = root.join("transformer/diffusion_pytorch_model.safetensors");
        let plan = crate::weight_plan::moss_sfx_weight_plan();
        let cancel = candle_audio::gen_core::CancelFlag::new();
        let mut hooks = candle_audio::weight_plan::NoopLifecycleHooks;
        let (vb, _receipt) = candle_audio::weight_plan::execute_audio_checkpoint_lifecycle(
            &plan,
            "dit",
            std::slice::from_ref(&dit_path),
            None,
            &cancel,
            &mut hooks,
            || {
                candle_audio::weights::mmap_var_builder(
                    std::slice::from_ref(&dit_path),
                    DType::F32,
                    device,
                )
                .map_err(AudioError::from)
            },
        )
        .map_err(|e| AudioError::Msg(format!("mmap {}: {e}", dit_path.display())))?;
        let dit = DiT::new(&config.dit, vb)
            .map_err(|e| AudioError::Msg(format!("build audio DiT: {e}")))?;
        if config.dit.in_dim != crate::vae::LATENT_DIM {
            return Err(AudioError::Msg(format!(
                "moss-sfx: DiT in_dim {} != VAE latent dim {}",
                config.dit.in_dim,
                crate::vae::LATENT_DIM
            )));
        }

        let vae = DacDecoder::load(&root.join("vae").join(VAE_FILE), device)?;

        Ok(Self {
            config,
            tokenizer,
            text_encoder,
            dit,
            vae,
            device: device.clone(),
        })
    }

    /// Encode one prompt to the DiT text context `[1, TEXT_LEN, text_dim]`: cleaned +
    /// tokenized (truncated to [`TEXT_LEN`]), Qwen3 last-hidden-states for the valid rows,
    /// zero rows after — the reference's padded-then-zeroed context, computed unpadded (causal
    /// attention makes the valid rows identical; see `crate::text`).
    fn encode_context(&self, prompt: &str) -> Result<Tensor> {
        let cleaned = clean_prompt(prompt);
        let ids = tokenize(&self.tokenizer, &cleaned)?;
        let text_dim = self.config.text_encoder.hidden_size;
        if ids.is_empty() {
            return Ok(Tensor::zeros(
                (1, TEXT_LEN, text_dim),
                DType::F32,
                &self.device,
            )?);
        }
        let valid = self.text_encoder.encode(&ids)?; // [1, n, text_dim]
        let n = valid.dims3().map_err(AudioError::from)?.1;
        if n >= TEXT_LEN {
            return Ok(valid.narrow(1, 0, TEXT_LEN)?);
        }
        let pad = Tensor::zeros((1, TEXT_LEN - n, text_dim), DType::F32, &self.device)?;
        Ok(Tensor::cat(&[&valid, &pad], 1)?)
    }

    /// Seeded standard-normal initial latents `[1, latent_dim, latent_len]`.
    fn seeded_noise(&self, latent_len: usize, seed: u64) -> Result<Tensor> {
        let n = self.config.dit.in_dim * latent_len;
        candle_audio::execution::runtime(&self.device, DType::F32);
        let mut rng = StdRng::seed_from_u64(candle_audio::execution::seed(
            "moss-sfx/pipeline.rs",
            "rand-0.9-StdRng",
            seed,
        ));
        let noise: Vec<f32> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
        Ok(Tensor::from_vec(
            noise,
            (1, self.config.dit.in_dim, latent_len),
            &self.device,
        )?)
    }

    /// The configured full denoise window in whole seconds. Requested output duration does not
    /// enter this seam; it controls only the post-decode crop.
    pub fn full_window_seconds(&self) -> u32 {
        configured_full_window_seconds(self.config.index.max_inference_seconds)
    }

    /// Compatibility wrapper for the original public API. The argument was always deliberately
    /// ignored: MOSS-SFX denoises the configured full window and crops only after decoding.
    pub fn window_seconds(&self, _requested_seconds: f32) -> u32 {
        self.full_window_seconds()
    }

    /// Resolve synthesis geometry and record the window policy for execution evidence.
    pub(crate) fn resolve_geometry(&self, seconds: f32) -> Result<(f32, usize, usize)> {
        let sample_rate = self.config.index.sample_rate;
        let rounded = crate::text::round_seconds(seconds);
        if rounded <= 0.0 {
            return Err(AudioError::Msg(format!(
                "moss-sfx: seconds must be > 0 after 0.1 s rounding (got {rounded})"
            )));
        }
        let geometry = synthesis_geometry(self.full_window_seconds(), sample_rate, rounded);
        candle_audio::execution::policy(
            "sfx-window",
            serde_json::json!({
                "rounded_seconds_bits": rounded.to_bits(),
                "full_window_seconds": geometry.denoise_seconds,
                "requested_samples": geometry.requested_samples,
            }),
        );
        let latent_len = geometry.denoise_seconds as usize * sample_rate as usize / HOP_LENGTH;
        Ok((rounded, latent_len, geometry.requested_samples))
    }

    /// Encode positive and (when CFG is active or requested) negative prompt embeddings under the
    /// universal prompt-encoding lifecycle.
    pub(crate) fn encode_prompts(
        &self,
        prompt: &str,
        rounded_seconds: f32,
        params: &SynthesisParams,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(crate::dit::ContextKv, Option<crate::dit::ContextKv>)> {
        self.encode_prompts_with_neg(prompt, rounded_seconds, params, false, on_progress)
    }

    /// Encode positive and negative prompt embeddings, optionally forcing negative prompt encoding
    /// when a chained pass overrides guidance away from `1.0`.
    pub(crate) fn encode_prompts_with_neg(
        &self,
        prompt: &str,
        rounded_seconds: f32,
        params: &SynthesisParams,
        require_neg: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(crate::dit::ContextKv, Option<crate::dit::ContextKv>)> {
        candle_audio::gen_core::with_prompt_encoding(on_progress, || {
            let positive = with_duration_suffix(prompt, rounded_seconds);
            let ctx_pos = self.dit.embed_context(&self.encode_context(&positive)?)?;
            let use_cfg = params.cfg_scale != 1.0 || require_neg;
            let ctx_neg = if use_cfg {
                Some(
                    self.dit
                        .embed_context(&self.encode_context(&params.negative_prompt)?)?,
                )
            } else {
                None
            };
            Ok((ctx_pos, ctx_neg))
        })
    }

    /// Seeded standard-normal initial latents for a planned denoise trajectory.
    pub(crate) fn init_latents(&self, latent_len: usize, seed: u64) -> Result<Tensor> {
        self.seeded_noise(latent_len, seed)
    }

    /// Run the shared flow-matching Euler denoising loop via `candle_audio::runner`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn denoise_latents(
        &self,
        latents: Tensor,
        latent_len: usize,
        ctx_pos: &crate::dit::ContextKv,
        ctx_neg: Option<&crate::dit::ContextKv>,
        params: &SynthesisParams,
        on_progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let schedule =
            FlowMatchSchedule::new(&self.config.scheduler, params.steps, params.sigma_shift);
        let (cos, sin) = self.dit.rope(latent_len, &self.device)?;

        candle_audio::execution::sampling(
            "flow-match-euler",
            serde_json::json!({"steps": schedule.num_steps()}),
        );
        candle_audio::execution::policy(
            "synthesis",
            serde_json::json!({
                "seconds_bits": params.seconds.to_bits(),
                "latent_length": latent_len,
                "cfg_bits": params.cfg_scale.to_bits(),
                "num_train_timesteps": self.config.scheduler.num_train_timesteps,
            }),
        );
        let evals_per_step = if ctx_neg.is_some() { 2 } else { 1 };
        let (final_latents, _state) = run_tensor_flow_euler(
            "moss_sfx_flow_euler",
            "flow-match-euler",
            schedule.as_shared(),
            EulerUpdateOp::AffineDt,
            evals_per_step,
            latents,
            params.seed,
            cancel,
            on_progress,
            |_k, cur, t, cancel| {
                let probe = || cancel.is_cancelled();
                let active_op = candle_audio::runner::active_audio_pass_guidance_operator();
                let non_plain_op = active_op.filter(|&op| {
                    op != candle_audio::gen_core::guidance::GuidanceOperator::PlainCfg
                });
                let step_cfg =
                    candle_audio::runner::resolve_active_chained_audio_guidance(params.cfg_scale);
                let v_pos = self
                    .dit
                    .forward(cur, t, ctx_pos, &cos, &sin, &probe)?
                    .ok_or(AudioError::Canceled)?;
                if step_cfg != 1.0 {
                    let Some(ctx_neg) = ctx_neg else {
                        return Err(AudioError::from(
                            candle_audio::gen_core::Error::Unsupported(format!(
                                "moss_sfx_v2: chained pass requested guidance={step_cfg} != 1.0, \
                                 but negative prompt context was not encoded"
                            )),
                        ));
                    };
                    let v_neg = self
                        .dit
                        .forward(cur, t, ctx_neg, &cos, &sin, &probe)?
                        .ok_or(AudioError::Canceled)?;
                    if non_plain_op.is_some() {
                        candle_audio::runner::combine_active_audio_guidance(
                            candle_audio::gen_core::guidance::GuidanceOperator::PlainCfg,
                            &v_pos,
                            Some(&v_neg),
                            candle_audio::gen_core::guidance::GuidanceCombineParams::new(
                                step_cfg,
                                v_pos.dims(),
                            ),
                        )
                    } else {
                        // v = v_neg + s·(v_pos − v_neg)
                        Ok((&v_neg + (v_pos - &v_neg)?.affine(step_cfg as f64, 0.0)?)?)
                    }
                } else if let Some(op) = non_plain_op {
                    Err(AudioError::from(
                        candle_audio::gen_core::Error::Unsupported(format!(
                            "moss_sfx_v2: chained pass guidance_operator {:?} requires guidance != 1.0 (got {step_cfg})",
                            op.name()
                        )),
                    ))
                } else {
                    Ok(v_pos)
                }
            },
        )?;
        Ok(final_latents)
    }

    /// Decode final latents through the continuous DAC VAE and crop to the requested sample count.
    pub(crate) fn decode_audio(
        &self,
        latents: &Tensor,
        requested_samples: usize,
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(AudioError::Canceled);
        }
        let probe = || cancel.is_cancelled();
        let audio = self
            .vae
            .decode(latents, &probe)?
            .ok_or(AudioError::Canceled)?; // [1, 1, window·sr]
        let full: Vec<f32> = audio.flatten_all()?.to_vec1::<f32>()?;
        Ok(crop_decoded_audio(full, requested_samples))
    }

    /// Synthesize one clip. `on_progress` receives standard [`Progress`] events (`EncodingPrompt`,
    /// `PromptEncodingComplete`, `Step { current, total }` for `1..=steps`, and `Decoding`);
    /// `cancel` is polled before every solver step, between DiT blocks, and inside the VAE decode
    /// stages, returning the typed [`AudioError::Canceled`].
    pub fn synthesize(
        &self,
        prompt: &str,
        params: &SynthesisParams,
        on_progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>> {
        let (rounded, latent_len, requested_samples) = self.resolve_geometry(params.seconds)?;
        if cancel.is_cancelled() {
            return Err(AudioError::Canceled);
        }
        let (ctx_pos, ctx_neg) = self.encode_prompts(prompt, rounded, params, on_progress)?;
        let initial = self.init_latents(latent_len, params.seed)?;
        let latents = self.denoise_latents(
            initial,
            latent_len,
            &ctx_pos,
            ctx_neg.as_ref(),
            params,
            on_progress,
            cancel,
        )?;
        on_progress(Progress::Decoding);
        self.decode_audio(&latents, requested_samples, cancel)
    }

    /// Complete this native call with same-attempt execution metadata, retaining its original output.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_with_execution_report(
        &self,
        prompt: &str,
        params: &SynthesisParams,
        on_progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> Result<candle_audio::execution::CompletedNative<Vec<f32>>> {
        let is_canceled = || cancel.is_cancelled();
        candle_audio::execution::capture_native(
            &crate::model::descriptor(),
            &is_canceled,
            || {
                self.synthesize(
                    prompt,
                    params,
                    &mut |value| candle_audio::execution::callback(|| on_progress(value)),
                    cancel,
                )
            },
            |value| {
                Some(candle_audio::execution::NativeOutput::pcm(
                    value,
                    self.config.index.sample_rate,
                    1,
                ))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        configured_full_window_seconds, crop_decoded_audio, synthesis_geometry, SynthesisGeometry,
    };
    use super::{mmap_text_encoder_shards, text_encoder_shards};
    use candle_audio::candle_core::Device;
    use std::path::Path;

    fn shard_fixture(path: &Path) {
        let header = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    fn shard_index(dir: &Path, name: &str) {
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({"weight_map": {"x": name}}).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn text_encoder_shard_loader_rejects_invalid_entries_before_mmap() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("text_encoder");
        std::fs::create_dir(&dir).unwrap();
        shard_fixture(&dir.join("model.safetensors"));
        shard_index(&dir, "model.safetensors");
        let shards = text_encoder_shards(&dir).unwrap();
        assert_eq!(
            mmap_text_encoder_shards(&shards, &Device::Cpu)
                .unwrap()
                .get((1,), "x")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1.0]
        );

        std::fs::create_dir(dir.join("nested")).unwrap();
        shard_fixture(&dir.join("nested/part.bin"));
        shard_index(&dir, "nested/part.bin");
        let nested = text_encoder_shards(&dir).unwrap();
        assert_eq!(
            mmap_text_encoder_shards(&nested, &Device::Cpu)
                .unwrap()
                .get((1,), "x")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1.0]
        );

        for name in [
            "../outside.safetensors",
            "/tmp/outside.safetensors",
            "missing.safetensors",
        ] {
            shard_index(&dir, name);
            assert!(text_encoder_shards(&dir).is_err(), "{name}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = temp.path().join("outside.safetensors");
            shard_fixture(&outside);
            symlink(&outside, dir.join("external.safetensors")).unwrap();
            shard_index(&dir, "external.safetensors");
            assert!(text_encoder_shards(&dir)
                .unwrap_err()
                .to_string()
                .contains("outside authorized"));

            let fifo = dir.join("pipe.safetensors");
            assert!(std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success());
            shard_index(&dir, "pipe.safetensors");
            assert!(text_encoder_shards(&dir)
                .unwrap_err()
                .to_string()
                .contains("not a regular file"));

            let repository = temp.path().join("models--org--moss");
            let cache_dir = repository.join("snapshots/revision/text_encoder");
            let blobs = repository.join("blobs");
            std::fs::create_dir_all(&cache_dir).unwrap();
            std::fs::create_dir(&blobs).unwrap();
            shard_fixture(&blobs.join("digest"));
            symlink("../../../blobs/digest", cache_dir.join("model.safetensors")).unwrap();
            shard_index(&cache_dir, "model.safetensors");
            let shards = text_encoder_shards(&cache_dir).unwrap();
            assert_eq!(
                mmap_text_encoder_shards(&shards, &Device::Cpu)
                    .unwrap()
                    .get((1,), "x")
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                vec![1.0]
            );
        }
    }

    #[test]
    fn denoise_window_is_configured_full_window_not_requested_crop() {
        assert_eq!(
            synthesis_geometry(30, 48_000, 4.0),
            SynthesisGeometry {
                denoise_seconds: 30,
                requested_samples: 4 * 48_000,
            }
        );
        assert_eq!(configured_full_window_seconds(0), 1);

        let decoded = vec![0.0_f32; 30 * 48_000];
        let allocation = decoded.as_ptr();
        let cropped = crop_decoded_audio(decoded, 4 * 48_000);
        assert_eq!(cropped.len(), 4 * 48_000);
        assert_eq!(cropped.as_ptr(), allocation, "crop must truncate in place");
    }
}

#[cfg(test)]
mod prompt_progress_tests {
    use super::*;

    #[test]
    fn prompt_stage_yields_before_following_conditioning_on_success_and_cancel() {
        use std::cell::RefCell;
        for canceled in [false, true] {
            let trace = RefCell::new(Vec::new());
            let mut progress = |event| {
                trace.borrow_mut().push(match event {
                    Progress::Loading(candle_audio::gen_core::LoadPhase::EncodingPrompt) => {
                        "encoding"
                    }
                    Progress::PromptEncodingComplete => "yielded",
                    _ => panic!("prompt stage must not emit generation steps"),
                })
            };
            let result = candle_audio::gen_core::with_prompt_encoding(&mut progress, || {
                trace.borrow_mut().push("encoder-call");
                if canceled {
                    Err(candle_audio::AudioError::Canceled)
                } else {
                    Ok(())
                }
            });
            trace.borrow_mut().push("next-conditioner");
            assert_eq!(result.is_err(), canceled);
            assert_eq!(
                *trace.borrow(),
                ["encoding", "encoder-call", "yielded", "next-conditioner"]
            );
        }
    }
}
