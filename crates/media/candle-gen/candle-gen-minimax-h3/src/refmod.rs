//! The Candle **RefMod extractor** (SW-6056 / SW-6057): a VAE-only provider that turns ordered
//! stills, videos and GIFs into a stored MiniMax-H3 RefMod — the sibling of
//! `mlx_gen_minimax_h3::refmod`.
//!
//! It loads the H3 video VAE's **encode half only** ([`MiniMaxH3VideoVae::load_encode_only`], the
//! 118 `encoder.*` / `quant_conv.*` tensors) — no DiT, no text encoder. Everything but the VAE
//! arithmetic is the shared gen-core pipeline ([`run_extraction`]): the request is planned against
//! this VAE's geometry ([`encoder_geometry`]), and each planned source is prepared
//! ([`gen_core_h3::h3_refmod::prepare_planned_frames`]), encoded as one clip to its posterior
//! **mean**, normalized by the VAE's per-channel statistics (the [`LatentCodec::encode`] contract,
//! [`encode_planned_source`]) and handed back for masking, pooling/refinement, stacking, the token
//! budget and metadata. Upstream stores the raw output of ComfyUI's `vae.encode`, which is exactly
//! that normalized mean (SPEC §1.2).
//!
//! The VAE runs at bf16 unless the spec asks for fp32 — the numerics a native reference is encoded
//! with at render time — on the default device.
//!
//! **Residency (SW-6061).** The extractor loads the encode half on its first extraction and keeps
//! it resident ([`ResidentEncoder`]) for every later one, so a batch of compatible jobs run through
//! one extractor pays one load. Each extraction still synchronizes the device afterwards so its
//! transient activations are freed; dropping the extractor (or
//! [`MiniMaxH3RefModExtractor::release_vae`]) drops the VAE and releases its device memory.

use std::path::PathBuf;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::codecs::LatentCodec;
use candle_gen::gen_core::refmod::{
    run_extraction, RefModArtifact, RefModEncoderGeometry, RefModExtractRequest, RefModExtractor,
    RefModExtractorDescriptor, RefModLatentTensor, RefModMode, RefModPlannedSource,
    RefModRawLatent, RefModSource, RefModSourceDtype, ResidentEncoder, REFMOD_LATENT_CHANNELS,
    REFMOD_MAX_SOURCES,
};
use candle_gen::gen_core::Error as GenCoreError;
use candle_gen::gen_core::{LoadPhase, LoadSpec, Precision, Progress, WeightsSource};
use candle_gen::{CandleError, Result};

use crate::vae::MiniMaxH3VideoVae;

/// The extractor id — the same on both backends, like the generator's.
pub const REFMOD_EXTRACTOR_ID: &str = "minimax_h3_refmod";

/// Modes this build implements.
const MODES: &[RefModMode] = &[RefModMode::Encode, RefModMode::Training];

/// The weights-free descriptor.
pub fn refmod_extractor_descriptor() -> RefModExtractorDescriptor {
    RefModExtractorDescriptor {
        id: REFMOD_EXTRACTOR_ID,
        family: "minimax_h3",
        backend: "candle",
        modes: MODES,
        latent_channels: REFMOD_LATENT_CHANNELS,
        max_sources: REFMOD_MAX_SOURCES,
        mac_only: false,
    }
}

/// Loads the VAE's encode half onto the given device; called on the first extraction and after a
/// release. `Send`, so the extractor itself stays `Send`.
type VaeLoader = Box<dyn Fn(&Device) -> Result<MiniMaxH3VideoVae> + Send>;

/// The loaded extractor: the device, how to load the VAE's encode half onto it, and the VAE once
/// loaded. The VAE stays resident across extractions and is released when the extractor drops
/// (see the module docs).
pub struct MiniMaxH3RefModExtractor {
    descriptor: RefModExtractorDescriptor,
    device: Device,
    load_vae: VaeLoader,
    vae: ResidentEncoder<MiniMaxH3VideoVae>,
}

impl MiniMaxH3RefModExtractor {
    /// An extractor reading the encode half from snapshot `root`'s `vae/` onto `device` at
    /// `dtype` ([`MiniMaxH3VideoVae::load_encode_only`]). Weights-free until the first extraction.
    pub fn from_snapshot(root: PathBuf, device: Device, dtype: DType) -> Self {
        Self::with_vae_loader(device, move |device| {
            MiniMaxH3VideoVae::load_encode_only(&root, device, dtype)
        })
    }

    /// An extractor on `device` whose VAE comes from `load` — the seam the model proofs use to hand
    /// in the committed fixture VAE; production builds extractors with [`Self::from_snapshot`].
    /// `load` receives `device` and must place the VAE on it: an extraction whose loaded VAE is on
    /// another device fails with a typed error and leaves nothing resident. It runs on the first
    /// extraction and again only after a release.
    #[doc(hidden)]
    pub fn with_vae_loader(
        device: Device,
        load: impl Fn(&Device) -> Result<MiniMaxH3VideoVae> + Send + 'static,
    ) -> Self {
        Self {
            descriptor: refmod_extractor_descriptor(),
            device,
            load_vae: Box::new(load),
            vae: ResidentEncoder::new(),
        }
    }

    /// Whether the VAE is resident now.
    pub fn is_vae_resident(&self) -> bool {
        self.vae.is_resident()
    }

    /// How many times this extractor has loaded the VAE.
    pub fn vae_loads(&self) -> usize {
        self.vae.loads()
    }

    /// Drop the resident VAE, if any, and release the device memory it held
    /// ([`crate::dit::release_device_memory`]); the next extraction loads it again. Returns whether
    /// a VAE was released. Dropping the extractor does this. Called from an extraction's own
    /// progress callback it releases nothing and returns `false` ([`ResidentEncoder::release`]).
    pub fn release_vae(&self) -> bool {
        let Some(vae) = self.vae.release() else {
            return false;
        };
        drop(vae);
        self.release_device_memory("the VAE's");
        true
    }

    /// Synchronize the device so freed buffers return to it. A failure is logged, never raised:
    /// it must not replace an extraction's outcome, and it runs from `Drop` and unwind paths.
    fn release_device_memory(&self, what: &str) {
        if let Err(e) = crate::dit::release_device_memory(&self.device) {
            tracing::warn!("{REFMOD_EXTRACTOR_ID}: releasing {what} device memory failed: {e}");
        }
    }
}

impl Drop for MiniMaxH3RefModExtractor {
    fn drop(&mut self) {
        self.release_vae();
    }
}

/// Load from the same `MiniMaxAI/MiniMax-H3` snapshot root the generator uses. Only `vae/` is
/// required; the generator's staged-component keys are accepted (and ignored) so a caller can hand
/// the generator's own [`LoadSpec`].
pub fn load_refmod_extractor(spec: &LoadSpec) -> Result<Box<dyn RefModExtractor>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(CandleError::Msg(format!(
                "{REFMOD_EXTRACTOR_ID}: expected a MiniMax-H3 snapshot directory (the dir holding \
                 `vae/`), not a single file"
            )))
        }
    };
    candle_gen::gen_core::reject_unknown_components(
        spec,
        &[
            crate::tier::DIT_COMPONENT,
            crate::tier::TEXT_ENCODER_COMPONENT,
            crate::veda::COMPONENT,
        ],
        REFMOD_EXTRACTOR_ID,
    )?;
    let config = root.join("vae").join("config.json");
    if !config.is_file() {
        return Err(CandleError::Msg(format!(
            "{REFMOD_EXTRACTOR_ID}: missing {} — RefMod extraction reads the H3 video VAE's encode \
             half from the snapshot's `vae/`",
            config.display()
        )));
    }
    let dtype = match spec.precision {
        Precision::Fp32 => DType::F32,
        _ => DType::BF16,
    };
    Ok(Box::new(MiniMaxH3RefModExtractor::from_snapshot(
        root,
        candle_gen::default_device()?,
        dtype,
    )))
}

/// The geometry a plan for `vae` must use: its spatial factor (`patch_size`) and temporal clip grid
/// (`clip_length`, latent frames per clip, `token_drop`).
pub fn encoder_geometry(vae: &MiniMaxH3VideoVae) -> RefModEncoderGeometry {
    let cfg = vae.config();
    RefModEncoderGeometry {
        spatial_factor: cfg.patch_size as u32,
        clip_length: cfg.clip_length.max(0) as u32,
        latents_per_clip: vae.geometry().tokens_chunk_size.max(0) as u32,
        token_drop: cfg.token_drop.max(0) as u32,
    }
}

/// Encode prepared VAE pixels (`[1, 3, T, H, W]`) in one call to the normalized posterior
/// **mean** (the [`LatentCodec::encode`] contract), read back to the host.
pub fn encode_pixels(vae: &MiniMaxH3VideoVae, pixels: &Tensor) -> Result<RefModRawLatent> {
    let s = pixels.dims();
    if s.len() != 5 || s[0] != 1 {
        return Err(CandleError::Msg(format!(
            "{REFMOD_EXTRACTOR_ID}: a source must be [1, 3, T, H, W]; got {s:?}"
        )));
    }
    to_host(&LatentCodec::encode(vae, pixels)?)
}

/// Encode already-prepared VAE pixels (`[1, 3, T, H, W]` each) into normalized latents, one per
/// source, in order ([`encode_pixels`]). Checks `cancel` before each source and reports
/// `Progress::Step` after it.
pub fn encode_sources(
    vae: &MiniMaxH3VideoVae,
    pixels: &[Tensor],
    cancel: &candle_gen::gen_core::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<RefModLatentTensor>> {
    let total = pixels.len() as u32;
    let mut out = Vec::with_capacity(pixels.len());
    for (i, p) in pixels.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let z = encode_pixels(vae, p)?;
        out.push(
            RefModLatentTensor::new(z.shape, z.data, RefModSourceDtype::F32)
                .map_err(|e| CandleError::Msg(format!("{REFMOD_EXTRACTOR_ID}: source {i}: {e}")))?,
        );
        on_progress(Progress::Step {
            current: i as u32 + 1,
            total,
        });
    }
    Ok(out)
}

/// One planned source, **one encoder clip at a time**: for each
/// [`RefModEncoderGeometry::clip_spans`] span, prepare just that clip's frames as the plan
/// decided, pad it by repeating its last frame, encode it ([`MiniMaxH3VideoVae::encode_clip_posterior`]),
/// normalize the posterior mean and read it back; then concatenate the clips and drop the VAE's
/// encoded tail. This is the whole-clip [`LatentCodec::encode`] of the source, computed without ever
/// holding more than one clip of pixels (host or device).
pub fn encode_planned_source(
    vae: &MiniMaxH3VideoVae,
    planned: &RefModPlannedSource,
    source: &RefModSource,
    device: &Device,
) -> Result<RefModRawLatent> {
    let geometry = encoder_geometry(vae);
    let n = planned.frame_indices.len();
    let mut clips = Vec::new();
    for span in geometry.clip_spans(n) {
        let mut frames =
            gen_core_h3::h3_refmod::prepare_planned_frames(source, planned, span.start..span.end)?;
        if let Some(last) = frames.last().cloned() {
            frames.extend(std::iter::repeat_n(last, span.pad));
        }
        let pixels = crate::conditioning::reference_clip_to_vae_pixels(&frames, device)?;
        drop(frames);
        let posterior = vae.encode_clip_posterior(&pixels)?;
        drop(pixels);
        clips.push(to_host(&vae.normalize(posterior.mean())?)?);
    }
    Ok(RefModRawLatent::concat_frames(&clips)
        .and_then(|z| z.drop_tail_frames(geometry.tail_drop(n)))
        .map_err(GenCoreError::from)?)
}

/// Read a normalized latent (`[1, C, T, H, W]`) back to the host as `f32`.
fn to_host(z: &Tensor) -> Result<RefModRawLatent> {
    let z = z.to_dtype(DType::F32)?;
    let zs = z.dims().to_vec();
    if zs.len() != 5 {
        return Err(CandleError::Msg(format!(
            "{REFMOD_EXTRACTOR_ID}: the VAE returned a rank-{} latent",
            zs.len()
        )));
    }
    let data = z.flatten_all()?.to_vec1::<f32>()?;
    Ok(RefModRawLatent::new([zs[1], zs[2], zs[3], zs[4]], data).map_err(GenCoreError::from)?)
}

/// The whole extraction against an already-loaded VAE: plan against this VAE, then encode each
/// planned source in turn through the shared pipeline.
pub fn extract_with_vae(
    vae: &MiniMaxH3VideoVae,
    req: &RefModExtractRequest,
    device: &Device,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<RefModArtifact> {
    Ok(run_extraction(
        req,
        encoder_geometry(vae),
        "candle",
        &mut |planned, source| Ok(encode_planned_source(vae, planned, source, device)?),
        on_progress,
    )?)
}

impl RefModExtractor for MiniMaxH3RefModExtractor {
    fn descriptor(&self) -> &RefModExtractorDescriptor {
        &self.descriptor
    }

    fn extract(
        &self,
        req: &RefModExtractRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<RefModArtifact> {
        self.validate(req)?;
        if req.cancel.is_cancelled() {
            return Err(GenCoreError::Canceled);
        }
        // The cleanup frees the extraction's transient activations (the resident VAE stays) on
        // every ending — including a panic, after the VAE dropped — except a poisoned error
        // (`PIPE-15`).
        self.vae.run(
            on_progress,
            |on_progress| {
                on_progress(Progress::Loading(LoadPhase::Renderer));
                let vae = (self.load_vae)(&self.device)?;
                if !vae.device().same_device(&self.device) {
                    return Err(GenCoreError::Msg(format!(
                        "{REFMOD_EXTRACTOR_ID}: the VAE loader placed the VAE on {:?}, not the \
                         extractor's {:?}",
                        vae.device().location(),
                        self.device.location()
                    )));
                }
                Ok(vae)
            },
            |vae, on_progress| Ok(extract_with_vae(vae, req, &self.device, on_progress)?),
            || self.release_device_memory("the extraction's"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_advertises_every_mode_on_candle() {
        let d = refmod_extractor_descriptor();
        assert_eq!(d.id, "minimax_h3_refmod");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modes, &[RefModMode::Encode, RefModMode::Training]);
        assert_eq!(d.latent_channels, 24);
        assert!(!d.mac_only);
    }

    #[test]
    fn load_requires_a_snapshot_with_vae() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
        let e = load_refmod_extractor(&spec).err().unwrap().to_string();
        assert!(e.contains("vae"), "{e}");
        let file = LoadSpec::new(WeightsSource::File(tmp.path().join("x.safetensors")));
        assert!(load_refmod_extractor(&file).is_err());
        std::fs::create_dir_all(tmp.path().join("vae")).unwrap();
        std::fs::write(tmp.path().join("vae/config.json"), "{}").unwrap();
        // Loading is weights-free: the VAE loads on the first extraction, not here.
        let x = load_refmod_extractor(&spec).unwrap();
        assert_eq!(x.descriptor().id, REFMOD_EXTRACTOR_ID);
    }

    #[test]
    fn invalid_requests_are_refused_before_the_vae_loads() {
        let tmp = tempfile::tempdir().unwrap();
        let x = MiniMaxH3RefModExtractor::from_snapshot(
            tmp.path().to_path_buf(),
            Device::Cpu,
            DType::F32,
        );
        let mut req = RefModExtractRequest::from_images(
            Vec::new(),
            candle_gen::gen_core::refmod::RefModRecipe::identity("x"),
        );
        let mut events = Vec::new();
        let e = x.extract(&req, &mut |p| events.push(p)).err().unwrap();
        assert!(e.to_string().contains("at least one"), "{e}");
        req.sources.push(RefModSource::image(
            "a",
            candle_gen::gen_core::Image {
                width: 32,
                height: 32,
                pixels: vec![0; 32 * 32 * 3],
            },
        ));
        req.recipe.pool_h = 3;
        let e = x.extract(&req, &mut |p| events.push(p)).err().unwrap();
        assert!(matches!(e, GenCoreError::Unsupported(_)), "{e}");
        req.recipe.pool_h = 16;
        req.cancel.cancel();
        assert!(matches!(
            x.extract(&req, &mut |p| events.push(p)),
            Err(GenCoreError::Canceled)
        ));
        assert!(events.is_empty(), "nothing loaded: {events:?}");
        assert_eq!(x.vae_loads(), 0);
    }

    /// SW-6061: a failed VAE load leaves nothing resident, and the next extraction calls the loader
    /// again from a clean state. Weights-free: the loader fails before any tensor exists.
    #[test]
    fn a_failed_vae_load_leaves_the_extractor_clean_and_reusable() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let x = MiniMaxH3RefModExtractor::with_vae_loader(Device::Cpu, move |_| {
            seen.fetch_add(1, Ordering::Relaxed);
            Err(CandleError::Msg("vae shard missing".into()))
        });
        let req = one_image_request();
        for attempt in 1..=2 {
            let mut events = Vec::new();
            let e = x.extract(&req, &mut |p| events.push(p)).err().unwrap();
            assert!(e.to_string().contains("vae shard missing"), "{e}");
            assert_eq!(events, vec![Progress::Loading(LoadPhase::Renderer)]);
            assert_eq!(
                calls.load(Ordering::Relaxed),
                attempt,
                "each extraction retries the load"
            );
            assert!(!x.is_vae_resident());
            assert_eq!(x.vae_loads(), 0);
        }
        assert!(!x.release_vae(), "nothing to release");
    }

    fn one_image_request() -> RefModExtractRequest {
        RefModExtractRequest::from_images(
            vec![candle_gen::gen_core::Image {
                width: 32,
                height: 32,
                pixels: vec![0; 32 * 32 * 3],
            }],
            candle_gen::gen_core::refmod::RefModRecipe::identity("x"),
        )
    }

    /// SW-6061: a panic inside an extraction (here, the loader) unwinds through the extractor's
    /// cleanup guard without leaving it wedged: the next extraction runs normally.
    #[test]
    fn a_panicking_extraction_leaves_the_extractor_usable() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let x = MiniMaxH3RefModExtractor::with_vae_loader(Device::Cpu, move |_| {
            if seen.fetch_add(1, Ordering::Relaxed) == 0 {
                panic!("loader panicked");
            }
            Err(CandleError::Msg("vae shard missing".into()))
        });
        let req = one_image_request();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = x.extract(&req, &mut |_| {});
        }));
        assert!(panicked.is_err());
        let e = x.extract(&req, &mut |_| {}).err().unwrap();
        assert!(e.to_string().contains("vae shard missing"), "{e}");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(!x.is_vae_resident());
    }

    /// The concrete Candle extractor stays `Send` (its loader is `Send`).
    #[test]
    fn the_candle_extractor_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<MiniMaxH3RefModExtractor>();
    }
}
