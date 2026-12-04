//! The Candle **RefMod extractor** (SW-6056 / SW-6057): a VAE-only provider that turns ordered
//! stills, videos and GIFs into a stored MiniMax-H3 RefMod — the sibling of
//! `mlx_gen_minimax_h3::refmod`.
//!
//! It loads the H3 video VAE's **encode half only** ([`MiniMaxH3VideoVae::load_encode_only`], the
//! 118 `encoder.*` / `quant_conv.*` tensors) — no DiT, no text encoder — from a MiniMax-H3 snapshot
//! (`vae/`) or a MiniMax-H3-Image one (`vae_diffusers/`, the byte-identical encoder;
//! [`refmod_vae_folder`]). Everything but the VAE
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
//! [`MiniMaxH3RefModExtractor::release_vae`]) drops the VAE and releases its device memory. A
//! release requested while an extraction runs is pending and honoured as that extraction ends
//! (SW-6062).
//!
//! **Admission (SW-6062).** While the VAE is resident the extractor reports its checkpoint weight
//! facts ([`RefModExtractor::checkpoint_weight_facts_by_source`]): the VAE shards as the source
//! and the encode half, at the load dtype, as resident ([`snapshot_weight_facts`]). Nothing is
//! reported while the VAE is not resident.
//!
//! **Cancellation (SW-6062).** A source is encoded one 17-frame clip at a time; cancellation is
//! checked before every clip and `Progress::Step` reports every finished clip
//! ([`RefModClipProgress`]), so a 4 800-frame training video stops within one clip.

use std::path::PathBuf;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::codecs::LatentCodec;
use candle_gen::gen_core::refmod::{
    component_shards, encoder_weight_facts, run_extraction, RefModArtifact, RefModClipProgress,
    RefModEncoderGeometry, RefModExtractRequest, RefModExtractor, RefModExtractorDescriptor,
    RefModLatentTensor, RefModMode, RefModPlannedSource, RefModRawLatent, RefModSource,
    RefModSourceDtype, ResidentEncoder, REFMOD_LATENT_CHANNELS, REFMOD_MAX_SOURCES,
};
use candle_gen::gen_core::CheckpointWeightFacts;
use candle_gen::gen_core::Error as GenCoreError;
use candle_gen::gen_core::{LoadPhase, LoadSpec, Precision, Progress, WeightsSource};
use candle_gen::{CandleError, Result};
use gen_core_h3::h3_refmod::refmod_vae_folder;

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

pub use crate::vae::ENCODE_HALF_PREFIXES;

/// Loads the VAE's encode half onto the given device, with its checkpoint weight facts; called on
/// the first extraction and after a release. `Send`, so the extractor itself stays `Send`.
type VaeLoader =
    Box<dyn Fn(&Device) -> Result<(MiniMaxH3VideoVae, Vec<CheckpointWeightFacts>)> + Send>;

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
    /// An extractor reading the encode half from snapshot `root`'s VAE folder onto `device` at
    /// `dtype` ([`MiniMaxH3VideoVae::load_encode_only`]). Weights-free until the first extraction.
    pub fn from_snapshot(root: PathBuf, device: Device, dtype: DType) -> Self {
        Self::with_vae_and_facts_loader(device, move |device| {
            let vae = MiniMaxH3VideoVae::load_encode_only(&root, device, dtype)?;
            Ok((vae, snapshot_weight_facts(&root, dtype)))
        })
    }

    /// An extractor on `device` whose VAE comes from `load` — the seam the model proofs use to hand
    /// in the committed fixture VAE; production builds extractors with [`Self::from_snapshot`].
    /// `load` receives `device` and must place the VAE on it: an extraction whose loaded VAE is on
    /// another device fails with a typed error and leaves nothing resident. It runs on the first
    /// extraction and again only after a release. It reports no weight facts.
    #[doc(hidden)]
    pub fn with_vae_loader(
        device: Device,
        load: impl Fn(&Device) -> Result<MiniMaxH3VideoVae> + Send + 'static,
    ) -> Self {
        Self::with_vae_and_facts_loader(device, move |device| Ok((load(device)?, Vec::new())))
    }

    /// [`Self::with_vae_loader`] whose `load` also returns the loaded VAE's checkpoint weight facts
    /// (what [`Self::from_snapshot`] computes from the snapshot's VAE shards).
    #[doc(hidden)]
    pub fn with_vae_and_facts_loader(
        device: Device,
        load: impl Fn(&Device) -> Result<(MiniMaxH3VideoVae, Vec<CheckpointWeightFacts>)>
            + Send
            + 'static,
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

    /// Whether a [`Self::release_vae`] is waiting for the extraction in progress to end.
    pub fn is_vae_release_pending(&self) -> bool {
        self.vae.is_release_pending()
    }

    /// Drop the resident VAE, if any, and release the device memory it held
    /// ([`crate::dit::release_device_memory`]); the next extraction loads it again. Returns whether
    /// a VAE was released now. Dropping the extractor does this. Called while an extraction runs
    /// (from its own progress callback) it returns `false` and the release is **pending**: the
    /// extraction drops the VAE and releases the device memory as it ends
    /// ([`ResidentEncoder::release`], [`Self::is_vae_release_pending`]).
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

/// The weight facts of the encode half [`MiniMaxH3VideoVae::load_encode_only`] loads from snapshot
/// `root` at `dtype`: every [`ENCODE_HALF_PREFIXES`] tensor at `dtype`'s width. The facts are a
/// report, not part of the load: if they cannot be computed (an unreadable shard header) this logs
/// a warning and returns none, so admission falls back rather than the extraction failing.
pub fn snapshot_weight_facts(root: &std::path::Path, dtype: DType) -> Vec<CheckpointWeightFacts> {
    let facts = refmod_vae_folder(root)
        .and_then(|folder| component_shards(&root.join(folder.name())))
        .and_then(|shards| {
            encoder_weight_facts(&shards, &ENCODE_HALF_PREFIXES, dtype.size_in_bytes())
        });
    facts.unwrap_or_else(|e| {
        tracing::warn!(
            "{REFMOD_EXTRACTOR_ID}: the resident VAE's weight facts are unavailable ({e}); \
             admission falls back to its estimate"
        );
        Vec::new()
    })
}

/// Load from the snapshot root the MiniMax-H3 or the MiniMax-H3-Image generator uses. Only the VAE
/// folder is required ([`refmod_vae_folder`]); the generator's staged-component keys are accepted
/// (and ignored) so a caller can hand the generator's own [`LoadSpec`].
pub fn load_refmod_extractor(spec: &LoadSpec) -> Result<Box<dyn RefModExtractor>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(CandleError::Msg(format!(
                "{REFMOD_EXTRACTOR_ID}: expected a MiniMax-H3 or MiniMax-H3-Image snapshot \
                 directory (the dir holding `vae/` or `vae_diffusers/`), not a single file"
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
    refmod_vae_folder(&root)?;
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
/// holding more than one clip of pixels (host or device). `progress` checks cancellation before
/// every clip and reports every finished clip.
pub fn encode_planned_source(
    vae: &MiniMaxH3VideoVae,
    planned: &RefModPlannedSource,
    source: &RefModSource,
    device: &Device,
    progress: &mut RefModClipProgress<'_>,
) -> Result<RefModRawLatent> {
    let geometry = encoder_geometry(vae);
    let n = planned.frame_indices.len();
    let mut clips = Vec::new();
    for span in geometry.clip_spans(n) {
        progress.begin_clip()?;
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
        progress.clip_done();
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
        &mut |planned, source, progress| {
            Ok(encode_planned_source(
                vae, planned, source, device, progress,
            )?)
        },
        on_progress,
    )?)
}

impl RefModExtractor for MiniMaxH3RefModExtractor {
    /// The resident VAE's facts when it lives in one shard; `None` while nothing is resident.
    fn checkpoint_weight_facts(&self) -> Option<CheckpointWeightFacts> {
        self.vae.primary_weight_facts()
    }

    /// One entry per VAE shard holding encode-half tensors, while the VAE is resident.
    fn checkpoint_weight_facts_by_source(&self) -> Vec<CheckpointWeightFacts> {
        self.vae.weight_facts()
    }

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
                let (vae, facts) = (self.load_vae)(&self.device)?;
                if !vae.device().same_device(&self.device) {
                    return Err(GenCoreError::Msg(format!(
                        "{REFMOD_EXTRACTOR_ID}: the VAE loader placed the VAE on {:?}, not the \
                         extractor's {:?}",
                        vae.device().location(),
                        self.device.location()
                    )));
                }
                self.vae.publish_facts(facts);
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

    /// Write a zero-valued F32 safetensors shard holding `tensors` (header-only test fixture).
    fn write_shard(path: &std::path::Path, tensors: &[(String, Vec<usize>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (key, shape) in tensors {
            let bytes = shape.iter().product::<usize>() * 4;
            header.insert(
                key.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + bytes]}),
            );
            offset += bytes;
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(std::iter::repeat_n(0u8, offset));
        std::fs::write(path, file).unwrap();
    }

    /// SW-6062: the reported facts cover exactly the tensors `load_encode_only` loads (its
    /// `ENCODE_HALF_PREFIXES` filter, read here through the same `Weights` loader on a synthetic
    /// shard) at the load dtype's width (`DType::size_in_bytes`); an unreadable shard yields no
    /// facts instead of failing the extraction.
    #[test]
    fn snapshot_facts_cover_exactly_the_loaded_encode_half_at_the_load_width() {
        let tmp = tempfile::tempdir().unwrap();
        let vae = tmp.path().join("vae");
        std::fs::create_dir_all(&vae).unwrap();
        std::fs::write(vae.join("config.json"), "{}").unwrap();
        let tensors: Vec<(String, Vec<usize>)> = vec![
            ("encoder.conv_in.weight".into(), vec![4, 3]),
            ("encoder.conv_in.bias".into(), vec![4]),
            ("quant_conv.weight".into(), vec![6, 6]),
            ("decoder.conv_out.weight".into(), vec![3, 4]),
            ("post_quant_conv.weight".into(), vec![2, 2]),
        ];
        let shard = vae.join("diffusion_pytorch_model.safetensors");
        write_shard(&shard, &tensors);
        let loaded = candle_gen::Weights::from_files_filtered(
            std::slice::from_ref(&shard),
            &Device::Cpu,
            DType::F32,
            &ENCODE_HALF_PREFIXES,
        )
        .unwrap();
        let mut loaded_keys: Vec<&String> = loaded.keys().collect();
        loaded_keys.sort();
        assert_eq!(
            loaded_keys,
            [
                "encoder.conv_in.bias",
                "encoder.conv_in.weight",
                "quant_conv.weight"
            ]
        );
        let elements = 4 * 3 + 4 + 6 * 6;
        for (dtype, width) in [(DType::BF16, 2u64), (DType::F16, 2), (DType::F32, 4)] {
            assert_eq!(dtype.size_in_bytes() as u64, width);
            let facts = snapshot_weight_facts(tmp.path(), dtype);
            assert_eq!(facts.len(), 1);
            assert_eq!(facts[0].receipt().tensor_count, loaded_keys.len());
            assert_eq!(facts[0].resident_bytes(), elements * width, "{dtype:?}");
            assert_eq!(facts[0].source().tensor_count, tensors.len());
        }

        // SW-7370: the same shard in an H3-Image snapshot's `vae_diffusers/` reports the same facts.
        let image = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(image.path().join("vae_diffusers")).unwrap();
        for file in ["config.json", "diffusion_pytorch_model.safetensors"] {
            std::fs::copy(
                vae.join(file),
                image.path().join("vae_diffusers").join(file),
            )
            .unwrap();
        }
        let [video, image] =
            [tmp.path(), image.path()].map(|root| snapshot_weight_facts(root, DType::BF16));
        assert_eq!(image.len(), 1);
        assert_eq!(image[0].receipt(), video[0].receipt());
        assert_eq!(image[0].source(), video[0].source());

        std::fs::write(vae.join("z_broken.safetensors"), b"not a safetensors file").unwrap();
        assert!(snapshot_weight_facts(tmp.path(), DType::BF16).is_empty());
        assert!(snapshot_weight_facts(&tmp.path().join("missing"), DType::BF16).is_empty());
    }

    #[test]
    fn descriptor_advertises_every_mode_on_candle() {
        let d = refmod_extractor_descriptor();
        assert_eq!(d.id, "minimax_h3_refmod");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modes, &[RefModMode::Encode, RefModMode::Training]);
        assert_eq!(d.latent_channels, 24);
        assert!(!d.mac_only);
    }

    /// SW-7370: a MiniMax-H3 snapshot's `vae/` or a MiniMax-H3-Image snapshot's `vae_diffusers/` is
    /// enough; with neither, the error names both.
    #[test]
    fn load_requires_a_snapshot_with_either_vae_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
        let e = load_refmod_extractor(&spec).err().unwrap().to_string();
        assert!(
            e.contains("vae/config.json") && e.contains("vae_diffusers/config.json"),
            "{e}"
        );
        let file = LoadSpec::new(WeightsSource::File(tmp.path().join("x.safetensors")));
        assert!(load_refmod_extractor(&file).is_err());
        for folder in ["vae", "vae_diffusers"] {
            let tmp = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(tmp.path().join(folder)).unwrap();
            std::fs::write(tmp.path().join(folder).join("config.json"), "{}").unwrap();
            // Loading is weights-free: the VAE loads on the first extraction, not here.
            let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
            let x = load_refmod_extractor(&spec).unwrap();
            assert_eq!(x.descriptor().id, REFMOD_EXTRACTOR_ID);
        }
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
