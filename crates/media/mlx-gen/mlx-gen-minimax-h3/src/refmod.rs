//! The MLX **RefMod extractor** (SW-6056): a VAE-only provider that encodes ordered source images
//! into a stored MiniMax-H3 RefMod.
//!
//! It loads the H3 video VAE's **encode half only** ([`MiniMaxH3VideoVae::load_encode_only`]) — no
//! DiT, no text encoder — and runs upstream's `encode` mode: each source is resized
//! ([`gen_core_h3::h3_refmod::prepare_encode_sources`]), encoded as a single frame to its
//! posterior **mean**, normalized by the VAE's per-channel statistics (the
//! [`LatentCodec::encode`] contract, `(mean − latents_mean) / latents_std`) and handed to the shared
//! [`assemble_encode_artifact`] for stacking, the token budget and metadata. Upstream stores the raw
//! output of ComfyUI's `vae.encode`, which is exactly that normalized mean (SPEC §1.2).
//!
//! The VAE runs at the generator's dtype (bf16 unless the spec asks for fp32), the same numerics a
//! native image reference is encoded with at render time.

use std::path::PathBuf;

use mlx_gen::codecs::LatentCodec;
use mlx_gen::gen_core::refmod::{
    assemble_encode_artifact, RefModArtifact, RefModExtractRequest, RefModExtractor,
    RefModExtractorDescriptor, RefModLatentTensor, RefModMode, RefModSourceDtype,
    REFMOD_LATENT_CHANNELS, REFMOD_MAX_SOURCES,
};
use mlx_gen::gen_core::Error as GenCoreError;
use mlx_gen::gen_core::{LoadPhase, LoadSpec, Precision, Progress, WeightsSource};
use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};

use crate::vae::MiniMaxH3VideoVae;

/// The extractor id — the same on both backends, like the generator's.
pub const REFMOD_EXTRACTOR_ID: &str = "minimax_h3_refmod";

/// Modes this build implements.
const MODES: &[RefModMode] = &[RefModMode::Encode];

/// The weights-free descriptor.
pub fn refmod_extractor_descriptor() -> RefModExtractorDescriptor {
    RefModExtractorDescriptor {
        id: REFMOD_EXTRACTOR_ID,
        family: "minimax_h3",
        backend: "mlx",
        modes: MODES,
        latent_channels: REFMOD_LATENT_CHANNELS,
        max_sources: REFMOD_MAX_SOURCES,
        mac_only: true,
    }
}

/// The loaded extractor — a snapshot root and a dtype; the VAE is mapped per extraction and
/// released after it, like every other H3 component.
pub struct MiniMaxH3RefModExtractor {
    descriptor: RefModExtractorDescriptor,
    root: PathBuf,
    dtype: Dtype,
}

/// Load from the same `MiniMaxAI/MiniMax-H3` snapshot root the generator uses. Only `vae/` is
/// required; the generator's staged-component keys are accepted (and ignored) so a caller can hand
/// the generator's own [`LoadSpec`].
pub fn load_refmod_extractor(spec: &LoadSpec) -> Result<Box<dyn RefModExtractor>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(Error::Msg(format!(
                "{REFMOD_EXTRACTOR_ID}: expected a MiniMax-H3 snapshot directory (the dir holding \
                 `vae/`), not a single file"
            )))
        }
    };
    mlx_gen::gen_core::reject_unknown_components(
        spec,
        &[
            crate::model::DIT_COMPONENT,
            crate::model::TEXT_ENCODER_COMPONENT,
            crate::veda::contract::COMPONENT,
        ],
        REFMOD_EXTRACTOR_ID,
    )?;
    let config = root.join("vae").join("config.json");
    if !config.is_file() {
        return Err(Error::Msg(format!(
            "{REFMOD_EXTRACTOR_ID}: missing {} — RefMod extraction reads the H3 video VAE's encode \
             half from the snapshot's `vae/`",
            config.display()
        )));
    }
    let dtype = match spec.precision {
        Precision::Fp32 => Dtype::Float32,
        _ => Dtype::Bfloat16,
    };
    Ok(Box::new(MiniMaxH3RefModExtractor {
        descriptor: refmod_extractor_descriptor(),
        root,
        dtype,
    }))
}

/// Encode already-prepared VAE pixels (`[1, 3, 1, H, W]` each) into normalized latents, one per
/// source, in order: posterior **mean**, normalized ([`LatentCodec::encode`]). Checks `cancel`
/// before each source and reports `Progress::Step` after it.
pub fn encode_sources(
    vae: &MiniMaxH3VideoVae,
    pixels: &[Array],
    cancel: &mlx_gen::gen_core::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<RefModLatentTensor>> {
    encode_sources_with(
        vae,
        pixels.len(),
        &mut |i| Ok(pixels[i].clone()),
        cancel,
        on_progress,
    )
}

/// [`encode_sources`] over `count` sources produced **one at a time** by `pixels_for(i)`: each
/// source's VAE pixels exist only while it is encoded, so a 256-image extraction never holds more
/// than one prepared source on the device.
pub fn encode_sources_with(
    vae: &MiniMaxH3VideoVae,
    count: usize,
    pixels_for: &mut dyn FnMut(usize) -> Result<Array>,
    cancel: &mlx_gen::gen_core::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Vec<RefModLatentTensor>> {
    let total = count as u32;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let p = pixels_for(i)?;
        let s = p.shape();
        if s.len() != 5 || s[0] != 1 || s[2] != 1 {
            return Err(Error::Msg(format!(
                "{REFMOD_EXTRACTOR_ID}: source {i} must be one frame, [1, 3, 1, H, W]; got {s:?}"
            )));
        }
        let z = LatentCodec::encode(vae, &p)?.as_dtype(Dtype::Float32)?;
        mlx_gen::exec_policy::materialize(&z)?;
        drop(p);
        let zs = z.shape();
        let shape = [
            zs[1] as usize,
            zs[2] as usize,
            zs[3] as usize,
            zs[4] as usize,
        ];
        out.push(
            RefModLatentTensor::new(shape, z.as_slice::<f32>().to_vec(), RefModSourceDtype::F32)
                .map_err(|e| Error::Msg(format!("{REFMOD_EXTRACTOR_ID}: source {i}: {e}")))?,
        );
        on_progress(Progress::Step {
            current: i as u32 + 1,
            total,
        });
    }
    Ok(out)
}

/// The whole extraction against an already-loaded VAE: each source is resized, converted to VAE
/// pixels, encoded and dropped in turn, then the latents are assembled.
pub fn extract_with_vae(
    vae: &MiniMaxH3VideoVae,
    req: &RefModExtractRequest,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<RefModArtifact> {
    req.validate().map_err(GenCoreError::from)?;
    let short_edge = req.recipe.short_edge;
    let canvas = gen_core_h3::h3_refmod::encode_canvas(&req.images, short_edge)?;
    let latents = encode_sources_with(
        vae,
        req.images.len(),
        &mut |i| {
            let prepared =
                gen_core_h3::h3_refmod::prepare_encode_source(&req.images[i], canvas, short_edge)?;
            crate::keyframe::keyframe_to_vae_pixels(&prepared)
        },
        &req.cancel,
        on_progress,
    )?;
    if req.cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    Ok(assemble_encode_artifact(
        &req.recipe,
        &latents,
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
    ) -> mlx_gen::gen_core::Result<RefModArtifact> {
        self.validate(req)?;
        if req.cancel.is_cancelled() {
            return Err(GenCoreError::Canceled);
        }
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let vae = MiniMaxH3VideoVae::load_encode_only(&self.root, self.dtype)?;
        let artifact = extract_with_vae(&vae, req, on_progress);
        drop(vae);
        Ok(artifact?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_advertises_encode_on_mlx() {
        let d = refmod_extractor_descriptor();
        assert_eq!(d.id, "minimax_h3_refmod");
        assert_eq!(d.backend, "mlx");
        assert_eq!(d.modes, &[RefModMode::Encode]);
        assert_eq!(d.latent_channels, 24);
        assert!(d.mac_only);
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
        // Loading is weights-free: the VAE is mapped per extraction, not here.
        let x = load_refmod_extractor(&spec).unwrap();
        assert_eq!(x.descriptor().id, REFMOD_EXTRACTOR_ID);
    }

    #[test]
    fn invalid_requests_are_refused_before_the_vae_loads() {
        let tmp = tempfile::tempdir().unwrap();
        let x = MiniMaxH3RefModExtractor {
            descriptor: refmod_extractor_descriptor(),
            root: tmp.path().to_path_buf(),
            dtype: Dtype::Float32,
        };
        let mut req = RefModExtractRequest {
            images: Vec::new(),
            recipe: mlx_gen::gen_core::refmod::RefModRecipe::identity("x"),
            cancel: Default::default(),
        };
        let mut events = Vec::new();
        let e = x.extract(&req, &mut |p| events.push(p)).err().unwrap();
        assert!(e.to_string().contains("at least one"), "{e}");
        req.images.push(mlx_gen::gen_core::Image {
            width: 32,
            height: 32,
            pixels: vec![0; 32 * 32 * 3],
        });
        req.recipe.mode = RefModMode::Training;
        let e = x.extract(&req, &mut |p| events.push(p)).err().unwrap();
        assert!(matches!(e, GenCoreError::Unsupported(_)), "{e}");
        req.recipe.mode = RefModMode::Encode;
        req.cancel.cancel();
        assert!(matches!(
            x.extract(&req, &mut |p| events.push(p)),
            Err(GenCoreError::Canceled)
        ));
        assert!(events.is_empty(), "nothing loaded: {events:?}");
    }
}
