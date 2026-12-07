//! Preparing catalog clips through the existing MLX video VAE and native audio encoder.

use std::path::Path;

use gen_core_ltx::training_clip::{
    audio_encoder_mel, check_clip_cancel, clip_fingerprint, write_prepared_clip, Ltx25ClipAssets,
    Ltx25ClipInput, Ltx25PreparedReceipt,
};
use mlx_gen::{
    gen_core::{CancelFlag, Error, LoadSpec, Result, WeightsSource},
    weights::{to_dtype, Weights},
};
use mlx_rs::{
    ops::{multiply, subtract},
    Array, Dtype,
};

use crate::{
    audio_vae::AudioEncoder,
    config::{AudioVaeConfig, LtxVaeConfig},
    vae::LtxVideoVae,
};

pub struct Ltx25ClipEncoder {
    assets: Ltx25ClipAssets,
    video_config: LtxVaeConfig,
    video_encoder: Option<LtxVideoVae>,
    audio_encoder: Option<AudioEncoder>,
}

impl Ltx25ClipEncoder {
    pub fn load(spec: &LoadSpec, audio_encoder: &Path) -> Result<Self> {
        Self::load_with_cancel(spec, audio_encoder, &CancelFlag::new())
    }

    pub fn load_with_cancel(
        spec: &LoadSpec,
        audio_encoder: &Path,
        cancel: &CancelFlag,
    ) -> Result<Self> {
        spec.validate_prepared_file_pins()?;
        let WeightsSource::Dir(root) = &spec.weights else {
            return Err(Error::Unsupported(
                "LTX-2.5 clip preparation expects a split component directory".into(),
            ));
        };
        let bundle = crate::bundle::resolve_split_bundle(spec)?;
        let component = crate::model::ltx25_video_component(spec);
        let video = bundle.require(component)?;
        let component_path = video.path();
        let component_root = component_path.parent().unwrap_or(root);
        let path = crate::model::ltx25_encoder_path(component_root, component, component_path);
        let assets = Ltx25ClipAssets::load(&path, video.config()?, audio_encoder, cancel)?;
        let video_config = LtxVaeConfig::from_bundle(&bundle, component)?;
        Ok(Self {
            assets,
            video_config,
            video_encoder: None,
            audio_encoder: None,
        })
    }

    pub fn fingerprint(&self, clip: &Ltx25ClipInput<'_>) -> Result<Ltx25PreparedReceipt> {
        self.assets.verify_unchanged()?;
        clip_fingerprint(clip, self.assets.identity("mlx-f32")?)
    }

    pub fn prepare(
        &mut self,
        clip: &Ltx25ClipInput<'_>,
        output: &Path,
        cancel: &CancelFlag,
    ) -> Result<Ltx25PreparedReceipt> {
        check_clip_cancel(cancel)?;
        let receipt = self.fingerprint(clip)?;
        // Materialize the first device result before launching the second encoder. Only the
        // host-side video latent crosses the phase boundary, rather than a deferred MLX graph.
        let video_latents = self.encode_video(clip, receipt.video_shape)?;
        check_clip_cancel(cancel)?;
        let audio_latents = self.encode_audio(clip, receipt.audio_shape, cancel)?;
        self.assets.verify_unchanged()?;
        write_prepared_clip(output, &receipt, &video_latents, &audio_latents, cancel)?;
        Ok(receipt)
    }

    fn encode_video(
        &mut self,
        clip: &Ltx25ClipInput<'_>,
        expected: [usize; 5],
    ) -> mlx_gen::Result<Vec<f32>> {
        if self.video_encoder.is_none() {
            self.video_encoder = Some(self.assets.read_video(|path| {
                let weights = Weights::from_file(path)?;
                weights.materialize()?;
                LtxVideoVae::encoder_only(&weights, &self.video_config)
            })?);
        }
        let g = clip.geometry;
        let shape = [
            1,
            i32::try_from(g.frames).map_err(|error| error.to_string())?,
            i32::try_from(g.height).map_err(|error| error.to_string())?,
            i32::try_from(g.width).map_err(|error| error.to_string())?,
            3,
        ];
        let rgb = Array::from_slice(clip.rgb24, &shape);
        let video = to_dtype(&rgb.transpose_axes(&[0, 4, 1, 2, 3])?, Dtype::Float32)?;
        let video = subtract(
            &multiply(&video, Array::from_f32(1.0 / 127.5))?,
            Array::from_f32(1.0),
        )?;
        let encoded = self
            .video_encoder
            .as_ref()
            .expect("encoder loaded")
            .encode(&video)?;
        host_values(encoded, &expected, "video")
    }

    fn encode_audio(
        &mut self,
        clip: &Ltx25ClipInput<'_>,
        expected: [usize; 4],
        cancel: &CancelFlag,
    ) -> mlx_gen::Result<Vec<f32>> {
        let mel = audio_encoder_mel(clip, cancel)?;
        if self.audio_encoder.is_none() {
            let config = AudioVaeConfig::from_ddconfig(self.assets.audio_ddconfig());
            self.audio_encoder = Some(self.assets.read_audio(|path| {
                let weights = Weights::from_file(path)?;
                AudioEncoder::from_weights(&weights, &config)
            })?);
        }
        let mel = Array::from_slice(
            &mel.values,
            &[
                1,
                2,
                i32::try_from(mel.frames).map_err(|error| error.to_string())?,
                i32::try_from(mel.bins).map_err(|error| error.to_string())?,
            ],
        );
        let encoded = self
            .audio_encoder
            .as_ref()
            .expect("encoder loaded")
            .encode(&mel)?;
        host_values(encoded, &expected, "audio")
    }
}

fn host_values(encoded: Array, expected: &[usize], modality: &str) -> mlx_gen::Result<Vec<f32>> {
    if !encoded
        .shape()
        .iter()
        .map(|&axis| axis as usize)
        .eq(expected.iter().copied())
    {
        return Err(mlx_gen::Error::Msg(format!(
            "LTX-2.5 {modality} encoder returned {:?}, expected {expected:?}",
            encoded.shape()
        )));
    }
    let encoded = crate::contiguous(&to_dtype(&encoded, Dtype::Float32)?)?;
    mlx_gen::exec_policy::materialize(&encoded)?;
    Ok(encoded.as_slice::<f32>().to_vec())
}
