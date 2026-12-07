//! Preparing catalog clips through the existing Candle video VAE and native audio encoder.

use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::{CancelFlag, Error, LoadSpec, Result, WeightsSource};
use gen_core_ltx::{
    ltx_checkpoint::LtxComponent,
    training_clip::{
        audio_encoder_mel, check_clip_cancel, clip_fingerprint, write_prepared_clip,
        Ltx25ClipAssets, Ltx25ClipInput, Ltx25PreparedReceipt,
    },
};

use crate::{
    audio_vae::encoder::AudioEncoder,
    config::AudioVaeConfig,
    tier::{ltx25_vae_encoder_vb, Ltx25Tier},
    vae::LtxVideoVae,
};

pub struct Ltx25ClipEncoder {
    assets: Ltx25ClipAssets,
    device: Device,
    converted: bool,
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
        let video_component = crate::ltx25_video_component(
            spec.components
                .contains_key(LtxComponent::DiffusionVideoVae.id()),
        );
        let video = bundle.require(video_component)?;
        let component_path = video.path();
        let component_root = component_path.parent().unwrap_or(root);
        let video_path = crate::ltx25_encoder_path(component_root, video_component, component_path);
        let converted = Ltx25Tier::detect(component_root)?.is_some();
        let assets = Ltx25ClipAssets::load(&video_path, video.config()?, audio_encoder, cancel)?;
        Ok(Self {
            assets,
            device: candle_gen::default_device()?,
            converted,
            video_encoder: None,
            audio_encoder: None,
        })
    }

    pub fn fingerprint(&self, clip: &Ltx25ClipInput<'_>) -> Result<Ltx25PreparedReceipt> {
        self.assets.verify_unchanged()?;
        let backend = match self.device {
            Device::Cpu => "candle-cpu-f32",
            Device::Cuda(_) => "candle-cuda-f32",
            Device::Metal(_) => "candle-metal-f32",
        };
        clip_fingerprint(clip, self.assets.identity(backend)?)
    }

    pub fn prepare(
        &mut self,
        clip: &Ltx25ClipInput<'_>,
        output: &Path,
        cancel: &CancelFlag,
    ) -> Result<Ltx25PreparedReceipt> {
        check_clip_cancel(cancel)?;
        let receipt = self.fingerprint(clip)?;
        // Keep video and audio activation workspaces disjoint. The only data crossing from the
        // video forward to the audio forward is the much smaller host-side video latent.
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
    ) -> candle_gen::Result<Vec<f32>> {
        if self.video_encoder.is_none() {
            self.video_encoder = Some(self.assets.read_video(|path| {
                let vb = if self.converted {
                    ltx25_vae_encoder_vb(path, DType::F32, &self.device)?.pp("vae")
                } else {
                    candle_gen::mmap_var_builder(&[path.to_path_buf()], DType::F32, &self.device)?
                };
                LtxVideoVae::new_encoder_only(vb, crate::config::LATENT_CHANNELS, 4)
                    .map_err(candle_gen::CandleError::from)
            })?);
        }
        let geometry = clip.geometry;
        let rgb8 = Tensor::from_slice(
            clip.rgb24,
            (
                1,
                geometry.frames as usize,
                geometry.height as usize,
                geometry.width as usize,
                3,
            ),
            &self.device,
        )?;
        let video = rgb8
            .permute((0, 4, 1, 2, 3))?
            .to_dtype(DType::F32)?
            .affine(1.0 / 127.5, -1.0)?;
        drop(rgb8);
        let encoded = __model_proof_output!(self
            .video_encoder
            .as_ref()
            .expect("encoder loaded")
            .encode(&video))?;
        if encoded.dims() != expected {
            return Err(candle_gen::CandleError::Msg(format!(
                "LTX-2.5 video encoder returned {:?}, expected {expected:?}",
                encoded.dims()
            )));
        }
        Ok(encoded.flatten_all()?.to_vec1::<f32>()?)
    }

    fn encode_audio(
        &mut self,
        clip: &Ltx25ClipInput<'_>,
        expected: [usize; 4],
        cancel: &CancelFlag,
    ) -> candle_gen::Result<Vec<f32>> {
        let mel = audio_encoder_mel(clip, cancel)?;
        if self.audio_encoder.is_none() {
            let config = AudioVaeConfig::from_ddconfig(self.assets.audio_ddconfig());
            self.audio_encoder = Some(self.assets.read_audio(|path| {
                let vb =
                    candle_gen::mmap_var_builder(&[path.to_path_buf()], DType::F32, &self.device)?
                        .pp("audio_vae");
                AudioEncoder::load(&vb, &config).map_err(candle_gen::CandleError::from)
            })?);
        }
        let mel = Tensor::from_vec(mel.values, (1, 2, mel.frames, mel.bins), &self.device)?;
        let encoded = __model_proof_output!(self
            .audio_encoder
            .as_ref()
            .expect("encoder loaded")
            .encode(&mel))?;
        if encoded.dims() != expected {
            return Err(candle_gen::CandleError::Msg(format!(
                "LTX-2.5 audio encoder returned {:?}, expected {expected:?}",
                encoded.dims()
            )));
        }
        Ok(encoded.flatten_all()?.to_vec1::<f32>()?)
    }
}
