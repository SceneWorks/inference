//! Shared 1D audio latent codec & neural vocoder contract (`SW-6999`, `COMP-2`).
//!
//! Aligns all `crates/audio/*` waveform/spectrogram codecs and neural vocoders behind one
//! backend-neutral [`AudioCodecDescriptor`] + [`TilingLaw`] surface without creating any cycle
//! between `candle-audio` and `candle-gen`.

use candle_core::Tensor;
pub use gen_core::latent_codec::{
    AudioCodecDescriptor, AudioCodecKind, DecodeOverrideKind, TemporalTilingLaw, TilingLaw,
    TilingQualityClass, AUDIO_BOUNDED_TILING_LAW, AUDIO_CODEC_TILING_LAW,
};
pub use gen_core::tiling::TilingConfig;
pub use gen_core::CancelFlag;

use crate::{AudioError, Result};

/// Bounded vs monolithic execution mode for a 1D [`AudioLatentCodec`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioDecodeMode {
    /// Decode the full frame sequence in a single pass.
    SinglePass,
    /// Decode with bounded temporal chunk/halo tiling (respecting [`TilingLaw`]).
    Bounded {
        chunk_frames: usize,
        halo_frames: usize,
    },
}

/// Shared contract for 1D audio latent codecs, RVQ waveform decoders, and neural vocoders (`SW-6999`).
///
/// Parallel to `LatentCodec` in the image/video backend crates: continuous VAEs (`Oobleck`,
/// `DacDecoder`, `SameAutoencoder`), mel-VAE + BigVGAN pairs (`MMAudio`), neural vocoders
/// (`HiFT`, `iSTFTNet`), and RVQ/RLFQ token codecs (`XY_Tokenizer`, `MOSS-Audio-Tokenizer`,
/// `Xcodec`) declare their exact sample rate, hop length, channel geometry, and bounded/halo
/// [`TilingLaw`] while keeping essential singleton decode variance explicit.
pub trait AudioLatentCodec {
    /// Static weights-free codec metadata descriptor (`sample_rate`, `hop_length`, `tiling_law`).
    fn codec_descriptor(&self) -> AudioCodecDescriptor;

    /// Temporal / halo tiling law governing bounded execution (`MEM-1`).
    fn tiling_law(&self) -> &'static TilingLaw {
        self.codec_descriptor().tiling_law
    }

    /// Output PCM sample rate in Hz.
    fn sample_rate_hz(&self) -> u32 {
        self.codec_descriptor().sample_rate_hz
    }

    /// Output PCM channel count (1 = mono, 2 = stereo).
    fn output_channels(&self) -> u16 {
        self.codec_descriptor().output_channels
    }

    /// Decoder upsampling ratio (samples emitted per latent/mel/code frame).
    fn hop_length(&self) -> u32 {
        self.codec_descriptor().hop_length
    }

    /// Whether continuous waveform encoding is supported on this instance.
    fn supports_encode(&self) -> bool {
        false
    }

    /// Expected PCM output length for `latent_frames` inputs, before codec-specific tail trim.
    fn expected_samples(&self, latent_frames: usize) -> usize {
        latent_frames.saturating_mul(self.hop_length() as usize)
    }

    /// Decode a continuous `[B, C_lat, T_lat]` latent or mel spectrogram tensor into PCM `[B, C_out, S]`.
    fn decode_latent(&self, _latents: &Tensor, cancel: Option<&CancelFlag>) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(AudioError::Canceled);
        }
        Err(AudioError::Msg(format!(
            "{}: continuous latent decoding requires discrete tokens or additional conditioning",
            self.codec_descriptor().codec_id
        )))
    }

    /// Encode a `[B, C_out, S]` waveform tensor into latent representation when supported.
    fn encode_audio(&self, _audio: &Tensor, cancel: Option<&CancelFlag>) -> Result<Tensor> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(AudioError::Canceled);
        }
        Err(AudioError::Msg(format!(
            "{}: audio encoding is not supported on this codec",
            self.codec_descriptor().codec_id
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyAudioCodec;

    impl AudioLatentCodec for DummyAudioCodec {
        fn codec_descriptor(&self) -> AudioCodecDescriptor {
            AudioCodecDescriptor {
                codec_id: "dummy_oobleck",
                kind: AudioCodecKind::OobleckVae,
                sample_rate_hz: 48_000,
                output_channels: 2,
                latent_channels: 64,
                hop_length: 1920,
                causal: false,
                tiling_law: &AUDIO_BOUNDED_TILING_LAW,
            }
        }
    }

    #[test]
    fn audio_codec_contract_reports_geometry_and_checks_cancellation() {
        let codec = DummyAudioCodec;
        assert_eq!(codec.sample_rate_hz(), 48_000);
        assert_eq!(codec.output_channels(), 2);
        assert_eq!(codec.hop_length(), 1920);
        assert_eq!(codec.expected_samples(10), 19_200);
        assert!(!codec.supports_encode());
        assert!(codec.tiling_law().supports_decode_quality_bound());

        let canceled = CancelFlag::new();
        canceled.cancel();
        let dummy = Tensor::zeros(
            (1, 64, 4),
            candle_core::DType::F32,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        assert!(matches!(
            codec.decode_latent(&dummy, Some(&canceled)),
            Err(AudioError::Canceled)
        ));
    }
}
