//! PCM delivery on the absolute video-frame and native 40 Hz latent clocks.

use std::borrow::Cow;
use std::ops::Range;

use gen_core::h3_continuity::{clock_boundary, H3_CONTINUITY_AUDIO_HZ, H3_CONTINUITY_FPS};
use gen_core::{AudioTrack, Error, Result};

use crate::h3_audio_config::AUDIO_SAMPLE_RATE;

/// Convert an absolute audio latent row to a sample boundary on the decoder's own clock.
pub(crate) fn decoder_audio_origin(latent: u64, sample_rate: u32) -> Result<u64> {
    if sample_rate == 0 {
        return Err(invalid("audio sample rate must be positive"));
    }
    let hz = u128::from(H3_CONTINUITY_AUDIO_HZ);
    u64::try_from((u128::from(latent) * u128::from(sample_rate) + hz / 2) / hz)
        .map_err(|_| invalid("audio latent sample origin overflows"))
}

/// Fit a native decode through its intended endpoint. Check the raw decode against the local
/// video duration before fitting: native audio row counts still round the local duration, even
/// when the first row has an absolute phase offset. The phase can add another fraction of a token
/// to the required tail correction without indicating an invalid decode.
///
/// The ramp duration preserves the provider's existing tail-padding behavior (zero for Candle,
/// 1 ms for MLX). The same policy applies to every stem.
pub fn fit_decoder_audio_tail(
    mut track: AudioTrack,
    frames: usize,
    want: usize,
    pad_join_ramp_seconds: f64,
) -> Result<AudioTrack> {
    if track.sample_rate == 0 {
        return Err(invalid("audio sample rate must be positive"));
    }
    let channels = usize::from(track.channels);
    if channels == 0 {
        return Err(invalid("the decoded soundtrack declares zero channels"));
    }
    if !track.samples.len().is_multiple_of(channels) {
        return Err(invalid(&format!(
            "{} interleaved samples is not a whole number of {channels}-channel frames",
            track.samples.len()
        )));
    }
    let nominal = clock_boundary(frames as u64, AUDIO_SAMPLE_RATE)?;
    let have = track.samples.len() / channels;
    let drift = (have as f64 - nominal as f64) / f64::from(track.sample_rate);
    let max_drift = 0.5 / f64::from(H3_CONTINUITY_AUDIO_HZ);
    if drift.abs() > max_drift + 1e-6 {
        return Err(invalid(&format!(
            "the decoded soundtrack is {have} samples against the {nominal} that {frames} \
             frames at {H3_CONTINUITY_FPS} fps implies — {drift:+.4} s, beyond the \
             {max_drift} s the audio-latent rounding can produce. That is a geometry error, not a mux one"
        )));
    }
    // The decoder's origin is at most half a latent tick away from the video boundary. Allow
    // one sample for integer-clock rounding, and keep the destination tied to the local clip.
    let origin_limit = u64::from(AUDIO_SAMPLE_RATE / H3_CONTINUITY_AUDIO_HZ / 2) + 1;
    if (want as u64).abs_diff(nominal) > origin_limit {
        return Err(invalid(
            "decoder PCM target is outside the native window geometry",
        ));
    }
    want.checked_mul(channels)
        .ok_or_else(|| invalid("PCM length exceeds platform limits"))?;
    fit_tail(
        &mut track.samples,
        channels,
        want,
        track.sample_rate,
        pad_join_ramp_seconds,
    );
    for stem in &mut track.stems {
        fit_tail(
            &mut stem.samples,
            channels,
            want,
            track.sample_rate,
            pad_join_ramp_seconds,
        );
    }
    Ok(track)
}

/// Deliver the untrimmed linked clip on the video-frame clock. First reconcile the decoded
/// duration at its actual latent origin, then place that PCM at the nominal video boundary.
/// The existing absolute crop operation supplies silence for a late first row and drops whole
/// interleaved channel-frames for an early first row.
pub(crate) fn fit_audio_to_interval(
    track: AudioTrack,
    frames: usize,
    origin: u64,
    absolute: Range<u64>,
    pad_join_ramp_seconds: f64,
) -> Result<AudioTrack> {
    let want = absolute
        .end
        .checked_sub(origin)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or_else(|| invalid("invalid decoder PCM interval"))?;
    let mut track = fit_decoder_audio_tail(track, frames, want, pad_join_ramp_seconds)?;
    if origin != absolute.start {
        let channels = usize::from(track.channels);
        for samples in std::iter::once(&mut track.samples)
            .chain(track.stems.iter_mut().map(|stem| &mut stem.samples))
        {
            let (present, missing) =
                pcm_alignment(samples.len(), channels, origin, absolute.clone())?;
            let length = missing + present.len();
            if length > samples.len() {
                samples.resize(length, 0.0);
            }
            samples.copy_within(present, missing);
            samples[..missing].fill(0.0);
            samples.truncate(length);
        }
    }
    Ok(track)
}

pub(crate) fn aligned_pcm(
    samples: &[f32],
    channels: usize,
    origin: u64,
    absolute: Range<u64>,
) -> Result<Cow<'_, [f32]>> {
    let (present, missing) = pcm_alignment(samples.len(), channels, origin, absolute)?;
    let present = &samples[present];
    if missing == 0 {
        Ok(Cow::Borrowed(present))
    } else {
        let mut aligned = Vec::with_capacity(missing + present.len());
        aligned.resize(missing, 0.0);
        aligned.extend_from_slice(present);
        Ok(Cow::Owned(aligned))
    }
}

fn pcm_alignment(
    samples: usize,
    channels: usize,
    origin: u64,
    absolute: Range<u64>,
) -> Result<(Range<usize>, usize)> {
    let values = |frames: u64| {
        usize::try_from(frames)
            .ok()
            .and_then(|frames| frames.checked_mul(channels))
            .ok_or_else(|| invalid("absolute PCM interval exceeds local limits"))
    };
    let desired = absolute
        .end
        .checked_sub(absolute.start)
        .ok_or_else(|| invalid("absolute PCM interval is reversed"))?;
    let start = values(absolute.start.saturating_sub(origin))?;
    let end = values(absolute.end.saturating_sub(origin))?;
    if end > samples {
        return Err(invalid(
            "decoded PCM falls short of the absolute window end",
        ));
    }
    let present = start..end;
    let missing = values(desired)? - present.len();
    Ok((present, missing))
}

// Fit a buffer by value count so stems with a partial final channel-frame are still truncated.
// When adding trailing silence, preserve the provider's raised-cosine fade before the join.
fn fit_tail(
    samples: &mut Vec<f32>,
    channels: usize,
    want: usize,
    sample_rate: u32,
    pad_join_ramp_seconds: f64,
) {
    let target = want * channels;
    match samples.len().cmp(&target) {
        std::cmp::Ordering::Greater => samples.truncate(target),
        std::cmp::Ordering::Equal => {}
        std::cmp::Ordering::Less => {
            let have = samples.len() / channels;
            let ramp =
                ((f64::from(sample_rate) * pad_join_ramp_seconds).round() as usize).min(have);
            for k in 0..ramp {
                // Raised cosine over the last `ramp` frames of content. Exactly 1.0 at k = 0 and
                // exactly 0.0 at k = ramp - 1, so neither end of the fade is itself an edge: the
                // content before it is untouched and the silence after it joins zero to zero.
                let gain = if ramp == 1 {
                    0.0
                } else {
                    0.5 * (1.0 + (std::f64::consts::PI * k as f64 / (ramp - 1) as f64).cos())
                };
                let frame = have - ramp + k;
                for c in 0..channels {
                    samples[frame * channels + c] *= gain as f32;
                }
            }
            samples.resize(target, 0.0);
        }
    }
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("minimax_h3 mux: {reason}"))
}
