//! Read back the actual native MLX inputs in the guarded continuous-window proof.

use std::cell::Cell;

use mlx_gen::{Error, Result};
use mlx_rs::{ops, Array, Dtype};

use super::{LtxWindow, LtxWindowLatents, LtxWindowScene, LtxWindowStep};
use crate::pipeline::DistilledAvConditioning;

pub(super) fn enabled() -> bool {
    matches!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok("ltx23_windows_real::ltx23_native_windows_real")
    )
}

pub(super) fn decode_memory(window: &LtxWindow, phase: &str) {
    if enabled() {
        println!(
            "LTX23_WINDOW_DECODE_MEMORY window={} phase={phase} active_bytes={} cache_bytes={} peak_bytes={}",
            window.index,
            mlx_rs::memory::get_active_memory(),
            mlx_rs::memory::get_cache_memory(),
            mlx_rs::memory::get_peak_memory(),
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Applied {
    pub(super) clean_motion: (usize, usize),
    pub(super) scene: bool,
}

pub(super) struct Prediction<'a> {
    window: &'a LtxWindow,
    step: &'a LtxWindowStep,
    latents: &'a LtxWindowLatents,
    motion: Option<&'a LtxWindowLatents>,
    scene: Option<&'a LtxWindowScene>,
    plane: [usize; 3],
    observed: Cell<Option<Applied>>,
}

impl<'a> Prediction<'a> {
    pub(super) fn new(
        window: &'a LtxWindow,
        step: &'a LtxWindowStep,
        latents: &'a LtxWindowLatents,
        motion: Option<&'a LtxWindowLatents>,
        scene: Option<&'a LtxWindowScene>,
        plane: [usize; 3],
    ) -> Self {
        Self {
            window,
            step,
            latents,
            motion,
            scene,
            plane,
            observed: Cell::new(None),
        }
    }

    pub(super) fn observe(
        &self,
        video: (&Array, &Array),
        audio: (&Array, &Array),
        conditioning: &DistilledAvConditioning<'_>,
    ) -> Result<()> {
        let [channels, height, width] = self.plane;
        let spatial = height * width;
        let planes = self.window.video_latents.len();
        let rows = self.window.audio_latents.len();
        check_native_positions(
            self.window,
            spatial,
            conditioning.video_pos,
            conditioning.audio_pos,
        )?;

        let mut held_video = 0;
        let mut held_audio = 0;
        if let Some(motion) = self.motion {
            if !motion.video.is_empty() {
                let actual = token_values(video.0, 0, self.step.held_video_latents * spatial)?;
                held_video = check_video_prefix(&motion.video, &actual, channels, spatial)?;
            }
            if !motion.audio.is_empty() {
                let actual = token_values(audio.0, 0, self.step.held_audio_latents)?;
                check_bits(&motion.audio, &actual, "held audio tokens")?;
                require_signal(&motion.audio, "held audio tokens")?;
                held_audio = actual.len() / super::LtxCarryGeometry::AUDIO_ROW_VALUES;
            }
        }

        let video_dtype = video.0.dtype();
        let video_ticks = token_values(video.1, 0, planes * spatial)?;
        let audio_ticks = token_values(audio.1, 0, rows)?;
        let full_tick = scalar(self.step.sigma, video_dtype)?;
        let full = read(&full_tick)?[0];
        let selected_scene = if let Some(scene) = self.scene {
            require_signal(&scene.video, "inherited scene plane")?;
            let f = scene.target_row;
            let plane_size = channels * spatial;
            let source = self
                .latents
                .video
                .get(f * plane_size..(f + 1) * plane_size)
                .ok_or_else(|| invalid("scene anchor names a missing solver plane"))?;
            let packed = |values: &[f32]| -> Result<Array> {
                if values.len() != plane_size {
                    return Err(invalid("scene model plane has invalid geometry"));
                }
                Ok(
                    Array::from_slice(values, &[channels as i32, spatial as i32])
                        .transpose_axes(&[1, 0])?
                        .as_dtype(video_dtype)?,
                )
            };
            // Independently build the expected input in MLX compute precision. Reusing the
            // production model-view blend here would let a changed blend break both paths.
            let keep = scalar(1.0 - scene.strength, video_dtype)?;
            let guide = ops::subtract(&scalar(1.0, video_dtype)?, &keep)?;
            let base = ops::multiply(&packed(source)?, &keep)?;
            let reference = ops::multiply(&packed(&scene.video)?, &guide)?;
            let expected = read(&ops::add(&base, &reference)?)?;
            let actual = token_values(video.0, f * spatial, spatial)?;
            check_bits(
                &expected,
                &actual,
                "inherited scene at the native DiT input",
            )?;
            Some((f, read(&ops::multiply(&full_tick, &keep)?)?[0]))
        } else {
            None
        };

        for (plane, values) in video_ticks.chunks_exact(spatial).enumerate() {
            let expected = selected_scene
                .filter(|(target, _)| *target == plane)
                .map_or(if plane < held_video { 0.0 } else { full }, |(_, sigma)| {
                    sigma
                });
            check_sigma(values, expected, "native video token sigma")?;
        }
        for (row, &actual) in audio_ticks.iter().enumerate() {
            check_sigma(
                &[actual],
                if row < held_audio { 0.0 } else { full },
                "native audio token sigma",
            )?;
        }
        let applied = Applied {
            clean_motion: (held_video, held_audio),
            scene: selected_scene.is_some(),
        };
        if self.observed.replace(Some(applied)).is_some() {
            return Err(invalid("native predictor unexpectedly ran more than once"));
        }
        Ok(())
    }

    pub(super) fn finish(&self, clean: &LtxWindowLatents) -> Result<Applied> {
        let observed = self
            .observed
            .get()
            .ok_or_else(|| invalid("native DiT inputs were not inspected"))?;
        if let Some(motion) = self.motion {
            let video = clean
                .video
                .get(..motion.video.len())
                .ok_or_else(|| invalid("clean video prefix is missing"))?;
            let audio = clean
                .audio
                .get(..motion.audio.len())
                .ok_or_else(|| invalid("clean audio prefix is missing"))?;
            check_bits(
                &motion.video,
                video,
                "held video in the native clean estimate",
            )?;
            check_bits(
                &motion.audio,
                audio,
                "held audio in the native clean estimate",
            )?;
        }
        Ok(observed)
    }
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("LTX-2.3 MLX window proof: {reason}"))
}

fn scalar(value: f32, dtype: Dtype) -> Result<Array> {
    Ok(mlx_gen::array::scalar(value).as_dtype(dtype)?)
}

fn read(array: &Array) -> Result<Vec<f32>> {
    let copy = mlx_gen::array::contiguous(&array.as_dtype(Dtype::Float32)?)?;
    mlx_gen::exec_policy::materialize(&copy)?;
    copy.try_as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| invalid(&format!("native readback failed: {error}")))
}

fn token_values(array: &Array, start: usize, count: usize) -> Result<Vec<f32>> {
    if start + count > array.shape()[1] as usize {
        return Err(invalid(
            "native token selection exceeds the predictor input",
        ));
    }
    let indices: Vec<i32> = (start as i32..(start + count) as i32).collect();
    read(&array.take_axis(Array::from_slice(&indices, &[count as i32]), 1)?)
}

fn check_bits(expected: &[f32], actual: &[f32], label: &str) -> Result<()> {
    if !expected
        .iter()
        .map(|x| x.to_bits())
        .eq(actual.iter().map(|x| x.to_bits()))
    {
        return Err(invalid(&format!(
            "{label} differ from the verified native inputs"
        )));
    }
    Ok(())
}

fn check_video_prefix(
    expected: &[f32],
    actual: &[f32],
    channels: usize,
    spatial: usize,
) -> Result<usize> {
    let plane = channels * spatial;
    if actual.len() != expected.len() || !actual.len().is_multiple_of(plane) {
        return Err(invalid("held video token geometry differs"));
    }
    require_signal(expected, "held video tokens")?;
    for (host, native) in expected.chunks_exact(plane).zip(actual.chunks_exact(plane)) {
        for (xy, token) in native.chunks_exact(channels).enumerate() {
            if !host[xy..]
                .iter()
                .step_by(spatial)
                .map(|x| x.to_bits())
                .eq(token.iter().map(|x| x.to_bits()))
            {
                return Err(invalid("held video tokens differ from the verified prefix"));
            }
        }
    }
    Ok(actual.len() / plane)
}

fn require_signal(values: &[f32], label: &str) -> Result<()> {
    if !values
        .iter()
        .any(|&value| value.is_finite() && value != 0.0)
    {
        return Err(invalid(&format!("{label} contain no native signal")));
    }
    Ok(())
}

fn check_sigma(actual: &[f32], expected: f32, label: &str) -> Result<()> {
    if actual
        .iter()
        .any(|value| value.to_bits() != expected.to_bits())
    {
        return Err(invalid(&format!(
            "{label} differ from the resolved native mask"
        )));
    }
    Ok(())
}

fn check_native_positions(
    window: &LtxWindow,
    spatial: usize,
    video: &Array,
    audio: &Array,
) -> Result<()> {
    let [1, 3, tokens, 2] = video.shape() else {
        return Err(invalid("unexpected native video RoPE grid shape"));
    };
    let rows = window.video_latents.len();
    if (*tokens as usize) < rows * spatial
        || audio.shape() != [1, 1, window.audio_latents.len() as i32, 2]
    {
        return Err(invalid("native RoPE grid has the wrong extent"));
    }
    let video = read(video)?;
    let audio = read(audio)?;
    for (token, pair) in video[..rows * spatial * 2].chunks_exact(2).enumerate() {
        check_bits(
            &window.video_position_seconds(token / spatial),
            pair,
            "absolute video RoPE bounds",
        )?;
    }
    for (row, pair) in audio.chunks_exact(2).enumerate() {
        check_bits(
            &window.audio_position_seconds(row),
            pair,
            "absolute audio RoPE bounds",
        )?;
    }
    Ok(())
}

pub(super) fn check_decoder_origin(native: &Array, expected: &[f32]) -> Result<()> {
    require_signal(expected, "verified clean decoder origin")?;
    let actual = crate::continuity::read_rows(native, &(0..1), &[0, 2, 1, 3, 4])?;
    check_bits(
        expected,
        &actual,
        "clean origin at the native decoder input",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_prefix_matcher_rejects_lost_or_reordered_conditions() {
        let host = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tokens = [1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
        assert_eq!(check_video_prefix(&host, &tokens, 3, 2).unwrap(), 1);
        assert!(check_video_prefix(&host, &[0.0; 6], 3, 2).is_err());
        assert!(check_video_prefix(&host, &host, 3, 2).is_err());
        assert!(check_sigma(&[0.0, 0.25], 0.0, "held sigma").is_err());
        assert!(check_bits(&[1.0], &[0.0], "decoder origin").is_err());
    }
}
