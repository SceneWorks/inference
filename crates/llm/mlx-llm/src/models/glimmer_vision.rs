//! Muse Glimmer 1.5 perception. Each independent temporal patch (a duplicated
//! still or two ordered video frames) is fully evaluated before the next one.
use super::qwen35_vision::{load_vision_projection, VisionBlock};
use crate::error::{Error, Result};
use crate::primitives::{
    nn::{gelu_fp32, layer_norm_fp32, rms_norm_unscaled},
    Projection, Weights,
};
use core_llm::glimmer::{self as g, Attention, Grid, Media};
use mlx_layers::{exec_policy::MlxExecPolicy, gen_core::exec_policy::ExecPolicy as _};
use mlx_rs::{
    ops::{add, multiply},
    Array, Dtype,
};

#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) mod probe;

pub(super) fn norm(x: &Array, w: &Array, b: &Array, eps: f32) -> Result<Array> {
    #[cfg(all(test, feature = "model-inference-proof"))]
    if probe::welford() {
        return crate::primitives::decode_kernels::vision_welford::apply(x, w, b, eps);
    }
    layer_norm_fp32(x, w, b, eps)
}

// Keep each temporary local to its original expression in every build.
#[inline]
fn observed(_name: &str, value: Array) -> Array {
    #[cfg(all(test, feature = "model-inference-proof"))]
    probe::record(_name, &value);
    value
}

struct Norm(Array, Array);
impl Norm {
    fn forward(&self, x: &Array) -> Result<Array> {
        norm(x, &self.0, &self.1, g::VISION_NORM_EPS as f32)
    }
}

pub(crate) struct Tower {
    heads: i32,
    patch: Projection,
    table: Array,
    pre: Norm,
    layers: Vec<(Attention, VisionBlock)>,
    post: Norm,
    fc1: Projection,
    fc2: Projection,
    project: Projection,
}

impl Tower {
    pub(crate) fn load(w: &Weights, config: g::Config) -> Result<Self> {
        Self::build(w, config, g::VISION_LAYERS, g::VISION_HEADS as i32)
    }

    #[cfg(test)]
    pub(crate) fn tiny(w: &Weights, config: g::Config) -> Result<Self> {
        Self::build(w, config, 4, 2)
    }

    fn build(w: &Weights, config: g::Config, depth: usize, heads: i32) -> Result<Self> {
        let cancel = core_llm::active_load_cancel();
        crate::primitives::weights::check_cancel(cancel.as_ref())?;
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm(
                w.require(&format!("model.vision_tower.{name}.weight"))?
                    .clone(),
                w.require(&format!("model.vision_tower.{name}.bias"))?
                    .clone(),
            ))
        };
        let proj = |name: &str| load_vision_projection(w, name, mlx_layers::glimmer_q8::GROUP_SIZE);
        let layers = (0..depth)
            .map(|i| {
                crate::primitives::weights::check_cancel(cancel.as_ref())?;
                let attention = config
                    .vision_attention(i)
                    .map_err(|e| Error::Config(e.to_string()))?;
                Ok((attention, VisionBlock::glimmer(w, i)?))
            })
            .collect::<Result<_>>()?;
        let tower = Self {
            heads,
            patch: proj("model.vision_tower.patch_embedder.patch_embedding")?,
            table: w
                .require("model.vision_tower.patch_embedder.position_embedding_table.weight")?
                .clone(),
            pre: norm("ln_pre")?,
            layers,
            post: norm("ln_post")?,
            fc1: proj("model.vision_adapter.fc1")?,
            fc2: proj("model.vision_adapter.fc2")?,
            project: proj("model.vision_projection")?,
        };
        w.verify_accessed_gpu_view_with_cancel(cancel.as_ref())?;
        Ok(tower)
    }

    fn position_embedding(&self, grid: Grid) -> Result<Array> {
        let n = (grid.width * grid.height) as i32;
        let (indices, weights): (Vec<_>, Vec<_>) = grid
            .positions()
            .flatten()
            .map(|(i, w)| (i as i32, w))
            .unzip();
        let selected = self
            .table
            .take_axis(Array::from_slice(&indices, &[4 * n]), 0)?
            .reshape(&[n, 4, self.table.shape()[1]])?;
        Ok(
            multiply(&selected, Array::from_slice(&weights, &[n, 4, 1]))?
                .sum_axis(1, false)?
                .as_dtype(self.table.dtype())?,
        )
    }

    pub(crate) fn encode(&self, media: &Media<'_>) -> Result<(Vec<f32>, Array)> {
        crate::decode::cancel::check_prefill()?;
        let grid = media.grid;
        let patches = media.patches().map_err(|e| Error::Msg(e.to_string()))?;
        let n = patches.rows as i32;
        let input = Array::from_slice(&patches.values, &[n, g::PATCH_FEATURES as i32])
            .as_dtype(self.table.dtype())?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        probe::record("input", &input);
        let hidden = observed(
            "pre",
            self.pre.forward(&observed(
                "sum",
                add(
                    observed("patch", self.patch.forward(&input)?),
                    observed("position", self.position_embedding(grid)?),
                )?,
            ))?,
        );
        let mut order = Vec::with_capacity(n as usize);
        let mut boundaries = vec![0];
        for indices in grid.windows() {
            order.extend(indices.into_iter().map(|i| i as i32));
            boundaries.push(order.len() as i32);
        }
        let mut inverse = vec![0; n as usize];
        for (i, &pos) in order.iter().enumerate() {
            inverse[pos as usize] = i as i32;
        }
        let mut x = hidden.take_axis(Array::from_slice(&order, &[n]), 0)?;
        let dim = self.table.shape()[1] / self.heads;
        let (cos, sin) = rope(grid, &order, dim)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        {
            probe::record("cos", &cos);
            probe::record("sin", &sin);
        }
        let exec = MlxExecPolicy::new();
        let global = [0, n];
        for (attn, block) in &self.layers {
            crate::decode::cancel::check_prefill()?;
            let bounds = if *attn == Attention::Local {
                &boundaries[..]
            } else {
                &global[..]
            };
            x = block.forward(
                &x,
                &cos,
                &sin,
                self.heads,
                dim,
                g::VISION_NORM_EPS as f32,
                bounds,
                Some(super::qwen35::qwen4::SMALL_ATTN_SCORES),
            )?;
            exec.materialize(&x)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            probe::record("block", &x);
        }
        let x = self
            .post
            .forward(&x.take_axis(Array::from_slice(&inverse, &[n]), 0)?)?;
        let merged = merge(&x, grid)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        {
            probe::record("post", &x);
            probe::record("merge", &merged);
        }
        let x = observed(
            "gelu1",
            gelu_fp32(&observed("fc1", self.fc1.forward(&merged)?))?,
        );
        let x = observed("gelu2", gelu_fp32(&observed("fc2", self.fc2.forward(&x)?))?);
        let features = rms_norm_unscaled(
            &observed("project", self.project.forward(&x)?),
            g::RMS_NORM_EPS as f32,
        )?;
        exec.materialize(&features)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        probe::record("features", &features);
        Ok((patches.values, features))
    }
}

/// One-based column then row angles. HF stores NeoX half-split Q/K.
fn rope(grid: Grid, order: &[i32], dim: i32) -> Result<(Array, Array)> {
    let axis = crate::primitives::Rope::standard(dim / 2, g::VISION_ROPE_THETA as f32);
    #[cfg(all(test, feature = "model-inference-proof"))]
    let axis = probe::axis(axis)?;
    let mut angles = Vec::with_capacity(order.len() * dim as usize);
    for &i in order {
        let start = angles.len();
        for p in [i % grid.width as i32, i / grid.width as i32] {
            angles.extend(axis.inv_freq().iter().map(|f| (p + 1) as f32 * f));
        }
        angles.extend_from_within(start..);
    }
    let a = Array::from_slice(&angles, &[1, order.len() as i32, dim]);
    Ok((mlx_rs::ops::cos(&a)?, mlx_rs::ops::sin(&a)?))
}

/// Video pools in FP32 before channel-major 2x2 pixel unshuffle.
fn merge(x: &Array, grid: Grid) -> Result<Array> {
    let (mut h, mut w, c) = (grid.height as i32, grid.width as i32, x.shape()[1]);
    let x = if grid.video {
        h /= 2;
        w /= 2;
        x.reshape(&[h, 2, w, 2, c])?
            .transpose_axes(&[0, 2, 1, 3, 4])?
            .reshape(&[h * w, 4, c])?
            .as_dtype(Dtype::Float32)?
            .mean_axis(1, false)?
            .as_dtype(x.dtype())?
    } else {
        x.clone()
    };
    Ok(x.reshape(&[h / 2, 2, w / 2, 2, c])?
        .transpose_axes(&[0, 2, 4, 1, 3])?
        .reshape(&[h * w / 4, c * 4])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::kv_cache::testing::{host, on_cpu};

    #[test]
    fn glimmer_video_pools_before_channel_major_merge() {
        on_cpu(|| {
            let pixels =
                Array::from_slice(&(0..32).map(|v| v as f32).collect::<Vec<_>>(), &[16, 2]);
            let mut grid = Grid {
                height: 4,
                width: 4,
                video: true,
            };
            let video = merge(&pixels, grid).unwrap();
            assert_eq!(video.shape(), &[1, 8]);
            assert_eq!(host(&video), [5., 9., 21., 25., 6., 10., 22., 26.]);
            grid.video = false;
            let image = merge(&pixels, grid).unwrap();
            assert_eq!(image.shape(), &[4, 8]);
            assert_eq!(host(&image)[..8], [0., 2., 8., 10., 1., 3., 9., 11.]);
        });
    }
}
