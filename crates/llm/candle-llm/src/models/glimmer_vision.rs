//! Glimmer's ViT works on one independent temporal pair at a time. Keep the
//! published window order through every block (including global attention)
//! then invert it before pooling and pixel shuffle.
use crate::primitives::{
    attention::sdpa_gqa,
    nn::{gelu_erf, layer_norm, linear, rms_norm_unscaled},
    rope::{apply_glimmer_rope, Rope},
    AttnMask, Weights,
};
use crate::{Error, Result};
use candle_core::{DType, Device, Tensor};
use core_llm::glimmer::{self as g, Grid};

pub(crate) fn is_vision(name: &str) -> bool {
    name.starts_with("model.vision_tower.")
        || name.starts_with("model.vision_adapter.")
        || name == "model.vision_projection.weight"
}

// The largest biased projection is fc1. The temporary FP32 cast of its
// matrix and bias dies before the next projection. Unbiased patch, adapter
// and final projection matrices stay in their checkpoint dtype throughout.
pub(crate) const PROJECTION_SCRATCH_BYTES: u64 =
    (4 * (g::VISION_HIDDEN_SIZE + 1) * g::VISION_INTERMEDIATE_SIZE) as u64;

// PyTorch's exact CUDA GELU computes the normal CDF and product in FP32.
// Candle's BF16 CUDA kernel rounds the CDF before multiplying by x.
fn gelu_round_once(x: &Tensor) -> Result<Tensor> {
    Ok(gelu_erf(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?)
}

enum Affine {
    Dense { w: Tensor, b: Option<Tensor> },
    Native(Box<crate::primitives::Projection>),
}
impl Affine {
    fn load(w: &Weights, key: &str, bias: bool) -> Result<Self> {
        let b = bias
            .then(|| w.require(&format!("{key}.bias")).cloned())
            .transpose()?;
        let key = format!("{key}.weight");
        if w.has_native_projection(&key) {
            return Ok(Self::Native(Box::new(w.linear(&key, DType::BF16, b)?)));
        }
        Ok(Self::Dense {
            w: w.require(&key)?.clone(),
            b,
        })
    }
    fn project(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Native(op) => Ok(op.forward(x)?),
            Self::Dense { w, b: None } => linear(x, w, None),
            // Add bias in FP32 before the single BF16 output rounding.
            Self::Dense { w, b: Some(bias) } => Ok(linear(
                &x.to_dtype(DType::F32)?,
                &w.to_dtype(DType::F32)?,
                Some(&bias.to_dtype(DType::F32)?),
            )?
            .to_dtype(x.dtype())?),
        }
    }
    fn norm(&self, x: &Tensor) -> Result<Tensor> {
        let Self::Dense { w, b: Some(b) } = self else {
            return Err(Error::Config(
                "Glimmer norm requires dense affine parameters".into(),
            ));
        };
        layer_norm(x, w, b, g::VISION_NORM_EPS)
    }
}

// The vision encoder attends over full heads within each window. Use the
// standard FP32 normalization here. The decoder's direct-division kernel
// changes the BF16 residuals accumulated over the vision tower.
fn attend_window(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
    Ok(sdpa_gqa(
        &q.to_dtype(DType::F32)?,
        &k.to_dtype(DType::F32)?,
        &v.to_dtype(DType::F32)?,
        scale,
        AttnMask::None,
    )?
    .to_dtype(q.dtype())?)
}

struct Block {
    q: Affine,
    k: Affine,
    v: Affine,
    out: Affine,
    norm1: Affine,
    norm2: Affine,
    fc1: Affine,
    fc2: Affine,
    global: bool,
}

impl Block {
    fn load(w: &Weights, index: usize, global: bool) -> Result<Self> {
        let load = |suffix: &str| {
            Affine::load(
                w,
                &format!("model.vision_tower.layers.{index}.{suffix}"),
                true,
            )
        };
        Ok(Self {
            q: load("attn.q_proj")?,
            k: load("attn.k_proj")?,
            v: load("attn.v_proj")?,
            out: load("attn.proj")?,
            norm1: load("norm1")?,
            norm2: load("norm2")?,
            fc1: load("mlp.fc1")?,
            fc2: load("mlp.fc2")?,
            global,
        })
    }

    fn forward(&self, x: &Tensor, layout: &Layout, heads: usize) -> Result<Tensor> {
        let (n, width) = x.dims2()?;
        let d = width / heads;
        let z = self.norm1.norm(x)?;
        let project = |p: &Affine, rotate: bool| -> Result<Tensor> {
            let y = p.project(&z)?.reshape((1, n, heads, d))?;
            let y = if rotate {
                apply_glimmer_rope(&y, &layout.cos, &layout.sin)?
            } else {
                y
            };
            Ok(y.transpose(1, 2)?.contiguous()?)
        };
        let (q, k, v) = (
            project(&self.q, true)?,
            project(&self.k, true)?,
            project(&self.v, false)?,
        );
        let attend = |start: usize, len: usize| -> Result<Tensor> {
            attend_window(
                &q.narrow(2, start, len)?,
                &k.narrow(2, start, len)?,
                &v.narrow(2, start, len)?,
                (d as f32).powf(-0.5),
            )
        };
        let y = if self.global || layout.windows.len() == 1 {
            attend(0, n)?
        } else {
            let mut offset = 0;
            let mut blocks = Vec::with_capacity(layout.windows.len());
            for &len in &layout.windows {
                crate::decode::cancel::check_canceled()?;
                blocks.push(attend(offset, len)?);
                offset += len;
            }
            Tensor::cat(&blocks, 2)?
        };
        let y = y.transpose(1, 2)?.contiguous()?.reshape((n, width))?;
        let residual = (x + self.out.project(&y)?)?;
        let ff = self.fc1.project(&self.norm2.norm(&residual)?)?;
        Ok((&residual + self.fc2.project(&gelu_round_once(&ff)?)?)?)
    }
}

struct Layout {
    order: Tensor,
    inverse: Tensor,
    windows: Vec<usize>,
    cos: Tensor,
    sin: Tensor,
}
impl Layout {
    fn new(grid: Grid, axis: &Rope, device: &Device) -> Result<Self> {
        let n = grid.height * grid.width;
        let mut order = Vec::with_capacity(n);
        let mut inverse = vec![0u32; n];
        let mut windows = Vec::new();
        for window in grid.windows() {
            windows.push(window.len());
            for pos in window {
                inverse[pos] = order.len() as u32;
                order.push(pos as u32);
            }
        }
        let inv = axis.inv_freq();
        let mut angles = Vec::with_capacity(n * axis.dim());
        for &pos in &order {
            for axis in [pos as usize % grid.width, pos as usize / grid.width] {
                angles.extend(inv.iter().map(|freq| (axis + 1) as f32 * freq));
            }
        }
        let angles = Tensor::from_vec(angles, (1, n, axis.dim()), device)?;
        let full = Tensor::cat(&[&angles, &angles], 2)?;
        Ok(Self {
            order: Tensor::from_vec(order, n, device)?,
            inverse: Tensor::from_vec(inverse, n, device)?,
            windows,
            cos: full.cos()?,
            sin: full.sin()?,
        })
    }
}

pub(crate) struct Vision {
    axis: Rope,
    patch: Affine,
    table: Tensor,
    pre: Affine,
    post: Affine,
    blocks: Vec<Block>,
    heads: usize,
    fc1: Affine,
    fc2: Affine,
    projection: Affine,
}

impl Vision {
    pub(crate) fn load(w: &Weights, cfg: g::Config) -> Result<Self> {
        let global = (0..g::VISION_LAYERS)
            .map(|i| matches!(cfg.vision_attention(i), Ok(g::Attention::Global)))
            .collect::<Vec<_>>();
        Self::from_weights(w, g::VISION_HEADS, &global)
    }

    pub(crate) fn from_weights(w: &Weights, heads: usize, global: &[bool]) -> Result<Self> {
        let table = w
            .require("model.vision_tower.patch_embedder.position_embedding_table.weight")?
            .clone();
        let (_, width) = table.dims2()?;
        if heads == 0 || width % (4 * heads) != 0 {
            return Err(Error::Config("Glimmer vision invalid head geometry".into()));
        }
        Ok(Self {
            axis: Rope::glimmer(
                width / heads / 2,
                g::VISION_ROPE_THETA as f32,
                table.device(),
            )?,
            patch: Affine::load(
                w,
                "model.vision_tower.patch_embedder.patch_embedding",
                false,
            )?,
            table,
            pre: Affine::load(w, "model.vision_tower.ln_pre", true)?,
            post: Affine::load(w, "model.vision_tower.ln_post", true)?,
            blocks: global
                .iter()
                .enumerate()
                .map(|(i, &global)| Block::load(w, i, global))
                .collect::<Result<_>>()?,
            heads,
            fc1: Affine::load(w, "model.vision_adapter.fc1", false)?,
            fc2: Affine::load(w, "model.vision_adapter.fc2", false)?,
            projection: Affine::load(w, "model.vision_projection", false)?,
        })
    }

    fn positions(&self, grid: Grid) -> Result<Tensor> {
        let n = grid.height * grid.width;
        let device = self.table.device();
        let mut indices = Vec::with_capacity(4 * n);
        let mut weights = Vec::with_capacity(4 * n);
        for (index, weight) in grid.positions().flatten() {
            indices.push(index as u32);
            weights.push(weight);
        }
        let index = Tensor::from_vec(indices, 4 * n, device)?;
        let weight = Tensor::from_vec(weights, (n, 4, 1), device)?;
        let rows = self
            .table
            .to_dtype(DType::F32)?
            .index_select(&index, 0)?
            .reshape((n, 4, ()))?;
        Ok(rows
            .broadcast_mul(&weight)?
            .sum(1)?
            .to_dtype(self.table.dtype())?)
    }

    pub(crate) fn encode(&self, media: &g::Media<'_>) -> core_llm::Result<Tensor> {
        let rows = media.patches()?;
        let device = self.table.device();
        let grid = media.grid;
        let encode = || -> Result<Tensor> {
            let x = Tensor::from_vec(rows.values, (rows.rows, rows.features), device)?
                .to_dtype(self.table.dtype())?;
            let z = (self.patch.project(&x)? + self.positions(grid)?)?;
            let layout = Layout::new(grid, &self.axis, device)?;
            let mut h = self.pre.norm(&z)?.index_select(&layout.order, 0)?;
            for block in &self.blocks {
                crate::decode::cancel::check_canceled()?;
                h = block.forward(&h, &layout, self.heads)?;
            }
            let h = self.post.norm(&h.index_select(&layout.inverse, 0)?)?;
            let shuffled = downsample(&h, grid)?;
            let first = gelu_round_once(&self.fc1.project(&shuffled)?)?;
            let adapter = gelu_round_once(&self.fc2.project(&first)?)?;
            rms_norm_unscaled(&self.projection.project(&adapter)?, g::RMS_NORM_EPS)
        };
        encode().map_err(crate::error::to_core)
    }
}

fn downsample(x: &Tensor, grid: Grid) -> Result<Tensor> {
    let (mut h, mut w) = (grid.height, grid.width);
    let width = x.dim(1)?;
    let mut y = x.clone();
    if grid.video {
        h /= 2;
        w /= 2;
        y = y
            .to_dtype(DType::F32)?
            .reshape((h, 2, w, 2, width))?
            .mean((1, 3))?
            .to_dtype(x.dtype())?;
    }
    Ok(y.reshape((h / 2, 2, w / 2, 2, width))?
        .permute((0, 2, 4, 1, 3))?
        .contiguous()?
        .reshape((grid.tokens(), 4 * width))?)
}

/// Exercise the production leaves on the same CUDA device as the manual
/// model proof. The inputs distinguish the rounding boundaries exactly,
/// independent of the learned checkpoint or its calibration.
#[cfg(test)]
pub(crate) fn verify_opmath(device: &Device) -> Result<()> {
    use half::bf16;
    let value = bf16::from_f32(1. + 1. / 128.);
    let affine = Affine::Dense {
        w: Tensor::full(value, (16, 16), device)?,
        b: Some(Tensor::full(bf16::from_f32(-16.25), 16, device)?),
    };
    let x = Tensor::full(value, (32, 16), device)?;
    let output = affine.project(&x)?;
    assert_eq!(output.dtype(), DType::BF16);
    // 16 * (129 / 128)^2 - 16.25 = 1 / 1024. Rounding the
    // dot product to BF16 before adding the bias would yield zero.
    assert!(output
        .flatten_all()?
        .to_vec1::<bf16>()?
        .iter()
        .all(|v| v.to_f32() == 1. / 1024.));
    let gelu = gelu_round_once(&Tensor::full(bf16::from_f32(1.125), 16, device)?)?;
    // 1.125 * Phi(1.125) rounds to 0.9765625, versus 0.98046875
    // if the CDF itself is rounded first.
    assert!(gelu
        .to_vec1::<bf16>()?
        .iter()
        .all(|v| v.to_f32() == 0.9765625));
    println!("Glimmer CUDA vision BF16 addmm and exact GELU single rounding verified");
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A tower without blocks or projection weights: each media row is its
    /// patches' normalized position rows, `[tokens, 64]`.
    pub(crate) fn position_tower() -> Vision {
        use crate::models::block_draft::tests::leading_columns;
        let (cpu, width) = (&Device::Cpu, 16);
        let op = |out, input| {
            Affine::Native(Box::new(leading_columns((out, input), &Default::default())))
        };
        let norm = || Affine::Dense {
            w: Tensor::ones(width, DType::F32, cpu).unwrap(),
            b: Some(Tensor::zeros(width, DType::F32, cpu).unwrap()),
        };
        let cells = g::VISION_WINDOW * g::VISION_WINDOW;
        let table = (0..cells * width).map(|i| (i as f32 * 0.7).sin());
        Vision {
            axis: Rope::glimmer(width / 2, g::VISION_ROPE_THETA as f32, cpu).unwrap(),
            patch: op(width, g::PATCH_FEATURES),
            table: Tensor::from_iter(table, cpu)
                .unwrap()
                .reshape((cells, width))
                .unwrap(),
            pre: norm(),
            post: norm(),
            blocks: Vec::new(),
            heads: 1,
            fc1: op(4 * width, 4 * width),
            fc2: op(4 * width, 4 * width),
            projection: op(4 * width, 4 * width),
        }
    }

    #[test]
    fn glimmer_vision_rounding_witnesses_and_peak_projection_scratch() {
        let bf = |v| half::bf16::from_f32(v).to_f32();
        let dot = 16.0 * (129.0 / 128.0) * (129.0 / 128.0);
        assert_eq!(bf(dot - 16.25), 1.0 / 1024.);
        assert_eq!(bf(bf(dot) - 16.25), 0.);
        // Bracket Phi(1.125) tightly enough that both endpoints
        // independently select the same pair of BF16 bins.
        for cdf in [0.86970, 0.86971] {
            assert_eq!(bf(1.125 * cdf), 0.9765625);
            assert_eq!(bf(1.125 * bf(cdf)), 0.98046875);
        }
        assert_eq!(PROJECTION_SCRATCH_BYTES, 4 * (1536 + 1) * 8960);
    }

    #[test]
    fn glimmer_vision_window_keeps_probabilities_in_fp32_until_the_value_product() {
        // Each head sees two keys in a noncontiguous slice. The first value
        // nearly cancels the second, exposing any early BF16 probability cast.
        let window = |data: [f32; 6]| {
            Tensor::from_slice(&data, (1, 2, 3, 1), &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .narrow(2, 1, 2)
                .unwrap()
        };
        let q = window([0., 1., 0., 0., 1., 0.]);
        let k = window([99., 0., 1., 99., 0., 1.]);
        let v = window([99., -174., 64., 99., 174., -64.]);
        let result = attend_window(&q, &k, &v, 1.).unwrap();
        assert_eq!(result.dtype(), DType::BF16);
        let rows = result
            .flatten_all()
            .unwrap()
            .to_vec1::<half::bf16>()
            .unwrap();
        let rounded = half::bf16::from_f32;
        let first = rounded((-174. + 64. * 1f32.exp()) / (1. + 1f32.exp()));
        assert_eq!(rows, [first, rounded(-55.), -first, rounded(55.)]);
    }

    #[test]
    fn glimmer_row_order_and_temporal_pool_before_shuffle() {
        let grid = Grid {
            height: 4,
            width: 8,
            video: true,
        };
        let x = Tensor::arange(0f32, 32f32, &Device::Cpu)
            .unwrap()
            .reshape((32, 1))
            .unwrap();
        assert_eq!(
            downsample(&x, grid).unwrap().to_vec2::<f32>().unwrap(),
            vec![vec![4.5, 6.5, 20.5, 22.5], vec![8.5, 10.5, 24.5, 26.5]]
        );
        // Channel precedes the four spatial subpixels in the flattened adapter input.
        let two = Tensor::arange(0f32, 8f32, &Device::Cpu)
            .unwrap()
            .reshape((4, 2))
            .unwrap();
        let image = Grid {
            height: 2,
            width: 2,
            video: false,
        };
        assert_eq!(
            downsample(&two, image).unwrap().to_vec2::<f32>().unwrap(),
            vec![vec![0., 2., 4., 6., 1., 3., 5., 7.]]
        );
        let grid = Grid {
            height: 36,
            width: 34,
            video: false,
        };
        let axis = Rope::glimmer(48, g::VISION_ROPE_THETA as f32, &Device::Cpu).unwrap();
        let layout = Layout::new(grid, &axis, &Device::Cpu).unwrap();
        assert_eq!(layout.cos.dims(), &[1, 1224, 96]);
        assert_eq!(layout.sin.dims(), &[1, 1224, 96]);
        assert_eq!(layout.windows, vec![1024, 64, 128, 8]);
        let x = Tensor::arange(0u32, 1224u32, &Device::Cpu).unwrap();
        let roundtrip = x
            .index_select(&layout.order, 0)
            .unwrap()
            .index_select(&layout.inverse, 0)
            .unwrap();
        assert_eq!(
            roundtrip.to_vec1::<u32>().unwrap(),
            x.to_vec1::<u32>().unwrap()
        );
    }
}
