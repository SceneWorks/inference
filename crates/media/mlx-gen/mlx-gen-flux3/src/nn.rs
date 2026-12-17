//! The leaf modules of the FLUX 3 DiT graph and the precision policy they share.
//!
//! **Precision policy** (mirrors upstream's CUDA path, `torch.autocast(bfloat16)` over bf16
//! parameters, and degenerates to the oracle's FP32 CPU path when the compute dtype is f32):
//!
//! * every [`Linear`] casts its input to the compute dtype and returns the compute dtype
//!   (autocast's matmul rule) — its weight is stored in the compute dtype;
//! * `F.layer_norm` is on autocast's f32 list: [`layer_norm_f32`] normalizes in f32 and returns
//!   f32, so the modulated input of a block is f32 until the next Linear casts it back;
//! * the q/k RMSNorm + RoPE (`rmsnorm_rope`) runs in f32 and returns the dtype it was given;
//! * attention runs in the compute dtype (`scaled_dot_product_attention` is on autocast's
//!   low-precision list); the residual streams and the modulation vectors are outputs of
//!   Linears, so they stay in the compute dtype;
//! * every other elementwise op follows ordinary type promotion, exactly as torch does.

use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::attention::{
    AttentionOp, AttnInputs, AttnMask, AttnPerturbation, AttnPolicy, AttnScale,
};
use mlx_gen::gen_core::attention::PagSpan;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout};
use mlx_gen::gen_core::NagConfig;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::fast::rms_norm;
use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};

/// LayerNorm eps of every `layernorm_modulation` (`F.layer_norm(..., eps=1e-6)`).
pub const LN_EPS: f32 = 1e-6;
/// RMSNorm eps of the q/k norms (`rmsnorm_rope(..., eps=1e-6)`).
pub const RMS_EPS: f32 = 1e-6;

/// Builds modules from a checkpoint at one compute dtype.
pub struct Loader<'a> {
    pub weights: &'a Weights,
    pub compute: Dtype,
    /// MLX affine targets of a converted package; `None` for the dense package.
    pub affine: Option<&'a AffineTargets>,
}

/// The packed `<stem>.weight` targets of an MLX affine package and their exact parameters.
#[derive(Clone)]
pub struct AffineTargets {
    pub targets: std::collections::BTreeSet<String>,
    pub bits: i32,
    pub group_size: i32,
}

impl Loader<'_> {
    fn require(&self, key: &str) -> Result<&Array> {
        self.weights.require(key)
    }

    /// A tensor kept in f32 (the q/k RMSNorm scales).
    pub fn f32(&self, key: &str) -> Result<Array> {
        Ok(self.require(key)?.as_dtype(Dtype::Float32)?)
    }

    /// A bias-less `nn.Linear` (`{prefix}.weight`, `[out, in]`), stored in the compute dtype.
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        if let Some(inner) = mlx_gen::quant::native_lin(self.weights, prefix, false)? {
            return Ok(Linear {
                inner,
                compute: self.compute,
            });
        }
        if let Some(affine) = self
            .affine
            .filter(|a| a.targets.contains(&format!("{prefix}.weight")))
        {
            let wq = self.require(&format!("{prefix}.weight"))?;
            let scales = self.require(&format!("{prefix}.scales"))?;
            // The packed shapes must encode EXACTLY the declared bits at the declared group.
            let bits = mlx_gen::quant::packed_bits(wq, scales, affine.group_size)?;
            if bits != affine.bits {
                return Err(Error::Unsupported(format!(
                    "flux3: {prefix} packs {bits} bits, the package declares {}",
                    affine.bits
                )));
            }
            return Ok(Linear {
                inner: AdaptableLinear::from_quantized_parts(
                    wq.clone(),
                    scales.as_dtype(self.compute)?,
                    self.require(&format!("{prefix}.biases"))?
                        .as_dtype(self.compute)?,
                    None,
                    affine.group_size,
                    bits,
                ),
                compute: self.compute,
            });
        }
        let weight = self
            .require(&format!("{prefix}.weight"))?
            .as_dtype(self.compute)?;
        Ok(Linear {
            inner: AdaptableLinear::dense(weight, None),
            compute: self.compute,
        })
    }
}

/// `nn.Linear(bias=False)` as the repo's [`AdaptableLinear`]: the bare forward is `x·Wᵀ`, and an
/// installed LoRA (sc-26239) adds its residual on top.
#[derive(Clone)]
pub struct Linear {
    inner: AdaptableLinear,
    compute: Dtype,
}

impl Linear {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let x = x.as_dtype(self.compute)?;
        self.inner.forward(&x)
    }

    /// Attach a preflight-validated additive bottleneck without fusing the base.
    pub fn push_lora(&mut self, down: Array, up: Array, scale: f64) -> Result<()> {
        let adapter = mlx_gen::adapters::Adapter::Lora {
            a: down.transpose_axes(&[1, 0])?.as_dtype(self.compute)?,
            b: up.transpose_axes(&[1, 0])?.as_dtype(self.compute)?,
            scale: scale as f32,
        };
        adapter.materialize()?;
        self.inner.push(adapter);
        Ok(())
    }

    /// Replace the factors inside the functional autograd closure. No evaluation,
    /// serialization or merged delta: each trace receives the current A/B arrays.
    /// Normal inference residual arithmetic is deliberate: source mixed precision and
    /// generation reload must use the same cast/alpha/rank convention.
    pub fn replace_training_lora(&mut self, down: Array, up: Array, scale: f64) -> Result<()> {
        self.replace_training_lora_with_qlora(down, up, scale, false)
    }

    /// Functional training reinjection with optional QLoRA opt-in (`SW-7436`): when
    /// `allow_quantized_base` is `true`, packed MLX affine Q4/Q8 bases are admitted as frozen
    /// QLoRA hosts (FP8 bases remain refused).
    pub fn replace_training_lora_with_qlora(
        &mut self,
        down: Array,
        up: Array,
        scale: f64,
        allow_quantized_base: bool,
    ) -> Result<()> {
        let allowed_quant =
            allow_quantized_base && self.inner.is_quantized() && self.inner.fp8_base().is_none();
        if self.is_quantized() && !allowed_quant {
            return Err(Error::Unsupported(
                "flux3 training: a packed MLX affine base has no differentiable dense weight; \
                 train on the original dense package or opt into qlora_quantized_base for affine Q4/Q8"
                    .into(),
            ));
        }
        let (output, input) = self.out_in()?;
        let rank = down.shape().first().copied().unwrap_or(0);
        if rank <= 0
            || down.shape() != [rank, input]
            || up.shape() != [output, rank]
            || !scale.is_finite()
        {
            return Err(Error::Unsupported(
                "flux3 training: invalid trainable LoRA shape/gain".into(),
            ));
        }
        self.inner
            .set_adapters(vec![mlx_gen::adapters::Adapter::Lora {
                a: down.transpose_axes(&[1, 0])?.as_dtype(self.compute)?,
                b: up.transpose_axes(&[1, 0])?.as_dtype(self.compute)?,
                scale: scale as f32,
            }]);
        Ok(())
    }

    /// Append this projection's traced LoRA `(a, b)` arrays to `out` so `mlx_rs::transforms::checkpoint`
    /// threads them explicitly across a checkpointed block boundary.
    pub(crate) fn push_training_lora_arrays(&self, out: &mut Vec<Array>) -> Result<()> {
        for adapter in self.inner.adapters() {
            match adapter {
                mlx_gen::adapters::Adapter::Lora { a, b, .. } => {
                    out.push(a.clone());
                    out.push(b.clone());
                }
                _ => {
                    return Err(Error::Unsupported(
                        "flux3 checkpoint: only plain additive LoRA adapters are supported".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Rebind this cloned projection's LoRA `(a, b)` arrays from the checkpoint closure's traced
    /// input slice `arrays`, preserving each adapter's scalar `scale`.
    pub(crate) fn rebind_training_lora_arrays(
        &mut self,
        arrays: &[Array],
        cursor: &mut usize,
    ) -> Result<()> {
        if self.inner.adapters().is_empty() {
            return Ok(());
        }
        let mut rebound = Vec::with_capacity(self.inner.adapters().len());
        for adapter in self.inner.adapters() {
            match adapter {
                mlx_gen::adapters::Adapter::Lora { scale, .. } => {
                    if *cursor + 2 > arrays.len() {
                        return Err(Error::Msg(
                            "flux3 checkpoint: adapter factor input underflow".into(),
                        ));
                    }
                    rebound.push(mlx_gen::adapters::Adapter::Lora {
                        a: arrays[*cursor].clone(),
                        b: arrays[*cursor + 1].clone(),
                        scale: *scale,
                    });
                    *cursor += 2;
                }
                _ => {
                    return Err(Error::Unsupported(
                        "flux3 checkpoint: only plain additive LoRA adapters are supported".into(),
                    ));
                }
            }
        }
        self.inner.set_adapters(rebound);
        Ok(())
    }

    /// `[out, in]` of the base (a packed base reports its logical, unpacked shape).
    pub fn out_in(&self) -> Result<(i32, i32)> {
        let sh = self.inner.base_shape();
        match sh.as_slice() {
            [out, input] => Ok((*out, *input)),
            other => Err(Error::Msg(format!(
                "flux3: a Linear base has shape {other:?}"
            ))),
        }
    }

    /// Whether the base is a packed MLX affine projection.
    pub fn is_quantized(&self) -> bool {
        self.inner.dense_weight().is_none()
    }

    /// Every base parameter (dense weight, or packed codes + scales + biases), for eval.
    pub fn arrays(&self) -> Vec<&Array> {
        self.inner.base_arrays()
    }
}

/// `F.layer_norm(x, (dim,), eps)` without affine parameters, computed and returned in **f32**
/// (autocast's policy for `layer_norm`).
pub fn layer_norm_f32(x: &Array) -> Result<Array> {
    mlx_gen::norm::layer_norm_no_affine(&x.as_dtype(Dtype::Float32)?, LN_EPS)
}

/// `layernorm_modulation(x, scale, shift) = (1 + scale) · layer_norm(x) + shift`. The `1` is
/// created in `scale`'s dtype (torch's weak Python scalar): `1 + scale` rounds in the compute
/// dtype, and the product with the f32 norm promotes to f32, exactly as upstream.
///
/// The affine is the shared eager [`mlx_gen::nn::modulate_eager`] with `one_matches_scale = true`
/// (SW-6140), the same three-op chain as this crate's private copy.
pub fn layernorm_modulation(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    let norm = layer_norm_f32(x)?;
    mlx_gen::nn::modulate(&norm, scale, shift, true)
}

/// `rmsnorm_rope(x, scale, freqs)`: per-head RMSNorm in f32 with an f32 gain, then the adjacent-pair
/// complex rotation in f32, returned in `x`'s dtype. `x` is `[B, H, L, D]`; `cos`/`sin` are
/// `[L, D/2]` (the [`gen_core_flux3::rope_cos_sin`] tables of the tokens, in token order).
///
/// [`gen_core_flux3::rope_cos_sin`]: gen_core_flux3::rope_cos_sin
///
/// The rotation is the shared eager cos/sin route [`mlx_gen::qkv::apply_rope_eager`]
/// (`RopeStyle::AdjacentPair`, head-major, no casts on the already-f32 normed stream; SW-6140) —
/// the same `x0·cos − x1·sin`, `x1·cos + x0·sin` chain (IEEE products and sums commute) over the
/// same `[1, 1, L, D/2]` broadcast as this crate's private copy — then cast back to `x`'s dtype.
/// FLUX.3's positions are 4-axis ids, so there is no fused `fast::rope` route.
pub fn rmsnorm_rope(x: &Array, scale: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let normed = rms_norm(&x.as_dtype(Dtype::Float32)?, scale, RMS_EPS)?;
    let out = mlx_gen::qkv::apply_rope_eager(
        &normed,
        mlx_gen::qkv::RopeTables::new(cos, sin),
        mlx_gen::qkv::RopeStyle::AdjacentPair,
        mlx_gen::qkv::RotationAxes::HeadMajor,
        None,
        mlx_gen::qkv::RopeDtype::Promoted,
    )?;
    Ok(out.as_dtype(x.dtype())?)
}

thread_local! {
    static REQUEST_ATTN_BUDGET: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for MLX FLUX 3 packed attention.
pub fn with_attention_budget<T>(budget: Option<u64>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<u64>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_BUDGET.set(self.0);
        }
    }
    let previous = REQUEST_ATTN_BUDGET.replace(budget);
    let _guard = Guard(previous);
    f()
}

fn active_attn_policy() -> AttnPolicy<'static> {
    match REQUEST_ATTN_BUDGET.get() {
        Some(budget) => AttnPolicy::dense().with_plan(mlx_gen::AttentionPlan::budgeted(
            mlx_gen::gen_core::attention::AttentionBudget::from_score_elements(budget, true),
        )),
        None => AttnPolicy::dense(),
    }
}

/// `packed_attention(q, k, v, bounds)`: per-sample SDPA over `[1, H, L, D]` (samples never attend
/// each other), in the compute dtype; returns `[L, H·D]` in token order. An empty bound
/// contributes nothing (upstream skips it and leaves zeros, which the single stream never reads).
pub fn packed_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    bounds: &[(i32, i32)],
    compute: Dtype,
) -> Result<Array> {
    let sh = q.shape();
    let (h, l, d) = (sh[1], sh[2], sh[3]);
    let scale = 1.0 / (d as f32).sqrt();
    let (q, k, v) = (
        q.as_dtype(compute)?,
        k.as_dtype(compute)?,
        v.as_dtype(compute)?,
    );
    let one = |start: i32, end: i32| -> Result<Array> {
        let (q, k, v) = if start == 0 && end == l {
            (q.clone(), k.clone(), v.clone())
        } else {
            let slice = |a: &Array| -> Result<Array> {
                let mut parts = a.split_axis(&[start, end], 2)?;
                Ok(parts.swap_remove(1))
            };
            (slice(&q)?, slice(&k)?, slice(&v)?)
        };
        let o = AttentionOp::attend_bhsd(&q, &k, &v, scale, AttnMask::None, active_attn_policy())?;
        Ok(o.transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[end - start, h * d])?)
    };
    let mut chunks = Vec::with_capacity(bounds.len());
    for &(start, end) in bounds {
        if end > start {
            chunks.push(one(start, end)?);
        }
    }
    match chunks.len() {
        0 => Err(Error::Msg(
            "flux3: packed attention over no tokens (every sample bound is empty)".into(),
        )),
        1 => Ok(chunks.pop().unwrap()),
        _ => {
            let refs: Vec<&Array> = chunks.iter().collect();
            Ok(concatenate_axis(&refs, 0)?)
        }
    }
}

/// Perturbed-attention guidance over FLUX 3 packed `[1, H, L, D]` tokens:
/// for each sample `s` with `bounds[s] = (start, end)` and `image_placements[s] = (start, img_end)`,
/// `Q_image` (`start..img_end`) receives `V_image` directly, while any `[image_cond, text]` suffix
/// (`img_end..end`) runs normal SDPA over the full sample `(K[start..end], V[start..end])`.
///
/// The perturbed image rows lead each sample, so each sample is one shared call with the leading
/// [`AttnPerturbation::PagSpan`] ([`PagSpan::leading`]) over its own rows.
pub fn packed_attention_pag(
    q: &Array,
    k: &Array,
    v: &Array,
    bounds: &[(i32, i32)],
    image_placements: &[(i32, i32)],
    compute: Dtype,
) -> Result<Array> {
    let sh = q.shape();
    let (h, l, d) = (sh[1], sh[2], sh[3]);
    let scale = 1.0 / (d as f32).sqrt();
    let (q, k, v) = (
        q.as_dtype(compute)?,
        k.as_dtype(compute)?,
        v.as_dtype(compute)?,
    );
    let slice = |a: &Array, a_start: i32, a_end: i32| -> Result<Array> {
        if a_start == 0 && a_end == l {
            Ok(a.clone())
        } else {
            Ok(a.split_axis(&[a_start, a_end], 2)?.swap_remove(1))
        }
    };
    let mut chunks = Vec::with_capacity(bounds.len());
    for (&(start, end), &(img_start, img_end)) in bounds.iter().zip(image_placements) {
        if end <= start {
            continue;
        }
        debug_assert_eq!(img_start, start);
        let image_rows = usize::try_from(img_end - start)
            .map_err(|_| Error::Msg(format!("flux3: image placement {img_end} before {start}")))?;
        let out = AttentionOp::attend(
            AttnInputs::new(
                &slice(&q, start, end)?,
                &slice(&k, start, end)?,
                &slice(&v, start, end)?,
            ),
            active_attn_policy()
                .with_scale(AttnScale::Explicit(scale))
                .with_perturbation(AttnPerturbation::PagSpan(PagSpan::leading(image_rows))),
        )?;
        chunks.push(
            out.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[end - start, h * d])?,
        );
    }
    match chunks.len() {
        0 => Err(Error::Msg(
            "flux3: packed attention over no tokens (every sample bound is empty)".into(),
        )),
        1 => Ok(chunks.pop().unwrap()),
        _ => {
            let refs: Vec<&Array> = chunks.iter().collect();
            Ok(concatenate_axis(&refs, 0)?)
        }
    }
}

/// Normalized attention guidance over FLUX 3 packed `[1, H, L, D]` tokens: one shared NAG call per
/// sample bound with that sample's declared `layouts[s]` (`[image, image_cond, text, negative
/// text]`, see [`gen_model_flux3::single_stream_nag_layout`]), in the compute dtype like
/// [`packed_attention`].
pub fn packed_attention_nag(
    q: &Array,
    k: &Array,
    v: &Array,
    bounds: &[(i32, i32)],
    layouts: &[NagLayout],
    config: &NagConfig,
    compute: Dtype,
) -> Result<Array> {
    if layouts.len() != bounds.len() {
        return Err(Error::Msg(format!(
            "flux3: NAG needs one layout per sample bound ({} for {})",
            layouts.len(),
            bounds.len()
        )));
    }
    let sh = q.shape();
    let (h, d) = (sh[1], sh[3]);
    let scale = 1.0 / (d as f32).sqrt();
    let (q, k, v) = (
        q.as_dtype(compute)?,
        k.as_dtype(compute)?,
        v.as_dtype(compute)?,
    );
    let mut chunks = Vec::with_capacity(bounds.len());
    for (&(start, end), layout) in bounds.iter().zip(layouts) {
        if end <= start {
            continue;
        }
        let slice =
            |a: &Array| -> Result<Array> { Ok(a.split_axis(&[start, end], 2)?.swap_remove(1)) };
        let out = mlx_gen::nag::attend(
            AttnInputs::new(&slice(&q)?, &slice(&k)?, &slice(&v)?)
                .with_nag(AttnNag { layout, config }),
            active_attn_policy().with_scale(AttnScale::Explicit(scale)),
        )?;
        chunks.push(
            out.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[end - start, h * d])?,
        );
    }
    match chunks.len() {
        0 => Err(Error::Msg(
            "flux3: packed attention over no tokens (every sample bound is empty)".into(),
        )),
        1 => Ok(chunks.pop().unwrap()),
        _ => {
            let refs: Vec<&Array> = chunks.iter().collect();
            Ok(concatenate_axis(&refs, 0)?)
        }
    }
}

/// Split the last axis into `n` equal chunks (`tensor.chunk(n, dim=-1)`).
pub fn chunk_last(x: &Array, n: i32) -> Result<Vec<Array>> {
    let axis = x.ndim() as i32 - 1;
    Ok(x.split(n, axis)?)
}

/// `F.silu` in the input dtype.
pub fn silu(x: &Array) -> Result<Array> {
    mlx_gen::nn::silu(x)
}

/// Concatenate along `axis`.
pub fn cat(parts: &[&Array], axis: i32) -> Result<Array> {
    Ok(concatenate_axis(parts, axis)?)
}

/// Shape check with a named error (checkpoint/config disagreement surfaces at load, by key).
pub fn expect_shape(name: &str, a: &Array, want: &[i32]) -> Result<()> {
    if a.shape() != want {
        return Err(Error::Msg(format!(
            "flux3: {name} has shape {:?}, the config implies {want:?}",
            a.shape()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod affine_tests {
    use super::*;
    use gen_core_flux3::affine;

    fn seeded(n: usize, salt: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.37 + salt).sin() * 0.8 + (i as f32 * 0.011).cos() * 0.2)
            .collect()
    }

    fn bf16_array(bits: &[u16], shape: &[i32]) -> Array {
        let values: Vec<f32> = bits.iter().map(|b| affine::bf16_value(*b)).collect();
        Array::from_slice(&values, shape)
            .as_dtype(Dtype::Bfloat16)
            .unwrap()
    }

    /// Hosted-only (MLX does not build on Windows). The backend-neutral converter's pack runs
    /// through MLX's own `quantized_matmul` exactly as its dequantized reference, and reconstructs
    /// within one affine step of `mx.quantize` on the same weights (byte identity is NOT claimed).
    ///
    /// *Mutations that red this:* packing codes high-bits-first, swapping scales and biases, or
    /// casting the `u32` codes in the loader.
    #[test]
    fn gen_core_affine_pack_runs_through_mlx_quantized_matmul() {
        let (n, k) = (32usize, 128usize);
        let w = seeded(n * k, 0.3);
        let x = Array::from_slice(&seeded(3 * k, 1.7), &[3, k as i32]);
        for (bits, group) in [(4u32, 64u32), (8, 32)] {
            let packed = affine::quantize(&w, n, k, bits, group).unwrap();
            let words = (k * bits as usize / 32) as i32;
            let groups = (k / group as usize) as i32;
            let linear = Linear {
                inner: AdaptableLinear::from_quantized_parts(
                    Array::from_slice(&packed.codes, &[n as i32, words]),
                    bf16_array(&packed.scales, &[n as i32, groups])
                        .as_dtype(Dtype::Float32)
                        .unwrap(),
                    bf16_array(&packed.biases, &[n as i32, groups])
                        .as_dtype(Dtype::Float32)
                        .unwrap(),
                    None,
                    group as i32,
                    bits as i32,
                ),
                compute: Dtype::Float32,
            };
            assert!(linear.is_quantized());
            assert_eq!(linear.out_in().unwrap(), (n as i32, k as i32));
            let y = linear.forward(&x).unwrap();
            let reference = Array::from_slice(
                &affine::dequantize(&packed, n, k, bits, group).unwrap(),
                &[n as i32, k as i32],
            );
            let want = x
                .matmul(reference.transpose_axes(&[1, 0]).unwrap())
                .unwrap();
            let diff = y
                .subtract(&want)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            let peak = want.abs().unwrap().max(None).unwrap().item::<f32>();
            assert!(diff <= 1e-4 * peak.max(1.0), "q{bits}: {diff} vs {peak}");
            // Same weights through mx.quantize: both reconstruct within one affine step.
            let dense = Array::from_slice(&w, &[n as i32, k as i32])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let (mq, ms, mb) = mlx_rs::ops::quantize(dense, group as i32, bits as i32).unwrap();
            let theirs = mlx_rs::ops::dequantize(mq, ms, &mb, group as i32, bits as i32)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap();
            let gap = theirs
                .subtract(reference)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            let step = packed
                .scales
                .iter()
                .map(|s| affine::bf16_value(*s).abs())
                .fold(0f32, f32::max);
            assert!(gap <= 1.5 * step, "q{bits}: {gap} vs step {step}");
        }
    }

    #[test]
    fn packed_attention_pag_perturbs_only_leading_image_tokens_and_descriptors_align() {
        let distilled = crate::descriptor().capabilities.pag.expect("distilled pag");
        assert_eq!(distilled.num_blocks, 33);
        assert_eq!(distilled.block_domain.as_ref(), "flux3_blocks");
        assert_eq!(distilled.default_layers, vec![19]);
        assert_eq!(
            (distilled.default_start, distilled.default_stop),
            (0.0, 0.75)
        );
        assert_eq!(
            (distilled.recommended_scale, distilled.max_scale),
            (1.2, 15.0)
        );

        let base = crate::descriptor_base().capabilities.pag.expect("base pag");
        assert_eq!(base.num_blocks, 33);
        assert_eq!(base.block_domain.as_ref(), "flux3_blocks");
        assert_eq!(base.default_layers, vec![19]);
        assert_eq!((base.default_start, base.default_stop), (0.0, 1.0));
        assert_eq!((base.recommended_scale, base.max_scale), (1.5, 15.0));

        let (h, l, d) = (2i32, 9i32, 4i32);
        let elems = (h * l * d) as usize;
        let q = Array::from_slice(&seeded(elems, 0.1), &[1, h, l, d]);
        let k = Array::from_slice(&seeded(elems, 0.9), &[1, h, l, d]);
        let v = Array::from_slice(&seeded(elems, 1.7), &[1, h, l, d]);

        // Two packed samples: sample 0 = [0..5) with image [0..2), sample 1 = [5..9) with image [5..7).
        let bounds = [(0, 5), (5, 9)];
        let placements = [(0, 2), (5, 7)];
        let full = packed_attention(&q, &k, &v, &bounds, Dtype::Float32).unwrap();
        let pag = packed_attention_pag(&q, &k, &v, &bounds, &placements, Dtype::Float32).unwrap();
        let v_lhd = v
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap()
            .reshape(&[l, h * d])
            .unwrap();

        let pag_parts = pag.split_axis(&[2, 5, 7], 0).unwrap();
        let full_parts = full.split_axis(&[2, 5, 7], 0).unwrap();
        let v_parts = v_lhd.split_axis(&[2, 5, 7], 0).unwrap();

        // Leading image tokens in each sample equal V_image.
        assert!(mlx_rs::ops::array_eq(&pag_parts[0], &v_parts[0], false)
            .unwrap()
            .item::<bool>());
        assert!(mlx_rs::ops::array_eq(&pag_parts[2], &v_parts[2], false)
            .unwrap()
            .item::<bool>());

        // Suffix [image_cond, text] tokens in each sample match full SDPA over [image, image_cond, text].
        for (got, want) in [
            (&pag_parts[1], &full_parts[1]),
            (&pag_parts[3], &full_parts[3]),
        ] {
            let diff = got
                .subtract(want)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>();
            assert!(diff < 1e-6, "suffix SDPA mismatch {diff}");
        }

        // Early image_blocks pass bounds == placements (pure image stream -> pure V_image).
        let early = packed_attention_pag(&q, &k, &v, &bounds, &bounds, Dtype::Float32).unwrap();
        assert!(mlx_rs::ops::array_eq(&early, &v_lhd, false)
            .unwrap()
            .item::<bool>());
    }

    /// The private FLUX 3 PAG split this crate carried before SW-7518, kept verbatim as the oracle
    /// of the shared [`AttnPerturbation::PagPrefix`] composition that replaced it.
    fn retired_pag_split(
        q: &Array,
        k: &Array,
        v: &Array,
        bounds: &[(i32, i32)],
        image_placements: &[(i32, i32)],
        compute: Dtype,
    ) -> Result<Array> {
        let sh = q.shape();
        let (h, l, d) = (sh[1], sh[2], sh[3]);
        let scale = 1.0 / (d as f32).sqrt();
        let (q, k, v) = (
            q.as_dtype(compute)?,
            k.as_dtype(compute)?,
            v.as_dtype(compute)?,
        );
        let slice = |a: &Array, a_start: i32, a_end: i32| -> Result<Array> {
            if a_start == 0 && a_end == l {
                Ok(a.clone())
            } else {
                Ok(a.split_axis(&[a_start, a_end], 2)?.swap_remove(1))
            }
        };
        let mut chunks = Vec::with_capacity(bounds.len());
        for (&(start, end), &(_, img_end)) in bounds.iter().zip(image_placements) {
            if end <= start {
                continue;
            }
            let out_img = slice(&v, start, img_end)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[img_end - start, h * d])?;
            if end > img_end {
                let out_suffix = AttentionOp::attend_bhsd(
                    &slice(&q, img_end, end)?,
                    &slice(&k, start, end)?,
                    &slice(&v, start, end)?,
                    scale,
                    AttnMask::None,
                    active_attn_policy(),
                )?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[end - img_end, h * d])?;
                chunks.push(concatenate_axis(&[&out_img, &out_suffix], 0)?);
            } else {
                chunks.push(out_img);
            }
        }
        let refs: Vec<&Array> = chunks.iter().collect();
        Ok(concatenate_axis(&refs, 0)?)
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        a.subtract(b)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>()
    }

    #[test]
    fn shared_pag_prefix_is_bit_identical_to_the_retired_private_split() {
        let (h, l, d) = (2i32, 12i32, 16i32);
        let elems = (h * l * d) as usize;
        let q = Array::from_slice(&seeded(elems, 0.2), &[1, h, l, d]);
        let k = Array::from_slice(&seeded(elems, 0.8), &[1, h, l, d]);
        let v = Array::from_slice(&seeded(elems, 1.5), &[1, h, l, d]);
        type Bounds<'a> = &'a [(i32, i32)];
        // Single stream (image then [image_cond, text]), an empty sample, and the early image
        // blocks (the whole sample perturbed).
        let cases: [(Bounds, Bounds); 3] = [
            (&[(0, 7), (7, 12)], &[(0, 3), (7, 9)]),
            (&[(0, 5), (5, 5), (5, 12)], &[(0, 2), (5, 5), (5, 12)]),
            (&[(0, 6), (6, 12)], &[(0, 6), (6, 12)]),
        ];
        for compute in [Dtype::Float32, Dtype::Bfloat16] {
            for budget in [None, Some(7)] {
                for (bounds, placements) in cases {
                    let (retired, shared) = with_attention_budget(budget, || {
                        (
                            retired_pag_split(&q, &k, &v, bounds, placements, compute).unwrap(),
                            packed_attention_pag(&q, &k, &v, bounds, placements, compute).unwrap(),
                        )
                    });
                    assert_eq!(retired.shape(), shared.shape());
                    assert_eq!(retired.dtype(), shared.dtype());
                    assert!(
                        mlx_rs::ops::array_eq(&retired, &shared, false)
                            .unwrap()
                            .item::<bool>(),
                        "{compute:?} {budget:?} {bounds:?}"
                    );
                }
            }
        }
    }

    /// The SW-7518 composition this crate carried until SW-F405 (the image rows through
    /// [`AttnPerturbation::PagPrefix`] with an empty prefix, the `[image_cond, text]` rows through
    /// a family SDPA call), kept verbatim as the oracle of the single shared leading-span call.
    fn retired_pag_prefix_composition(
        q: &Array,
        k: &Array,
        v: &Array,
        bounds: &[(i32, i32)],
        image_placements: &[(i32, i32)],
        compute: Dtype,
    ) -> Result<Array> {
        let sh = q.shape();
        let (h, l, d) = (sh[1], sh[2], sh[3]);
        let scale = 1.0 / (d as f32).sqrt();
        let (q, k, v) = (
            q.as_dtype(compute)?,
            k.as_dtype(compute)?,
            v.as_dtype(compute)?,
        );
        let slice = |a: &Array, a_start: i32, a_end: i32| -> Result<Array> {
            if a_start == 0 && a_end == l {
                Ok(a.clone())
            } else {
                Ok(a.split_axis(&[a_start, a_end], 2)?.swap_remove(1))
            }
        };
        let mut chunks = Vec::with_capacity(bounds.len());
        for (&(start, end), &(img_start, img_end)) in bounds.iter().zip(image_placements) {
            if end <= start {
                continue;
            }
            debug_assert_eq!(img_start, start);
            let img_len = img_end - start;
            let out_img = AttentionOp::attend(
                AttnInputs::new(
                    &slice(&q, start, img_end)?,
                    &slice(&k, start, img_end)?,
                    &slice(&v, start, img_end)?,
                ),
                active_attn_policy()
                    .with_scale(AttnScale::Explicit(scale))
                    .with_perturbation(AttnPerturbation::PagPrefix { prefix_len: 0 }),
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[img_len, h * d])?;
            if end > img_end {
                let q_suffix = slice(&q, img_end, end)?;
                let k_sample = slice(&k, start, end)?;
                let v_sample = slice(&v, start, end)?;
                let out_suffix = AttentionOp::attend_bhsd(
                    &q_suffix,
                    &k_sample,
                    &v_sample,
                    scale,
                    AttnMask::None,
                    active_attn_policy(),
                )?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[end - img_end, h * d])?;
                chunks.push(concatenate_axis(&[&out_img, &out_suffix], 0)?);
            } else {
                chunks.push(out_img);
            }
        }
        match chunks.len() {
            0 => Err(Error::Msg(
                "flux3: packed attention over no tokens (every sample bound is empty)".into(),
            )),
            1 => Ok(chunks.pop().unwrap()),
            _ => {
                let refs: Vec<&Array> = chunks.iter().collect();
                Ok(concatenate_axis(&refs, 0)?)
            }
        }
    }

    /// One shared [`PagSpan::leading`] call per sample is bit-identical to the retired two-call
    /// composition: single stream, an empty sample, a sample with no image rows, and the early
    /// image blocks (the whole sample perturbed), in F32 and BF16 compute, unbounded and
    /// query-chunked. MLX twin of the Candle proof of the same name.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition() {
        let (h, l, d) = (2i32, 12i32, 16i32);
        let elems = (h * l * d) as usize;
        let q = Array::from_slice(&seeded(elems, 0.3), &[1, h, l, d]);
        let k = Array::from_slice(&seeded(elems, 0.7), &[1, h, l, d]);
        let v = Array::from_slice(&seeded(elems, 1.1), &[1, h, l, d]);
        type Bounds<'a> = &'a [(i32, i32)];
        let cases: [(Bounds, Bounds); 4] = [
            (&[(0, 7), (7, 12)], &[(0, 3), (7, 9)]),
            (&[(0, 5), (5, 5), (5, 12)], &[(0, 2), (5, 5), (5, 12)]),
            (&[(0, 4), (4, 12)], &[(0, 0), (4, 10)]),
            (&[(0, 6), (6, 12)], &[(0, 6), (6, 12)]),
        ];
        for compute in [Dtype::Float32, Dtype::Bfloat16] {
            for budget in [None, Some(7)] {
                for (bounds, placements) in cases {
                    let (retired, shared) = with_attention_budget(budget, || {
                        (
                            retired_pag_prefix_composition(&q, &k, &v, bounds, placements, compute)
                                .unwrap(),
                            packed_attention_pag(&q, &k, &v, bounds, placements, compute).unwrap(),
                        )
                    });
                    let case = format!("{compute:?} {budget:?} {bounds:?} {placements:?}");
                    assert_eq!(retired.shape(), shared.shape(), "{case}");
                    assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                    assert!(
                        mlx_rs::ops::array_eq(&retired, &shared, false)
                            .unwrap()
                            .item::<bool>(),
                        "{case}"
                    );
                }
            }
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED nn::affine_tests::shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition"
        );
    }

    #[test]
    fn packed_attention_nag_guides_only_image_rows_and_references_reach_both_branches() {
        use mlx_gen::gen_core::nag::NagSpan;
        // Two samples: [image 3, image_cond 2, text 2, negative 2] and [image 2, text 2, negative 1].
        let (h, l, d) = (2i32, 14i32, 8i32);
        let elems = (h * l * d) as usize;
        let q = Array::from_slice(&seeded(elems, 0.3), &[1, h, l, d]);
        let k = Array::from_slice(&seeded(elems, 0.9), &[1, h, l, d]);
        let v = Array::from_slice(&seeded(elems, 1.7), &[1, h, l, d]);
        let bounds = [(0, 9), (9, 14)];
        let layouts = [
            NagLayout::joint([
                NagSpan::target(3),
                NagSpan::shared(2),
                NagSpan::positive(2),
                NagSpan::negative(2),
            ])
            .unwrap(),
            NagLayout::joint([
                NagSpan::target(2),
                NagSpan::positive(2),
                NagSpan::negative(1),
            ])
            .unwrap(),
        ];
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let guided =
            packed_attention_nag(&q, &k, &v, &bounds, &layouts, &config, Dtype::Float32).unwrap();
        assert_eq!(guided.shape(), &[l, h * d]);
        let take = |t: &Array, idx: &[i32]| {
            t.take_axis(Array::from_slice(idx, &[idx.len() as i32]), 2)
                .unwrap()
        };
        let branch = |idx: &[i32]| {
            packed_attention(
                &take(&q, idx),
                &take(&k, idx),
                &take(&v, idx),
                &[(0, idx.len() as i32)],
                Dtype::Float32,
            )
            .unwrap()
        };
        let rows = |t: &Array, start: i32, len: i32| {
            t.split_axis(&[start, start + len], 0)
                .unwrap()
                .swap_remove(1)
        };
        // Sample 0: positive branch [image, image_cond, text], negative branch [image, image_cond,
        // negative] (the reference rows are keys of both).
        let positive = branch(&[0, 1, 2, 3, 4, 5, 6]);
        let negative = branch(&[0, 1, 2, 3, 4, 7, 8]);
        assert!(max_diff(&rows(&guided, 3, 4), &rows(&positive, 3, 4)) < 1e-5);
        assert!(max_diff(&rows(&guided, 7, 2), &rows(&negative, 5, 2)) < 1e-5);
        // Only the image rows are guided.
        assert!(max_diff(&rows(&guided, 0, 3), &rows(&positive, 0, 3)) > 1e-4);
        // Sample 1 never sees sample 0.
        let positive1 = branch(&[9, 10, 11, 12]);
        assert!(max_diff(&rows(&guided, 11, 2), &rows(&positive1, 2, 2)) < 1e-5);
        assert!(
            packed_attention_nag(&q, &k, &v, &bounds, &layouts[..1], &config, Dtype::Float32)
                .is_err()
        );
    }

    #[test]
    fn compiled_flux3_layernorm_modulation_matches_eager() {
        let x = Array::from_slice(&[1.0f32, -0.5, 0.25, 2.0, -1.0, 0.5, 1.5, -0.25], &[2, 4]);
        let scale = Array::from_slice(&[0.25f32, -0.5, 1.0, 0.125], &[1, 4]);
        let shift = Array::from_slice(&[-0.25f32, 0.75, -0.5, 0.5], &[1, 4]);

        mlx_gen::nn::set_compile_glue(false);
        let eager = layernorm_modulation(&x, &scale, &shift).unwrap();

        let _guard = mlx_gen::nn::CompileGlueGuard::enable();
        let scope =
            mlx_gen::diagnostics::begin_observed_request("flux3-opt16-epilogue-parity", "flux3")
                .unwrap();
        let compiled = layernorm_modulation(&x, &scale, &shift).unwrap();
        let report = scope.finish();

        assert!(
            mlx_gen::nn::max_rel_diff(&compiled, &eager) <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(report.counters.iter().any(|c| matches!(
            c,
            mlx_gen::diagnostics::DiagnosticCounter::Compile {
                site: mlx_gen::exec_policy::SITE_MODULATE,
                ..
            }
        )));
    }
}
