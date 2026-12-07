//! SeedVR2 dual-stream MMDiT — native MLX port (sc-4813), image-mode (B=1) parity.
//!
//! Port of `mflux.models.seedvr2.model.seedvr2_transformer`. Flow:
//! `txt_in` (proj precomputed neg-prompt embed) + `vid_in` (3-D patchify) + `emb_in` (sinusoidal
//! timestep → AdaLN params) → N dual-stream blocks → `vid_out_norm`+out-AdaLN → `vid_out` (unpatchify).
//!
//! Each block: plain-RMSNorm → AdaLN-in → windowed joint attention (QK-norm + 3-D axial RoPE) →
//! AdaLN-out → residual → RMSNorm → AdaLN-in → SwiGLU → AdaLN-out → residual (txt frozen on the
//! last layer when `last_layer_vid_only`). Layers ≥ `mm_layers` share the MLP/AdaLN (`.all`); the
//! attention always keeps separate `_vid`/`_txt` projection *fields*, but on shared layers those
//! fields hold handles to the checkpoint's single `.all` tensor set — one buffer dense (F-012, see
//! `Seedvr2Pipeline::load`) and one packed tensor set after quantization (`MMAttention::quantize`).
//!
//! Window attention: the partition is data-independent (depends only on the patch grid + window +
//! shift), so the forward/reverse permutations and per-window shapes are computed on the host.
//! Each window jointly attends over its video tokens + all text tokens; video is scattered back,
//! text is averaged across the windows it appeared in.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use mlx_gen::attention::{AttentionOp, AttnMask, AttnPolicy};
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackDiagnostics, BlockStackLayout,
    MlxBlockStack, MlxBlockState, NoopBlockHooks,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::nn::{quantized_matmul_with_bias, silu};
use mlx_gen::patchify::{patchify_3d, unpatchify_3d, PatchOrder};
use mlx_gen::timestep::{timestep_sincos_with_spec, SinusoidSpec};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};
use mlx_rs::fast::rms_norm;
use mlx_rs::ops::{
    add, broadcast_to, concatenate_axis, cos, matmul, multiply, quantize as quantize_affine, sin,
};
use mlx_rs::{Array, Dtype};

use crate::config::DitConfig;
use crate::convert;

// ---------------------------------------------------------------------------
// small leaves
// ---------------------------------------------------------------------------

/// A dense or group-wise-affine-quantized `[out,in]` weight (sc-5198). Quantization is **Linear-only**
/// (the VAE convs stay dense) and skips any Linear whose `in_features` is not a multiple of the group
/// size — matching the reference predicate (which leaves e.g. `vid_in.proj`, in=132, dense).
/// `Clone` clones the refcounted `Array` handles (not the buffers) — shared-block attention uses it
/// to re-share one packed tensor set across the `_vid`/`_txt` fields after quantization (F-012).
///
/// A sanctioned exception to the "every quantizable projection is an `AdaptableLinear`" rule
/// (sc-27321, listed in `crates/media/mlx-gen/ARCHITECTURE.md`): this dense forward is
/// `matmul + add` (not `AdaptableLinear`'s fused `addmm`, which rounds differently on the bf16
/// activations SeedVR2 runs), and the quantized form keeps the bias in its loaded dtype rather than
/// `AdaptableLinear::quantize`'s bf16 cast, so migrating would move the pinned parity numerics.
#[derive(Clone)]
enum LinearWeight {
    Native(mlx_gen::adapters::AdaptableLinear),
    Dense(Array),
    Quant {
        wq: Array,
        scales: Array,
        biases: Array,
        group: i32,
        bits: i32,
    },
}

struct Linear {
    w: LinearWeight,
    b: Option<Array>,
}
impl Linear {
    fn load(w: &Weights, prefix: &str, bias: bool) -> Result<Self> {
        if let Some(native) = mlx_gen::quant::native_lin(w, prefix, bias)? {
            return Ok(Self {
                w: LinearWeight::Native(native),
                b: None,
            });
        }
        Ok(Self {
            w: LinearWeight::Dense(w.require(&format!("{prefix}.weight"))?.clone()),
            b: if bias {
                Some(w.require(&format!("{prefix}.bias"))?.clone())
            } else {
                None
            },
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        match &self.w {
            LinearWeight::Native(native) => native.forward(x),
            LinearWeight::Dense(w) => {
                let y = matmul(x, w.t())?;
                match &self.b {
                    Some(b) => Ok(add(&y, b)?),
                    None => Ok(y),
                }
            }
            LinearWeight::Quant {
                wq,
                scales,
                biases,
                group,
                bits,
            } => quantized_matmul_with_bias(x, wq, scales, biases, self.b.as_ref(), *group, *bits),
        }
    }

    /// Quantize the dense weight to `bits` (group-wise affine, with the fork's bf16-parity cast).
    /// No-op when already quantized or when `in_features % group != 0` (the reference predicate
    /// leaves those dense — group-wise quantization requires the contraction dim divisible by `group`).
    /// Evals the packed tensors so the dense weight is freed promptly.
    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        if let LinearWeight::Dense(w) = &self.w {
            if !mlx_gen::quant::is_quant_aligned(*w.shape().last().unwrap(), group) {
                return Ok(());
            }
            let (wq, scales, biases) = quantize_affine(&w.as_dtype(Dtype::Bfloat16)?, group, bits)?;
            MlxExecPolicy::new().materialize_all([&wq, &scales, &biases])?;
            self.w = LinearWeight::Quant {
                wq,
                scales,
                biases,
                group,
                bits,
            };
        }
        Ok(())
    }
}

fn arange_f32(n: i32) -> Array {
    Array::from_slice(&(0..n).map(|i| i as f32).collect::<Vec<f32>>(), &[n])
}

/// fast RMSNorm with a unit (`ones`) weight — the block pre-norms have no learnable scale.
fn rms_plain(x: &Array, eps: f32) -> Result<Array> {
    let dim = *x.shape().last().unwrap();
    Ok(rms_norm(x, &Array::ones::<f32>(&[dim])?, eps)?)
}

// ---------------------------------------------------------------------------
// time embedding
// ---------------------------------------------------------------------------

struct TimeEmbedding {
    proj_in: Linear,
    proj_hid: Linear,
    proj_out: Linear,
    sinusoidal_dim: i32,
}
impl TimeEmbedding {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            proj_in: Linear::load(w, &format!("{prefix}.proj_in"), true)?,
            proj_hid: Linear::load(w, &format!("{prefix}.proj_hid"), true)?,
            proj_out: Linear::load(w, &format!("{prefix}.proj_out"), true)?,
            sinusoidal_dim: 256,
        })
    }
    fn forward(&self, timestep: &Array) -> Result<Array> {
        // timestep: scalar or (B,). sinusoidal embedding ([sin, cos], host f64 inv_freq).
        let ts = if timestep.ndim() == 0 {
            timestep.reshape(&[1])?
        } else {
            timestep.clone()
        };
        let spec = SinusoidSpec::host_f64_freqs().with_cos_first(false);
        let emb = timestep_sincos_with_spec(&ts, self.sinusoidal_dim as usize, &spec)?; // (B, 256)
        let emb = silu(&self.proj_in.forward(&emb)?)?;
        let emb = silu(&self.proj_hid.forward(&emb)?)?;
        self.proj_out.forward(&emb)
    }
    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        self.proj_in.quantize(bits, group)?;
        self.proj_hid.quantize(bits, group)?;
        self.proj_out.quantize(bits, group)
    }
}

// ---------------------------------------------------------------------------
// patch in / out
// ---------------------------------------------------------------------------

struct PatchIn {
    proj: Linear,
    pt: i32,
    ph: i32,
    pw: i32,
}
impl PatchIn {
    fn load(w: &Weights, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            proj: Linear::load(w, &format!("{prefix}.proj"), true)?,
            pt: cfg.patch_t,
            ph: cfg.patch_h,
            pw: cfg.patch_w,
        })
    }
    /// `(B,C,T,H,W)` → tokens `(B, Tp*Hp*Wp, dim)` + `(Tp,Hp,Wp)`.
    fn forward(&self, vid: &Array) -> Result<(Array, (i32, i32, i32))> {
        let (tokens, (tp, hp, wp)) = patchify_3d(
            vid,
            (self.pt as usize, self.ph as usize, self.pw as usize),
            PatchOrder::ChannelLast,
        )?;
        let x = self.proj.forward(&tokens)?;
        Ok((x, (tp as i32, hp as i32, wp as i32)))
    }
    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        self.proj.quantize(bits, group) // in=patch·channels=132 → left dense by the predicate
    }
}

struct PatchOut {
    proj: Linear,
    pt: i32,
    ph: i32,
    pw: i32,
}
impl PatchOut {
    fn load(w: &Weights, prefix: &str, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            proj: Linear::load(w, &format!("{prefix}.proj"), true)?,
            pt: cfg.patch_t,
            ph: cfg.patch_h,
            pw: cfg.patch_w,
        })
    }
    fn forward(&self, vid: &Array, shape: (i32, i32, i32)) -> Result<Array> {
        let (tp, hp, wp) = shape;
        let x = self.proj.forward(vid)?;
        let cc = *x.shape().last().unwrap() / (self.pt * self.ph * self.pw);
        unpatchify_3d(
            &x,
            (tp as usize, hp as usize, wp as usize),
            cc as usize,
            (self.pt as usize, self.ph as usize, self.pw as usize),
            PatchOrder::ChannelLast,
        )
    }
    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        self.proj.quantize(bits, group)
    }
}

// ---------------------------------------------------------------------------
// window partition (host-side, data-independent)
// ---------------------------------------------------------------------------

/// python `round` (round-half-to-even).
fn py_round(x: f64) -> i64 {
    let f = x.floor();
    let diff = x - f;
    if (diff - 0.5).abs() < 1e-9 {
        let fi = f as i64;
        if fi % 2 == 0 {
            fi
        } else {
            fi + 1
        }
    } else {
        x.round() as i64
    }
}
fn ceil_div_f(a: f64, b: f64) -> i64 {
    (a / b).ceil() as i64
}

/// Replicates `WindowPartitioner._make_windows`. Returns each window's `(t0,t1,h0,h1,w0,w1)`.
fn make_windows(
    t: i32,
    h: i32,
    w: i32,
    window: (i32, i32, i32),
    shift: bool,
) -> Vec<(i32, i32, i32, i32, i32, i32)> {
    let (nt_w, nh_w, nw_w) = window;
    let scale = ((45.0 * 80.0) / (h as f64 * w as f64)).sqrt();
    let resized_h = py_round(h as f64 * scale) as f64;
    let resized_w = py_round(w as f64 * scale) as f64;
    let wh = ceil_div_f(resized_h, nh_w as f64);
    let ww = ceil_div_f(resized_w, nw_w as f64);
    let wt = ceil_div_f(t.min(30) as f64, nt_w as f64);

    let (st, sh_, sw_, nt, nh, nw);
    if shift {
        st = if wt < t as i64 { 0.5 } else { 0.0 };
        sh_ = if wh < h as i64 { 0.5 } else { 0.0 };
        sw_ = if ww < w as i64 { 0.5 } else { 0.0 };
        nt = if st > 0.0 {
            ceil_div_f(t as f64 - st, wt as f64) + 1
        } else {
            1
        };
        nh = if sh_ > 0.0 {
            ceil_div_f(h as f64 - sh_, wh as f64) + 1
        } else {
            1
        };
        nw = if sw_ > 0.0 {
            ceil_div_f(w as f64 - sw_, ww as f64) + 1
        } else {
            1
        };
    } else {
        st = 0.0;
        sh_ = 0.0;
        sw_ = 0.0;
        nt = ceil_div_f(t as f64, wt as f64);
        nh = ceil_div_f(h as f64, wh as f64);
        nw = ceil_div_f(w as f64, ww as f64);
    }

    let mut out = Vec::new();
    for iw in 0..nw {
        let w0 = (((iw as f64 - sw_) * ww as f64) as i64).max(0) as i32;
        let w1 = (((iw as f64 - sw_ + 1.0) * ww as f64) as i64).min(w as i64) as i32;
        if w1 <= w0 {
            continue;
        }
        for ih in 0..nh {
            let h0 = (((ih as f64 - sh_) * wh as f64) as i64).max(0) as i32;
            let h1 = (((ih as f64 - sh_ + 1.0) * wh as f64) as i64).min(h as i64) as i32;
            if h1 <= h0 {
                continue;
            }
            for it in 0..nt {
                let t0 = (((it as f64 - st) * wt as f64) as i64).max(0) as i32;
                let t1 = (((it as f64 - st + 1.0) * wt as f64) as i64).min(t as i64) as i32;
                if t1 <= t0 {
                    continue;
                }
                out.push((t0, t1, h0, h1, w0, w1));
            }
        }
    }
    out
}

/// forward permutation (windowed order → original token index), per-window shapes.
struct WindowPlan {
    forward_idx: Vec<i32>,
    reverse_idx: Vec<i32>,
    window_shapes: Vec<(i32, i32, i32)>, // (f,h,w) per window
}
fn window_plan(tp: i32, hp: i32, wp: i32, window: (i32, i32, i32), shift: bool) -> WindowPlan {
    let wins = make_windows(tp, hp, wp, window, shift);
    let mut forward_idx = Vec::new();
    let mut window_shapes = Vec::new();
    for (t0, t1, h0, h1, w0, w1) in &wins {
        window_shapes.push((t1 - t0, h1 - h0, w1 - w0));
        for t in *t0..*t1 {
            for h in *h0..*h1 {
                for w in *w0..*w1 {
                    forward_idx.push((t * hp + h) * wp + w);
                }
            }
        }
    }
    let mut reverse_idx = vec![0i32; forward_idx.len()];
    for (i, &orig) in forward_idx.iter().enumerate() {
        reverse_idx[orig as usize] = i as i32;
    }
    WindowPlan {
        forward_idx,
        reverse_idx,
        window_shapes,
    }
}

// ---------------------------------------------------------------------------
// 3-D axial RoPE
// ---------------------------------------------------------------------------

/// `axial_1d(freqs, pos)`: for positions `pos` (len,), returns `(len, 2*nfreq)` =
/// `[p·f0, p·f0, p·f1, p·f1, …]` (each base freq duplicated).
fn axial_1d(freqs: &Array, pos: &Array) -> Result<Array> {
    let len = pos.shape()[0];
    let nf = freqs.shape()[0];
    let outer = multiply(&pos.reshape(&[len, 1])?, &freqs.reshape(&[1, nf])?)?; // (len, nf)
    let dup = broadcast_to(&outer.reshape(&[len, nf, 1])?, &[len, nf, 2])?;
    Ok(dup.reshape(&[len, nf * 2])?)
}

/// 1-D axis positions for 3-D RoPE. **lang mode** (3B): integer `arange(n) + offset` (the reference
/// `_get_axial_freqs` non-pixel branch; vid temporal is offset by `txt_len`). **pixel mode** (7B):
/// normalized `linspace(-1, 1, n)` (the `freqs_for="pixel"` branch; the offset is unused because the
/// 7B attention takes the non-mm rope path — `rope_on_text=false` — with no temporal offset). mlx
/// `linspace(-1,1,1)` returns `[-1]`.
fn axis_pos(n: i32, pixel: bool, offset: i32) -> Result<Array> {
    if pixel {
        let data: Vec<f32> = if n <= 1 {
            vec![-1.0]
        } else {
            let step = 2.0 / (n - 1) as f32;
            (0..n).map(|i| -1.0 + step * i as f32).collect()
        };
        Ok(Array::from_slice(&data, &[n]))
    } else if offset == 0 {
        Ok(arange_f32(n)) // bit-identical to the original plain `arange` for the h/w axes
    } else {
        Ok(add(arange_f32(n), Array::from_f32(offset as f32))?)
    }
}

/// Per-window video freqs `(f*h*w, nf2*3)`; temporal positions offset by `txt_off` (lang mode only —
/// pixel mode normalizes each window's f/h/w independently with no offset).
fn vid_freq_block(
    freqs: &Array,
    f: i32,
    h: i32,
    w: i32,
    txt_off: i32,
    pixel: bool,
) -> Result<Array> {
    let nf2 = freqs.shape()[0] * 2;
    let axt = broadcast_to(
        &axial_1d(freqs, &axis_pos(f, pixel, txt_off)?)?.reshape(&[f, 1, 1, nf2])?,
        &[f, h, w, nf2],
    )?;
    let axh = broadcast_to(
        &axial_1d(freqs, &axis_pos(h, pixel, 0)?)?.reshape(&[1, h, 1, nf2])?,
        &[f, h, w, nf2],
    )?;
    let axw = broadcast_to(
        &axial_1d(freqs, &axis_pos(w, pixel, 0)?)?.reshape(&[1, 1, w, nf2])?,
        &[f, h, w, nf2],
    )?;
    Ok(concatenate_axis(&[&axt, &axh, &axw], -1)?.reshape(&[f * h * w, nf2 * 3])?)
}

/// Text freqs `(txt_len, 126)` = the 1-D axial freqs tiled across the 3 axis slots.
fn txt_freq_block(freqs: &Array, txt_len: i32) -> Result<Array> {
    let a = axial_1d(freqs, &arange_f32(txt_len))?; // (txt_len, 42)
    Ok(concatenate_axis(&[&a, &a, &a], -1)?)
}

/// apply RoPE to `t` `(N, heads, head_dim)` with `freqs` `(N, rot)` (rot ≤ head_dim): the leading
/// `rot` channels rotate as adjacent pairs against the full-width `repeat_interleave(2)` angle table,
/// in f32, cast back to `t`'s dtype; the tail passes through.
///
/// The rotation is the shared eager cos/sin route [`mlx_gen::qkv::apply_rope_eager`] with
/// `RopeStyle::InterleavedFull`, `rot_dims = rot` and `RopeDtype::RestoreInput` (SW-6140) — the
/// same `x·cos + rotate_pairwise(x)·sin` per-element chain (the private copy's `x1·(−1)` lane is the
/// same bits as `−x1`) as this crate's private copy. `t` is viewed as token-major `[1, N, heads,
/// head_dim]` for the call. SeedVR2's angles are 3-axis (`f/h/w`), so there is no fused route.
fn apply_rope(t: &Array, freqs: &Array) -> Result<Array> {
    let sh = t.shape();
    let (n, heads, hd) = (sh[0], sh[1], sh[2]);
    let rot = freqs.shape()[1];
    let freqs = freqs.as_dtype(Dtype::Float32)?;
    let (cosf, sinf) = (cos(&freqs)?, sin(&freqs)?);
    let rotated = mlx_gen::qkv::apply_rope_eager(
        &t.reshape(&[1, n, heads, hd])?,
        mlx_gen::qkv::RopeTables::new(&cosf, &sinf),
        mlx_gen::qkv::RopeStyle::InterleavedFull,
        mlx_gen::qkv::RotationAxes::TokenMajor,
        Some(rot),
        mlx_gen::qkv::RopeDtype::RestoreInput,
    )?;
    Ok(rotated.reshape(&[n, heads, hd])?)
}

// ---------------------------------------------------------------------------
// AdaLN modulation
// ---------------------------------------------------------------------------

struct AdaParams {
    attn_shift: Array,
    attn_scale: Array,
    attn_gate: Array,
    mlp_shift: Array,
    mlp_scale: Array,
    mlp_gate: Array,
}
impl AdaParams {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let g = |n: &str| w.require(&format!("{prefix}.{n}")).cloned();
        Ok(Self {
            attn_shift: g("attn_shift")?,
            attn_scale: g("attn_scale")?,
            attn_gate: g("attn_gate")?,
            mlp_shift: g("mlp_shift")?,
            mlp_scale: g("mlp_scale")?,
            mlp_gate: g("mlp_gate")?,
        })
    }
}

/// emb (B, vid_dim, 2, 3); layer_idx 0=attn,1=mlp; comp 0=shift,1=scale,2=gate -> (B,1,vid_dim).
fn emb_param(emb: &Array, layer_idx: i32, comp: i32) -> Result<Array> {
    let m = emb.take_axis(Array::from_int(layer_idx), 2)?; // (B,vid_dim,3)
    let c = m.take_axis(Array::from_int(comp), 2)?; // (B,vid_dim)
    Ok(c.expand_dims(1)?) // (B,1,vid_dim)
}

/// One adaLN-single parameter: the timestep row `emb_param(emb, layer_idx, comp)` plus the block's
/// learned offset `p` (`shift`/`scale`/`gate`).
fn ada_param(emb: &Array, layer_idx: i32, comp: i32, p: &Array) -> Result<Array> {
    Ok(add(&emb_param(emb, layer_idx, comp)?, p)?)
}

/// adaLN-single input modulation `x·scale + shift` with `scale`/`shift` the full table rows (no
/// `1 +`): the shared eager [`mlx_gen::nn::scale_shift`] (SW-6140), the same two-op chain as this
/// crate's private copy.
fn modulate_in(
    hidden: &Array,
    emb: &Array,
    layer_idx: i32,
    p_shift: &Array,
    p_scale: &Array,
) -> Result<Array> {
    let shift = ada_param(emb, layer_idx, 0, p_shift)?;
    let scale = ada_param(emb, layer_idx, 1, p_scale)?;
    mlx_gen::nn::scale_shift(hidden, &scale, &shift)
}

/// adaLN-single gated residual `residual + hidden·(emb_gate + p_gate)` routed through the shared
/// retained-compiled [`mlx_gen::nn::gated`] epilogue (`SW-7443`).
fn gated_out(
    residual: &Array,
    hidden: &Array,
    emb: &Array,
    layer_idx: i32,
    p_gate: &Array,
) -> Result<Array> {
    let gate = ada_param(emb, layer_idx, 2, p_gate)?;
    mlx_gen::nn::gated(residual, &gate, hidden)
}

// ---------------------------------------------------------------------------
// MLP
// ---------------------------------------------------------------------------

enum Mlp {
    SwiGlu {
        proj_in: Linear,
        gate: Linear,
        proj_out: Linear,
    },
    Gelu {
        proj_in: Linear,
        proj_out: Linear,
    },
}
impl Mlp {
    fn load(w: &Weights, prefix: &str, swiglu: bool) -> Result<Self> {
        if swiglu {
            Ok(Mlp::SwiGlu {
                proj_in: Linear::load(w, &format!("{prefix}.proj_in"), false)?,
                gate: Linear::load(w, &format!("{prefix}.proj_in_gate"), false)?,
                proj_out: Linear::load(w, &format!("{prefix}.proj_out"), false)?,
            })
        } else {
            Ok(Mlp::Gelu {
                proj_in: Linear::load(w, &format!("{prefix}.proj_in"), true)?,
                proj_out: Linear::load(w, &format!("{prefix}.proj_out"), true)?,
            })
        }
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Mlp::SwiGlu {
                proj_in,
                gate,
                proj_out,
            } => proj_out.forward(&mlx_gen::mlp::swiglu(
                &gate.forward(x)?,
                &proj_in.forward(x)?,
            )?),
            Mlp::Gelu { proj_in, proj_out } => {
                proj_out.forward(&mlx_gen::nn::gelu_tanh_compiled(&proj_in.forward(x)?)?)
            }
        }
    }
    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        match self {
            Mlp::SwiGlu {
                proj_in,
                gate,
                proj_out,
            } => {
                proj_in.quantize(bits, group)?;
                gate.quantize(bits, group)?;
                proj_out.quantize(bits, group)?;
            }
            Mlp::Gelu { proj_in, proj_out } => {
                proj_in.quantize(bits, group)?;
                proj_out.quantize(bits, group)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// per-forward window/RoPE cache (sc — speed): the window partition + RoPE frequency blocks depend
// only on (grid, window, shift-parity, freqs, txt_len) — identical across all blocks of a given
// shift parity — so they are computed twice per forward (shift on/off) and shared, instead of being
// rebuilt in every one of the 32/36 layers. Output is bit-identical (the parity gates verify).
// ---------------------------------------------------------------------------

/// `((vid_shape), lt, even_cache, odd_cache)` cross-chunk memo for the window partition + RoPE freqs
/// (sc-6954).
type WindowCacheMemo = RefCell<Option<((i32, i32, i32), i32, WindowCache, WindowCache)>>;

#[derive(Clone)]
struct WindowCache {
    fwd: Array,                          // (L,) windowed-order permutation
    rev: Array,                          // (L,) inverse permutation
    window_shapes: Vec<(i32, i32, i32)>, // (f,h,w) per window
    vid_freqs: Array,                    // (L, nf2*3) video RoPE freqs
    txt_freqs: Option<Array>,            // (Lt, nf2*3) text RoPE freqs (lang mode only)
}

/// Build the (shift-specific) window partition + RoPE freq blocks once. `freqs` is any block's RoPE
/// buffer (identical across blocks); `lt` the text-token count.
#[allow(clippy::too_many_arguments)]
fn build_window_cache(
    freqs: &Array,
    vid_shape: (i32, i32, i32),
    window: (i32, i32, i32),
    shift: bool,
    pixel: bool,
    rope_on_text: bool,
    lt: i32,
) -> Result<WindowCache> {
    let plan = window_plan(vid_shape.0, vid_shape.1, vid_shape.2, window, shift);
    let l = plan.forward_idx.len() as i32;
    let fwd = Array::from_slice(&plan.forward_idx, &[l]);
    let rev = Array::from_slice(&plan.reverse_idx, &[l]);
    let txt_off = if rope_on_text { lt } else { 0 };
    let mut blocks = Vec::with_capacity(plan.window_shapes.len());
    for (f, wh, ww) in &plan.window_shapes {
        blocks.push(vid_freq_block(freqs, *f, *wh, *ww, txt_off, pixel)?);
    }
    let refs: Vec<&Array> = blocks.iter().collect();
    let vid_freqs = concatenate_axis(&refs, 0)?;
    let txt_freqs = if rope_on_text {
        Some(txt_freq_block(freqs, lt)?)
    } else {
        None
    };
    Ok(WindowCache {
        fwd,
        rev,
        window_shapes: plan.window_shapes,
        vid_freqs,
        txt_freqs,
    })
}

// ---------------------------------------------------------------------------
// attention
// ---------------------------------------------------------------------------

struct MMAttention {
    qkv_vid: Linear,
    out_vid: Linear,
    nq_vid: Array,
    nk_vid: Array,
    qkv_txt: Linear,
    out_txt: Linear,
    nq_txt: Array,
    nk_txt: Array,
    heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
    /// True for shared blocks (`idx >= mm_layers`): the checkpoint stores the attention projections
    /// once under `.attn.*.all`, and `convert_dit` duplicates that single tensor into the `_vid`/
    /// `_txt` keys — so the vid/txt fields hold identical weights by construction. `quantize` uses
    /// this to pack the shared weights once and re-share the handles (F-012).
    shared: bool,
}
impl MMAttention {
    fn load(w: &Weights, prefix: &str, cfg: &DitConfig, shared: bool) -> Result<Self> {
        Ok(Self {
            qkv_vid: Linear::load(w, &format!("{prefix}.proj_qkv_vid"), false)?,
            out_vid: Linear::load(w, &format!("{prefix}.proj_out_vid"), true)?,
            nq_vid: w.require(&format!("{prefix}.norm_q_vid.weight"))?.clone(),
            nk_vid: w.require(&format!("{prefix}.norm_k_vid.weight"))?.clone(),
            qkv_txt: Linear::load(w, &format!("{prefix}.proj_qkv_txt"), false)?,
            out_txt: Linear::load(w, &format!("{prefix}.proj_out_txt"), true)?,
            nq_txt: w.require(&format!("{prefix}.norm_q_txt.weight"))?.clone(),
            nk_txt: w.require(&format!("{prefix}.norm_k_txt.weight"))?.clone(),
            heads: cfg.heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f32).powf(-0.5),
            eps: cfg.norm_eps,
            shared,
        })
    }

    /// vid (1,L,vid_dim), txt (1,Lt,vid_dim) -> (vid_out (1,L,vid_dim), txt_out (1,Lt,vid_dim)). B=1.
    /// `cache` carries the shift-specific window partition + RoPE freqs (shared across same-parity
    /// blocks).
    fn forward(&self, vid: &Array, txt: &Array, cache: &WindowCache) -> Result<(Array, Array)> {
        let (h, hd) = (self.heads, self.head_dim);
        let l = vid.shape()[1];
        let lt = txt.shape()[1];
        let vid_dim = *vid.shape().last().unwrap();
        let txt_dim = *txt.shape().last().unwrap();

        let qkv_v = self
            .qkv_vid
            .forward(&vid.reshape(&[l, vid_dim])?)?
            .reshape(&[l, 3, h, hd])?;
        let qkv_t = self
            .qkv_txt
            .forward(&txt.reshape(&[lt, txt_dim])?)?
            .reshape(&[lt, 3, h, hd])?;

        let qkv_v = qkv_v.take_axis(&cache.fwd, 0)?; // windowed order (cached permutation)

        let q_v = rms_norm(
            &qkv_v.take_axis(Array::from_int(0), 1)?,
            &self.nq_vid,
            self.eps,
        )?; // (L,h,hd)
        let k_v = rms_norm(
            &qkv_v.take_axis(Array::from_int(1), 1)?,
            &self.nk_vid,
            self.eps,
        )?;
        let v_v = qkv_v.take_axis(Array::from_int(2), 1)?;
        let q_t = rms_norm(
            &qkv_t.take_axis(Array::from_int(0), 1)?,
            &self.nq_txt,
            self.eps,
        )?; // (Lt,h,hd)
        let k_t = rms_norm(
            &qkv_t.take_axis(Array::from_int(1), 1)?,
            &self.nk_txt,
            self.eps,
        )?;
        let v_t = qkv_t.take_axis(Array::from_int(2), 1)?;

        // RoPE: cached vid/txt freq blocks (shared across same-parity blocks).
        let q_v = apply_rope(&q_v, &cache.vid_freqs)?;
        let k_v = apply_rope(&k_v, &cache.vid_freqs)?;
        let (q_t, k_t) = match &cache.txt_freqs {
            Some(tf) => (apply_rope(&q_t, tf)?, apply_rope(&k_t, tf)?),
            None => (q_t, k_t),
        };

        // per-window joint attention; vid scattered back, txt averaged across windows
        let nwin = cache.window_shapes.len();
        let mut vid_out_parts: Vec<Array> = Vec::with_capacity(nwin);
        let mut txt_acc: Option<Array> = None;
        let mut start = 0i32;
        for (f, wh, ww) in &cache.window_shapes {
            let vlen = f * wh * ww;
            let idx = Array::from_slice(&(start..start + vlen).collect::<Vec<i32>>(), &[vlen]);
            let qv = q_v.take_axis(&idx, 0)?;
            let kv = k_v.take_axis(&idx, 0)?;
            let vv = v_v.take_axis(&idx, 0)?;
            // concat vid window + all txt -> (vlen+Lt, h, hd)
            let q = concatenate_axis(&[&qv, &q_t], 0)?;
            let k = concatenate_axis(&[&kv, &k_t], 0)?;
            let v = concatenate_axis(&[&vv, &v_t], 0)?;
            // -> (1, h, S, hd)
            let to_bhsd = |x: &Array| -> Result<Array> {
                Ok(x.reshape(&[1, vlen + lt, h, hd])?
                    .transpose_axes(&[0, 2, 1, 3])?)
            };
            let o = AttentionOp::attend_bhsd(
                &to_bhsd(&q)?,
                &to_bhsd(&k)?,
                &to_bhsd(&v)?,
                self.scale,
                AttnMask::None,
                AttnPolicy::dense(),
            )?;
            let o = o
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[vlen + lt, h, hd])?;
            let v_part = o.take_axis(
                Array::from_slice(&(0..vlen).collect::<Vec<i32>>(), &[vlen]),
                0,
            )?;
            let t_part = o.take_axis(
                Array::from_slice(&(vlen..vlen + lt).collect::<Vec<i32>>(), &[lt]),
                0,
            )?;
            vid_out_parts.push(v_part);
            txt_acc = Some(match txt_acc {
                Some(a) => add(&a, &t_part)?,
                None => t_part,
            });
            start += vlen;
        }

        // vid: concat windows -> (L,h,hd) -> reshape (L, h*hd) -> reverse permutation (cached)
        let vid_refs: Vec<&Array> = vid_out_parts.iter().collect();
        let vid_cat = concatenate_axis(&vid_refs, 0)?.reshape(&[l, h * hd])?;
        let vid_unwin = vid_cat.take_axis(&cache.rev, 0)?;
        let vid_out = self
            .out_vid
            .forward(&vid_unwin)?
            .reshape(&[1, l, vid_dim])?;

        // txt: mean over windows (an empty window list would make nwin==0 → divide-by-zero, and
        // txt_acc would be None) (F-075).
        let txt_acc = txt_acc.ok_or_else(|| {
            Error::Msg("seedvr2 attention: no windows accumulated for the text stream".into())
        })?;
        let txt_mean =
            multiply(&txt_acc, Array::from_f32(1.0 / nwin as f32))?.reshape(&[lt, h * hd])?;
        let txt_out = self
            .out_txt
            .forward(&txt_mean)?
            .reshape(&[1, lt, txt_dim])?;

        Ok((vid_out, txt_out))
    }

    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        if self.shared {
            // `convert_dit` must have duplicated each `.all` source tensor as two handles of one
            // dense buffer. Check that invariant before mutating the vid fields and replacing the
            // txt fields; otherwise a future per-stream checkpoint layout could be clobbered here.
            debug_assert_shared_dense("qkv", &self.qkv_vid.w, &self.qkv_txt.w);
            debug_assert_shared_dense("out", &self.out_vid.w, &self.out_txt.w);
        }
        self.qkv_vid.quantize(bits, group)?;
        self.out_vid.quantize(bits, group)?;
        if self.shared {
            // Shared blocks (F-012): `_vid`/`_txt` hold the checkpoint's single `.attn.*.all`
            // tensor (identical values; one shared buffer on the `Seedvr2Pipeline::load` path).
            // Quantizing each field separately would materialize two identical packed tensor sets
            // (MLX does not CSE across arrays), re-duplicating ~0.6 GB (Q8) / ~0.3 GB (Q4) on the
            // 3B — so pack once and re-share the handles. Bit-identical to quantizing both:
            // `quantize_affine` is deterministic on identical inputs. Biases and the norm weights
            // are not quantized and keep their (shared) handles.
            self.qkv_txt.w = self.qkv_vid.w.clone();
            self.out_txt.w = self.out_vid.w.clone();
            Ok(())
        } else {
            self.qkv_txt.quantize(bits, group)?;
            self.out_txt.quantize(bits, group) // norm_q/k are RMSNorm weights, not Linear
        }
    }
}

#[cfg(debug_assertions)]
fn debug_assert_shared_dense(label: &str, vid: &LinearWeight, txt: &LinearWeight) {
    let (LinearWeight::Dense(vid), LinearWeight::Dense(txt)) = (vid, txt) else {
        return;
    };
    // We only inspect the address. `as_slice_unchecked` is needed because production loads may be
    // bf16 or f32; it evaluates the array and returns the same underlying byte address for either.
    let vid_ptr = unsafe { vid.as_slice_unchecked::<u8>().as_ptr() };
    let txt_ptr = unsafe { txt.as_slice_unchecked::<u8>().as_ptr() };
    debug_assert_eq!(
        vid_ptr, txt_ptr,
        "shared SeedVR2 {label} vid/txt weights must reference one dense buffer"
    );
}

#[cfg(not(debug_assertions))]
fn debug_assert_shared_dense(_label: &str, _vid: &LinearWeight, _txt: &LinearWeight) {}

// ---------------------------------------------------------------------------
// block
// ---------------------------------------------------------------------------

struct Block {
    attn: MMAttention,
    mlp_vid: Option<Mlp>, // None when shared (the `.all` MLP is held once in `mlp_all`)
    mlp_txt: Option<Mlp>, // None when shared or last-layer-vid-only
    mlp_all: Option<Mlp>, // Some only when shared
    ada_vid: Option<AdaParams>, // None when shared (the `.all` ada is held once in `ada_all`)
    ada_txt: Option<AdaParams>,
    ada_all: Option<AdaParams>,
    shared: bool,
    is_last: bool,
    eps: f32,
}
impl Block {
    fn load(w: &Weights, idx: i32, cfg: &DitConfig) -> Result<Self> {
        let prefix = format!("blocks.{idx}");
        let shared = idx >= cfg.mm_layers;
        let is_last = cfg.last_layer_vid_only && idx == cfg.num_layers - 1;
        let attn = MMAttention::load(w, &format!("{prefix}.attn"), cfg, shared)?;
        // Shared blocks (`idx >= mm_layers`) route both streams through `.mlp.all`/`.ada.params_all`
        // (see `mlp_v`/`mlp_t`/`ada_v`/`ada_t`), so only load that single copy — the previous code
        // also loaded a dead `mlp_vid`/`ada_vid` copy of the same `.all` weights (and quantized the
        // MLP one), ~2× the shared-block MLP footprint for nothing (F-027).
        let (mlp_vid, mlp_txt, mlp_all) = if shared {
            (
                None,
                None,
                Some(Mlp::load(w, &format!("{prefix}.mlp.all"), cfg.swiglu_mlp)?),
            )
        } else {
            let txt = if is_last {
                None
            } else {
                Some(Mlp::load(w, &format!("{prefix}.mlp.txt"), cfg.swiglu_mlp)?)
            };
            (
                Some(Mlp::load(w, &format!("{prefix}.mlp.vid"), cfg.swiglu_mlp)?),
                txt,
                None,
            )
        };
        let (ada_vid, ada_txt, ada_all) = if shared {
            (
                None,
                None,
                Some(AdaParams::load(w, &format!("{prefix}.ada.params_all"))?),
            )
        } else {
            let txt = if is_last {
                None
            } else {
                Some(AdaParams::load(w, &format!("{prefix}.ada.params_txt"))?)
            };
            (
                Some(AdaParams::load(w, &format!("{prefix}.ada.params_vid"))?),
                txt,
                None,
            )
        };
        Ok(Self {
            attn,
            mlp_vid,
            mlp_txt,
            mlp_all,
            ada_vid,
            ada_txt,
            ada_all,
            shared,
            is_last,
            eps: cfg.norm_eps,
        })
    }

    // These resolve the shared vs per-stream (vid/txt) AdaParams/Mlp by the block's `shared` flag.
    // The flag-to-field invariant is maintained at load, but return a typed error rather than panic
    // if it is ever violated (F-075).
    fn ada_v(&self) -> Result<&AdaParams> {
        if self.shared {
            self.ada_all.as_ref()
        } else {
            self.ada_vid.as_ref()
        }
        .ok_or_else(|| Error::Msg("seedvr2 block: ada_v params missing for this block kind".into()))
    }
    fn ada_t(&self) -> Result<&AdaParams> {
        if self.shared {
            self.ada_all.as_ref()
        } else {
            self.ada_txt.as_ref()
        }
        .ok_or_else(|| Error::Msg("seedvr2 block: ada_t params missing for this block kind".into()))
    }
    fn mlp_v(&self) -> Result<&Mlp> {
        if self.shared {
            self.mlp_all.as_ref()
        } else {
            self.mlp_vid.as_ref()
        }
        .ok_or_else(|| Error::Msg("seedvr2 block: mlp_v missing for this block kind".into()))
    }
    fn mlp_t(&self) -> Result<&Mlp> {
        if self.shared {
            self.mlp_all.as_ref()
        } else {
            self.mlp_txt.as_ref()
        }
        .ok_or_else(|| Error::Msg("seedvr2 block: mlp_t missing for this block kind".into()))
    }

    fn forward(
        &self,
        vid: &Array,
        txt: &Array,
        emb: &Array,
        cache: &WindowCache,
    ) -> Result<(Array, Array)> {
        // attention
        let av = self.ada_v()?;
        let vid_attn = modulate_in(
            &rms_plain(vid, self.eps)?,
            emb,
            0,
            &av.attn_shift,
            &av.attn_scale,
        )?;
        let mut txt_attn = rms_plain(txt, self.eps)?;
        if !self.is_last {
            let at = self.ada_t()?;
            txt_attn = modulate_in(&txt_attn, emb, 0, &at.attn_shift, &at.attn_scale)?;
        }
        let (va, ta) = self.attn.forward(&vid_attn, &txt_attn, cache)?;
        let vid = gated_out(vid, &va, emb, 0, &av.attn_gate)?;
        let txt = if self.is_last {
            txt.clone()
        } else {
            gated_out(txt, &ta, emb, 0, &self.ada_t()?.attn_gate)?
        };

        // mlp
        let vid_mlp = modulate_in(
            &rms_plain(&vid, self.eps)?,
            emb,
            1,
            &av.mlp_shift,
            &av.mlp_scale,
        )?;
        let txt_mlp_in = if self.is_last {
            txt.clone()
        } else {
            let at = self.ada_t()?;
            modulate_in(
                &rms_plain(&txt, self.eps)?,
                emb,
                1,
                &at.mlp_shift,
                &at.mlp_scale,
            )?
        };
        let vid_mlp = self.mlp_v()?.forward(&vid_mlp)?;
        let vid = gated_out(&vid, &vid_mlp, emb, 1, &av.mlp_gate)?;
        let txt = if self.is_last {
            txt
        } else {
            let tm = self.mlp_t()?.forward(&txt_mlp_in)?;
            gated_out(&txt, &tm, emb, 1, &self.ada_t()?.mlp_gate)?
        };
        Ok((vid, txt))
    }

    fn quantize(&mut self, bits: i32, group: i32) -> Result<()> {
        self.attn.quantize(bits, group)?;
        if let Some(m) = &mut self.mlp_vid {
            m.quantize(bits, group)?;
        }
        if let Some(m) = &mut self.mlp_txt {
            m.quantize(bits, group)?;
        }
        if let Some(m) = &mut self.mlp_all {
            m.quantize(bits, group)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// transformer
// ---------------------------------------------------------------------------

/// Prefixes loaded once into the DiT trunk when transformer blocks are streamed via
/// [`MlxBlockStack`]. Keeps only patch in/out, text/time embeddings, output AdaLN, and the
/// shared RoPE base-frequency vector resident (~1% of the 3B/7B checkpoint).
const STREAMED_TRUNK_PREFIXES: &[&str] = &[
    "vid_in.",
    "txt_in.",
    "emb_in.",
    "vid_out_norm.",
    "vid_out_ada.",
    "out_shift",
    "out_scale",
    "vid_out.",
    "blocks.0.attn.rope.",
];

/// Declarative [`BlockStackLayout`] for SeedVR2's MLX DiT stack (`SW-7450` / `OPT-23`).
pub(crate) fn dit_block_stack_layout(num_layers: usize) -> BlockStackLayout {
    BlockStackLayout::single_group(
        "seedvr2_dit",
        BlockGroupLayout::new(
            "blocks",
            "blocks.",
            BlockGroupKind::DoubleStream,
            num_layers,
        )
        .with_streamable(true)
        .with_default_window_size(Some(1)),
    )
}

/// Shared single-owner [`MlxBlockStack`] driver for SeedVR2's DiT blocks.
pub(crate) fn dit_block_stack(num_layers: usize) -> Result<MlxBlockStack> {
    MlxBlockStack::new(dit_block_stack_layout(num_layers))
}

#[derive(Clone)]
enum StreamedBlockSource {
    File {
        path: PathBuf,
        cfg: DitConfig,
        dtype: Dtype,
        quant_bits: Option<i32>,
    },
    InMemory {
        weights: Box<Weights>,
        cfg: DitConfig,
        quant_bits: Option<i32>,
    },
}

impl StreamedBlockSource {
    fn set_quant_bits(&mut self, bits: i32) {
        match self {
            Self::File { quant_bits, .. } | Self::InMemory { quant_bits, .. } => {
                *quant_bits = Some(bits);
            }
        }
    }

    fn open_view(&self) -> Result<Weights> {
        match self {
            Self::File { path, .. } => Weights::from_file(path),
            Self::InMemory { weights, .. } => Ok((**weights).clone()),
        }
    }

    fn load_block(&self, view: &mut Weights, index: usize) -> Result<Block> {
        let prefix = format!("blocks.{index}.");
        let (mut block, cfg_quant) = match self {
            Self::File {
                cfg,
                dtype,
                quant_bits,
                ..
            } => {
                let block_w =
                    convert::convert_dit_subset(view, *dtype, |k| k.starts_with(&prefix))?;
                let block = Block::load(&block_w, index as i32, cfg)?;
                block_w.materialize_accessed()?;
                // Drain accessed keys from the outer lazy safetensors view so its refcounted
                // Array handles drop as soon as this window closes.
                view.remove_accessed();
                (block, *quant_bits)
            }
            Self::InMemory {
                cfg, quant_bits, ..
            } => {
                let block = Block::load(view, index as i32, cfg)?;
                view.remove_accessed();
                (block, *quant_bits)
            }
        };
        if let Some(bits) = cfg_quant {
            block.quantize(bits, mlx_gen::quant::DEFAULT_GROUP_SIZE)?;
        }
        Ok(block)
    }
}

enum BlockStorage {
    Resident(Vec<Block>),
    Streamed(Box<StreamedBlockSource>),
}

pub struct Seedvr2Transformer {
    vid_in: PatchIn,
    txt_in: Linear,
    emb_in: TimeEmbedding,
    blocks: BlockStorage,
    block_stack: MlxBlockStack,
    block_window: usize,
    rope_freqs: Array,
    window: (i32, i32, i32),
    rope_pixel: bool,
    rope_on_text: bool,
    num_layers: usize,
    vid_out_norm: Option<Array>,
    out_shift: Option<Array>,
    out_scale: Option<Array>,
    vid_out: PatchOut,
    vid_dim: i32,
    eps: f32,
    use_output_ada: bool,
    /// Cross-chunk cache for the (shift-even, shift-odd) window partition + RoPE freqs. These depend
    /// only on `(vid_shape, lt)` (the per-block RoPE buffer/window/flags are model constants), so for
    /// equal-T chunks the per-chunk rebuild is redundant (sc-6954). Keyed on `(vid_shape, lt)` and
    /// rebuilt only when the chunk shape changes (e.g. a final partial chunk); byte-identical.
    window_cache: WindowCacheMemo,
}

impl Seedvr2Transformer {
    fn build_trunk(
        w: &Weights,
        cfg: &DitConfig,
        blocks: BlockStorage,
        block_window: usize,
    ) -> Result<Self> {
        if cfg.num_layers <= 0 {
            return Err(Error::Msg("seedvr2 dit: num_layers must be >= 1".into()));
        }
        let num_layers = cfg.num_layers as usize;
        let block_stack = dit_block_stack(num_layers)?;
        let rope_freqs = w.require("blocks.0.attn.rope.freqs")?.clone();
        let (vid_out_norm, out_shift, out_scale) = if cfg.use_output_ada {
            (
                Some(w.require("vid_out_norm.weight")?.clone()),
                Some(w.require("out_shift")?.clone()),
                Some(w.require("out_scale")?.clone()),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            vid_in: PatchIn::load(w, "vid_in", cfg)?,
            txt_in: Linear::load(w, "txt_in", true)?,
            emb_in: TimeEmbedding::load(w, "emb_in")?,
            blocks,
            block_stack,
            block_window: block_window.max(1),
            rope_freqs,
            window: cfg.window,
            rope_pixel: cfg.rope_pixel,
            rope_on_text: cfg.rope_on_text,
            num_layers,
            vid_out_norm,
            out_shift,
            out_scale,
            vid_out: PatchOut::load(w, "vid_out", cfg)?,
            vid_dim: cfg.vid_dim,
            eps: cfg.norm_eps,
            use_output_ada: cfg.use_output_ada,
            window_cache: RefCell::new(None),
        })
    }

    pub fn from_weights(w: &Weights, cfg: &DitConfig) -> Result<Self> {
        let blocks = (0..cfg.num_layers)
            .map(|i| Block::load(w, i, cfg))
            .collect::<Result<Vec<_>>>()?;
        Self::build_trunk(
            w,
            cfg,
            BlockStorage::Resident(blocks),
            cfg.num_layers.max(1) as usize,
        )
    }

    /// Build a 1-block-streamed (or `window_size`-block-streamed) SeedVR2 DiT from a raw
    /// safetensors checkpoint: only the small trunk tensors are materialized at load, and each
    /// transformer block streams through the shared [`MlxBlockStack`] during the 1-step forward.
    pub fn load_streamed_from_file(
        path: impl AsRef<Path>,
        cfg: &DitConfig,
        dt: Dtype,
        quant_bits: Option<i32>,
        window_size: usize,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let raw = Weights::from_file(&path)?;
        let trunk_w = convert::convert_dit_subset(&raw, dt, |key| {
            STREAMED_TRUNK_PREFIXES
                .iter()
                .any(|prefix| key.starts_with(prefix))
        })?;
        let mut model = Self::build_trunk(
            &trunk_w,
            cfg,
            BlockStorage::Streamed(Box::new(StreamedBlockSource::File {
                path,
                cfg: *cfg,
                dtype: dt,
                quant_bits: None,
            })),
            window_size,
        )?;
        trunk_w.materialize_accessed()?;
        if let Some(bits) = quant_bits {
            model.quantize(bits)?;
        }
        Ok(model)
    }

    /// Build a block-streamed SeedVR2 DiT over an already-converted [`Weights`] map (used by
    /// synthetic parity tests to verify `MlxBlockStack` streaming matches resident execution).
    pub fn from_weights_streamed(
        weights: Weights,
        cfg: &DitConfig,
        quant_bits: Option<i32>,
        window_size: usize,
    ) -> Result<Self> {
        let trunk_ref = weights.clone();
        let mut model = Self::build_trunk(
            &trunk_ref,
            cfg,
            BlockStorage::Streamed(Box::new(StreamedBlockSource::InMemory {
                weights: Box::new(weights),
                cfg: *cfg,
                quant_bits: None,
            })),
            window_size,
        )?;
        if let Some(bits) = quant_bits {
            model.quantize(bits)?;
        }
        Ok(model)
    }

    /// Whether this DiT streams transformer blocks through [`MlxBlockStack`] instead of holding
    /// all layers resident.
    pub fn is_streamed(&self) -> bool {
        matches!(self.blocks, BlockStorage::Streamed(_))
    }

    /// Configured block-residency window size (1 for 1-block streaming, `num_layers` for resident).
    pub fn block_window(&self) -> usize {
        self.block_window
    }

    /// Total number of transformer blocks in this DiT.
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// vid `(1,33,T,H,W)`, txt `(1,Lt,5120)`, timestep scalar -> `(1,16,T,H,W)` plus
    /// [`BlockStackDiagnostics`] from the single-owner [`MlxBlockStack`] seam.
    pub fn forward_with_cancel(
        &self,
        vid: &Array,
        txt: &Array,
        timestep: &Array,
        cancel: &CancelFlag,
    ) -> Result<(Array, BlockStackDiagnostics)> {
        let txt = self.txt_in.forward(txt)?;
        let (vid, vid_shape) = self.vid_in.forward(vid)?;
        let emb = self
            .emb_in
            .forward(timestep)?
            .reshape(&[-1, self.vid_dim, 2, 3])?;

        // Build the window partition + RoPE freqs once per shift parity (shared across blocks). The
        // RoPE `freqs` buffer is identical across blocks (a fixed base-frequency vector); the grid
        // is constant through the stack. Both depend only on `(vid_shape, lt)`, so cache them
        // across chunks (sc-6954) — equal-T chunks reuse, a partial chunk rebuilds.
        let lt = txt.shape()[1];
        let (cache_even, cache_odd) = {
            let cached = self.window_cache.borrow();
            match cached.as_ref() {
                Some((s, l, e, o)) if *s == vid_shape && *l == lt => (e.clone(), o.clone()),
                _ => {
                    drop(cached);
                    let e = build_window_cache(
                        &self.rope_freqs,
                        vid_shape,
                        self.window,
                        false,
                        self.rope_pixel,
                        self.rope_on_text,
                        lt,
                    )?;
                    let o = build_window_cache(
                        &self.rope_freqs,
                        vid_shape,
                        self.window,
                        true,
                        self.rope_pixel,
                        self.rope_on_text,
                        lt,
                    )?;
                    *self.window_cache.borrow_mut() = Some((vid_shape, lt, e.clone(), o.clone()));
                    (e, o)
                }
            }
        };
        let ((mut vid, _txt), diag) = match &self.blocks {
            BlockStorage::Resident(blocks) => self.block_stack.run_resident(
                0,
                blocks,
                &BlockStackConfig::resident_default(),
                cancel,
                (vid, txt),
                &mut NoopBlockHooks,
                |block, (v, t), _kv, ctx| {
                    let cache = if ctx.local_index % 2 == 1 {
                        &cache_odd
                    } else {
                        &cache_even
                    };
                    block.forward(&v, &t, &emb, cache)
                },
            )?,
            BlockStorage::Streamed(source) => {
                let cfg = BlockStackConfig::windowed(self.block_window);
                mlx_gen::block_stack::run_weights_streamed(
                    &self.block_stack,
                    0,
                    &cfg,
                    cancel,
                    (vid, txt),
                    &mut NoopBlockHooks,
                    || source.open_view(),
                    |view, idx| source.load_block(view, idx),
                    |state| state.materialize_mlx(),
                    |block, (v, t), _kv, ctx| {
                        let cache = if ctx.local_index % 2 == 1 {
                            &cache_odd
                        } else {
                            &cache_even
                        };
                        block.forward(&v, &t, &emb, cache)
                    },
                )?
            }
        };
        if self.use_output_ada {
            vid = rms_norm(&vid, self.vid_out_norm.as_ref().unwrap(), self.eps)?;
            let shift_a = emb_param(&emb, 0, 0)?; // (1,1,vid_dim)
            let scale_a = emb_param(&emb, 0, 1)?;
            let scale = add(&scale_a, self.out_scale.as_ref().unwrap())?;
            let shift = add(&shift_a, self.out_shift.as_ref().unwrap())?;
            vid = mlx_gen::nn::scale_shift(&vid, &scale, &shift)?;
        }
        Ok((self.vid_out.forward(&vid, vid_shape)?, diag))
    }

    /// vid `(1,33,T,H,W)`, txt `(1,Lt,5120)`, timestep scalar -> `(1,16,T,H,W)`.
    pub fn forward(&self, vid: &Array, txt: &Array, timestep: &Array) -> Result<Array> {
        let cancel = CancelFlag::new();
        self.forward_with_cancel(vid, txt, timestep, &cancel)
            .map(|(out, _)| out)
    }

    /// Quantize every Linear to `bits` (group-wise affine, group 64) — sc-5198. Linear-only by
    /// construction (the DiT has no convs); `vid_in.proj` (in=132) is auto-skipped by the
    /// in-features-divisibility predicate, matching the reference. Idempotent / safe to call once.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let group = mlx_gen::quant::DEFAULT_GROUP_SIZE;
        self.vid_in.quantize(bits, group)?;
        self.txt_in.quantize(bits, group)?;
        self.emb_in.quantize(bits, group)?;
        match &mut self.blocks {
            BlockStorage::Resident(blocks) => {
                for block in blocks {
                    block.quantize(bits, group)?;
                }
            }
            BlockStorage::Streamed(source) => source.set_quant_bits(bits),
        }
        self.vid_out.quantize(bits, group)
    }
}

#[cfg(test)]
mod stage_tests {
    use super::*;

    fn gdir() -> std::path::PathBuf {
        std::env::var("SEEDVR2_GOLDEN_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| {
                std::path::Path::new(&std::env::var("HOME").unwrap())
                    .join(".cache/mlx-gen-seedvr2-golden")
            })
    }

    fn cmp(label: &str, got: &Array, exp: &Array) -> f32 {
        assert_eq!(
            got.shape(),
            exp.shape(),
            "{label} shape {:?} vs {:?}",
            got.shape(),
            exp.shape()
        );
        let g = got
            .as_dtype(Dtype::Float32)
            .unwrap()
            .reshape(&[-1])
            .unwrap();
        let e = exp.reshape(&[-1]).unwrap();
        let (gs, es) = (g.as_slice::<f32>(), e.as_slice::<f32>());
        let (mut dot, mut na, mut nb, mut maxd, mut maxr) = (0f64, 0f64, 0f64, 0f32, 0f32);
        for (a, b) in gs.iter().zip(es.iter()) {
            dot += (*a as f64) * (*b as f64);
            na += (*a as f64).powi(2);
            nb += (*b as f64).powi(2);
            maxd = maxd.max((a - b).abs());
            maxr = maxr.max(b.abs());
        }
        let cos = (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32;
        eprintln!(
            "[{label}] {:?} cosine={cos:.6} peak_rel={:.3e}",
            got.shape(),
            maxd / maxr.max(1e-12)
        );
        cos
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn dit_stage_localize() {
        let dir = gdir();
        if !dir.join("dit_io_f32.safetensors").exists() {
            eprintln!("SKIP: no dit goldens");
            crate::model_inference_device::record_model_inference_prerequisite_missing(
                "required work unavailable in dit_stage_localize; see preceding skip diagnostic",
            );
            return;
        }
        let w = Weights::from_file(dir.join("dit_f32.safetensors")).unwrap();
        let io = Weights::from_file(dir.join("dit_io_f32.safetensors")).unwrap();
        let cfg = DitConfig::seedvr2_3b();
        let m = Seedvr2Transformer::from_weights(&w, &cfg).unwrap();

        cmp(
            "txt_proj",
            &m.txt_in.forward(io.require("txt").unwrap()).unwrap(),
            io.require("txt_proj").unwrap(),
        );
        let (vid_tok, _) = m.vid_in.forward(io.require("vid").unwrap()).unwrap();
        cmp("vid_tok", &vid_tok, io.require("vid_tok").unwrap());
        cmp(
            "emb",
            &m.emb_in.forward(io.require("timestep").unwrap()).unwrap(),
            io.require("emb").unwrap(),
        );

        let out = m
            .forward(
                io.require("vid").unwrap(),
                io.require("txt").unwrap(),
                io.require("timestep").unwrap(),
            )
            .unwrap();
        let cos = cmp("dit_out", &out, io.require("dit_out").unwrap());
        assert!(cos > 0.999, "dit_out cosine {cos} too low");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED dit::stage_tests::dit_stage_localize");
    }

    /// F-012 pin, quantized path: a shared block's attention `_vid`/`_txt` fields hold ONE dense
    /// buffer after `convert_dit` (handles of the `.all` tensor), and `quantize` packs that buffer
    /// once, re-sharing the packed handles — not two identical, separately-materialized Q8 sets.
    #[test]
    fn shared_attention_shares_buffers_dense_and_quantized() {
        let (dim, heads, hd) = (64, 2, 32);
        let mut raw = Weights::empty();
        for (i, (name, shape)) in [
            ("proj_qkv.all.weight", vec![3 * heads * hd, dim]),
            ("proj_out.all.weight", vec![dim, dim]),
            ("proj_out.all.bias", vec![dim]),
            ("norm_q.all.weight", vec![hd]),
            ("norm_k.all.weight", vec![hd]),
            ("rope.rope.freqs", vec![hd / 2]),
        ]
        .into_iter()
        .enumerate()
        {
            // explicitly keyed RNG: the global RNG state binds to the first test thread's Metal
            // stream and panics later same-binary tests ("There is no Stream(gpu, 0)").
            let key = mlx_rs::random::key(i as u64).unwrap();
            raw.insert(
                format!("blocks.10.attn.{name}"),
                mlx_rs::random::normal::<f32>(&shape, None, None, Some(&key)).unwrap(),
            );
        }
        let w = crate::convert::convert_dit(&raw).unwrap();

        let mut cfg = DitConfig::seedvr2_3b();
        cfg.heads = heads;
        cfg.head_dim = hd;
        let mut attn = MMAttention::load(&w, "blocks.10.attn", &cfg, true).unwrap();

        // dense: both streams hold the same buffer (convert duplicates handles, not arrays).
        for (label, v, t) in [
            ("qkv", &attn.qkv_vid.w, &attn.qkv_txt.w),
            ("out", &attn.out_vid.w, &attn.out_txt.w),
        ] {
            let (LinearWeight::Dense(v), LinearWeight::Dense(t)) = (v, t) else {
                panic!("{label}: expected dense before quantize");
            };
            assert_eq!(
                v.as_slice::<f32>().as_ptr(),
                t.as_slice::<f32>().as_ptr(),
                "{label}: dense _vid/_txt must share one buffer"
            );
        }

        // Quantize independent copies too: the production branch relies on quantize_affine being
        // deterministic when it replaces the txt result with handles to the vid result.
        let mut independently_quantized = [
            Linear {
                w: attn.qkv_txt.w.clone(),
                b: None,
            },
            Linear {
                w: attn.out_txt.w.clone(),
                b: None,
            },
        ];
        for linear in &mut independently_quantized {
            linear
                .quantize(8, mlx_gen::quant::DEFAULT_GROUP_SIZE)
                .unwrap();
        }

        // Production quantization: one packed tensor set shared across both streams.
        attn.quantize(8, mlx_gen::quant::DEFAULT_GROUP_SIZE)
            .unwrap();
        for (label, v, t, independent) in [
            (
                "qkv",
                &attn.qkv_vid.w,
                &attn.qkv_txt.w,
                &independently_quantized[0].w,
            ),
            (
                "out",
                &attn.out_vid.w,
                &attn.out_txt.w,
                &independently_quantized[1].w,
            ),
        ] {
            let (
                LinearWeight::Quant {
                    wq: a,
                    scales: a_scales,
                    biases: a_biases,
                    ..
                },
                LinearWeight::Quant { wq: b, .. },
                LinearWeight::Quant {
                    wq: expected,
                    scales: expected_scales,
                    biases: expected_biases,
                    ..
                },
            ) = (v, t, independent)
            else {
                panic!("{label}: expected quantized after quantize");
            };
            assert_eq!(
                a.as_slice::<u32>().as_ptr(),
                b.as_slice::<u32>().as_ptr(),
                "{label}: packed _vid/_txt must share one tensor set"
            );
            assert_eq!(a, expected, "{label}: packed weights must be deterministic");
            assert_eq!(
                a_scales, expected_scales,
                "{label}: quantization scales must be deterministic"
            );
            assert_eq!(
                a_biases, expected_biases,
                "{label}: quantization biases must be deterministic"
            );
        }
    }

    #[test]
    fn compiled_seedvr2_modulate_in_and_gated_out_match_eager() {
        let x = Array::from_slice(
            &[1.0f32, -0.5, 0.25, 2.0, -1.0, 0.5, 1.5, -0.25],
            &[1, 2, 4],
        );
        let emb = Array::from_slice(&[0.1f32; 24], &[1, 4, 2, 3]);
        let p_shift = Array::from_slice(&[-0.25f32, 0.75, -0.5, 0.5], &[1, 1, 4]);
        let p_scale = Array::from_slice(&[0.25f32, -0.5, 1.0, 0.125], &[1, 1, 4]);
        let p_gate = Array::from_slice(&[0.5f32, -0.25, 0.75, -0.5], &[1, 1, 4]);

        mlx_gen::nn::set_compile_glue(false);
        let eager_in = modulate_in(&x, &emb, 0, &p_shift, &p_scale).unwrap();
        let eager_out = gated_out(&x, &eager_in, &emb, 0, &p_gate).unwrap();

        let _guard = mlx_gen::nn::CompileGlueGuard::enable();
        let scope = mlx_gen::diagnostics::begin_observed_request(
            "seedvr2-opt16-epilogue-parity",
            "seedvr2",
        )
        .unwrap();
        let compiled_in = modulate_in(&x, &emb, 0, &p_shift, &p_scale).unwrap();
        let compiled_out = gated_out(&x, &compiled_in, &emb, 0, &p_gate).unwrap();
        let report = scope.finish();

        assert!(
            mlx_gen::nn::max_rel_diff(&compiled_in, &eager_in)
                <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(
            mlx_gen::nn::max_rel_diff(&compiled_out, &eager_out)
                <= mlx_gen::nn::COMPILED_GLUE_F32_ULP_TOL
        );
        assert!(report.counters.iter().any(|c| matches!(
            c,
            mlx_gen::diagnostics::DiagnosticCounter::Compile {
                site: mlx_gen::exec_policy::SITE_SCALE_SHIFT,
                ..
            }
        )));
        assert!(report.counters.iter().any(|c| matches!(
            c,
            mlx_gen::diagnostics::DiagnosticCounter::Compile {
                site: mlx_gen::exec_policy::SITE_GATED,
                ..
            }
        )));
    }
}
