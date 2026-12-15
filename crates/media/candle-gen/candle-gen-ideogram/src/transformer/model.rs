//! The full Ideogram 4 DiT: token composition (`[text ; image]`), scalar-`t` AdaLN conditioning, 34
//! blocks, and the affine-less final layer. Port of `Ideogram4Transformer.forward`.
//!
//! Token roles (`indicator`): `LLM_TOKEN_INDICATOR = 3` (text), `OUTPUT_IMAGE_INDICATOR = 2`
//! (image). Text positions carry the projected Qwen3-VL features (`llm_cond_proj`); image positions
//! carry the patchified noise latents (`input_proj`). Both streams live in one sequence, mixed every
//! block by full (segment-masked) attention + interleaved 3D MRoPE.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, DeviceLocation, Result, Tensor, TensorId, D};
use candle_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use candle_gen::gen_core::{AdapterSpec, CancelFlag};

use super::block::Ideogram4Block;
use super::mrope::Ideogram4MRoPE;
use super::rmsnorm;
use crate::config::Ideogram4DitConfig;
use crate::loader::{embedding_detect, linear_detect, Weights};
use crate::quant::{QEmbedding, QLinear};

/// Token role constants (upstream `ideogram4.constants`).
const OUTPUT_IMAGE_INDICATOR: i64 = 2;
const LLM_TOKEN_INDICATOR: i64 = 3;
pub(crate) const REFERENCE_INDICATOR: i64 = 5;

/// NAG rows of one packed Ideogram sequence (SW-7519): `[positive text, references, image,
/// negative text]`. References are context of both prompts; only the image is guided. Negative text
/// goes last, so each branch is one contiguous run of rows.
pub(crate) fn nag_layout(
    positive_text: usize,
    references: usize,
    image: usize,
    negative_text: usize,
) -> candle_gen::gen_core::Result<NagLayout> {
    NagLayout::joint([
        NagSpan::positive(positive_text),
        NagSpan::shared(references),
        NagSpan::target(image),
        NagSpan::negative(negative_text),
    ])
}

/// Rows of the trailing text run of one packed sample: the negative caption of a NAG sequence,
/// `0` for an ordinary `[text, references, image]` one.
fn trailing_text_rows(indicator: &[i64], tokens: usize) -> usize {
    indicator[..tokens]
        .iter()
        .rev()
        .take_while(|&&role| role == LLM_TOKEN_INDICATOR)
        .count()
}

/// `llm_cond_norm` and the final LayerNorm both use eps 1e-6 (upstream).
const COND_NORM_EPS: f64 = 1e-6;
const FINAL_NORM_EPS: f64 = 1e-6;

static NEXT_IDEOGRAM_LOAD_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_IDEOGRAM_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn next_ideogram_load_id() -> u64 {
    NEXT_IDEOGRAM_LOAD_ID.fetch_add(1, Ordering::Relaxed)
}

fn host_slice_fingerprint(values: &[i64]) -> u64 {
    values.iter().fold(0xcbf29ce484222325, |hash, value| {
        value.to_le_bytes().iter().fold(hash, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
        })
    })
}

/// O(1) denoise-loop identity for the immutable host-owned role and segment packing. Construct this
/// only after `Packing` is complete, then pass the same value to preparation and every prepared
/// forward. A new request always receives a new nonce, even when its host arrays have identical data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostConditioningIdentity {
    request_id: u64,
    indicator_len: usize,
    segment_len: usize,
    indicator_fingerprint: u64,
    segment_fingerprint: u64,
}

impl HostConditioningIdentity {
    pub(crate) fn new(indicator: &[i64], segment_ids: &[i64]) -> Self {
        Self {
            request_id: NEXT_IDEOGRAM_REQUEST_ID.fetch_add(1, Ordering::Relaxed),
            indicator_len: indicator.len(),
            segment_len: segment_ids.len(),
            indicator_fingerprint: host_slice_fingerprint(indicator),
            segment_fingerprint: host_slice_fingerprint(segment_ids),
        }
    }

    fn matches_host(&self, indicator: &[i64], segment_ids: &[i64]) -> bool {
        self.indicator_len == indicator.len()
            && self.segment_len == segment_ids.len()
            && self.indicator_fingerprint == host_slice_fingerprint(indicator)
            && self.segment_fingerprint == host_slice_fingerprint(segment_ids)
    }
}

pub struct Ideogram4Transformer {
    input_proj: QLinear,
    llm_cond_norm: Tensor,
    llm_cond_proj: QLinear,
    t_mlp_in: QLinear,
    t_mlp_out: QLinear,
    adaln_proj: QLinear,
    embed_image_indicator: QEmbedding,
    reference: Option<ReferenceProjections>,
    rotary_emb: Ideogram4MRoPE,
    layers: TransformerLayers,
    final_adaln: QLinear,
    final_linear: QLinear,
    /// Sinusoidal frequencies for the `t` embedding (`[1, emb_dim/2]`, f32).
    t_freqs: Tensor,
    dtype: DType,
    load_id: u64,
}

struct ReferenceProjections {
    latent: QLinear,
    indicator: QEmbedding,
}

enum TransformerLayers {
    Resident(Vec<Ideogram4Block>),
    Streamed(StreamedLayers),
}

struct StreamedLayers {
    weights: Arc<Weights>,
    config: Ideogram4DitConfig,
    window_size: usize,
    turbo_adapter: Option<PathBuf>,
    user_adapters: Vec<AdapterSpec>,
    dev: bool,
}

struct MaterializedWindow {
    layers: Vec<(usize, Ideogram4Block)>,
    device: Device,
}

impl Drop for MaterializedWindow {
    fn drop(&mut self) {
        // Transfers and kernels may still reference the current window. Always synchronize before the
        // device tensors are released, including error, cancellation, and panic unwinding.
        let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorSpec {
    shape: Vec<usize>,
    dtype: DType,
    device: DeviceLocation,
}

impl TensorSpec {
    fn new(tensor: &Tensor) -> Self {
        Self {
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
            device: tensor.device().location(),
        }
    }

    fn matches(&self, tensor: &Tensor) -> bool {
        tensor.dims() == self.shape
            && tensor.dtype() == self.dtype
            && tensor.device().location() == self.device
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorIdentity {
    id: TensorId,
    spec: TensorSpec,
}

impl TensorIdentity {
    fn new(tensor: &Tensor) -> Self {
        Self {
            id: tensor.id(),
            spec: TensorSpec::new(tensor),
        }
    }

    fn matches(&self, tensor: &Tensor) -> bool {
        tensor.id() == self.id && self.spec.matches(tensor)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparedConditioningRequest {
    model_load_id: u64,
    host: HostConditioningIdentity,
    input: TensorSpec,
    llm_features: TensorIdentity,
    position_ids: TensorIdentity,
}

impl PreparedConditioningRequest {
    fn new(
        model_load_id: u64,
        host: HostConditioningIdentity,
        input: &Tensor,
        llm_features: &Tensor,
        position_ids: &Tensor,
    ) -> Result<Self> {
        let (b, l, _) = input.dims3()?;
        let (llm_b, llm_l, _) = llm_features.dims3()?;
        let (position_b, position_l, axes) = position_ids.dims3()?;
        if llm_b != b || llm_l > l || (position_b, position_l, axes) != (b, l, 3) {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ideogram: conditioning geometry does not match input [batch={b}, tokens={l}]"
            )));
        }
        let device = input.device().location();
        if llm_features.device().location() != device || position_ids.device().location() != device
        {
            return Err(candle_gen::candle_core::Error::Msg(
                "ideogram: conditioning tensors and input must share a device".into(),
            ));
        }
        Ok(Self {
            model_load_id,
            host,
            input: TensorSpec::new(input),
            llm_features: TensorIdentity::new(llm_features),
            position_ids: TensorIdentity::new(position_ids),
        })
    }

    fn validate(
        &self,
        model_load_id: u64,
        host: HostConditioningIdentity,
        input: &Tensor,
        llm_features: &Tensor,
        position_ids: &Tensor,
    ) -> Result<()> {
        if model_load_id != self.model_load_id
            || host != self.host
            || !self.input.matches(input)
            || !self.llm_features.matches(llm_features)
            || !self.position_ids.matches(position_ids)
        {
            return Err(candle_gen::candle_core::Error::Msg(
                "ideogram: prepared conditioning request identity does not match model, geometry, position grid, dtype, or device".into(),
            ));
        }
        Ok(())
    }
}

/// The step-invariant conditioning tensors prepared once per render (sc-11280). `seg_mask = None` when
/// every token shares a segment id — the additive mask is provably all-zeros, so the per-block add is
/// skipped entirely (softmax over `scores + 0` == softmax over `scores`, so the step is byte-identical).
pub(crate) struct PreparedConditioning {
    request: PreparedConditioningRequest,
    img_mask: Tensor,
    cos: Tensor,
    sin: Tensor,
    seg_mask: Option<Tensor>,
    llm: Tensor,
    indicator_emb: Tensor,
    ref_features: Option<Tensor>,
    ref_indicator_emb: Option<Tensor>,
}

impl Ideogram4Transformer {
    /// Load a DiT from a component dir of `.safetensors` (top-level keys: `input_proj.*`,
    /// `layers.{i}.*`, `final_layer.*`, …). `w`'s dtype is the DiT compute dtype (bf16).
    pub fn load(w: &Weights, cfg: &Ideogram4DitConfig) -> Result<Self> {
        Self::load_resident(w, cfg, false)
    }

    pub(crate) fn load_resident(w: &Weights, cfg: &Ideogram4DitConfig, dev: bool) -> Result<Self> {
        let head_dim = cfg.emb_dim / cfg.num_heads;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(Ideogram4Block::load(
                w,
                &format!("layers.{i}"),
                cfg.num_heads,
                head_dim,
                cfg.norm_eps,
            )?);
        }
        Self::load_top(w, cfg, TransformerLayers::Resident(layers), dev)
    }

    /// Build the exact deferred-materialization form: top-level projections remain resident for the
    /// denoise phase, while the 34 trunk blocks stay mmap-backed and are materialized in request-sized
    /// windows. Adapter factors are reattached to every materialized subset in their original order.
    pub(crate) fn load_streamed(
        weights: Weights,
        cfg: &Ideogram4DitConfig,
        window_size: usize,
        turbo_adapter: Option<&Path>,
        user_adapters: &[AdapterSpec],
    ) -> Result<Self> {
        Self::load_streamed_variant(
            weights,
            cfg,
            window_size,
            turbo_adapter,
            user_adapters,
            false,
        )
    }

    pub(crate) fn load_streamed_variant(
        weights: Weights,
        cfg: &Ideogram4DitConfig,
        window_size: usize,
        turbo_adapter: Option<&Path>,
        user_adapters: &[AdapterSpec],
        dev: bool,
    ) -> Result<Self> {
        if window_size == 0 || window_size > cfg.num_layers {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ideogram: invalid transformer window {window_size} for {} layers",
                cfg.num_layers
            )));
        }
        let weights = Arc::new(weights);
        let mut transformer = Self::load_top(
            &weights,
            cfg,
            TransformerLayers::Streamed(StreamedLayers {
                weights: Arc::clone(&weights),
                config: *cfg,
                window_size,
                turbo_adapter: turbo_adapter.map(Path::to_path_buf),
                user_adapters: user_adapters.to_vec(),
                dev,
            }),
            dev,
        )?;
        transformer.install_top_adapters()?;
        Ok(transformer)
    }

    fn load_top(
        w: &Weights,
        cfg: &Ideogram4DitConfig,
        layers: TransformerLayers,
        dev: bool,
    ) -> Result<Self> {
        let head_dim = cfg.emb_dim / cfg.num_heads;
        let half = cfg.emb_dim / 2;
        let lf = (1e4f32).ln() / (half as f32 - 1.0);
        let t_freqs = Tensor::from_vec(
            (0..half)
                .map(|d| (-lf * d as f32).exp())
                .collect::<Vec<_>>(),
            (1, half),
            w.device(),
        )?;
        let reference = if dev {
            Some(ReferenceProjections {
                latent: linear_detect(w, "ref_latent_proj", true)?,
                indicator: embedding_detect(w, "reference_latent_indicator")?,
            })
        } else {
            None
        };
        let make_rope = if dev {
            Ideogram4MRoPE::for_dev
        } else {
            Ideogram4MRoPE::new
        };
        Ok(Self {
            input_proj: linear_detect(w, "input_proj", true)?,
            llm_cond_norm: w.get("llm_cond_norm.weight")?,
            llm_cond_proj: linear_detect(w, "llm_cond_proj", true)?,
            t_mlp_in: linear_detect(w, "t_embedding.mlp_in", true)?,
            t_mlp_out: linear_detect(w, "t_embedding.mlp_out", true)?,
            adaln_proj: linear_detect(w, "adaln_proj", true)?,
            embed_image_indicator: embedding_detect(w, "embed_image_indicator")?,
            reference,
            rotary_emb: make_rope(head_dim, cfg.rope_theta, cfg.mrope_section, w.device())?,
            layers,
            final_adaln: linear_detect(w, "final_layer.adaln_modulation", true)?,
            final_linear: linear_detect(w, "final_layer.linear", true)?,
            t_freqs,
            dtype: w.dtype(),
            load_id: next_ideogram_load_id(),
        })
    }

    fn visit_top_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        f("input_proj", &mut self.input_proj)?;
        if let Some(reference) = &mut self.reference {
            f("ref_latent_proj", &mut reference.latent)?;
        }
        f("llm_cond_proj", &mut self.llm_cond_proj)?;
        f("t_embedding.mlp_in", &mut self.t_mlp_in)?;
        f("t_embedding.mlp_out", &mut self.t_mlp_out)?;
        f("adaln_proj", &mut self.adaln_proj)?;
        f("final_layer.adaln_modulation", &mut self.final_adaln)?;
        f("final_layer.linear", &mut self.final_linear)
    }

    fn install_top_adapters(&mut self) -> Result<()> {
        let TransformerLayers::Streamed(streamed) = &self.layers else {
            return Ok(());
        };
        if streamed.dev {
            let specs = streamed.user_adapters.clone();
            return crate::adapters_dev::install(
                &specs,
                &self.device(),
                |path| adapter_layer_index(path).is_none(),
                |visitor| self.visit_top_adaptable_mut(visitor),
            )
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()));
        }
        let turbo = streamed
            .turbo_adapter
            .as_ref()
            .filter(|path| adapter_targets(path, None).unwrap_or(true))
            .cloned();
        let adapters = streamed
            .user_adapters
            .iter()
            .filter(|adapter| adapter_targets(&adapter.path, None).unwrap_or(true))
            .cloned()
            .collect::<Vec<_>>();
        let device = self.device();
        if let Some(path) = turbo {
            crate::adapters::install_turbo_lora_additive_for_visitor(
                &device,
                &path,
                crate::config::TURBO_LORA_SCALE,
                |visitor| self.visit_top_adaptable_mut(visitor),
            )?;
        }
        if !adapters.is_empty() {
            candle_gen::quant::install_dotted_adapters(
                "ideogram streamed top-level",
                &adapters,
                &device,
                |visitor| self.visit_top_adaptable_mut(visitor),
            )
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        }
        Ok(())
    }

    /// The DiT's compute device (every weight loaded onto it) — the device a resolved additive residual
    /// factor is moved to before it is pushed onto a projection (sc-11104).
    pub fn device(&self) -> candle_gen::candle_core::Device {
        self.t_freqs.device().clone()
    }

    /// Walk **every** adaptable projection in the DiT with its canonical diffusers-style dotted path
    /// (sc-11104): the top-level `input_proj` / `llm_cond_proj` / `t_embedding.mlp_{in,out}` /
    /// `adaln_proj`, each block's `layers.{i}.*`, and the final layer's `final_layer.{adaln_modulation,
    /// linear}`. These are the keys a prefix-stripped TurboTime-LoRA module resolves against, so the
    /// additive installer ([`crate::adapters::install_turbo_lora_additive`]) can push a residual onto any
    /// matched projection while leaving the base packed. Ordered by walk, top-level first.
    pub fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        f("input_proj", &mut self.input_proj)?;
        if let Some(reference) = &mut self.reference {
            f("ref_latent_proj", &mut reference.latent)?;
        }
        f("llm_cond_proj", &mut self.llm_cond_proj)?;
        f("t_embedding.mlp_in", &mut self.t_mlp_in)?;
        f("t_embedding.mlp_out", &mut self.t_mlp_out)?;
        f("adaln_proj", &mut self.adaln_proj)?;
        if let TransformerLayers::Resident(layers) = &mut self.layers {
            for (i, layer) in layers.iter_mut().enumerate() {
                layer.visit_adaptable_mut(&format!("layers.{i}"), f)?;
            }
        }
        f("final_layer.adaln_modulation", &mut self.final_adaln)?;
        f("final_layer.linear", &mut self.final_linear)?;
        Ok(())
    }

    /// Sinusoidal scalar-`t` embedding → MLP. `t`: `[B]` in `[0,1]` → `[B, emb_dim]`.
    fn t_embedding(&self, t: &Tensor) -> Result<Tensor> {
        let scaled = (t.to_dtype(DType::F32)? * 1e4)?; // [B]
        let emb = scaled.unsqueeze(1)?.broadcast_mul(&self.t_freqs)?; // [B, half]
        let emb = Tensor::cat(&[emb.sin()?, emb.cos()?], D::Minus1)?.to_dtype(self.dtype)?;
        let h = self.t_mlp_in.forward(&emb)?.silu()?;
        self.t_mlp_out.forward(&h)
    }

    /// Velocity prediction `[B, L, in_channels]` (f32). Inputs follow the upstream packing:
    /// `llm_features [B,L,llm_dim]`, `x [B,L,in_ch]`, `t [B]`, `position_ids [B,L,3]`,
    /// `segment_ids [B,L]`, `indicator [B,L]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        llm_features: &Tensor,
        x: &Tensor,
        t: &Tensor,
        position_ids: &Tensor,
        segment_ids: &Tensor,
        indicator: &Tensor,
        attention_budget: usize,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let prepared = self.prepare(llm_features, x, indicator, segment_ids, position_ids)?;
        let host = prepared.request.host;
        self.forward_prepared(
            x,
            t,
            llm_features,
            position_ids,
            host,
            &prepared,
            attention_budget,
            cancel,
        )
    }

    /// Materialize request-scoped geometry conditioning. The caller owns the handle, rather than the
    /// model retaining a mutable cache, so repeated forwards never need a device-to-host key readback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_from_host(
        &self,
        llm_features: &Tensor,
        input: &Tensor,
        indicator: &[i64],
        segment_ids: &[i64],
        position_ids: &Tensor,
        host: HostConditioningIdentity,
    ) -> Result<PreparedConditioning> {
        self.prepare_conditioning(
            input,
            llm_features,
            None,
            indicator,
            segment_ids,
            position_ids,
            host,
        )
    }

    /// 4.6 conditioning holds only real prompt and reference latents until projection. It never
    /// materializes the wide Qwen features or 512-channel reference tensor for output positions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_conditioning(
        &self,
        input: &Tensor,
        llm_features: &Tensor,
        reference_latents: Option<&Tensor>,
        indicator: &[i64],
        segment_ids: &[i64],
        position_ids: &Tensor,
        host: HostConditioningIdentity,
    ) -> Result<PreparedConditioning> {
        let (b, l, _) = input.dims3()?;
        if indicator.len() != b * l || segment_ids.len() != b * l {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ideogram: host conditioning lengths ({}, {}) must equal batch*tokens {}",
                indicator.len(),
                segment_ids.len(),
                b * l
            )));
        }
        if !host.matches_host(indicator, segment_ids) {
            return Err(candle_gen::candle_core::Error::Msg(
                "ideogram: host conditioning identity does not match role or segment packing"
                    .into(),
            ));
        }
        let request = PreparedConditioningRequest::new(
            self.load_id,
            host,
            input,
            llm_features,
            position_ids,
        )?;
        let (llm_mask, img_mask, img_idx) =
            role_tensors(indicator, b, l, self.dtype, position_ids.device())?;
        let (cos, sin) = self.rotary_emb.forward(position_ids)?;
        let seg_mask = segment_mask(segment_ids, b, l, position_ids.device())?;
        let indicator_emb = self.embed_image_indicator.forward(&img_idx)?;
        let (llm, ref_features, ref_indicator_emb) = match &self.reference {
            Some(reference) => {
                // Sequence order is text, then each reference in user order, then the output.
                // Project each contiguous conditioning region once, adding zeros after projection
                // (so bias only contributes to tokens of its own role).
                // A NAG sequence carries the negative caption last: `llm_features` is then
                // `[positive; negative]` and the negative rows are the trailing text run.
                let (_, text_tokens, _) = llm_features.dims3()?;
                let negative_tokens = trailing_text_rows(indicator, l);
                let llm = rmsnorm(
                    &llm_features.to_dtype(self.dtype)?,
                    &self.llm_cond_norm,
                    COND_NORM_EPS,
                )?;
                let llm = zero_pad_tokens(
                    reference_latents,
                    reference,
                    &llm,
                    &self.llm_cond_proj,
                    text_tokens,
                    negative_tokens,
                    l,
                )?;
                let ref_indices = indicator
                    .iter()
                    .map(|&role| u32::from(role == REFERENCE_INDICATOR))
                    .collect::<Vec<_>>();
                let ref_indices = Tensor::from_vec(ref_indices, (b, l), position_ids.device())?;
                let ref_indicator = reference.indicator.forward(&ref_indices)?;
                (llm.0, llm.1, Some(ref_indicator))
            }
            None => {
                let llm = llm_features
                    .to_dtype(self.dtype)?
                    .broadcast_mul(&llm_mask)?;
                let llm = rmsnorm(&llm, &self.llm_cond_norm, COND_NORM_EPS)?;
                let llm = self.llm_cond_proj.forward(&llm)?.broadcast_mul(&llm_mask)?;
                (llm, None, None)
            }
        };
        Ok(PreparedConditioning {
            request,
            img_mask,
            cos,
            sin,
            seg_mask,
            llm,
            indicator_emb,
            ref_features,
            ref_indicator_emb,
        })
    }

    /// Compatibility preparation entry for one-off callers. Render loops must use
    /// [`prepare_from_host`](Self::prepare_from_host) while the packing is still host-owned.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &self,
        llm_features: &Tensor,
        input: &Tensor,
        indicator: &Tensor,
        segment_ids: &Tensor,
        position_ids: &Tensor,
    ) -> Result<PreparedConditioning> {
        let ind = indicator
            .to_dtype(DType::I64)?
            .flatten_all()?
            .to_vec1::<i64>()?;
        let seg = segment_ids
            .to_dtype(DType::I64)?
            .flatten_all()?
            .to_vec1::<i64>()?;
        let host = HostConditioningIdentity::new(&ind, &seg);
        self.prepare_from_host(llm_features, input, &ind, &seg, position_ids, host)
    }

    /// Run one denoise forward against request-scoped prepared conditioning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared(
        &self,
        x: &Tensor,
        t: &Tensor,
        llm_features: &Tensor,
        position_ids: &Tensor,
        host: HostConditioningIdentity,
        prepared: &PreparedConditioning,
        attention_budget: usize,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_prepared_guided(
            x,
            t,
            llm_features,
            position_ids,
            host,
            prepared,
            attention_budget,
            cancel,
            None,
        )
    }

    /// [`forward_prepared`](Self::forward_prepared) over packed prompt branches (SW-7519). With
    /// `nag`, the sequence is `[positive text, references, image, negative text]` as
    /// [`nag_layout`] declares, and every block attends through the shared NAG op.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared_guided(
        &self,
        x: &Tensor,
        t: &Tensor,
        llm_features: &Tensor,
        position_ids: &Tensor,
        host: HostConditioningIdentity,
        prepared: &PreparedConditioning,
        attention_budget: usize,
        cancel: &CancelFlag,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Tensor> {
        prepared
            .request
            .validate(self.load_id, host, x, llm_features, position_ids)?;
        crate::observe_component_precision("dit", self.t_freqs.device(), self.dtype);
        let cos = &prepared.cos;
        let sin = &prepared.sin;
        let seg_mask = &prepared.seg_mask;

        let (mut h, adaln_input) = self.input_hidden(x, t, prepared)?;

        match &self.layers {
            TransformerLayers::Resident(layers) => {
                if let Some((first_layer, rest_layers)) = layers.split_first() {
                    h = candle_gen::step_cache::run_single_stream(
                        layers.len(),
                        h,
                        |cur_h| {
                            if cancel.is_cancelled() {
                                return Err(candle_gen::candle_core::Error::Msg(
                                    "ideogram: generation canceled".into(),
                                ));
                            }
                            first_layer.forward_guided(
                                &cur_h,
                                cos,
                                sin,
                                seg_mask.as_ref(),
                                &adaln_input,
                                attention_budget,
                                nag,
                            )
                        },
                        |mut cur_h| {
                            for layer in rest_layers {
                                if cancel.is_cancelled() {
                                    return Err(candle_gen::candle_core::Error::Msg(
                                        "ideogram: generation canceled".into(),
                                    ));
                                }
                                cur_h = layer.forward_guided(
                                    &cur_h,
                                    cos,
                                    sin,
                                    seg_mask.as_ref(),
                                    &adaln_input,
                                    attention_budget,
                                    nag,
                                )?;
                            }
                            Ok(cur_h)
                        },
                        |e| e,
                    )?;
                }
            }
            TransformerLayers::Streamed(streamed) => {
                let run_streamed_range =
                    |mut cur_h: Tensor, start: usize, end: usize| -> Result<Tensor> {
                        for first in (start..end).step_by(streamed.window_size) {
                            if cancel.is_cancelled() {
                                return Err(candle_gen::candle_core::Error::Msg(
                                    "ideogram: generation canceled".into(),
                                ));
                            }
                            let count = streamed.window_size.min(end - first);
                            let mut window = MaterializedWindow {
                                layers: Vec::with_capacity(count),
                                device: streamed.weights.device().clone(),
                            };
                            for index in first..first + count {
                                window.layers.push((
                                    index,
                                    Ideogram4Block::load(
                                        &streamed.weights,
                                        &format!("layers.{index}"),
                                        streamed.config.num_heads,
                                        streamed.config.head_dim,
                                        streamed.config.norm_eps,
                                    )?,
                                ));
                            }
                            install_window_adapters(streamed, &mut window)?;
                            for (_, layer) in &window.layers {
                                cur_h = layer.forward_guided(
                                    &cur_h,
                                    cos,
                                    sin,
                                    seg_mask.as_ref(),
                                    &adaln_input,
                                    attention_budget,
                                    nag,
                                )?;
                            }
                            // The drop guard synchronizes before releasing this window.
                            drop(window);
                        }
                        Ok(cur_h)
                    };
                if streamed.config.num_layers > 0 {
                    if candle_gen::step_cache::is_skipping_enabled() {
                        h = candle_gen::step_cache::run_single_stream(
                            streamed.config.num_layers,
                            h,
                            |cur_h| run_streamed_range(cur_h, 0, 1),
                            |cur_h| run_streamed_range(cur_h, 1, streamed.config.num_layers),
                            |e| e,
                        )?;
                    } else {
                        if candle_gen::step_cache::is_active() {
                            candle_gen::step_cache::record_uncached_eval();
                        }
                        h = run_streamed_range(h, 0, streamed.config.num_layers)?;
                    }
                }
            }
        }

        self.project_output(&h, &adaln_input)
    }

    fn input_hidden(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedConditioning,
    ) -> Result<(Tensor, Tensor)> {
        let img_mask = &prepared.img_mask;
        let x = x.to_dtype(self.dtype)?.broadcast_mul(img_mask)?;
        let x = self.input_proj.forward(&x)?.broadcast_mul(img_mask)?;

        // The reference implementation casts time to the model dtype before constructing its
        // sinusoid. Preserve the pre-existing 4.0 float32 time path.
        let t_cast;
        let t = if self.reference.is_some() {
            t_cast = t.to_dtype(self.dtype)?;
            &t_cast
        } else {
            t
        };
        let t_cond = self.t_embedding(t)?.unsqueeze(1)?; // [B,1,emb]
        let adaln_input = self.adaln_proj.forward(&t_cond)?.silu()?; // [B,1,adaln]

        let mut h = (&x + &prepared.llm)?;
        if let Some(ref_features) = &prepared.ref_features {
            h = (h + ref_features)?;
        }
        h = (h + &prepared.indicator_emb)?;
        if let Some(ref_indicator) = &prepared.ref_indicator_emb {
            h = (h + ref_indicator)?;
        }

        Ok((h, adaln_input))
    }

    fn project_output(&self, h: &Tensor, adaln_input: &Tensor) -> Result<Tensor> {
        // Final layer: scale = 1 + adaln(silu(c)); linear(layernorm_no_affine(h) · scale).
        let raw_scale = self.final_adaln.forward(&adaln_input.silu()?)?;
        let out = self
            .final_linear
            .forward(&final_norm_scale(h, &raw_scale)?)?;
        out.to_dtype(DType::F32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn training_loss_and_grads(
        &self,
        x: &Tensor,
        t: &Tensor,
        text: &Tensor,
        references: Option<&Tensor>,
        indicator: &[i64],
        segment_ids: &[i64],
        position_ids: &Tensor,
        target: &Tensor,
        vars: &[candle_gen::candle_core::Var],
        checkpointed: bool,
        cancel: &CancelFlag,
    ) -> candle_gen::Result<(f32, candle_gen::candle_core::backprop::GradStore)> {
        use candle_gen::train::gradient_checkpoint::{checkpointed_backward, Segment};
        let TransformerLayers::Resident(layers) = &self.layers else {
            return Err(candle_gen::CandleError::Unsupported(
                "training requires a resident Dev DiT".into(),
            ));
        };
        candle_gen::ensure_training_sdpa_hook();
        let _op_mode = candle_gen::OpModeGuard::enter(candle_gen::OpMode::Composable);
        let host = HostConditioningIdentity::new(indicator, segment_ids);
        let prefix = text.dim(1)? + references.map(|r| r.dims()[1]).unwrap_or_default();
        let rows = gen_core_train::ideogram_4_6::generated_rows(x.dim(1)?, prefix, target.dim(1)?)?;
        let rotary = self.rotary_emb.forward(position_ids)?;
        let mask = segment_mask(segment_ids, x.dim(0)?, x.dim(1)?, x.device())?;
        let budget = candle_gen::ATTN_SCORES_BUDGET;
        let check = || -> Result<()> {
            cancel.check_or(|| {
                candle_gen::candle_core::Error::Msg("Ideogram training canceled".into())
            })
        };
        let input = |x: &Tensor, time: &Tensor| {
            check()?;
            let prepared = self.prepare_conditioning(
                x,
                text,
                references,
                indicator,
                segment_ids,
                position_ids,
                host,
            )?;
            self.input_hidden(x, time, &prepared)
        };
        let block = |layer: &Ideogram4Block, x: &Tensor, modulation: &Tensor| {
            check()?;
            layer.forward(x, &rotary.0, &rotary.1, mask.as_ref(), modulation, budget)
        };
        let loss = |h: &Tensor, modulation: &Tensor| -> Result<Tensor> {
            check()?;
            let generated = h.narrow(1, rows.start, rows.len())?;
            let prediction = self.project_output(&generated, modulation)?;
            candle_gen::train::flow_match::velocity_loss(&prediction, target, false)
        };

        // The first segment recomputes trainable conditioning and time projections. Carry time
        // modulation through each block's boundary so its full upstream gradient is retained.
        if checkpointed {
            let mut segments: Vec<Segment<'_>> = Vec::with_capacity(layers.len() + 2);
            segments.push(Box::new(|state| {
                let (h, modulation) = input(&state[0], &state[1])?;
                Ok(vec![h, modulation])
            }));
            for layer in layers {
                segments.push(Box::new(|state| {
                    Ok(vec![block(layer, &state[0], &state[1])?, state[1].clone()])
                }));
            }
            segments.push(Box::new(|state| Ok(vec![loss(&state[0], &state[1])?])));
            return checkpointed_backward(&segments, &[x.clone(), t.clone()], vars);
        }
        let (mut h, modulation) = input(x, t)?;
        for layer in layers {
            h = block(layer, &h, &modulation)?;
        }
        let loss = loss(&h, &modulation)?;
        Ok((loss.to_scalar::<f32>()?, loss.backward()?))
    }
}

fn adapter_layer_index(name: &str) -> Option<usize> {
    for marker in ["layers.", "layers_"] {
        if let Some(rest) = name.split(marker).nth(1) {
            let digits = rest
                .chars()
                .take_while(|character| character.is_ascii_digit())
                .collect::<String>();
            if !digits.is_empty() {
                return digits.parse().ok();
            }
        }
    }
    None
}

fn adapter_targets(path: &Path, window: Option<(usize, usize)>) -> Result<bool> {
    let headers = candle_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(path)
        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
    Ok(headers
        .iter()
        .any(|header| match (window, adapter_layer_index(&header.name)) {
            (None, None) => true,
            (Some((first, count)), Some(index)) => (first..first + count).contains(&index),
            _ => false,
        }))
}

fn install_window_adapters(
    streamed: &StreamedLayers,
    window: &mut MaterializedWindow,
) -> Result<()> {
    let Some(first) = window.layers.first().map(|(first, _)| *first) else {
        return Ok(());
    };
    let count = window.layers.len();
    let device = window.device.clone();
    if streamed.dev {
        return crate::adapters_dev::install(
            &streamed.user_adapters,
            &device,
            |path| {
                adapter_layer_index(path)
                    .is_some_and(|index| (first..first + count).contains(&index))
            },
            |visitor| {
                for (index, layer) in &mut window.layers {
                    layer.visit_adaptable_mut(&format!("layers.{index}"), visitor)?;
                }
                Ok(())
            },
        )
        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()));
    }
    if let Some(path) = streamed
        .turbo_adapter
        .as_ref()
        .filter(|path| adapter_targets(path, Some((first, count))).unwrap_or(true))
    {
        crate::adapters::install_turbo_lora_additive_for_visitor(
            &device,
            path,
            crate::config::TURBO_LORA_SCALE,
            |visitor| {
                for (index, layer) in &mut window.layers {
                    layer.visit_adaptable_mut(&format!("layers.{index}"), visitor)?;
                }
                Ok(())
            },
        )?;
    }
    let adapters = streamed
        .user_adapters
        .iter()
        .filter(|adapter| adapter_targets(&adapter.path, Some((first, count))).unwrap_or(true))
        .cloned()
        .collect::<Vec<_>>();
    if !adapters.is_empty() {
        candle_gen::quant::install_dotted_adapters(
            "ideogram streamed transformer window",
            &adapters,
            &device,
            |visitor| {
                for (index, layer) in &mut window.layers {
                    layer.visit_adaptable_mut(&format!("layers.{index}"), visitor)?;
                }
                Ok(())
            },
        )
        .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
    }
    Ok(())
}

/// Match upstream projection masking without allocating an output-sized raw conditioning tensor.
///
/// `llm` holds every text row: the leading caption, then `negative_tokens` rows of a NAG negative
/// caption (SW-7519) that belong at the end of the sequence. References follow the leading caption.
fn zero_pad_tokens(
    reference_latents: Option<&Tensor>,
    reference: &ReferenceProjections,
    llm: &Tensor,
    llm_projection: &QLinear,
    text_tokens: usize,
    negative_tokens: usize,
    seq_len: usize,
) -> Result<(Tensor, Option<Tensor>)> {
    if negative_tokens > text_tokens || text_tokens > seq_len {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "ideogram: {text_tokens} text rows ({negative_tokens} negative) do not fit the \
             {seq_len}-row conditioning sequence"
        )));
    }
    let llm = llm_projection.forward(llm)?;
    let (batch, _, width) = llm.dims3()?;
    let dtype = llm.dtype();
    let device = llm.device();
    let leading = text_tokens - negative_tokens;
    let tail = Tensor::zeros((batch, seq_len - leading, width), dtype, device)?;
    let projected_references = match reference_latents {
        Some(tokens) => {
            let (_, length, _) = tokens.dims3()?;
            if length > seq_len - text_tokens {
                return Err(candle_gen::candle_core::Error::Msg(
                    "ideogram: reference tokens exceed the conditioning sequence".into(),
                ));
            }
            let head = Tensor::zeros((batch, leading, width), dtype, device)?;
            let refs = reference.latent.forward(&tokens.to_dtype(dtype)?)?;
            let tail = tail.narrow(1, 0, seq_len - leading - length)?;
            Some(Tensor::cat(&[&head, &refs, &tail], 1)?)
        }
        None => None,
    };
    let llm = if negative_tokens == 0 {
        Tensor::cat(&[&llm, &tail], 1)?
    } else {
        let gap = tail.narrow(1, 0, seq_len - text_tokens)?;
        Tensor::cat(
            &[
                &llm.narrow(1, 0, leading)?,
                &gap,
                &llm.narrow(1, leading, negative_tokens)?,
            ],
            1,
        )?
    };
    Ok((llm, projected_references))
}

/// No-affine LayerNorm over the last dim (computed in f32 for stability, cast back to `x`'s dtype):
/// the final layer's former norm, kept as the oracle of [`final_norm_scale`] (SW-6129).
#[cfg(test)]
fn layer_norm_no_affine(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dt = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed.to_dtype(dt)
}

/// From `indicator` (host `[B·L]`, row-major): `(llm_mask [B,L,1], img_mask [B,L,1]` at `dtype`,
/// `img_idx [B,L]` u32). `img_idx` = 1 at image tokens, 0 elsewhere (the `embed_image_indicator`
/// lookup index). Takes the already-host-read `indicator` slice so the device→host round-trip happens
/// once per render, not once per step (sc-8992).
fn role_tensors(
    ind: &[i64],
    b: usize,
    l: usize,
    dtype: DType,
    dev: &candle_gen::candle_core::Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let n = b * l;
    let mut llm = vec![0f32; n];
    let mut img = vec![0f32; n];
    let mut idx = vec![0u32; n];
    for (p, &v) in ind.iter().enumerate().take(n) {
        if v == LLM_TOKEN_INDICATOR {
            llm[p] = 1.0;
        }
        if v == OUTPUT_IMAGE_INDICATOR {
            img[p] = 1.0;
            idx[p] = 1;
        }
    }
    Ok((
        Tensor::from_vec(llm, (b, l, 1), dev)?.to_dtype(dtype)?,
        Tensor::from_vec(img, (b, l, 1), dev)?.to_dtype(dtype)?,
        Tensor::from_vec(idx, (b, l), dev)?,
    ))
}

/// Additive attention mask `[B, 1, L, L]` (f32): `0` where two tokens share a `segment_id`, `-inf`
/// otherwise (full bidirectional attention within a packed sample — not causal). Takes the
/// already-host-read `seg` slice (sc-8992).
///
/// Returns `None` when **every** token shares one segment id — the mask would be all-zeros, so the
/// caller skips the per-block additive step entirely (`softmax(scores + 0) == softmax(scores)`, so the
/// step is byte-identical). This pipeline always packs a single uniform segment, so `None` is the hot
/// path and the ~`B·L²`-element allocation + per-block broadcast-add are avoided.
fn segment_mask(
    seg: &[i64],
    b: usize,
    l: usize,
    dev: &candle_gen::candle_core::Device,
) -> Result<Option<Tensor>> {
    let uniform = seg.iter().all(|&s| Some(s) == seg.first().copied());
    if uniform {
        return Ok(None);
    }
    let mut data = vec![0f32; b * l * l];
    for bi in 0..b {
        for i in 0..l {
            for j in 0..l {
                if seg[bi * l + i] != seg[bi * l + j] {
                    data[(bi * l + i) * l + j] = f32::NEG_INFINITY;
                }
            }
        }
    }
    Ok(Some(Tensor::from_vec(data, (b, 1, l, l), dev)?))
}

/// The final layer's `layer_norm_no_affine(h) · (1 + raw_scale)` (f32 affine-free LayerNorm cast
/// back, then the scale-only modulation) as the shared fused scale-only AdaLN over that composable
/// chain (SW-6129, `AdaLnChain::layer`): one launch on CUDA, bit-identical to the chain it ran,
/// which it runs everywhere else. A `[B, D]` scale is the right-aligned `[1, B, D]` broadcast.
pub(crate) fn final_norm_scale(h: &Tensor, raw_scale: &Tensor) -> Result<Tensor> {
    let mut scale = raw_scale.clone();
    while scale.rank() < 3 {
        scale = scale.unsqueeze(0)?;
    }
    candle_gen::modulate::adaln_chain_scale_only(
        h,
        &candle_gen::modulate::AdaLnChain::layer(FINAL_NORM_EPS),
        &scale,
    )
}

#[cfg(test)]
mod final_norm_adaln_tests {
    use super::*;
    use crate::transformer::block::adaln_route_tests::{bits, operands};

    /// `final_norm_scale` equals the former `layer_norm_no_affine(h) · (raw + 1)`, for a
    /// `[B, 1, D]` and a `[1, D]` scale.
    #[test]
    fn fused_final_layer_matches_the_former_chain() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, m, _) = operands(dtype, &Device::Cpu);
            let raw = m.chunk(4, D::Minus1).unwrap()[1].clone();
            for scale in [
                raw.clone(),
                raw.narrow(0, 0, 1).unwrap().squeeze(1).unwrap(),
            ] {
                let got = final_norm_scale(&x, &scale).unwrap();
                let want = layer_norm_no_affine(&x, FINAL_NORM_EPS)
                    .unwrap()
                    .broadcast_mul(&(&scale + 1.0).unwrap())
                    .unwrap();
                assert_eq!(bits(&got), bits(&want), "{dtype:?} {:?}", scale.dims());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    /// A uniform segment (every token shares one id) yields `None` — the caller skips the per-block
    /// additive mask, which is the always-taken path in this pipeline (sc-8992).
    #[test]
    fn segment_mask_uniform_is_none() {
        let dev = Device::Cpu;
        assert!(segment_mask(&[7, 7, 7, 7], 1, 4, &dev).unwrap().is_none());
        // A single-token sequence is trivially uniform.
        assert!(segment_mask(&[3], 1, 1, &dev).unwrap().is_none());
    }

    /// A non-uniform segment builds the additive `[B,1,L,L]` mask: `0` within a segment, `-inf` across.
    #[test]
    fn segment_mask_non_uniform_places_neg_inf_across_segments() {
        let dev = Device::Cpu;
        // Tokens 0,1 in segment 0; tokens 2,3 in segment 1.
        let m = segment_mask(&[0, 0, 1, 1], 1, 4, &dev).unwrap().unwrap();
        assert_eq!(m.dims(), &[1, 1, 4, 4]);
        let v = m.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let at = |i: usize, j: usize| v[i * 4 + j];
        // Same-segment pairs are 0; cross-segment pairs are -inf.
        assert_eq!(at(0, 1), 0.0);
        assert_eq!(at(2, 3), 0.0);
        assert!(at(0, 2).is_infinite() && at(0, 2) < 0.0);
        assert!(at(3, 1).is_infinite() && at(3, 1) < 0.0);
    }

    #[test]
    fn prepared_conditioning_request_reuses_once_and_rejects_stale_identity() -> Result<()> {
        let device = Device::Cpu;
        let input = Tensor::zeros((1, 4, 8), DType::F32, &device)?;
        let llm = Tensor::zeros((1, 4, 12), DType::F32, &device)?;
        let positions = Tensor::zeros((1, 4, 3), DType::I64, &device)?;
        let host = HostConditioningIdentity::new(&[3, 3, 2, 2], &[0, 0, 0, 0]);
        let prepared = PreparedConditioningRequest::new(23, host, &input, &llm, &positions)?;

        // The latent value changes each step, but the prepared request remains valid.
        for _ in 0..2 {
            let next = Tensor::ones((1, 4, 8), DType::F32, &device)?;
            prepared.validate(23, host, &next, &llm, &positions)?;
        }

        // Tensor identity catches a changed same-shape position grid; rebuilding accepts it.
        let changed_positions = Tensor::ones((1, 4, 3), DType::I64, &device)?;
        assert!(prepared
            .validate(23, host, &input, &llm, &changed_positions)
            .is_err());
        let rebuilt = PreparedConditioningRequest::new(23, host, &input, &llm, &changed_positions)?;
        rebuilt.validate(23, host, &input, &llm, &changed_positions)?;

        let changed_llm = Tensor::ones((1, 4, 12), DType::F32, &device)?;
        assert!(prepared
            .validate(23, host, &input, &changed_llm, &positions)
            .is_err());
        let wrong_geometry = Tensor::zeros((1, 5, 8), DType::F32, &device)?;
        assert!(prepared
            .validate(23, host, &wrong_geometry, &llm, &positions)
            .is_err());
        let wrong_dtype = input.to_dtype(DType::F16)?;
        assert!(prepared
            .validate(23, host, &wrong_dtype, &llm, &positions)
            .is_err());
        let mut wrong_device = prepared.clone();
        wrong_device.input.device = DeviceLocation::Cuda { gpu_id: 9 };
        assert!(wrong_device
            .validate(23, host, &input, &llm, &positions)
            .is_err());
        let new_host = HostConditioningIdentity::new(&[3, 2, 2, 2], &[0, 0, 0, 0]);
        assert!(prepared
            .validate(23, new_host, &input, &llm, &positions)
            .is_err());
        let rebuilt_host =
            PreparedConditioningRequest::new(23, new_host, &input, &llm, &positions)?;
        rebuilt_host.validate(23, new_host, &input, &llm, &positions)?;
        assert!(prepared
            .validate(24, host, &input, &llm, &positions)
            .is_err());
        Ok(())
    }

    #[test]
    fn streamed_adapter_routing_covers_top_first_middle_and_last_windows() {
        use std::collections::HashMap;

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("adapter.safetensors");
        let mut tensors = HashMap::new();
        for name in [
            "input_proj.lora_A.weight",
            "layers.0.attention.qkv.lora_A.weight",
            "layers.16.feed_forward.w1.lora_A.weight",
            "layers.33.attention.o.lora_A.weight",
        ] {
            tensors.insert(
                name.to_owned(),
                Tensor::ones((1, 1), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
        assert!(adapter_targets(&path, None).unwrap());
        assert!(adapter_targets(&path, Some((0, 4))).unwrap());
        assert!(adapter_targets(&path, Some((16, 4))).unwrap());
        assert!(adapter_targets(&path, Some((32, 2))).unwrap());
        assert!(!adapter_targets(&path, Some((4, 4))).unwrap());
        assert_eq!(
            adapter_layer_index("lora_unet_layers_33_attention_o"),
            Some(33)
        );
    }
}

#[cfg(test)]
mod nag_tests {
    use super::*;
    use candle_gen::attention::{attend_nag, AttnInputs, AttnMask, AttnPolicy};
    use candle_gen::candle_nn::ops::softmax_last_dim;
    use candle_gen::gen_core::nag::NagBranch;
    use candle_gen::gen_core::NagConfig;
    use std::collections::HashMap;

    fn config() -> NagConfig {
        NagConfig {
            negative_prompt: "blur".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar()
            .unwrap()
    }

    fn values(x: &Tensor) -> Vec<f32> {
        x.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// Rows `idx` of `x` along `axis`.
    fn pick(x: &Tensor, axis: usize, idx: &[usize]) -> Tensor {
        let idx = idx.iter().map(|&i| i as u32).collect::<Vec<_>>();
        let n = idx.len();
        x.contiguous()
            .unwrap()
            .index_select(&Tensor::from_vec(idx, n, x.device()).unwrap(), axis)
            .unwrap()
    }

    fn mask(seg: &[i64]) -> Option<Tensor> {
        segment_mask(seg, 1, seg.len(), &Device::Cpu).unwrap()
    }

    /// Attention as the Ideogram block runs it: the shared NAG op, or ordinary attention.
    fn attend(qkv: &Tensor, mask: Option<&Tensor>, nag: Option<AttnNag<'_>>) -> Tensor {
        let scale = (qkv.dim(3).unwrap() as f64).powf(-0.5);
        match nag {
            Some(nag) => {
                let inputs = AttnInputs::new(qkv, qkv, qkv).with_nag(nag);
                let inputs = match mask {
                    Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                    None => inputs,
                };
                attend_nag("ideogram", inputs, AttnPolicy::dense()).unwrap()
            }
            None => candle_gen::sdpa_budgeted_bhsd(
                qkv,
                qkv,
                qkv,
                scale,
                mask,
                softmax_last_dim,
                usize::MAX,
            )
            .unwrap(),
        }
    }

    #[test]
    fn nag_layout_packs_references_as_context_of_both_prompts() {
        let layout = nag_layout(3, 2, 4, 2).unwrap();
        assert_eq!(
            layout,
            NagLayout::joint([
                NagSpan::positive(3),
                NagSpan::shared(2),
                NagSpan::target(4),
                NagSpan::negative(2),
            ])
            .unwrap()
        );
        assert_eq!(layout.target_rows(), 4);
        // Negative text last: each branch is one contiguous run, references in both.
        assert_eq!(layout.query_ranges(NagBranch::Positive), vec![0..9]);
        assert_eq!(layout.key_ranges(NagBranch::Positive), vec![0..9]);
        assert_eq!(layout.query_ranges(NagBranch::Negative), vec![5..11]);
        assert_eq!(layout.key_ranges(NagBranch::Negative), vec![3..11]);
        // Without references (Ideogram 4.0) the image follows the caption directly.
        assert_eq!(
            nag_layout(3, 0, 4, 2)
                .unwrap()
                .key_ranges(NagBranch::Negative),
            vec![3..9]
        );
        assert!(nag_layout(3, 2, 4, 0).is_err());
    }

    #[test]
    fn trailing_text_rows_find_the_negative_caption() {
        let (text, image, reference) = (
            LLM_TOKEN_INDICATOR,
            OUTPUT_IMAGE_INDICATOR,
            REFERENCE_INDICATOR,
        );
        assert_eq!(
            trailing_text_rows(&[text, text, reference, image, image, text, text], 7),
            2
        );
        assert_eq!(trailing_text_rows(&[text, text, image, image], 4), 0);
    }

    /// Random q = k = v through the shared op with Ideogram's packed segment mask. Identical
    /// captions give the ordinary masked attention over `[text, references, image]` on every row:
    /// the references and the segment mask reach the negative branch exactly as the positive one.
    #[test]
    fn equal_captions_with_references_reproduce_ordinary_segment_masked_attention() {
        let dev = Device::Cpu;
        let (h, d, p, r, i) = (2, 8, 3, 2, 4);
        let pos = Tensor::randn(0f32, 1.0, (1, h, p, d), &dev).unwrap();
        let refs = Tensor::randn(0f32, 1.0, (1, h, r, d), &dev).unwrap();
        let image = Tensor::randn(0f32, 1.0, (1, h, i, d), &dev).unwrap();
        let plain = Tensor::cat(&[&pos, &refs, &image], 2).unwrap();
        let packed = Tensor::cat(&[&plain, &pos], 2).unwrap();
        let plain_seg = [1, 1, 2, 1, 2, 1, 1, 2, 2];
        let packed_seg = [&plain_seg[..], &plain_seg[..p]].concat();
        let layout = nag_layout(p, r, i, p).unwrap();
        let cfg = config();
        let nag = AttnNag {
            layout: &layout,
            config: &cfg,
        };
        let guided = attend(&packed, mask(&packed_seg).as_ref(), Some(nag));
        let ordinary = attend(&plain, mask(&plain_seg).as_ref(), None);
        let target = p + r;
        let image_diff = max_diff(
            &guided.narrow(2, target, i).unwrap(),
            &ordinary.narrow(2, target, i).unwrap(),
        );
        assert!(image_diff < 1e-4, "guided image rows: {image_diff}");
        assert!(
            max_diff(
                &guided.narrow(2, 0, target).unwrap(),
                &ordinary.narrow(2, 0, target).unwrap()
            ) < 1e-6
        );
        // Negative rows read the negative branch, here equal to the positive caption.
        assert!(
            max_diff(
                &guided.narrow(2, target + i, p).unwrap(),
                &ordinary.narrow(2, 0, p).unwrap()
            ) < 1e-5
        );
        // The mask is load-bearing: without it the image rows read other segments.
        let unmasked = attend(&plain, None, None);
        assert!(
            max_diff(
                &unmasked.narrow(2, target, i).unwrap(),
                &ordinary.narrow(2, target, i).unwrap()
            ) > 1e-3
        );
    }

    /// The packed segment mask isolates segments inside the negative branch too: a negative-caption
    /// row of another segment cannot move a target row, one of its own segment does.
    #[test]
    fn segment_masks_apply_to_both_nag_branches() {
        let dev = Device::Cpu;
        let (h, d, p, r, i, n) = (2, 8, 3, 2, 4, 2);
        let rows = p + r + i + n;
        let qkv = Tensor::randn(0f32, 1.0, (1, h, rows, d), &dev).unwrap();
        // [pos 1 1 2 | refs 1 2 | image 1 1 2 2 | neg 1 2]
        let seg = [1, 1, 2, 1, 2, 1, 1, 2, 2, 1, 2];
        let packed_mask = mask(&seg).unwrap();
        let layout = nag_layout(p, r, i, n).unwrap();
        let cfg = config();
        let nag = AttnNag {
            layout: &layout,
            config: &cfg,
        };
        let base = attend(&qkv, Some(&packed_mask), Some(nag));
        let bump_row = |row: usize| {
            let bump = Tensor::zeros((1, h, rows, d), DType::F32, &dev)
                .unwrap()
                .slice_assign(
                    &[0..1, 0..h, row..row + 1, 0..d],
                    &Tensor::full(3f32, (1, h, 1, d), &dev).unwrap(),
                )
                .unwrap();
            attend(&(&qkv + bump).unwrap(), Some(&packed_mask), Some(nag))
        };
        let image_seg1 = [p + r, p + r + 1];
        let image_seg2 = [p + r + 2, p + r + 3];
        let context: Vec<usize> = (0..p + r).collect();
        for (row, moved, kept) in [
            (rows - 1, image_seg2, image_seg1),
            (rows - 2, image_seg1, image_seg2),
        ] {
            let bumped = bump_row(row);
            assert_eq!(
                values(&pick(&bumped, 2, &kept)),
                values(&pick(&base, 2, &kept)),
                "negative row {row} of another segment moved a target row"
            );
            assert!(
                max_diff(&pick(&bumped, 2, &moved), &pick(&base, 2, &moved)) > 1e-4,
                "negative row {row} must guide its own segment"
            );
            // Text and reference rows read only the positive branch.
            assert_eq!(
                values(&pick(&bumped, 2, &context)),
                values(&pick(&base, 2, &context))
            );
        }
    }

    fn tiny(dev: bool) -> (Ideogram4DitConfig, Ideogram4Transformer, tempfile::TempDir) {
        let cfg = Ideogram4DitConfig {
            emb_dim: 16,
            num_layers: 2,
            num_heads: 2,
            head_dim: 8,
            mlp_dim: 32,
            adaln_dim: 8,
            in_channels: 4,
            llm_features_dim: 12,
            mrope_section: [2, 1, 1],
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
        };
        let (e, a, m) = (cfg.emb_dim, cfg.adaln_dim, cfg.mlp_dim);
        let mut shapes: Vec<(String, Vec<usize>)> = vec![
            ("input_proj.weight".into(), vec![e, cfg.in_channels]),
            ("input_proj.bias".into(), vec![e]),
            ("llm_cond_norm.weight".into(), vec![cfg.llm_features_dim]),
            ("llm_cond_proj.weight".into(), vec![e, cfg.llm_features_dim]),
            ("llm_cond_proj.bias".into(), vec![e]),
            ("t_embedding.mlp_in.weight".into(), vec![e, e]),
            ("t_embedding.mlp_in.bias".into(), vec![e]),
            ("t_embedding.mlp_out.weight".into(), vec![e, e]),
            ("t_embedding.mlp_out.bias".into(), vec![e]),
            ("adaln_proj.weight".into(), vec![a, e]),
            ("adaln_proj.bias".into(), vec![a]),
            ("embed_image_indicator.weight".into(), vec![2, e]),
            ("final_layer.adaln_modulation.weight".into(), vec![e, a]),
            ("final_layer.adaln_modulation.bias".into(), vec![e]),
            ("final_layer.linear.weight".into(), vec![cfg.in_channels, e]),
            ("final_layer.linear.bias".into(), vec![cfg.in_channels]),
        ];
        if dev {
            shapes.push(("ref_latent_proj.weight".into(), vec![e, 6]));
            shapes.push(("ref_latent_proj.bias".into(), vec![e]));
            shapes.push(("reference_latent_indicator.weight".into(), vec![2, e]));
        }
        for layer in 0..cfg.num_layers {
            let at = |name: &str| format!("layers.{layer}.{name}");
            shapes.extend([
                (at("attention.qkv.weight"), vec![3 * e, e]),
                (at("attention.o.weight"), vec![e, e]),
                (at("attention.norm_q.weight"), vec![cfg.head_dim]),
                (at("attention.norm_k.weight"), vec![cfg.head_dim]),
                (at("feed_forward.w1.weight"), vec![m, e]),
                (at("feed_forward.w2.weight"), vec![e, m]),
                (at("feed_forward.w3.weight"), vec![m, e]),
                (at("adaln_modulation.weight"), vec![4 * e, a]),
                (at("adaln_modulation.bias"), vec![4 * e]),
                (at("attention_norm1.weight"), vec![e]),
                (at("attention_norm2.weight"), vec![e]),
                (at("ffn_norm1.weight"), vec![e]),
                (at("ffn_norm2.weight"), vec![e]),
            ]);
        }
        let device = Device::Cpu;
        let map: HashMap<String, Tensor> = shapes
            .into_iter()
            .map(|(name, dims)| {
                let scale = if name.ends_with("norm_q.weight")
                    || name.ends_with("norm_k.weight")
                    || name.contains("norm")
                {
                    1.0
                } else {
                    0.3
                };
                let t = if scale == 1.0 {
                    (Tensor::randn(0f32, 0.1, dims, &device).unwrap() + 1.0).unwrap()
                } else {
                    Tensor::randn(0f32, scale, dims, &device).unwrap()
                };
                (name, t)
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        candle_gen::candle_core::safetensors::save(&map, dir.path().join("model.safetensors"))
            .unwrap();
        let w = Weights::from_dir(dir.path(), &device, DType::F32).unwrap();
        let model = Ideogram4Transformer::load_resident(&w, &cfg, dev).unwrap();
        (cfg, model, dir)
    }

    /// One packed sample: roles, segment ids and `[t, h, w]` positions of
    /// `[text, references, image (2x2), negative text]`.
    fn packing(text: usize, references: usize, negative: usize) -> (Vec<i64>, Vec<i64>, Tensor) {
        let mut indicator = vec![LLM_TOKEN_INDICATOR; text];
        let mut positions: Vec<i64> = (0..text as i64).flat_map(|i| [i, i, i]).collect();
        for j in 0..references as i64 {
            indicator.push(REFERENCE_INDICATOR);
            positions.extend([text as i64, 500, 500 + j]);
        }
        for j in 0..4i64 {
            indicator.push(OUTPUT_IMAGE_INDICATOR);
            positions.extend([1000, 1000 + j / 2, 1000 + j % 2]);
        }
        for i in 0..negative as i64 {
            indicator.push(LLM_TOKEN_INDICATOR);
            positions.extend([i, i, i]);
        }
        let l = indicator.len();
        let positions = Tensor::from_vec(positions, (1, l, 3), &Device::Cpu).unwrap();
        (indicator, vec![1; l], positions)
    }

    struct Sample {
        x: Tensor,
        llm: Tensor,
        positions: Tensor,
        host: HostConditioningIdentity,
        prepared: PreparedConditioning,
    }

    /// Prepared conditioning of `[text, references, image, negative]` for `z` (`[1, 4, ch]`).
    fn sample(
        model: &Ideogram4Transformer,
        text: &Tensor,
        negative: Option<&Tensor>,
        references: Option<&Tensor>,
        z: &Tensor,
        full_width_text: bool,
    ) -> Sample {
        let dev = Device::Cpu;
        let (p, n) = (
            text.dim(1).unwrap(),
            negative.map_or(0, |t| t.dim(1).unwrap()),
        );
        let r = references.map_or(0, |t| t.dim(1).unwrap());
        let (indicator, seg, positions) = packing(p, r, n);
        let ch = z.dim(2).unwrap();
        let x = Tensor::cat(
            &[
                &Tensor::zeros((1, p + r, ch), DType::F32, &dev).unwrap(),
                z,
                &Tensor::zeros((1, n, ch), DType::F32, &dev).unwrap(),
            ],
            1,
        )
        .unwrap();
        let mut parts = vec![text.clone()];
        if full_width_text {
            // Ideogram 4.0 reads text features over the whole sequence, zero outside text rows.
            parts.push(Tensor::zeros((1, r + 4, text.dim(2).unwrap()), DType::F32, &dev).unwrap());
        }
        parts.extend(negative.cloned());
        let llm = Tensor::cat(&parts, 1).unwrap();
        let host = HostConditioningIdentity::new(&indicator, &seg);
        let prepared = model
            .prepare_conditioning(&x, &llm, references, &indicator, &seg, &positions, host)
            .unwrap();
        Sample {
            x,
            llm,
            positions,
            host,
            prepared,
        }
    }

    fn run(
        model: &Ideogram4Transformer,
        s: &Sample,
        t: &Tensor,
        budget: usize,
        nag: Option<AttnNag<'_>>,
    ) -> Tensor {
        model
            .forward_prepared_guided(
                &s.x,
                t,
                &s.llm,
                &s.positions,
                s.host,
                &s.prepared,
                budget,
                &CancelFlag::default(),
                nag,
            )
            .unwrap()
    }

    /// The learned proof: NAG off is the ordinary forward bit for bit; identical captions reproduce
    /// it with and without references (references and the projected negative caption reach both
    /// branches); a real negative caption moves only the image rows of a block, with the segment
    /// mask applied to each branch.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_image_rows_of_a_tiny_ideogram_dit() {
        let dev = Device::Cpu;
        let cfg_nag = config();
        let t = Tensor::new(&[0.5f32], &dev).unwrap();
        let (p, n, img) = (3usize, 2usize, 4usize);
        for with_references in [false, true] {
            let (cfg, model, _dir) = tiny(with_references);
            let r = if with_references { 2 } else { 0 };
            let pos = Tensor::randn(0f32, 1.0, (1, p, cfg.llm_features_dim), &dev).unwrap();
            let neg = Tensor::randn(0f32, 1.0, (1, n, cfg.llm_features_dim), &dev).unwrap();
            let z = Tensor::randn(0f32, 1.0, (1, img, cfg.in_channels), &dev).unwrap();
            let refs = with_references.then(|| Tensor::randn(0f32, 1.0, (1, r, 6), &dev).unwrap());
            let full = !with_references;
            let plain = sample(&model, &pos, None, refs.as_ref(), &z, full);

            // NAG off: the guided entry without a declaration is the ordinary forward.
            let ordinary = __model_proof_output!(model.forward_prepared(
                &plain.x,
                &t,
                &plain.llm,
                &plain.positions,
                plain.host,
                &plain.prepared,
                usize::MAX,
                &CancelFlag::default(),
            ))
            .unwrap();
            assert_eq!(
                values(&run(&model, &plain, &t, usize::MAX, None)),
                values(&ordinary)
            );
            let ordinary_image = ordinary.narrow(1, p + r, img).unwrap();

            // Identical captions: the guided image equals the ordinary one.
            let same = sample(&model, &pos, Some(&pos), refs.as_ref(), &z, full);
            let layout = nag_layout(p, r, img, p).unwrap();
            let same_out = run(
                &model,
                &same,
                &t,
                usize::MAX,
                Some(AttnNag {
                    layout: &layout,
                    config: &cfg_nag,
                }),
            );
            let d = max_diff(&same_out.narrow(1, p + r, img).unwrap(), &ordinary_image);
            assert!(
                d < 1e-4,
                "identical captions (references: {with_references}): {d}"
            );

            // A real negative caption moves the image; a bounded score budget gives the same.
            let guided_sample = sample(&model, &pos, Some(&neg), refs.as_ref(), &z, full);
            let layout = nag_layout(p, r, img, n).unwrap();
            let nag = AttnNag {
                layout: &layout,
                config: &cfg_nag,
            };
            let guided = run(&model, &guided_sample, &t, usize::MAX, Some(nag));
            let guided_image = guided.narrow(1, p + r, img).unwrap();
            assert!(
                max_diff(&guided_image, &ordinary_image) > 1e-4,
                "NAG must move the image"
            );
            let bounded = run(&model, &guided_sample, &t, 17, Some(nag));
            assert!(max_diff(&bounded, &guided) < 1e-5, "bounded NAG");
        }

        // Block level, with a non-uniform segment mask: caption rows equal the ordinary block of
        // their own prompt; only image rows are guided.
        let (cfg, model, _dir) = tiny(false);
        let TransformerLayers::Resident(layers) = &model.layers else {
            unreachable!("tiny model is resident")
        };
        let block = &layers[0];
        let (_, _, positions) = packing(p, 0, n);
        let (cos, sin) = model.rotary_emb.forward(&positions).unwrap();
        let rows = p + img + n;
        let h = Tensor::randn(0f32, 1.0, (1, rows, cfg.emb_dim), &dev).unwrap();
        let adaln = Tensor::randn(0f32, 1.0, (1, 1, cfg.adaln_dim), &dev).unwrap();
        // [pos 1 1 2 | image 1 1 2 2 | neg 1 2]
        let seg = [1, 1, 2, 1, 1, 2, 2, 1, 2];
        let layout = nag_layout(p, 0, img, n).unwrap();
        let nag = AttnNag {
            layout: &layout,
            config: &cfg_nag,
        };
        let block_run = |idx: &[usize], nag| {
            let seg: Vec<i64> = idx.iter().map(|&i| seg[i]).collect();
            block
                .forward_guided(
                    &pick(&h, 1, idx),
                    &pick(&cos, 1, idx),
                    &pick(&sin, 1, idx),
                    mask(&seg).as_ref(),
                    &adaln,
                    usize::MAX,
                    nag,
                )
                .unwrap()
        };
        let all: Vec<usize> = (0..rows).collect();
        let positive: Vec<usize> = (0..p + img).collect();
        let negative: Vec<usize> = (p..rows).collect();
        let packed = block_run(&all, Some(nag));
        let pos_block = block_run(&positive, None);
        let neg_block = block_run(&negative, None);
        let (dp, dn) = (
            max_diff(
                &packed.narrow(1, 0, p).unwrap(),
                &pos_block.narrow(1, 0, p).unwrap(),
            ),
            max_diff(
                &packed.narrow(1, p + img, n).unwrap(),
                &neg_block.narrow(1, img, n).unwrap(),
            ),
        );
        assert!(dp < 1e-4 && dn < 1e-4, "caption rows: {dp} {dn}");
        assert!(
            max_diff(
                &packed.narrow(1, p, img).unwrap(),
                &pos_block.narrow(1, p, img).unwrap()
            ) > 1e-4,
            "image rows are guided"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::model::nag_tests::nag_guides_only_image_rows_of_a_tiny_ideogram_dit");
    }
}
