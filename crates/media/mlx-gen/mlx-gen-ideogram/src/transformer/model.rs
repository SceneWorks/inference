//! The full Ideogram 4 DiT: token composition (`[text ; image]`), scalar-`t` AdaLN conditioning,
//! 34 blocks, and the affine-less final layer. Port of `Ideogram4Transformer.forward`.
//!
//! Token roles (`indicator`): `LLM_TOKEN_INDICATOR = 3` (text), `OUTPUT_IMAGE_INDICATOR = 2`
//! (image). Text positions carry the projected Qwen3-VL features (`llm_cond_proj`); image
//! positions carry the patchified noise latents (`input_proj`). Both streams live in one sequence,
//! mixed every block by full (segment-masked) attention + interleaved 3D MRoPE.

use mlx_rs::ops::{add, concatenate_axis, multiply, split_sections, zeros};
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear, LinearFacts};
use mlx_gen::array::host_i32;
use mlx_gen::attention::AttentionPlan;
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, MlxBlockStack,
    NoopBlockHooks,
};
use mlx_gen::nn::{silu, TokenEmbedding};
use mlx_gen::norm::{layer_norm_no_affine, rms_norm};
use mlx_gen::timestep::{timestep_sincos_with_spec, SinusoidSpec};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result, WeightsSource};

use super::block::Ideogram4Block;
use super::mrope::Ideogram4MRoPE;
use super::{join, lin};
use crate::config::Ideogram4DitConfig;
use crate::loader::ComponentSource;

/// Token role constants (upstream `ideogram4.constants`).
const OUTPUT_IMAGE_INDICATOR: i32 = 2;
const LLM_TOKEN_INDICATOR: i32 = 3;

pub struct Ideogram4Transformer {
    input_proj: mlx_gen::adapters::AdaptableLinear,
    llm_cond_norm: Array,
    llm_cond_proj: mlx_gen::adapters::AdaptableLinear,
    t_mlp_in: mlx_gen::adapters::AdaptableLinear,
    t_mlp_out: mlx_gen::adapters::AdaptableLinear,
    adaln_proj: mlx_gen::adapters::AdaptableLinear,
    embed_image_indicator: TokenEmbedding,
    reference: Option<ReferenceProjection>,
    rotary_emb: Ideogram4MRoPE,
    layers: Vec<Ideogram4Block>,
    num_layers: usize,
    block_stream: Option<crate::residency::IdeogramBlockStream>,
    final_norm_eps: f32,
    final_adaln: mlx_gen::adapters::AdaptableLinear,
    final_linear: mlx_gen::adapters::AdaptableLinear,
    /// Sinusoidal `t`-embedding width (`cfg.emb_dim`).
    t_emb_dim: usize,
}

struct ReferenceProjection {
    latent: AdaptableLinear,
    indicator: TokenEmbedding,
}

impl Ideogram4Transformer {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Ideogram4DitConfig) -> Result<Self> {
        Self::from_layout(w, None, prefix, cfg, false)
    }

    /// Construct a deferred transformer. Non-block weights stay resident while the layer stack
    /// is reopened window by window through the shared MLX block runner.
    pub fn from_weights_streamed(
        w: &Weights,
        source: WeightsSource,
        prefix: &str,
        cfg: &Ideogram4DitConfig,
    ) -> Result<Self> {
        Self::from_layout(w, Some(ComponentSource::Legacy(source)), prefix, cfg, false)
    }

    pub(crate) fn from_layout(
        w: &Weights,
        source: Option<ComponentSource>,
        prefix: &str,
        cfg: &Ideogram4DitConfig,
        ideogram_46: bool,
    ) -> Result<Self> {
        let p = |n: &str| join(prefix, n);
        let head_dim = cfg.emb_dim / cfg.num_heads;
        let num_layers = cfg.num_layers as usize;
        let (layers, block_stream) = if let Some(source) = source {
            let on_disk_quantized = crate::residency::has_packed_layer_weights(w, prefix);
            let stream = crate::residency::IdeogramBlockStream::from_layout(
                source,
                prefix,
                *cfg,
                on_disk_quantized,
                ideogram_46,
            );
            (Vec::new(), Some(stream))
        } else {
            let mut layers = Vec::with_capacity(num_layers);
            for i in 0..num_layers {
                layers.push(Ideogram4Block::from_layout(
                    w,
                    &p(&format!("layers.{i}")),
                    cfg.num_heads,
                    head_dim,
                    cfg.norm_eps,
                    ideogram_46,
                )?);
            }
            (layers, None)
        };
        let reference = if ideogram_46 {
            Some(ReferenceProjection {
                latent: lin(w, &p("ref_latent_proj"), true)?,
                indicator: TokenEmbedding::Dense(
                    w.require(&p("reference_latent_indicator.weight"))?.clone(),
                ),
            })
        } else {
            None
        };
        let rotary_emb = if ideogram_46 {
            Ideogram4MRoPE::new_46(head_dim, cfg.rope_theta, cfg.mrope_section)
        } else {
            Ideogram4MRoPE::new(head_dim, cfg.rope_theta, cfg.mrope_section)
        };
        Ok(Self {
            input_proj: lin(w, &p("input_proj"), true)?,
            llm_cond_norm: w.require(&p("llm_cond_norm.weight"))?.clone(),
            llm_cond_proj: lin(w, &p("llm_cond_proj"), true)?,
            t_mlp_in: lin(w, &p("t_embedding.mlp_in"), true)?,
            t_mlp_out: lin(w, &p("t_embedding.mlp_out"), true)?,
            adaln_proj: lin(w, &p("adaln_proj"), true)?,
            embed_image_indicator: TokenEmbedding::Dense(
                w.require(&p("embed_image_indicator.weight"))?.clone(),
            ),
            reference,
            rotary_emb,
            num_layers,
            layers,
            block_stream,
            final_norm_eps: 1e-6,
            final_adaln: lin(w, &p("final_layer.adaln_modulation"), true)?,
            final_linear: lin(w, &p("final_layer.linear"), true)?,
            t_emb_dim: cfg.emb_dim as usize,
        })
    }

    /// Whether this transformer streams its `layers.{i}` stack through [`MlxBlockStack`].
    pub fn has_block_stream(&self) -> bool {
        self.block_stream.is_some()
    }

    /// Whether this transformer runs quantized projections (resident or streamed).
    pub fn is_quantized(&self) -> bool {
        self.input_proj.is_quantized()
            || self
                .layers
                .first()
                .is_some_and(Ideogram4Block::is_quantized)
            || self
                .block_stream
                .as_ref()
                .is_some_and(crate::residency::IdeogramBlockStream::is_quantized)
    }

    /// Declarative [`BlockStackLayout`] for Ideogram 4 given layer count and streamability.
    pub fn block_stack_layout_for(num_layers: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "ideogram_4",
            BlockGroupLayout::new(
                "layers",
                "layers.",
                BlockGroupKind::SingleStream,
                num_layers,
            )
            .with_streamable(streamable),
        )
    }

    /// Declarative [`BlockStackLayout`] for this loaded transformer instance.
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(self.num_layers, self.block_stream.is_some())
    }

    /// Compact any staged streamed block adapter slots into lightweight [`AdapterStack`]s,
    /// dropping temporary placeholder base weights.
    pub(crate) fn compact_streamed_adapters(&mut self) {
        if let Some(stream) = self.block_stream.as_mut() {
            stream.compact_adapters();
        }
    }

    /// Quantize every projection in place (group-wise affine Q4/Q8). The norms, the sinusoidal
    /// `t` table, and the tiny `embed_image_indicator` lookup stay dense (negligible memory,
    /// quality-sensitive); `AdaptableLinear::quantize`'s shape guard leaves any group-size-indivisible
    /// weight dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.input_proj.quantize(bits, None)?;
        self.llm_cond_proj.quantize(bits, None)?;
        self.t_mlp_in.quantize(bits, None)?;
        self.t_mlp_out.quantize(bits, None)?;
        self.adaln_proj.quantize(bits, None)?;
        for layer in &mut self.layers {
            layer.quantize(bits)?;
        }
        if let Some(stream) = self.block_stream.as_mut() {
            stream.set_quant_bits(bits);
        }
        self.final_adaln.quantize(bits, None)?;
        self.final_linear.quantize(bits, None)?;
        Ok(())
    }

    /// Sinusoidal scalar-`t` embedding → MLP. `t`: `[B]` in `[0,1]` → `[B, emb_dim]`.
    fn t_embedding(&self, t: &Array) -> Result<Array> {
        let spec = SinusoidSpec::sin_first()
            .with_downscale_freq_shift(1.0)
            .with_scale(1e4);
        let emb = timestep_sincos_with_spec(t, self.t_emb_dim, &spec)?;
        let emb = match self
            .reference
            .as_ref()
            .and_then(|_| self.t_mlp_in.compute_dtype())
        {
            Some(dtype) => emb.as_dtype(dtype)?,
            None => emb,
        };
        let h = silu(&self.t_mlp_in.forward(&emb)?)?;
        self.t_mlp_out.forward(&h)
    }

    /// Velocity prediction `[B, L, in_channels]` (f32). Inputs follow the upstream packing:
    /// `llm_features [B,L,llm_dim]`, `x [B,L,in_ch]`, `t [B]`, `position_ids [B,L,3]`,
    /// `segment_ids [B,L]`, `indicator [B,L]`.
    ///
    /// The full public entry: builds the step-invariant conditioning ([`prepare`](Self::prepare)) and
    /// the additive segment mask, then runs the denoise forward. Kept output-identical to the original
    /// (the parity golden drives this path with a real `segment_ids`). The per-step denoise loop uses
    /// [`prepare`](Self::prepare) + [`forward_prepared`](Self::forward_prepared) instead, hoisting the
    /// role/MRoPE build out of the step loop and — because the packed Ideogram sequence is a single
    /// segment (all `segment_ids == 1` ⇒ the mask is identically zero) — passing `None` for the mask
    /// (F-029).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        llm_features: &Array,
        x: &Array,
        t: &Array,
        position_ids: &Array,
        segment_ids: &Array,
        indicator: &Array,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, l) = (sh[0], sh[1]);
        let prep = self.prepare(llm_features, position_ids, indicator, b, l)?;
        // The general public path honours a non-trivial `segment_ids` (the DiT parity golden may carry
        // one); pass the built additive mask. When all segments match, this mask is identically zero
        // and `Some(zero)` is numerically identical to `None` (`logit + 0 == logit`).
        let mask = segment_mask(segment_ids, b, l)?;
        self.forward_prepared(x, t, &prep, Some(&mask))
    }

    /// Build the step-invariant conditioning tensors from the packed `llm_features`/`position_ids`/
    /// `indicator`: the MRoPE `(cos, sin)`, the image role mask, the projected+masked LLM conditioning
    /// stream, and the image-indicator embedding. None depend on the noise latent `x` or the timestep
    /// `t`, so a denoise loop builds them once per guidance branch and reuses them across every step
    /// (F-029 hoisted the masks/MRoPE; F-151 hoists the LLM stream too — the largest step-invariant
    /// compute: `rms_norm(llm_features)` + the full-sequence `llm_cond_proj` matmul, previously rerun on
    /// every one of the ~96 forwards/image, including the unconditional branch where the mask is
    /// identically zero so the whole stream is provably zero).
    pub fn prepare(
        &self,
        llm_features: &Array,
        position_ids: &Array,
        indicator: &Array,
        b: i32,
        l: i32,
    ) -> Result<PreparedConditioning> {
        let (llm_mask, img_mask, img_idx) = role_tensors(indicator, b, l)?;
        let (cos, sin) = self.rotary_emb.forward(position_ids)?;
        // Step-invariant LLM stream: mask → RMSNorm → projection → mask. Computed once here; the
        // per-step body then only adds it (same op order as before, so bit-identical).
        let llm = rms_norm(
            &multiply(llm_features, &llm_mask)?,
            &self.llm_cond_norm,
            1e-6,
        )?;
        let llm_stream = multiply(&self.llm_cond_proj.forward(&llm)?, &llm_mask)?;
        let indicator_emb = self.embed_image_indicator.forward(&img_idx)?;
        Ok(PreparedConditioning {
            cos,
            sin,
            image_input: ImageInput::Masked(img_mask),
            llm_stream,
            indicator_emb,
            reference: None,
        })
    }

    /// Build [text, ordered references, output image] conditioning for one unpadded sample.
    /// Each projection only sees its own tokens. Padding after projection keeps masked bias
    /// rows zero without ever allocating an L × 53,248 padded text tensor.
    pub(crate) fn prepare_46(
        &self,
        text: &Array,
        reference_tokens: Option<&Array>,
        position_ids: &Array,
        image_tokens: i32,
    ) -> Result<PreparedConditioning> {
        let ref_projection = self.reference.as_ref().ok_or_else(|| {
            Error::Unsupported("Ideogram 4.6 reference projections were not loaded".into())
        })?;
        let dtype = self.input_proj.compute_dtype().unwrap_or(Dtype::Bfloat16);
        let num_text = text.shape()[1];
        let num_ref = reference_tokens.map_or(0, |array| array.shape()[1]);
        let cond_tokens = num_text + num_ref;
        let num_all = cond_tokens + image_tokens;
        let hidden = self.t_emb_dim as i32;
        let padding = |n| -> Result<Array> { Ok(zeros::<f32>(&[1, n, hidden])?.as_dtype(dtype)?) };

        let text = rms_norm(&text.as_dtype(dtype)?, &self.llm_cond_norm, 1e-6)?;
        let text = self.llm_cond_proj.forward(&text)?;
        let llm_stream = concatenate_axis(&[&text, &padding(num_ref + image_tokens)?], 1)?;
        let ref_stream = match reference_tokens {
            Some(latents) => {
                let latents = ref_projection.latent.forward(&latents.as_dtype(dtype)?)?;
                Some(concatenate_axis(
                    &[&padding(num_text)?, &latents, &padding(image_tokens)?],
                    1,
                )?)
            }
            None => None,
        };
        let role_ids = |start, end| {
            let ids: Vec<i32> = (0..num_all)
                .map(|i| i32::from(i >= start && i < end))
                .collect();
            Array::from_slice(&ids, &[1, num_all])
        };
        let (cos, sin) = self.rotary_emb.forward(position_ids)?;
        Ok(PreparedConditioning {
            cos: cos.as_dtype(dtype)?,
            sin: sin.as_dtype(dtype)?,
            image_input: ImageInput::Suffix { cond_tokens, dtype },
            llm_stream,
            indicator_emb: self
                .embed_image_indicator
                .forward(&role_ids(cond_tokens, num_all))?,
            reference: Some(PreparedReference {
                stream: ref_stream,
                indicator: ref_projection
                    .indicator
                    .forward(&role_ids(num_text, cond_tokens))?,
            }),
        })
    }

    /// Velocity prediction from precomputed [`PreparedConditioning`]. `mask` is the optional additive
    /// attention mask (`None` = unmasked; the single-segment packed sequence needs no mask). Identical
    /// compute to [`forward`](Self::forward) given the same `prep`/`mask`.
    pub fn forward_prepared(
        &self,
        x: &Array,
        t: &Array,
        prep: &PreparedConditioning,
        mask: Option<&Array>,
    ) -> Result<Array> {
        self.forward_prepared_with_options(x, t, prep, mask, AttentionPlan::UNBOUNDED, None)
    }

    /// As [`Self::forward_prepared`] with explicit bounded attention and transformer block-window
    /// streaming options executed through the single-owner [`MlxBlockStack`] (OPT-10).
    pub fn forward_prepared_with_options(
        &self,
        x: &Array,
        t: &Array,
        prep: &PreparedConditioning,
        mask: Option<&Array>,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &CancelFlag)>,
    ) -> Result<Array> {
        self.forward_with_training(x, t, prep, mask, attention_plan, block_window, None)
    }

    // Keep the established forward inputs intact for both autograd and inference.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_training(
        &self,
        x: &Array,
        t: &Array,
        prep: &PreparedConditioning,
        mask: Option<&Array>,
        attention_plan: AttentionPlan<'_>,
        block_window: Option<(usize, &CancelFlag)>,
        checkpoint: Option<&crate::training::step::Checkpoint<'_>>,
    ) -> Result<Array> {
        let (x, t) = match &prep.image_input {
            ImageInput::Masked(mask) => {
                let masked = multiply(x, mask)?;
                (
                    multiply(&self.input_proj.forward(&masked)?, mask)?,
                    t.clone(),
                )
            }
            ImageInput::Suffix { cond_tokens, dtype } => {
                let x = self.input_proj.forward(&x.as_dtype(*dtype)?)?;
                let padding =
                    zeros::<f32>(&[1, *cond_tokens, self.t_emb_dim as i32])?.as_dtype(*dtype)?;
                (concatenate_axis(&[&padding, &x], 1)?, t.as_dtype(*dtype)?)
            }
        };

        let t_cond = self.t_embedding(&t)?.expand_dims(1)?; // [B,1,emb]
        let adaln_input = silu(&self.adaln_proj.forward(&t_cond)?)?; // [B,1,adaln]

        // `(x + llm_stream) + indicator_emb` — the exact addition order the pre-hoist body used, now
        // reading the once-built step-invariant tensors from `prep` (F-151).
        let mut h = add(&x, &prep.llm_stream)?;
        if let Some(stream) = prep
            .reference
            .as_ref()
            .and_then(|reference| reference.stream.as_ref())
        {
            h = add(&h, stream)?;
        }
        h = add(&h, &prep.indicator_emb)?;
        if let Some(reference) = &prep.reference {
            h = add(&h, &reference.indicator)?;
        }

        let stack_layout = self.block_stack_layout();
        if let Some(train) = checkpoint {
            h = train.blocks(
                &self.layers,
                h,
                &adaln_input,
                &prep.cos,
                &prep.sin,
                attention_plan.budget,
            )?;
        } else if stack_layout.total_blocks() > 0 {
            let stack = MlxBlockStack::new(stack_layout)?;
            let default_cancel = CancelFlag::default();
            // A deferred/streamed transformer whose caller passes `block_window = None` defaults
            // to streaming rather than attempting resident execution over an empty/evicted stack.
            let effective_window = match block_window {
                Some(window) => Some(window),
                None if self.block_stream.is_some() => Some((
                    crate::memory_strategy::TRANSFORMER_WINDOW_SIZE as usize,
                    &default_cancel,
                )),
                None => None,
            };
            h = match effective_window {
                None => {
                    let mut hooks =
                        mlx_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
                    let (out, _) = stack.run_resident(
                        0,
                        &self.layers,
                        &BlockStackConfig::resident_default(),
                        attention_plan.cancel.unwrap_or(&default_cancel),
                        h,
                        &mut hooks,
                        |layer, hidden, _kv, _ctx| {
                            layer.forward_with_attention(
                                &hidden,
                                &prep.cos,
                                &prep.sin,
                                mask,
                                &adaln_input,
                                attention_plan,
                            )
                        },
                    )?;
                    out
                }
                Some((size, cancel)) => {
                    let stream = self.block_stream.as_ref().ok_or_else(|| {
                        Error::Unsupported(
                            "ideogram: bounded transformer residency requires a deferred/streamed transformer"
                                .to_owned(),
                        )
                    })?;
                    let streamed_cfg = BlockStackConfig::resident_default()
                        .with_window(Some(size))
                        .with_cancel_per_block(false);
                    let mut hooks =
                        mlx_gen::step_cache::StepCacheSingleBlockHooks::new(NoopBlockHooks);
                    let (out, _) = stack.run_streamed(
                        0,
                        &streamed_cfg,
                        cancel,
                        h,
                        &mut hooks,
                        || stream.open(),
                        |view, idx| stream.materialize(view, idx),
                        mlx_gen::exec_policy::materialize,
                        |layer, hidden, _kv, _ctx| {
                            layer.forward_with_attention(
                                &hidden,
                                &prep.cos,
                                &prep.sin,
                                mask,
                                &adaln_input,
                                attention_plan,
                            )
                        },
                    )?;
                    out
                }
            };
        }

        // 4.6 only uses the output image velocities. The final layer is token-local, so
        // discard the other rows after the last attention block and before projecting.
        if let ImageInput::Suffix { cond_tokens, .. } = &prep.image_input {
            h = split_sections(&h, &[*cond_tokens], 1)?.swap_remove(1);
        }
        // Final layer: scale = 1 + adaln(silu(c)); linear(layernorm_no_affine(h) · scale).
        let scale = self.final_adaln.forward(&silu(&adaln_input)?)?;
        let normed = layer_norm_no_affine(&h, self.final_norm_eps)?;
        let modulated = mlx_gen::nn::scale_modulate(&normed, &scale, false)?;
        let out = self.final_linear.forward(&modulated)?;
        Ok(out.as_dtype(mlx_rs::Dtype::Float32)?)
    }
}

/// Step-invariant conditioning for one guidance branch, built once per denoise (F-029 + F-151): the
/// MRoPE `(cos, sin)`, the image role `img_mask`, the projected+masked LLM conditioning stream
/// (`llm_stream`), and the image-indicator embedding (`indicator_emb`). None depend on `x`/`t`.
pub struct PreparedConditioning {
    cos: Array,
    sin: Array,
    image_input: ImageInput,
    llm_stream: Array,
    indicator_emb: Array,
    reference: Option<PreparedReference>,
}

struct PreparedReference {
    stream: Option<Array>,
    indicator: Array,
}

enum ImageInput {
    Masked(Array),
    Suffix { cond_tokens: i32, dtype: Dtype },
}

/// Adapter (LoRA) host map for the Ideogram 4 DiT — the key→`AdaptableLinear` resolution the shared
/// loader ([`mlx_gen::adapters::loader::apply_adapters_strict`]) walks after stripping the file's
/// namespace prefix (`diffusion_model.` for the ostris TurboTime LoRA / sd-scripts exports). The
/// per-layer modules (`layers.{i}.{attention.qkv, attention.o, feed_forward.w{1,2,3},
/// adaln_modulation}`) are the TurboTime targets; the globals are exposed for symmetry so a
/// full-surface Ideogram LoRA also resolves rather than failing the strict no-silent-drop apply.
impl AdaptableHost for Ideogram4Transformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // Per-block targets: `layers.{i}.…` → delegate to the indexed resident block or
            // deferred block stream slot.
            ["layers", idx, rest @ ..] => {
                if self.layers.is_empty() {
                    return self.block_stream.as_mut()?.adaptable_mut(path);
                }
                self.layers
                    .get_mut(idx.parse::<usize>().ok()?)?
                    .adaptable_mut(rest)
            }
            // Globals (not TurboTime targets; covered for a full-surface Ideogram LoRA).
            ["input_proj"] => Some(&mut self.input_proj),
            ["ref_latent_proj"] => self
                .reference
                .as_mut()
                .map(|reference| &mut reference.latent),
            ["llm_cond_proj"] => Some(&mut self.llm_cond_proj),
            ["t_embedding", "mlp_in"] => Some(&mut self.t_mlp_in),
            ["t_embedding", "mlp_out"] => Some(&mut self.t_mlp_out),
            ["adaln_proj"] => Some(&mut self.adaln_proj),
            ["final_layer", "adaln_modulation"] => Some(&mut self.final_adaln),
            ["final_layer", "linear"] => Some(&mut self.final_linear),
            _ => None,
        }
    }

    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        if matches!(path, ["layers", ..]) && self.layers.is_empty() {
            return self.block_stream.as_mut()?.adaptable_facts(path);
        }
        self.adaptable_mut(path).map(|lin| LinearFacts::of(lin))
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.layers.is_empty() {
            if let Some(stream) = &self.block_stream {
                out.extend(stream.adaptable_paths());
            }
        } else {
            for (i, layer) in self.layers.iter().enumerate() {
                out.extend(prefixed_paths(&format!("layers.{i}"), layer));
            }
        }
        if self.reference.is_some() {
            out.push("ref_latent_proj".to_owned());
        }
        out.extend(
            [
                "input_proj",
                "llm_cond_proj",
                "t_embedding.mlp_in",
                "t_embedding.mlp_out",
                "adaln_proj",
                "final_layer.adaln_modulation",
                "final_layer.linear",
            ]
            .into_iter()
            .map(String::from),
        );
        out
    }
}

/// From `indicator [B,L]`: `(llm_mask [B,L,1] f32, img_mask [B,L,1] f32, img_idx [B,L] i32)`.
/// `img_idx` = 1 at image tokens, 0 elsewhere (the `embed_image_indicator` lookup index).
fn role_tensors(indicator: &Array, b: i32, l: i32) -> Result<(Array, Array, Array)> {
    let ind = host_i32(indicator)?;
    let n = (b * l) as usize;
    let mut llm = vec![0f32; n];
    let mut img = vec![0f32; n];
    let mut idx = vec![0i32; n];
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
        Array::from_slice(&llm, &[b, l, 1]),
        Array::from_slice(&img, &[b, l, 1]),
        Array::from_slice(&idx, &[b, l]),
    ))
}

/// Additive attention mask `[B, 1, L, L]`: `0` where two tokens share a `segment_id`, `-inf`
/// otherwise (full bidirectional attention within a packed sample — not causal).
fn segment_mask(segment_ids: &Array, b: i32, l: i32) -> Result<Array> {
    let seg = host_i32(segment_ids)?;
    let (bu, lu) = (b as usize, l as usize);
    let mut data = vec![0f32; bu * lu * lu];
    for bi in 0..bu {
        for i in 0..lu {
            for j in 0..lu {
                if seg[bi * lu + i] != seg[bi * lu + j] {
                    data[(bi * lu + i) * lu + j] = f32::NEG_INFINITY;
                }
            }
        }
    }
    Ok(Array::from_slice(&data, &[b, 1, l, l]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::adapters::Adapter;
    use mlx_gen::attention::AttentionBudget;

    fn tiny_dit_cfg(num_layers: i32) -> Ideogram4DitConfig {
        Ideogram4DitConfig {
            emb_dim: 64,
            num_layers,
            num_heads: 2,
            head_dim: 32,
            mlp_dim: 128,
            adaln_dim: 64,
            in_channels: 64,
            llm_features_dim: 64,
            mrope_section: [4, 6, 6],
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
        }
    }

    fn det_tensor(shape: &[i32], seed: u32, scale: f32) -> Array {
        let len: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(1_597_334_677));
                let unit = ((x >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect();
        Array::from_slice(&data, shape)
    }

    fn det_ones(shape: &[i32]) -> Array {
        mlx_rs::ops::ones::<f32>(shape).unwrap()
    }

    fn write_tiny_dit_safetensors(
        path: &std::path::Path,
        cfg: &Ideogram4DitConfig,
        seed_offset: u32,
    ) {
        let e = cfg.emb_dim;
        let m = cfg.mlp_dim;
        let a = cfg.adaln_dim;
        let hd = cfg.head_dim;
        let in_ch = cfg.in_channels;
        let llm = cfg.llm_features_dim;
        // Xavier-scale (~1/sqrt(64) = 0.125) so sandwich RMSNorm outputs stay O(1) rather than
        // amplifying 1e-6 SDPA kernel rounding noise.
        let s = 0.125_f32;
        let mut tensors: Vec<(String, Array)> = vec![
            (
                "input_proj.weight".into(),
                det_tensor(&[e, in_ch], seed_offset + 1, s),
            ),
            (
                "input_proj.bias".into(),
                det_tensor(&[e], seed_offset + 2, s),
            ),
            ("llm_cond_norm.weight".into(), det_ones(&[llm])),
            (
                "llm_cond_proj.weight".into(),
                det_tensor(&[e, llm], seed_offset + 3, s),
            ),
            (
                "llm_cond_proj.bias".into(),
                det_tensor(&[e], seed_offset + 4, s),
            ),
            (
                "t_embedding.mlp_in.weight".into(),
                det_tensor(&[e, e], seed_offset + 5, s),
            ),
            (
                "t_embedding.mlp_in.bias".into(),
                det_tensor(&[e], seed_offset + 6, s),
            ),
            (
                "t_embedding.mlp_out.weight".into(),
                det_tensor(&[e, e], seed_offset + 7, s),
            ),
            (
                "t_embedding.mlp_out.bias".into(),
                det_tensor(&[e], seed_offset + 8, s),
            ),
            (
                "adaln_proj.weight".into(),
                det_tensor(&[a, e], seed_offset + 9, s),
            ),
            (
                "adaln_proj.bias".into(),
                det_tensor(&[a], seed_offset + 10, s),
            ),
            (
                "embed_image_indicator.weight".into(),
                det_tensor(&[2, e], seed_offset + 11, s),
            ),
            (
                "final_layer.adaln_modulation.weight".into(),
                det_tensor(&[e, a], seed_offset + 12, s),
            ),
            (
                "final_layer.adaln_modulation.bias".into(),
                det_tensor(&[e], seed_offset + 13, s),
            ),
            (
                "final_layer.linear.weight".into(),
                det_tensor(&[in_ch, e], seed_offset + 14, s),
            ),
            (
                "final_layer.linear.bias".into(),
                det_tensor(&[in_ch], seed_offset + 15, s),
            ),
        ];

        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            let b = seed_offset + 100 + (i as u32) * 20;
            tensors.push((
                format!("{p}.attention.qkv.weight"),
                det_tensor(&[3 * e, e], b, s),
            ));
            tensors.push((
                format!("{p}.attention.o.weight"),
                det_tensor(&[e, e], b + 1, s),
            ));
            tensors.push((format!("{p}.attention.norm_q.weight"), det_ones(&[hd])));
            tensors.push((format!("{p}.attention.norm_k.weight"), det_ones(&[hd])));
            tensors.push((
                format!("{p}.feed_forward.w1.weight"),
                det_tensor(&[m, e], b + 2, s),
            ));
            tensors.push((
                format!("{p}.feed_forward.w2.weight"),
                det_tensor(&[e, m], b + 3, s),
            ));
            tensors.push((
                format!("{p}.feed_forward.w3.weight"),
                det_tensor(&[m, e], b + 4, s),
            ));
            tensors.push((format!("{p}.attention_norm1.weight"), det_ones(&[e])));
            tensors.push((format!("{p}.attention_norm2.weight"), det_ones(&[e])));
            tensors.push((format!("{p}.ffn_norm1.weight"), det_ones(&[e])));
            tensors.push((format!("{p}.ffn_norm2.weight"), det_ones(&[e])));
            tensors.push((
                format!("{p}.adaln_modulation.weight"),
                det_tensor(&[4 * e, a], b + 5, s),
            ));
            tensors.push((
                format!("{p}.adaln_modulation.bias"),
                det_tensor(&[4 * e], b + 6, s),
            ));
        }

        crate::residency::save_test_safetensors(path, &tensors).unwrap();
    }

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        a.subtract(b)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>()
    }

    struct SyntheticInputs {
        llm: Array,
        x: Array,
        t: Array,
        pos_ids: Array,
        indicator: Array,
    }

    fn make_inputs(cfg: &Ideogram4DitConfig) -> SyntheticInputs {
        let txt_len = 4;
        let img_len = 8;
        let seq = txt_len + img_len;
        let llm = det_tensor(&[1, seq, cfg.llm_features_dim], 71, 0.25);
        let x = det_tensor(&[1, seq, cfg.in_channels], 72, 0.25);
        let t = Array::from_slice(&[0.5_f32], &[1]);
        let mut pos = Vec::with_capacity((seq * 3) as usize);
        let mut ind = Vec::with_capacity(seq as usize);
        for i in 0..txt_len {
            pos.extend_from_slice(&[i, i, i]);
            ind.push(LLM_TOKEN_INDICATOR);
        }
        for i in 0..img_len {
            pos.extend_from_slice(&[txt_len, i / 4, i % 4]);
            ind.push(OUTPUT_IMAGE_INDICATOR);
        }
        SyntheticInputs {
            llm,
            x,
            t,
            pos_ids: Array::from_slice(&pos, &[1, seq, 3]),
            indicator: Array::from_slice(&ind, &[1, seq]),
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ideogram_4_quality_optimized_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_dit_cfg(4);
        let cond_path = tmp.path().join("cond.safetensors");
        let uncond_path = tmp.path().join("uncond.safetensors");
        write_tiny_dit_safetensors(&cond_path, &cfg, 0);
        write_tiny_dit_safetensors(&uncond_path, &cfg, 1000);

        let load_pair = |streamed: bool| -> (Ideogram4Transformer, Ideogram4Transformer) {
            let cw = Weights::from_file(&cond_path).unwrap();
            let uw = Weights::from_file(&uncond_path).unwrap();
            if streamed {
                (
                    Ideogram4Transformer::from_weights_streamed(
                        &cw,
                        WeightsSource::File(cond_path.clone()),
                        "",
                        &cfg,
                    )
                    .unwrap(),
                    Ideogram4Transformer::from_weights_streamed(
                        &uw,
                        WeightsSource::File(uncond_path.clone()),
                        "",
                        &cfg,
                    )
                    .unwrap(),
                )
            } else {
                (
                    Ideogram4Transformer::from_weights(&cw, "", &cfg).unwrap(),
                    Ideogram4Transformer::from_weights(&uw, "", &cfg).unwrap(),
                )
            }
        };

        let (mut cond_res, mut uncond_res) = load_pair(false);
        let (mut cond_str, mut uncond_str) = load_pair(true);
        assert!(!cond_res.has_block_stream());
        assert!(cond_str.has_block_stream());
        assert!(uncond_str.has_block_stream());
        assert!(!cond_str.is_quantized());

        let inp = make_inputs(&cfg);
        let prep = |m: &Ideogram4Transformer| {
            m.prepare(&inp.llm, &inp.pos_ids, &inp.indicator, 1, 12)
                .unwrap()
        };
        let prep_c_res = prep(&cond_res);
        let prep_u_res = prep(&uncond_res);
        let prep_c_str = prep(&cond_str);
        let prep_u_str = prep(&uncond_str);

        let guidance = 7.0_f32;
        let run_cfg = |c: &Ideogram4Transformer,
                       u: &Ideogram4Transformer,
                       pc: &PreparedConditioning,
                       pu: &PreparedConditioning,
                       attn: AttentionPlan<'_>,
                       win: Option<(usize, &CancelFlag)>|
         -> Array {
            let vc = c
                .forward_prepared_with_options(&inp.x, &inp.t, pc, None, attn, win)
                .unwrap();
            let vu = u
                .forward_prepared_with_options(&inp.x, &inp.t, pu, None, attn, win)
                .unwrap();
            let diff = vc.subtract(&vu).unwrap();
            add(&vu, multiply(&diff, Array::from_f32(guidance)).unwrap()).unwrap()
        };

        let cancel = CancelFlag::default();
        // Score budget 96 over (B=1, H=2, Sq=12, Sk=12) => 4 query rows per chunk (3 real chunks).
        let budget = AttentionBudget::from_score_elements(96, true);
        assert_eq!(budget.query_block(1, cfg.num_heads, 12, 12), 4);
        let chunked = AttentionPlan::budgeted(budget).with_cancel(&cancel);

        let res_v = run_cfg(
            &cond_res,
            &uncond_res,
            &prep_c_res,
            &prep_u_res,
            AttentionPlan::UNBOUNDED,
            None,
        );
        let str_unbounded_v = run_cfg(
            &cond_str,
            &uncond_str,
            &prep_c_str,
            &prep_u_str,
            AttentionPlan::UNBOUNDED,
            Some((1, &cancel)),
        );
        let stream_only_diff = max_abs_diff(&res_v, &str_unbounded_v);
        assert!(
            stream_only_diff < 1e-4,
            "ideogram_4 quality resident vs streamed-only (unbounded attn) diverged: max|delta|={stream_only_diff:.3e}"
        );
        for window_size in [
            1usize,
            crate::memory_strategy::TRANSFORMER_WINDOW_SIZE as usize,
        ] {
            let opt_v = run_cfg(
                &cond_str,
                &uncond_str,
                &prep_c_str,
                &prep_u_str,
                chunked,
                Some((window_size, &cancel)),
            );
            let diff = max_abs_diff(&res_v, &opt_v);
            assert!(
                diff < 1e-4,
                "ideogram_4 quality resident vs optimized (window={window_size}) diverged: max|delta|={diff:.3e}"
            );
        }

        // `block_window = None` on a streamed Ideogram4Transformer must default to streaming
        // (never eager-materialize or skip blocks).
        let default_win_v = run_cfg(
            &cond_str,
            &uncond_str,
            &prep_c_str,
            &prep_u_str,
            chunked,
            None,
        );
        let default_diff = max_abs_diff(&res_v, &default_win_v);
        assert!(
            default_diff < 1e-4,
            "ideogram_4 streamed block_window=None diverged: max|delta|={default_diff:.3e}"
        );

        // Quantized streamed parity & `is_quantized()`
        cond_res.quantize(8).unwrap();
        uncond_res.quantize(8).unwrap();
        cond_str.quantize(8).unwrap();
        uncond_str.quantize(8).unwrap();
        assert!(cond_res.is_quantized());
        assert!(
            cond_str.is_quantized() && uncond_str.is_quantized(),
            "streamed Ideogram4Transformer must report is_quantized() after quantize(8)"
        );
        let prep_c_res_q = prep(&cond_res);
        let prep_u_res_q = prep(&uncond_res);
        let prep_c_str_q = prep(&cond_str);
        let prep_u_str_q = prep(&uncond_str);
        let res_q8 = run_cfg(
            &cond_res,
            &uncond_res,
            &prep_c_res_q,
            &prep_u_res_q,
            AttentionPlan::UNBOUNDED,
            None,
        );
        let opt_q8 = run_cfg(
            &cond_str,
            &uncond_str,
            &prep_c_str_q,
            &prep_u_str_q,
            chunked,
            Some((1, &cancel)),
        );
        let q8_diff = max_abs_diff(&res_q8, &opt_q8);
        assert!(
            q8_diff < 1e-3,
            "ideogram_4 quality Q8 resident vs optimized diverged: max|delta|={q8_diff:.3e}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::model::tests::ideogram_4_quality_optimized_parity"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ideogram_4_turbo_lora_optimized_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_dit_cfg(4);
        let cond_path = tmp.path().join("turbo_cond.safetensors");
        write_tiny_dit_safetensors(&cond_path, &cfg, 2000);

        let w_res = Weights::from_file(&cond_path).unwrap();
        let w_str = Weights::from_file(&cond_path).unwrap();
        let mut res = Ideogram4Transformer::from_weights(&w_res, "", &cfg).unwrap();
        let mut streamed = Ideogram4Transformer::from_weights_streamed(
            &w_str,
            WeightsSource::File(cond_path.clone()),
            "",
            &cfg,
        )
        .unwrap();

        let inp = make_inputs(&cfg);
        let cancel = CancelFlag::default();
        // Score budget 96 over (B=1, H=2, Sq=12, Sk=12) => 4 query rows per chunk (3 real chunks).
        let budget = AttentionBudget::from_score_elements(96, true);
        assert_eq!(budget.query_block(1, cfg.num_heads, 12, 12), 4);
        let chunked = AttentionPlan::budgeted(budget).with_cancel(&cancel);

        // Baseline output before installing synthetic TurboTime LoRA.
        let prep = |m: &Ideogram4Transformer| {
            m.prepare(&inp.llm, &inp.pos_ids, &inp.indicator, 1, 12)
                .unwrap()
        };
        let prep_base = prep(&streamed);
        let base_out = streamed
            .forward_prepared_with_options(
                &inp.x,
                &inp.t,
                &prep_base,
                None,
                chunked,
                Some((1, &cancel)),
            )
            .unwrap();

        // Install synthetic TurboTime LoRA across all 4 layers (attention + FFN + AdaLN) on BOTH
        // resident and streamed hosts.
        let install_turbo_lora = |host: &mut Ideogram4Transformer| {
            let e = cfg.emb_dim;
            let m = cfg.mlp_dim;
            let a = cfg.adaln_dim;
            let rank = 2;
            let specs: [(&[&str], i32, i32, u32); 6] = [
                (&["attention", "qkv"], 3 * e, e, 1),
                (&["attention", "o"], e, e, 2),
                (&["feed_forward", "w1"], m, e, 3),
                (&["feed_forward", "w2"], e, m, 4),
                (&["feed_forward", "w3"], m, e, 5),
                (&["adaln_modulation"], 4 * e, a, 6),
            ];
            for layer in 0..cfg.num_layers as usize {
                let idx_str = layer.to_string();
                for (leaf, out_dim, in_dim, tag) in specs {
                    let mut path = vec!["layers", idx_str.as_str()];
                    path.extend_from_slice(leaf);
                    let lora_a = det_tensor(&[in_dim, rank], 5000 + layer as u32 * 30 + tag, 0.12);
                    let lora_b = det_tensor(&[rank, out_dim], 6000 + layer as u32 * 30 + tag, 0.12);
                    host.adaptable_mut(&path)
                        .unwrap_or_else(|| panic!("missing adapter slot {:?}", path))
                        .set_adapters(vec![Adapter::Lora {
                            a: lora_a,
                            b: lora_b,
                            scale: crate::config::TURBO_LORA_SCALE,
                        }]);
                }
            }
        };

        install_turbo_lora(&mut res);
        install_turbo_lora(&mut streamed);

        let prep_res = prep(&res);
        let prep_str = prep(&streamed);
        let res_lora = res
            .forward_prepared_with_options(
                &inp.x,
                &inp.t,
                &prep_res,
                None,
                AttentionPlan::UNBOUNDED,
                None,
            )
            .unwrap();
        let opt_lora = streamed
            .forward_prepared_with_options(
                &inp.x,
                &inp.t,
                &prep_str,
                None,
                chunked,
                Some((1, &cancel)),
            )
            .unwrap();
        let diff = max_abs_diff(&res_lora, &opt_lora);
        assert!(
            diff < 1e-4,
            "ideogram_4_turbo resident+LoRA vs streamed+LoRA diverged: max|delta|={diff:.3e}"
        );
        assert!(
            max_abs_diff(&base_out, &opt_lora) > 1e-4,
            "TurboTime LoRA residuals must visibly affect streamed block outputs"
        );

        // Production load order: quantize(8) BEFORE installing TurboTime LoRA.
        let w_res_q = Weights::from_file(&cond_path).unwrap();
        let w_str_q = Weights::from_file(&cond_path).unwrap();
        let mut res_q = Ideogram4Transformer::from_weights(&w_res_q, "", &cfg).unwrap();
        let mut str_q = Ideogram4Transformer::from_weights_streamed(
            &w_str_q,
            WeightsSource::File(cond_path),
            "",
            &cfg,
        )
        .unwrap();
        res_q.quantize(8).unwrap();
        str_q.quantize(8).unwrap();
        assert!(res_q.is_quantized() && str_q.is_quantized());
        install_turbo_lora(&mut res_q);
        install_turbo_lora(&mut str_q);

        let prep_res_q = prep(&res_q);
        let prep_str_q = prep(&str_q);
        let res_q_out = res_q
            .forward_prepared_with_options(
                &inp.x,
                &inp.t,
                &prep_res_q,
                None,
                AttentionPlan::UNBOUNDED,
                None,
            )
            .unwrap();
        let opt_q_out = str_q
            .forward_prepared_with_options(
                &inp.x,
                &inp.t,
                &prep_str_q,
                None,
                chunked,
                Some((1, &cancel)),
            )
            .unwrap();
        let q_diff = max_abs_diff(&res_q_out, &opt_q_out);
        assert!(
            q_diff < 1e-3,
            "ideogram_4_turbo Q8+LoRA resident vs streamed diverged: max|delta|={q_diff:.3e}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::model::tests::ideogram_4_turbo_lora_optimized_parity"
        );
    }
}
