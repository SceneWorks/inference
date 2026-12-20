//! The H3 condition-encoder forward backed by [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`]:
//! token embedding → causal Qwen3-VL-32B decoder layers (`0..select_hidden`) → the hidden state
//! at [`SELECT_HIDDEN`](super::SELECT_HIDDEN). That `[B, L, 5120]` tensor is the `context` the
//! H3 DiT consumes, **one row per presentation token, none dropped** — the reference applies no
//! chat template, so there is no prefix to slice (sc-18741; see
//! [`APPLIES_CHAT_TEMPLATE`](super::tokenizer::APPLIES_CHAT_TEMPLATE)).
//!
//! # The off-by-one, stated once
//!
//! HF `output_hidden_states` indexing: `hidden_states[k]` is the state **after running `k` decoder
//! layers**, so `hidden_states[0]` is the raw embedding and `hidden_states[50]` — the card's "50th
//! layer" — is the OUTPUT of 0-indexed layer **49**. This encoder therefore:
//!
//! - loads and runs layers `0..=49` only (50 of the checkpoint's 64, via `EncoderLoadOptions`);
//! - never applies the final `norm` (`FinalNormPolicy::None`);
//! - never loads `lm_head`.

use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype, StreamOrDevice};

use mlx_gen::nn::build_mask;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::Architecture;
use mlx_llm::core_llm::ComputePrecision;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::QuantSpec;
use mlx_llm::{
    CausalLm, DeepStackFeatures, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine,
    TapMaskMode, TapPolicy, TapPositions,
};

use super::{join_key, MiniMaxH3TeConfig, GROUP_SIZE, SPATIAL_MERGE};

/// The two vision-grounded routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroundedRoute {
    /// `fl2va` — keyframes only, so `<|image_pad|>` alone.
    Fl2va,
    /// `ref2va` — image *and* video references, so both pads.
    Ref2va,
}

impl GroundedRoute {
    /// The route name, used when a whole context comes back degenerate.
    fn context_label(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va",
            Self::Ref2va => "ref2va",
        }
    }

    /// The route name at the token-embedding stage — the sc-17153 detection point.
    fn embed_label(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va token embedding",
            Self::Ref2va => "ref2va token embedding",
        }
    }
}

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("minimax-h3 te: {other}")),
    }
}

fn h3_tap_policy(out_layer: usize) -> TapPolicy {
    TapPolicy::blocks(vec![out_layer])
        .with_final_norm(FinalNormPolicy::None)
        .with_combine(TapCombine::Single)
        .with_mask_mode(TapMaskMode::CausalWithPadding)
}

fn h3_model_config(cfg: &MiniMaxH3TeConfig) -> ModelConfig {
    ModelConfig {
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_layers: cfg.num_layers as usize,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
        vocab_size: cfg.vocab_size,
        rms_norm_eps: cfg.rms_norm_eps,
        rope_theta: cfg.rope_theta,
        rope_scaling: None,
        tie_word_embeddings: false,
        architecture: Architecture::Qwen3Vl,
        max_position_embeddings: 262_144,
        quantization: None,
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: None,
        partial_rotary_factor: 1.0,
        mla: None,
        yarn: None,
        mrope_section: Some(cfg.mrope_section),
        uniform_sliding: None,
        gemma4: None,
        quantization_overrides: Default::default(),
        activation_role: ActivationRole::LlmDecode,
    }
}

/// Inspect the 7 linear projections of every loaded layer `0..=out_layer` in `w` and verify they
/// share one uniform quantization bit width (or are all dense).
fn inspect_packed_bits(
    w: &Weights,
    prefix: &str,
    out_layer: usize,
) -> std::result::Result<Option<i32>, String> {
    const PROJS: [&str; 7] = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    let mut seen_layer: Option<Option<i32>> = None;
    for i in 0..=out_layer {
        let lp = join_key(prefix, &format!("layers.{i}"));
        let mut layer_bits: Option<Option<i32>> = None;
        for proj in PROJS {
            let base = join_key(&lp, proj);
            let scales_key = format!("{base}.scales");
            let bits = if w.keys().any(|k| k == scales_key) {
                let wq = w.get(&format!("{base}.weight"));
                let sc = w.get(&scales_key);
                match (wq, sc) {
                    (Some(wq), Some(sc)) => mlx_gen::quant::packed_bits(wq, sc, GROUP_SIZE).ok(),
                    _ => None,
                }
            } else {
                None
            };
            match layer_bits {
                None => layer_bits = Some(bits),
                Some(first) if first != bits => {
                    return Err(format!(
                        "minimax-h3 te: layer {i} {proj} is {bits:?}-bit but earlier projection \
                         is {first:?}-bit — the staged tier mixes quantization widths"
                    ));
                }
                Some(_) => {}
            }
        }
        let bits = layer_bits.flatten();
        match seen_layer {
            None => seen_layer = Some(bits),
            Some(first) if first != bits => {
                return Err(format!(
                    "minimax-h3 te: layer {i} is {bits:?}-bit but layer 0 is {first:?}-bit — \
                     the staged tier mixes quantization widths"
                ));
            }
            Some(_) => {}
        }
    }
    Ok(seen_layer.flatten())
}

/// Returns true iff `key` belongs to the exact Qwen3-VL subset loaded for `prefix` and
/// `0..=out_layer` (`embed_tokens` + layers `0..=out_layer`; excludes unused tail layers,
/// `norm`, `lm_head`, and `model.visual.*`).
fn is_h3_encoder_key(prefix: &str, out_layer: usize, key: &str) -> bool {
    let rest = if prefix.is_empty() {
        key
    } else {
        let Some(r) = key.strip_prefix(prefix).and_then(|s| s.strip_prefix('.')) else {
            return false;
        };
        r
    };
    if let Some(leaf) = rest.strip_prefix("embed_tokens.") {
        return matches!(leaf, "weight" | "scales" | "biases");
    }
    let Some(after_layers) = rest.strip_prefix("layers.") else {
        return false;
    };
    let Some((idx_str, _)) = after_layers.split_once('.') else {
        return false;
    };
    let Ok(idx) = idx_str.parse::<usize>() else {
        return false;
    };
    idx <= out_layer
}

/// MiniMax-H3's Qwen3-VL-32B condition encoder, backed by [`mlx_llm::CausalLm`].
pub struct MiniMaxH3TextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
    /// Number of loaded/tapped decoder layers (`select_hidden`, 50 shipped).
    loaded_layers: usize,
    /// The per-step block window. `None` runs the resident stack (or refuses on a deferred load
    /// until [`Self::set_block_window`] is called).
    window: Option<mlx_gen::block_residency::BlockPlan>,
    /// Checked at every window boundary — the only cancellation point inside one encoder forward.
    window_cancel: mlx_gen::CancelFlag,
    image_token_id: i32,
    /// `<|video_pad|>` — the pad a `ref2va` **video** reference's blocks occupy. `fl2va` never
    /// emits one, which is why the base grounded path scans for `image_token_id` alone.
    video_token_id: i32,
    mrope_section: [i32; 3],
    /// Uniform quantization width across loaded layers (`Ok(Some(bits))`, `Ok(None)` for dense /
    /// deferred, or `Err(msg)` if a resident tier mixed widths across layers).
    packed_bits_state: std::result::Result<Option<i32>, String>,
}

impl MiniMaxH3TextEncoder {
    /// Load from the `text_encoder` weights under `prefix` (normally
    /// [`LM_PREFIX`](super::LM_PREFIX) = `"model.language_model"`):
    /// `{prefix}.embed_tokens.weight` and `{prefix}.layers.{i}.…` for `i` in `0..select_hidden`.
    ///
    /// Deliberately loads **only** the layers it will run — `{prefix}.norm.weight`, layers
    /// `select_hidden..num_layers` and `lm_head.weight` are never touched.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &MiniMaxH3TeConfig) -> Result<Self> {
        let out_layer = cfg.out_layer()?;
        if out_layer as i32 >= cfg.num_layers {
            return Err(Error::Msg(format!(
                "minimax-h3 te: select_hidden {} needs layer {out_layer} but the encoder has {} \
                 layers",
                cfg.select_hidden, cfg.num_layers
            )));
        }

        let packed_bits_state = inspect_packed_bits(w, prefix, out_layer);
        let policy = h3_tap_policy(out_layer);
        let model_cfg = h3_model_config(cfg);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers as usize)
            .map_err(|e| Error::Msg(format!("minimax-h3 te: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32)
            .with_cpu_pinned_embeddings(true);

        let llm_weights = w
            .select_renamed(|k| is_h3_encoder_key(prefix, out_layer, k).then(|| k.to_string()))
            .into_language_weights();
        // LOAD-BEARING (sc-23402): evaluate + GPU-verify the read set before any forward.
        w.materialize_accessed()?;

        let lm =
            CausalLm::from_weights_with_options(&llm_weights, prefix, model_cfg, None, &options)
                .map_err(from_llm)?;

        Ok(Self {
            lm,
            policy,
            loaded_layers: out_layer + 1,
            window: None,
            window_cancel: mlx_gen::CancelFlag::default(),
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            mrope_section: cfg.mrope_section,
            packed_bits_state,
        })
    }

    /// **The rung-4 loader** (sc-18662): load only `embed_tokens` and defer the 50 decoder layers
    /// via [`mlx_llm::CausalLm::from_source_sequential`] with `cpu_pinned_embeddings = true`.
    pub fn from_dir_deferred(
        dir: impl AsRef<std::path::Path>,
        prefix: &str,
        cfg: &MiniMaxH3TeConfig,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        if !dir.join("config.json").is_file() {
            return Err(Error::Msg(format!(
                "minimax-h3 te stream: {} has no config.json; a window cannot verify the tier it is \
                 re-opening",
                dir.display()
            )));
        }
        let out_layer = cfg.out_layer()?;
        if out_layer as i32 >= cfg.num_layers {
            return Err(Error::Msg(format!(
                "minimax-h3 te: select_hidden {} needs layer {out_layer} but the encoder has {} \
                 layers",
                cfg.select_hidden, cfg.num_layers
            )));
        }

        let policy = h3_tap_policy(out_layer);
        let model_cfg = h3_model_config(cfg);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers as usize)
            .map_err(|e| Error::Msg(format!("minimax-h3 te: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32)
            .with_cpu_pinned_embeddings(true);

        let lm = CausalLm::from_source_sequential(
            mlx_llm::residency::WeightsSource::from_path(dir),
            prefix,
            model_cfg,
            None,
            1,
            &options,
        )
        .map_err(from_llm)?;
        // Force GPU coherence verification on the resident embedding sources before returning
        // (sc-17153 / sc-23402).
        mlx_gen::coherence::verify_gpu_view(lm.token_embedding_sources())?;

        Ok(Self {
            lm,
            policy,
            loaded_layers: out_layer + 1,
            window: None,
            window_cancel: mlx_gen::CancelFlag::default(),
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            mrope_section: cfg.mrope_section,
            packed_bits_state: Ok(None),
        })
    }

    /// Select the per-step block window for a deferred load. `window` blocks materialized at once;
    /// `1` is the floor.
    pub fn set_block_window(&mut self, window: usize, cancel: mlx_gen::CancelFlag) -> Result<()> {
        if !self.is_deferred() {
            return Err(Error::Msg(
                "minimax-h3 te: a block window was set on a RESIDENT encoder; load with \
                 `from_dir_deferred` for rung 4"
                    .into(),
            ));
        }
        let plan = mlx_gen::block_residency::BlockPlan::new(self.loaded_layers, window)?;
        self.lm.set_stream_window_size(window);
        self.window = Some(plan);
        self.window_cancel = cancel;
        Ok(())
    }

    /// Whether this load defers layer materialization.
    pub fn is_deferred(&self) -> bool {
        self.lm.stream_window_size().is_some()
    }

    /// Layers currently materialized. `0` under a deferred load — the residency claim.
    pub fn resident_layers(&self) -> usize {
        if self.is_deferred() {
            0
        } else {
            self.loaded_layers
        }
    }

    /// The block window in force, or `None` on a resident stack.
    pub fn block_window(&self) -> Option<&mlx_gen::block_residency::BlockPlan> {
        self.window.as_ref()
    }

    /// The token-embedding lookup, screened — **this is the sc-17153 detection point.**
    fn embed_screened(&self, producer: &'static str, input_ids: &Array) -> Result<Array> {
        let cpu = StreamOrDevice::cpu();
        let reference = self.lm.embed_on_cpu(input_ids).map_err(from_llm)?;
        if let Some(defect) = super::degeneracy::inspect_conditioning_on(producer, &reference, cpu)?
        {
            return Err(Error::Msg(format!(
                "CPU token-embedding lookup is invalid; this is not a GPU-only visibility \
                 disagreement. Check the loaded weights and token IDs. {defect}"
            )));
        }
        let before = mlx_gen::coherence::retries();
        mlx_gen::coherence::verify_gpu_view(self.lm.token_embedding_sources())?;
        let retries = mlx_gen::coherence::retries().saturating_sub(before);
        if retries != 0 {
            eprintln!(
                "minimax-h3 {producer}: GPU weight visibility recovered after {retries} \
                 verification retries (sc-23053); generation has not been retried"
            );
        }
        let hidden = self.lm.embed(input_ids).map_err(from_llm)?;
        super::degeneracy::refuse_if_degenerate(producer, &hidden)?;
        Ok(hidden)
    }

    /// The screened token-embedding lookup on its own — `embed_screened` for the `ref2va` route,
    /// without the splice or the decoder walk.
    pub fn screened_ref2va_token_embedding(&self, input_ids: &Array) -> Result<Array> {
        self.embed_screened(GroundedRoute::Ref2va.embed_label(), input_ids)
    }

    /// Check deferred-vs-resident window invariants before entering `encode_taps_from_embeds`.
    fn check_residency_window(&self) -> Result<Option<&mlx_gen::CancelFlag>> {
        match (self.is_deferred(), &self.window) {
            (false, None) => Ok(None),
            (true, Some(_)) => Ok(Some(&self.window_cancel)),
            (true, None) => Err(Error::Msg(
                "minimax-h3 te: a deferred encoder has no block window; call `set_block_window` \
                 before the forward, or load resident"
                    .into(),
            )),
            (false, Some(_)) => Err(Error::Msg(
                "minimax-h3 te: a resident encoder carries a block window; it would bound nothing"
                    .into(),
            )),
        }
    }

    /// How many decoder layers were actually loaded — `select_hidden`, not `num_layers`.
    pub fn num_loaded_layers(&self) -> usize {
        self.loaded_layers
    }

    /// Quantize the token table + every loaded projection in place. Norms stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let spec = QuantSpec {
            bits,
            group_size: GROUP_SIZE,
            grid: Default::default(),
        };
        self.lm
            .quantize_in_place(spec, true, true)
            .map_err(from_llm)?;
        if !self.is_deferred() {
            self.packed_bits_state = Ok(Some(bits));
        }
        Ok(())
    }

    /// The bit width every packed projection in this encoder was built at, or `None` if it loaded
    /// dense (or deferred). Errors if layers disagree on quantization width.
    pub fn packed_bits(&self) -> Result<Option<i32>> {
        self.packed_bits_state.clone().map_err(Error::Msg)
    }

    /// `true` when the encoder's projections loaded packed rather than dense.
    pub fn is_quantized(&self) -> Result<bool> {
        Ok(self.packed_bits()?.is_some())
    }

    /// `true` when the token table loaded packed.
    pub fn token_table_is_quantized(&self) -> bool {
        self.lm.probe_quant_embed().is_some()
    }

    /// Device bytes this encoder currently holds resident (packed triples as stored; streamed
    /// stacks contribute only their resident token table).
    pub fn nbytes(&self) -> usize {
        self.lm.resident_nbytes()
    }

    /// Text-only (t2va) conditioning. `input_ids` / `attention_mask`: `[b, s]` int32. Returns the
    /// DiT context `[b, s, hidden]` — one row per presentation token.
    pub fn forward(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        let cancel = self.check_residency_window()?;
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        let mask = build_mask(attention_mask, b, s)?;
        let hidden = self.embed_screened("t2va token embedding", input_ids)?;

        let llm_cancel = cancel.map(mlx_gen::CancelFlag::to_llm);
        let context = self
            .lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Additive(&mask),
                None,
                llm_cancel.as_ref(),
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)?;
        super::degeneracy::refuse_if_degenerate("t2va", &context)?;
        Ok(context)
    }

    /// **Vision-grounded** conditioning (the fl2va / Ref2VA image path): run the encoder with each
    /// reference's tower features spliced over its `<|image_pad|>` block and 3-D interleaved MRoPE
    /// positions.
    pub fn forward_with_images(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        image_embeds: &[Array],
        deepstack: &[Vec<Array>],
        grids: &[[i32; 3]],
    ) -> Result<Array> {
        self.forward_grounded(
            GroundedRoute::Fl2va,
            input_ids,
            attention_mask,
            image_embeds,
            deepstack,
            grids,
        )
    }

    /// The **`ref2va`** grounded forward: splice reference features into runs of *both*
    /// `<|image_pad|>` and `<|video_pad|>`.
    pub fn forward_with_references(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        embeds: &[Array],
        deepstack: &[Vec<Array>],
        grids: &[[i32; 3]],
    ) -> Result<Array> {
        self.forward_grounded(
            GroundedRoute::Ref2va,
            input_ids,
            attention_mask,
            embeds,
            deepstack,
            grids,
        )
    }

    fn forward_grounded(
        &self,
        route: GroundedRoute,
        input_ids: &Array,
        attention_mask: &Array,
        image_embeds: &[Array],
        deepstack: &[Vec<Array>],
        grids: &[[i32; 3]],
    ) -> Result<Array> {
        let cancel = self.check_residency_window()?;
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        let ids_arr = input_ids.as_dtype(Dtype::Int32)?;
        let ids: Vec<i32> = ids_arr.as_slice::<i32>().to_vec();

        let image_only = [self.image_token_id];
        let image_and_video = [self.image_token_id, self.video_token_id];
        let pad_ids: &[i32] = match route {
            GroundedRoute::Fl2va => &image_only,
            GroundedRoute::Ref2va => &image_and_video,
        };

        let runs = image_token_runs(&ids, pad_ids, s);
        if runs.is_empty() {
            return Err(Error::Msg(
                "minimax-h3 te (grounded): prompt has no vision-pad tokens".into(),
            ));
        }
        if runs.len() != image_embeds.len() || runs.len() != grids.len() {
            return Err(Error::Msg(format!(
                "minimax-h3 te (grounded): {} vision-pad run(s) but {} embeds / {} grids",
                runs.len(),
                image_embeds.len(),
                grids.len()
            )));
        }

        // SCREENED BEFORE THE SPLICE.
        let mut hidden = self.embed_screened(route.embed_label(), input_ids)?;
        let dt = hidden.dtype();
        for (&(start, end), emb) in runs.iter().zip(image_embeds) {
            let img = emb.expand_dims(0)?.as_dtype(dt)?;
            hidden = replace_seq(&hidden, &img, start, end)?;
        }

        let (pt, ph, pw) = mrope_positions_multi(&ids, pad_ids, grids);
        let mask = build_mask(attention_mask, b, s)?;

        // DeepStack features: concatenate per-reference taps along axis 0 in sequence order,
        // matching `visual_pos_mask` (true on every vision-pad run).
        let visual_pos_mask: Vec<bool> = ids.iter().map(|id| pad_ids.contains(id)).collect();
        let max_ds_depth = deepstack.iter().map(Vec::len).max().unwrap_or(0);
        let mut ds_layers = Vec::with_capacity(max_ds_depth);
        for layer_idx in 0..max_ds_depth {
            let mut parts: Vec<Array> = Vec::with_capacity(runs.len());
            for (&(start, end), ds_img) in runs.iter().zip(deepstack) {
                if let Some(feat) = ds_img.get(layer_idx) {
                    parts.push(feat.as_dtype(dt)?);
                } else {
                    parts.push(
                        mlx_rs::ops::zeros::<f32>(&[end - start, self.lm.config().hidden_size])?
                            .as_dtype(dt)?,
                    );
                }
            }
            let refs: Vec<&Array> = parts.iter().collect();
            ds_layers.push(concatenate_axis(&refs, 0)?);
        }
        let ds_opt = (!ds_layers.is_empty()).then_some(DeepStackFeatures {
            visual_pos_mask: &visual_pos_mask,
            features: &ds_layers,
        });

        let llm_cancel = cancel.map(mlx_gen::CancelFlag::to_llm);
        let sections = [
            self.mrope_section[0] as usize,
            self.mrope_section[1] as usize,
            self.mrope_section[2] as usize,
        ];
        let context = self
            .lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::MropeInterleaved {
                    positions: [&pt, &ph, &pw],
                    sections: Some(sections),
                },
                AttnMask::Additive(&mask),
                ds_opt,
                llm_cancel.as_ref(),
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)?;
        super::degeneracy::refuse_if_degenerate(route.context_label(), &context)?;
        Ok(context)
    }
}

// ── Vision-grounded helpers ──────────────────────────────────────────────────────────────────────

/// Replace `x[:, start:end, :]` with `repl` by concatenating the surrounding contiguous splits.
fn replace_seq(x: &Array, repl: &Array, start: i32, end: i32) -> Result<Array> {
    let mut parts = x.split_axis(&[start, end], 1)?;
    let after = parts.swap_remove(2);
    let before = parts.swap_remove(0);
    Ok(concatenate_axis(&[&before, repl, &after], 1)?)
}

/// Contiguous runs of `pad_ids` in `ids` (`[start, end)` per run), in sequence order.
fn image_token_runs(ids: &[i32], pad_ids: &[i32], s: i32) -> Vec<(i32, i32)> {
    let is_pad = |v: i32| pad_ids.contains(&v);
    let mut runs = Vec::new();
    let mut i = 0i32;
    while i < s {
        if is_pad(ids[i as usize]) {
            let start = i;
            let first = ids[i as usize];
            while i < s && ids[i as usize] == first {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    runs
}

/// Multi-reference 3-D MRoPE positions (mirrors Qwen3-VL `get_rope_index` over `image_grid_thw`).
fn mrope_positions_multi(
    ids: &[i32],
    pad_ids: &[i32],
    grids: &[[i32; 3]],
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let (mut pt, mut ph, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    let mut cur = 0i32;
    let mut img_i = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if pad_ids.contains(&ids[i]) && img_i < grids.len() {
            let g = grids[img_i];
            let (llm_h, llm_w) = (g[1] / SPATIAL_MERGE, g[2] / SPATIAL_MERGE);
            let step = g[1].max(g[2]) / SPATIAL_MERGE;
            for idx in 0..(llm_h * llm_w) {
                pt.push(cur);
                ph.push(cur + idx / llm_w);
                pw.push(cur + idx % llm_w);
            }
            cur += step;
            i += (llm_h * llm_w) as usize;
            img_i += 1;
        } else {
            pt.push(cur);
            ph.push(cur);
            pw.push(cur);
            cur += 1;
            i += 1;
        }
    }
    (pt, ph, pw)
}

/// Build the **interleaved** MRoPE `cos`/`sin` `[1, s, head_dim]`, cast to `dt` (test helper).
#[cfg(test)]
fn mrope_cos_sin(
    pt: &[i32],
    ph: &[i32],
    pw: &[i32],
    head_dim: i32,
    theta: f32,
    section: [i32; 3],
    dt: Dtype,
) -> Result<(Array, Array)> {
    let s = pt.len();
    let half = (head_dim / 2) as usize;
    let sec_h = (section[1] * 3) as usize;
    let sec_w = (section[2] * 3) as usize;
    let inv: Vec<f32> = (0..half)
        .map(|j| (theta as f64).powf(-(2.0 * j as f64) / head_dim as f64) as f32)
        .collect();

    let hd = head_dim as usize;
    let mut emb = vec![0f32; s * hd];
    for i in 0..s {
        for j in 0..half {
            let pos = if j < sec_h && j % 3 == 1 {
                ph[i]
            } else if j < sec_w && j % 3 == 2 {
                pw[i]
            } else {
                pt[i]
            };
            let angle = pos as f32 * inv[j];
            emb[i * hd + j] = angle;
            emb[i * hd + half + j] = angle;
        }
    }
    let arr = Array::from_slice(&emb, &[1, s as i32, head_dim]);
    Ok((arr.cos()?.as_dtype(dt)?, arr.sin()?.as_dtype(dt)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::nn::TextRope;

    const TEST_PREFIX: &str = "language_model";

    fn tiny_config() -> MiniMaxH3TeConfig {
        MiniMaxH3TeConfig {
            hidden_size: 16,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 32,
            vocab_size: 32,
            image_token_id: 7,
            video_token_id: 8,
            select_hidden: 2,
            mrope_section: [2, 1, 1],
            ..MiniMaxH3TeConfig::qwen3_vl_32b()
        }
    }

    fn packed_tiny_config() -> MiniMaxH3TeConfig {
        MiniMaxH3TeConfig {
            hidden_size: 64,
            intermediate_size: 64,
            head_dim: 32,
            mrope_section: [8, 4, 4],
            ..tiny_config()
        }
    }

    fn weight(seed: u64, shape: &[i32]) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect();
        Array::from_slice(&vals, shape)
            .as_dtype(Dtype::Bfloat16)
            .expect("bf16 cast")
    }

    fn tiny_weights(cfg: &MiniMaxH3TeConfig, live_token_table: bool) -> Weights {
        let mut w = Weights::empty();
        let (h, q_out, kv_out) = (
            cfg.hidden_size,
            cfg.num_heads * cfg.head_dim,
            cfg.num_kv_heads * cfg.head_dim,
        );
        let table = if live_token_table {
            weight(1, &[cfg.vocab_size, h])
        } else {
            Array::from_slice(
                &vec![0f32; (cfg.vocab_size * h) as usize],
                &[cfg.vocab_size, h],
            )
            .as_dtype(Dtype::Bfloat16)
            .expect("bf16 cast")
        };
        w.insert(join_key(TEST_PREFIX, "embed_tokens.weight"), table);

        let mut seed = 1u64;
        for i in 0..cfg.num_layers {
            let layer = join_key(TEST_PREFIX, &format!("layers.{i}"));
            for (leaf, shape) in [
                ("input_layernorm.weight", vec![h]),
                ("post_attention_layernorm.weight", vec![h]),
                ("self_attn.q_proj.weight", vec![q_out, h]),
                ("self_attn.k_proj.weight", vec![kv_out, h]),
                ("self_attn.v_proj.weight", vec![kv_out, h]),
                ("self_attn.o_proj.weight", vec![h, q_out]),
                ("self_attn.q_norm.weight", vec![cfg.head_dim]),
                ("self_attn.k_norm.weight", vec![cfg.head_dim]),
                ("mlp.gate_proj.weight", vec![cfg.intermediate_size, h]),
                ("mlp.up_proj.weight", vec![cfg.intermediate_size, h]),
                ("mlp.down_proj.weight", vec![h, cfg.intermediate_size]),
            ] {
                seed += 1;
                w.insert(join_key(&layer, leaf), weight(seed, &shape));
            }
        }
        w
    }

    fn tiny_prompt(cfg: &MiniMaxH3TeConfig) -> (Array, Array) {
        let ids: Vec<i32> = (0..6).map(|i| (i * 5 + 3) % cfg.vocab_size).collect();
        let n = ids.len() as i32;
        (
            Array::from_slice(&ids, &[1, n]),
            Array::from_slice(&vec![1i32; ids.len()], &[1, n]),
        )
    }

    struct TinyGrounded {
        ids: Vec<i32>,
        input_ids: Array,
        mask: Array,
        embeds: Vec<Array>,
        deepstack: Vec<Vec<Array>>,
        grids: Vec<[i32; 3]>,
    }

    fn tiny_grounded(cfg: &MiniMaxH3TeConfig) -> TinyGrounded {
        let img = cfg.image_token_id;
        let ids = vec![1, 2, img, img, 3, 4];
        let n = ids.len() as i32;
        TinyGrounded {
            input_ids: Array::from_slice(&ids, &[1, n]),
            mask: Array::from_slice(&vec![1i32; ids.len()], &[1, n]),
            embeds: vec![weight(99, &[2, cfg.hidden_size])],
            deepstack: vec![vec![]],
            grids: vec![[1, 4, 2]],
            ids,
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_with_images_refuses_a_zeroed_token_table_the_context_screen_cannot_see() {
        let cfg = tiny_config();
        let te = MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, false), TEST_PREFIX, &cfg)
            .expect("build tiny encoder");
        let g = tiny_grounded(&cfg);

        let message = te
            .forward_with_images(&g.input_ids, &g.mask, &g.embeds, &g.deepstack, &g.grids)
            .expect_err("a zeroed token table must be refused on the grounded route too")
            .to_string();
        assert!(
            message.contains("fl2va token embedding"),
            "the refusal must name the embedding stage, not the context: {message}"
        );
        assert!(message.contains("sc-17153"), "{message}");
        assert!(
            message.contains("CPU token-embedding lookup is invalid"),
            "{message}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::forward_with_images_refuses_a_zeroed_token_table_the_context_screen_cannot_see");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_with_images_returns_a_healthy_grounded_context() {
        let cfg = tiny_config();
        let te = MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, true), TEST_PREFIX, &cfg)
            .expect("build tiny encoder");
        let g = tiny_grounded(&cfg);

        let context = te
            .forward_with_images(&g.input_ids, &g.mask, &g.embeds, &g.deepstack, &g.grids)
            .expect("a live grounded encoder must forward");
        assert_eq!(context.shape(), &[1, 6, cfg.hidden_size]);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::forward_with_images_returns_a_healthy_grounded_context");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_with_references_screens_a_zeroed_packed_token_table_at_the_cpu_lookup() {
        let cfg = packed_tiny_config();
        let mut te =
            MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, false), TEST_PREFIX, &cfg)
                .expect("build tiny encoder");
        te.quantize(4).expect("pack the tiny encoder in place");
        assert!(te.token_table_is_quantized(), "the fixture must be packed");
        let g = tiny_grounded(&cfg);

        let message = te
            .forward_with_references(&g.input_ids, &g.mask, &g.embeds, &g.deepstack, &g.grids)
            .expect_err("a zeroed packed token table must be refused on the ref2va route")
            .to_string();
        assert!(
            message.contains("ref2va token embedding"),
            "the refusal must name the ref2va embedding stage: {message}"
        );
        assert!(
            message.contains("CPU token-embedding lookup is invalid"),
            "the packed table must be screened at the CPU lookup, not only after the gather: \
             {message}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::forward_with_references_screens_a_zeroed_packed_token_table_at_the_cpu_lookup");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_live_packed_token_table_passes_the_screen_and_matches_the_gpu_lookup() {
        let cfg = packed_tiny_config();
        let mut te =
            MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, true), TEST_PREFIX, &cfg)
                .expect("build tiny encoder");
        te.quantize(4).expect("pack the tiny encoder in place");
        let (ids, _) = tiny_prompt(&cfg);

        let before = mlx_gen::coherence::retries();
        let hidden = te
            .screened_ref2va_token_embedding(&ids)
            .expect("a live packed table must pass the screen");
        assert_eq!(hidden.shape(), &[1, 6, cfg.hidden_size]);
        assert_eq!(
            mlx_gen::coherence::retries(),
            before,
            "a coherent table needs no GPU re-read"
        );

        let reference = te.lm.embed_on_cpu(&ids).unwrap();
        let gpu = te.lm.embed(&ids).unwrap();
        let drift = reference
            .subtract(&gpu)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            drift <= 4.0e-3,
            "CPU and GPU dequantized lookups must agree to bf16 rounding, drift {drift}"
        );
        let magnitude = reference.abs().unwrap().max(None).unwrap().item::<f32>();
        assert!(
            magnitude > 0.0,
            "the CPU reference must carry the live rows"
        );
        assert_eq!(
            te.lm.token_embedding_sources().len(),
            3,
            "a packed table verifies weight, scales and biases"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::a_live_packed_token_table_passes_the_screen_and_matches_the_gpu_lookup");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_grounded_context_hides_a_zeroed_token_table_from_the_post_stack_screen() {
        let cfg = tiny_config();
        let te = MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, false), TEST_PREFIX, &cfg)
            .expect("build tiny encoder");
        let g = tiny_grounded(&cfg);

        let hidden = te.lm.embed(&g.input_ids).unwrap();
        let dt = hidden.dtype();
        let img = g.embeds[0].expand_dims(0).unwrap().as_dtype(dt).unwrap();
        let hidden = replace_seq(&hidden, &img, 2, 4).unwrap();
        let (pt, ph, pw) = mrope_positions_multi(&g.ids, &[cfg.image_token_id], &g.grids);
        let m = build_mask(&g.mask, 1, 6).unwrap();
        let context = te
            .lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::MropeInterleaved {
                    positions: [&pt, &ph, &pw],
                    sections: Some([
                        cfg.mrope_section[0] as usize,
                        cfg.mrope_section[1] as usize,
                        cfg.mrope_section[2] as usize,
                    ]),
                },
                AttnMask::Additive(&m),
                None,
                None,
                &te.policy,
            )
            .unwrap()
            .into_single()
            .unwrap();

        assert!(
            crate::text_encoder::degeneracy::inspect_conditioning("fl2va", &context)
                .unwrap()
                .is_none(),
            "premise of `embed_screened`: a whole-context screen is blind to this"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::a_grounded_context_hides_a_zeroed_token_table_from_the_post_stack_screen");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_refuses_a_context_the_stack_itself_poisoned() {
        let cfg = tiny_config();
        let mut w = tiny_weights(&cfg, true);
        let poisoned = Array::from_slice(
            &{
                let mut v = vec![1.0f32; cfg.hidden_size as usize];
                v[3] = f32::NAN;
                v
            },
            &[cfg.hidden_size],
        )
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        w.insert(
            join_key(TEST_PREFIX, "layers.0.input_layernorm.weight"),
            poisoned,
        );
        let te = MiniMaxH3TextEncoder::from_weights(&w, TEST_PREFIX, &cfg).expect("build encoder");
        let (ids, mask) = tiny_prompt(&cfg);

        let message = te
            .forward(&ids, &mask)
            .expect_err("a NaN context must be refused")
            .to_string();
        assert!(
            message.contains("NaN or infinite"),
            "the backstop must report the non-finite defect: {message}"
        );
        assert!(
            message.contains("te (t2va):"),
            "must be the post-stack screen, not the embedding one: {message}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::forward_refuses_a_context_the_stack_itself_poisoned");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_refuses_an_all_zero_context() {
        let cfg = tiny_config();
        let te = MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, false), TEST_PREFIX, &cfg)
            .expect("build tiny encoder");
        let (ids, mask) = tiny_prompt(&cfg);

        let message = te
            .forward(&ids, &mask)
            .expect_err("an all-zero context must be refused, never returned")
            .to_string();
        assert!(
            message.contains("t2va"),
            "the route must be named: {message}"
        );
        assert!(
            message.contains("degenerate conditioning tensor"),
            "{message}"
        );
        assert!(message.contains("sc-17153"), "{message}");
        assert!(
            message.contains("CPU token-embedding lookup is invalid"),
            "{message}"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::forward_refuses_an_all_zero_context");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_returns_a_healthy_context_untouched() {
        let cfg = tiny_config();
        let te = MiniMaxH3TextEncoder::from_weights(&tiny_weights(&cfg, true), TEST_PREFIX, &cfg)
            .expect("build tiny encoder");
        let (ids, mask) = tiny_prompt(&cfg);

        let context = te
            .forward(&ids, &mask)
            .expect("a live encoder must forward");
        assert_eq!(context.shape(), &[1, 6, cfg.hidden_size]);
        assert!(
            crate::text_encoder::degeneracy::inspect_conditioning("t2va", &context)
                .unwrap()
                .is_none()
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::forward_returns_a_healthy_context_untouched");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn a_zeroed_token_table_produces_an_exactly_zero_context() {
        let cfg = tiny_config();
        let w = tiny_weights(&cfg, false);
        let te = MiniMaxH3TextEncoder::from_weights(&w, TEST_PREFIX, &cfg).unwrap();
        let (ids, mask) = tiny_prompt(&cfg);

        let hidden = te.lm.embed(&ids).unwrap();
        let m = build_mask(&mask, 1, 6).unwrap();
        let context = te
            .lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Additive(&m),
                None,
                None,
                &te.policy,
            )
            .unwrap()
            .into_single()
            .unwrap();

        let peak = context
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap()
            .item::<f32>();
        assert_eq!(
            peak, 0.0,
            "a zeroed token table must walk the stack unchanged"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::a_zeroed_token_table_produces_an_exactly_zero_context");
    }

    #[test]
    fn mrope_positions_text_only_is_sequential() {
        let (pt, ph, pw) = mrope_positions_multi(&[10, 11, 12, 13], &[151655], &[]);
        assert_eq!(pt, vec![0, 1, 2, 3]);
        assert_eq!(pt, ph);
        assert_eq!(pt, pw);
    }

    #[test]
    fn mrope_positions_lays_out_text_then_image_grid() {
        let img = 151655;
        let ids = vec![1, 2, img, img, img, img, 3];
        let (pt, ph, pw) = mrope_positions_multi(&ids, &[img], &[[1, 4, 4]]);
        assert_eq!(pt, vec![0, 1, 2, 2, 2, 2, 4]);
        assert_eq!(ph, vec![0, 1, 2, 2, 3, 3, 4]);
        assert_eq!(pw, vec![0, 1, 2, 3, 2, 3, 4]);
    }

    #[test]
    fn mrope_positions_handles_two_references() {
        let img = 151655;
        let ids = vec![1, img, img, img, img, 2, img, 3];
        let (pt, _, _) = mrope_positions_multi(&ids, &[img], &[[1, 4, 4], [1, 2, 2]]);
        assert_eq!(pt, vec![0, 1, 1, 1, 1, 3, 4, 5]);
    }

    #[test]
    fn image_token_runs_are_per_reference() {
        let img = 151655;
        let ids = vec![1, img, img, 2, img, 3];
        assert_eq!(
            image_token_runs(&ids, &[img], ids.len() as i32),
            vec![(1, 3), (4, 5)]
        );
        assert!(image_token_runs(&[1, 2, 3], &[img], 3).is_empty());
    }

    #[test]
    fn interleaved_mrope_routes_h_and_w_to_distinct_frequencies() {
        let head_dim = 24;
        let section = [4, 4, 4];
        let (t, h, w) = (vec![0], vec![5], vec![9]);
        let (cos_a, _) =
            mrope_cos_sin(&t, &h, &w, head_dim, 10_000.0, section, Dtype::Float32).unwrap();
        let (cos_b, _) =
            mrope_cos_sin(&t, &w, &h, head_dim, 10_000.0, section, Dtype::Float32).unwrap();
        let a: Vec<f32> = cos_a.as_slice::<f32>().to_vec();
        let b: Vec<f32> = cos_b.as_slice::<f32>().to_vec();
        assert_ne!(a, b, "H and W must land on distinct frequency slots");
        let half = (head_dim / 2) as usize;
        assert_eq!(a[..half], a[half..]);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn text_only_mrope_matches_plain_rope() {
        let head_dim = 24;
        let theta = 5_000_000.0;
        let pos = vec![0, 1, 2, 3];
        let (cos_m, sin_m) =
            mrope_cos_sin(&pos, &pos, &pos, head_dim, theta, [4, 4, 4], Dtype::Float32).unwrap();
        let (cos_r, sin_r) = TextRope::new(head_dim, theta).forward(4).unwrap();
        let close = |a: &Array, b: &Array| {
            let a = a.as_slice::<f32>().to_vec();
            let b = b.as_slice::<f32>().to_vec();
            a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5)
        };
        assert!(close(&cos_m, &cos_r), "cos diverged from 1-D RoPE");
        assert!(close(&sin_m, &sin_r), "sin diverged from 1-D RoPE");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::text_only_mrope_matches_plain_rope");
    }
}
