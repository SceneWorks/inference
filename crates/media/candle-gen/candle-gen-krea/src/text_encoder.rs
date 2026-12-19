//! Krea 2's **Qwen3-VL-4B-Instruct** condition encoder, backed by the shared
//! [`candle_llm::CausalLm`] decoder and [`candle_llm::TapPolicy`] (`TapCombine::Stack { axis: 2 }`,
//! `FinalNormPolicy::None`, `ComputePrecision::F32`, M-RoPE + DeepStack via
//! `encode_taps_from_embeds`).
//!
//! A 36-layer decoder-only LM; the hidden states at the 12 evenly-spaced indices
//! `text_encoder_select_layers = [2,5,…,35]` are **stacked** (not aggregated here) into
//! `[B, L, 12, 2560]` — the exact `context` the DiT's `TextFusionTransformer` consumes (sc-7569).
//!
//! **Computes in f32** while storing weights compactly (bf16 / packed) via
//! [`ComputePrecision::F32`] (sc-12828): every projection upcasts per matmul (`forward_upcast`)
//! and norms/RoPE/SDPA run in f32, bit-identical to an f32 store at half the resident footprint.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_gen::candle_core::quantized::QTensor;
use candle_gen::candle_core::{DType, Device, Error as CandleCoreError, IndexOp, Result, Tensor};
use candle_gen::candle_nn::linear::NativeLinearWeight;
use candle_gen::grounding::{image_blocks, mrope_positions, replace_seq};
use candle_gen::quant::PackedConfig;
use candle_llm::core_llm::ComputePrecision;
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::projection::QuantSpec;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{
    Architecture, CausalLm, DeepStackFeatures, EncoderLoadOptions, FinalNormPolicy, ModelConfig,
    TapCombine, TapMaskMode, TapPolicy, TapPositions,
};

use crate::loader::Weights;

fn from_llm(e: candle_llm::Error) -> CandleCoreError {
    match e {
        candle_llm::Error::Candle(c) => c,
        other => CandleCoreError::Msg(format!("krea te: {other}")),
    }
}

/// Qwen3-VL-4B text-tower architecture (verified from the published `text_encoder/config.json`:
/// `qwen3_vl_text`, hidden 2560, 36 layers, GQA 32/8, head_dim 128, FFN 9728, eps 1e-6) + the Krea
/// conditioning policy (which hidden-state layers to stack, how many template-prefix tokens to drop).
#[derive(Debug, Clone, PartialEq)]
pub struct KreaTeConfig {
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    /// HF `output_hidden_states` indices the pipeline stacks (`model_index.json`
    /// `text_encoder_select_layers`): `hidden_states[i]` = the LM state after running `i` layers.
    pub select_hidden: Vec<usize>,
    /// Leading template-prefix tokens dropped from the conditioning (`Qwen3VLConditioner`'s
    /// `prompt_template_encode_start_idx`); the system-instruction prefix tokenizes to this many.
    pub prefix_tokens: usize,
    /// `<|image_pad|>` id (the vision-embed splice placeholder) — image-grounded edit path only
    /// (epic 10871 / sc-10880). Standard Qwen3-VL `151655` (confirmed for Krea, sc-10875).
    pub image_token_id: u32,
    /// Qwen3-VL `text_config.rope_parameters.mrope_section` — the per-axis (T/H/W) frequency counts over
    /// `head_dim/2 = 64` used by the 3-D interleaved MRoPE on the image-grounded path (`[24, 20, 20]`).
    pub mrope_section: [usize; 3],
}

impl KreaTeConfig {
    pub fn qwen3_vl_4b() -> Self {
        Self {
            num_layers: 36,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_hidden: vec![2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
            prefix_tokens: 34,
            image_token_id: 151655,
            mrope_section: [24, 20, 20],
        }
    }

    /// Parse `<root>/text_encoder/config.json` (`text_config`) + `<root>/model_index.json`
    /// (`text_encoder_select_layers`). Architecture scalars are required and fail closed.
    pub fn from_snapshot(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        let path = root.join("text_encoder").join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| CandleCoreError::Msg(format!("krea te: read {}: {e}", path.display())))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| CandleCoreError::Msg(format!("krea te: parse {}: {e}", path.display())))?;
        let tc = v.get("text_config").unwrap_or(&v);
        let d = Self::qwen3_vl_4b();
        let required_usize = |k: &str| -> Result<usize> {
            tc.get(k)
                .and_then(serde_json::Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    CandleCoreError::Msg(format!(
                        "krea te: {} missing required integer {k}",
                        path.display()
                    ))
                })
        };
        for (field, expected) in [
            ("hidden_size", 2560),
            ("intermediate_size", 9728),
            ("vocab_size", 151_936),
        ] {
            let actual = required_usize(field)?;
            if actual != expected {
                return Err(CandleCoreError::Msg(format!(
                    "krea te: {} field {field} expected {expected}, got {actual}",
                    path.display()
                )));
            }
        }

        let mut cfg = Self {
            num_layers: required_usize("num_hidden_layers")?,
            num_heads: required_usize("num_attention_heads")?,
            num_kv_heads: required_usize("num_key_value_heads")?,
            head_dim: required_usize("head_dim")?,
            rms_norm_eps: tc
                .get("rms_norm_eps")
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| {
                    CandleCoreError::Msg(format!(
                        "krea te: {} missing required number rms_norm_eps",
                        path.display()
                    ))
                })?,
            rope_theta: tc
                .get("rope_parameters")
                .or_else(|| tc.get("rope_scaling"))
                .and_then(|r| r.get("rope_theta"))
                .or_else(|| tc.get("rope_theta"))
                .and_then(serde_json::Value::as_f64)
                .map(|n| n as f32)
                .unwrap_or(d.rope_theta),
            select_hidden: d.select_hidden.clone(),
            prefix_tokens: d.prefix_tokens,
            image_token_id: v
                .get("image_token_id")
                .and_then(serde_json::Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    CandleCoreError::Msg(format!(
                        "krea te: {} missing required integer image_token_id",
                        path.display()
                    ))
                })?,
            mrope_section: tc
                .get("rope_parameters")
                .or_else(|| tc.get("rope_scaling"))
                .and_then(|r| r.get("mrope_section"))
                .and_then(serde_json::Value::as_array)
                .and_then(|a| read_mrope_section(a))
                .ok_or_else(|| {
                    CandleCoreError::Msg(format!(
                        "krea te: {} missing required three-value mrope_section",
                        path.display()
                    ))
                })?,
        };

        if let Some(mv) = read_optional_model_index(&root.join("model_index.json"))? {
            if let Some(arr) = mv
                .get("text_encoder_select_layers")
                .and_then(|a| a.as_array())
            {
                let sel: Vec<usize> = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect();
                if !sel.is_empty() {
                    cfg.select_hidden = sel;
                }
            }
        }
        #[cfg(feature = "model-inference-proof")]
        candle_gen::gen_core::model_input_proof::record_reader_paths(
            "candle-gen-krea::text_encoder::KreaTeConfig::from_snapshot",
            candle_gen::gen_core::model_input_proof::InputRole::Configuration,
            &[&path],
        );
        Ok(cfg)
    }
}

fn read_optional_model_index(path: &Path) -> Result<Option<serde_json::Value>> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(CandleCoreError::Msg(format!(
                "krea te: read {}: {e}",
                path.display()
            )))
        }
    };
    let v = serde_json::from_str(&text).map_err(|e| {
        CandleCoreError::Msg(format!(
            "krea te: parse {} (corrupt snapshot?): {e}",
            path.display()
        ))
    })?;
    Ok(Some(v))
}

fn read_mrope_section(a: &[serde_json::Value]) -> Option<[usize; 3]> {
    if a.len() != 3 {
        return None;
    }
    let mut out = [0usize; 3];
    for (i, x) in a.iter().enumerate() {
        out[i] = x.as_u64()? as usize;
    }
    Some(out)
}

trait KreaTeWeightSource {
    fn native_projection_weight(&self, base: &str) -> Result<Option<Arc<dyn NativeLinearWeight>>>;
    fn load_stored_ggml(&self, base: &str, device: &Device) -> Result<Option<QTensor>>;
    fn contains(&self, name: &str) -> bool;
    fn get(&self, name: &str) -> Result<Tensor>;
    fn get_cpu(&self, name: &str) -> Result<Tensor>;
    fn get_f32(&self, name: &str) -> Result<Tensor>;
    fn shape(&self, name: &str) -> Option<Vec<usize>>;
    fn packed(&self) -> Option<PackedConfig>;
    fn device(&self) -> &Device;
    fn dtype(&self) -> DType;
}

impl KreaTeWeightSource for Weights {
    fn native_projection_weight(&self, base: &str) -> Result<Option<Arc<dyn NativeLinearWeight>>> {
        Weights::native_projection_weight(self, base)
    }
    fn load_stored_ggml(&self, base: &str, device: &Device) -> Result<Option<QTensor>> {
        Weights::load_stored_ggml(self, base, device)
    }
    fn contains(&self, name: &str) -> bool {
        Weights::contains(self, name)
    }
    fn get(&self, name: &str) -> Result<Tensor> {
        Weights::get(self, name)
    }
    fn get_cpu(&self, name: &str) -> Result<Tensor> {
        Weights::get_cpu(self, name)
    }
    fn get_f32(&self, name: &str) -> Result<Tensor> {
        Weights::get_f32(self, name)
    }
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        Weights::shape(self, name)
    }
    fn packed(&self) -> Option<PackedConfig> {
        Weights::packed(self)
    }
    fn device(&self) -> &Device {
        Weights::device(self)
    }
    fn dtype(&self) -> DType {
        Weights::dtype(self)
    }
}

fn collect_krea_weight(
    w: &impl KreaTeWeightSource,
    base: &str,
    allow_native: bool,
    out: &mut HashMap<String, Tensor>,
    native: &mut HashMap<String, Arc<dyn NativeLinearWeight>>,
) -> Result<()> {
    let w_key = format!("{base}.weight");
    if allow_native {
        if let Some(op) = w.native_projection_weight(base)? {
            native.insert(w_key, op);
            return Ok(());
        }
    }
    if let Some(qt) = w.load_stored_ggml(base, &Device::Cpu)? {
        let block = candle_llm::candle_layers::llm_projection::to_ggml_block_tensor(&qt)
            .map_err(|e| CandleCoreError::Msg(format!("krea te: {e}")))?;
        out.insert(w_key, block);
        return Ok(());
    }
    let scales_key = format!("{base}.scales");
    if w.contains(&scales_key) {
        out.insert(w_key, w.get_cpu(&format!("{base}.weight"))?);
        out.insert(
            scales_key,
            w.get_cpu(&format!("{base}.scales"))?.to_dtype(DType::F32)?,
        );
        out.insert(
            format!("{base}.biases"),
            w.get_cpu(&format!("{base}.biases"))?.to_dtype(DType::F32)?,
        );
        return Ok(());
    }
    out.insert(w_key, w.get(&format!("{base}.weight"))?);
    Ok(())
}

/// The Krea Qwen3-VL-4B text-path condition encoder, backed by [`candle_llm::CausalLm`].
pub struct KreaTextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
    rms_norm_eps: f64,
    mrope_section: [usize; 3],
    image_token_id: u32,
}

impl KreaTextEncoder {
    /// Load from the `text_encoder` weights under `prefix` (`"language_model"`). The final
    /// `{prefix}.norm.weight` is intentionally not loaded. `_max_seq` is accepted for call-site
    /// compatibility (CausalLm computes RoPE tables dynamically per sequence length).
    pub fn load(w: &Weights, prefix: &str, cfg: &KreaTeConfig, _max_seq: usize) -> Result<Self> {
        Self::load_from_source(w, prefix, cfg)
    }

    fn load_from_source(
        w: &impl KreaTeWeightSource,
        prefix: &str,
        cfg: &KreaTeConfig,
    ) -> Result<Self> {
        let out_layers: Vec<usize> = cfg
            .select_hidden
            .iter()
            .map(|&s| {
                s.checked_sub(1).ok_or_else(|| {
                    CandleCoreError::Msg(
                        "krea te: select_hidden index 0 has no layer output".into(),
                    )
                })
            })
            .collect::<Result<_>>()?;
        let max_layer = *out_layers.iter().max().unwrap_or(&0);
        if max_layer >= cfg.num_layers {
            return Err(CandleCoreError::Msg(format!(
                "krea te: select_hidden needs layer {max_layer} but the encoder has {} layers",
                cfg.num_layers
            )));
        }

        let policy = TapPolicy::blocks(out_layers)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Stack { axis: 2 })
            .with_mask_mode(TapMaskMode::Causal)
            .with_drop_prefix(cfg.prefix_tokens);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers)
            .map_err(|e| CandleCoreError::Msg(format!("krea te: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32)
            .with_prefer_dequant_forward(true);

        let mut tensors = HashMap::new();
        let mut native = HashMap::new();
        let embed_base = format!("{prefix}.embed_tokens");
        collect_krea_weight(w, &embed_base, false, &mut tensors, &mut native)?;
        let embed_shape = w
            .shape(&format!("{embed_base}.weight"))
            .ok_or_else(|| CandleCoreError::Msg(format!("krea te: missing {embed_base}.weight")))?;
        let vocab_size = embed_shape[0];
        let hidden_size = if cfg.num_layers > 0 {
            let ln_key = format!("{prefix}.layers.0.input_layernorm.weight");
            w.shape(&ln_key)
                .and_then(|sh| sh.first().copied())
                .ok_or_else(|| CandleCoreError::Msg(format!("krea te: missing {ln_key}")))?
        } else if let (Some(wt), Some(sc), Some(bi)) = (
            tensors.get(&format!("{embed_base}.weight")),
            tensors.get(&format!("{embed_base}.scales")),
            tensors.get(&format!("{embed_base}.biases")),
        ) {
            let hint = w.packed().map(|p| (p.bits as usize, p.group_size as usize));
            let (bits, _gs) = candle_llm::primitives::projection::infer_mlx_affine_geometry(
                wt.dtype() == DType::U32,
                wt.dims2()?,
                sc.dims2()?,
                bi.dims2()?,
                None,
                hint,
            )
            .ok_or_else(|| {
                CandleCoreError::Msg(format!(
                    "krea te: cannot infer MLX affine geometry for {embed_base}"
                ))
            })?;
            embed_shape[1] * (32 / bits)
        } else {
            embed_shape[1]
        };

        let mut intermediate_size = hidden_size * 4;
        for i in 0..=max_layer {
            let lp = format!("{prefix}.layers.{i}");
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                let k = format!("{lp}.{norm}");
                tensors.insert(k.clone(), w.get_f32(&k)?);
            }
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let full = format!("{lp}.{proj}");
                collect_krea_weight(w, &full, true, &mut tensors, &mut native)?;
                if i == 0 && proj == "mlp.gate_proj" {
                    let w_key = format!("{full}.weight");
                    if let Some(op) = native.get(&w_key) {
                        intermediate_size = op.dims().0;
                    } else if let Some(sh) = w.shape(&w_key) {
                        intermediate_size = sh[0];
                    }
                }
            }
        }
        let quantization = w.packed().and_then(|p| {
            QuantSpec::from_bits_and_group_size(p.bits as u32, p.group_size as usize)
        });
        let model_cfg = ModelConfig {
            hidden_size: hidden_size as i32,
            intermediate_size: intermediate_size as i32,
            num_layers: cfg.num_layers,
            num_heads: cfg.num_heads as i32,
            num_kv_heads: cfg.num_kv_heads as i32,
            head_dim: cfg.head_dim as i32,
            vocab_size: vocab_size as i32,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            rope_theta: cfg.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen3Vl,
            max_position_embeddings: 0,
            quantization,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: Some([
                cfg.mrope_section[0] as i32,
                cfg.mrope_section[1] as i32,
                cfg.mrope_section[2] as i32,
            ]),
            uniform_sliding: None,
            gemma4: None,
            stored_overrides: Default::default(),
        };
        let llm_weights = LlmWeights::from_map_with_native(tensors, native, w.device().clone());
        let lm = CausalLm::from_weights_on_device_with_options(
            &llm_weights,
            prefix,
            model_cfg,
            None,
            w.dtype(),
            w.device(),
            &options,
        )
        .map_err(from_llm)?;

        Ok(Self {
            lm,
            policy,
            rms_norm_eps: cfg.rms_norm_eps,
            mrope_section: cfg.mrope_section,
            image_token_id: cfg.image_token_id,
        })
    }

    /// Build the dense encoder on CPU, fold every advertised projection directly onto the compute
    /// device, and migrate only dense-kept leaves. This avoids a full dense-TE CUDA transient.
    pub(crate) fn quantize_onto(
        &mut self,
        quant: candle_gen::gen_core::Quant,
        device: &Device,
    ) -> Result<()> {
        let bits = match quant {
            candle_gen::gen_core::Quant::Q4 => 4,
            candle_gen::gen_core::Quant::Q8 => 8,
            other => {
                return Err(CandleCoreError::Msg(format!(
                    "krea text encoder: runtime quantization {other:?} is not supported"
                )))
            }
        };
        let spec = QuantSpec::from_bits(bits)
            .ok_or_else(|| {
                CandleCoreError::Msg(format!("krea te: unsupported quantization bits {bits}"))
            })?
            .with_dequantized_forward();
        self.lm.quantize_onto(spec, device).map_err(from_llm)
    }

    /// `input_ids`: `[1, S]` u32. Returns the stacked conditioning `[1, S - prefix_tokens,
    /// num_select, hidden]` (the DiT's `context`), f32. The final norm is never applied; only
    /// layers up to `max(out_layers)` are run.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_, s) = input_ids.dims2()?;
        if self.policy.drop_prefix >= s {
            return Err(CandleCoreError::Msg(format!(
                "krea te: prompt has {s} tokens but the {} template-prefix tokens leave nothing",
                self.policy.drop_prefix
            )));
        }
        let embeds = self.lm.embed(input_ids).map_err(from_llm)?;
        candle_gen::execution::component_runtime(
            "krea/text_encoder",
            embeds.device(),
            embeds.dtype(),
        );
        self.lm
            .encode_taps_from_embeds(
                &embeds,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Causal,
                None,
                None,
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    /// Image-grounded condition encoding for the edit path (epic 10871 / sc-10880): splices each
    /// reference's `image_embeds[k]` over its `<|image_pad|>` block, runs the shared [`CausalLm`]
    /// under 3-D interleaved M-RoPE, and injects each reference's `deepstack[k]` via
    /// [`DeepStackFeatures`].
    pub fn forward_with_images(
        &self,
        input_ids: &Tensor,
        image_embeds: &[Tensor],
        deepstack: &[Vec<Tensor>],
        grids: &[[i32; 3]],
    ) -> Result<Tensor> {
        let (_, s) = input_ids.dims2()?;
        if self.policy.drop_prefix >= s {
            return Err(CandleCoreError::Msg(format!(
                "krea te: prompt has {s} tokens but the {} template-prefix tokens leave nothing",
                self.policy.drop_prefix
            )));
        }
        let ids: Vec<u32> = input_ids.i(0)?.to_dtype(DType::U32)?.to_vec1::<u32>()?;

        // Contiguous `<|image_pad|>` blocks, in order; block k carries reference k.
        let blocks = image_blocks(&ids, self.image_token_id);
        if blocks.len() != image_embeds.len() {
            return Err(CandleCoreError::Msg(format!(
                "krea te: {} image-token blocks in input_ids but {} reference embeds",
                blocks.len(),
                image_embeds.len()
            )));
        }

        // Token embeddings (f32), then splice each reference's vision embeds over its block.
        let mut hidden = self.lm.embed(input_ids).map_err(from_llm)?;
        candle_gen::execution::component_runtime(
            "krea/text_encoder",
            hidden.device(),
            hidden.dtype(),
        );
        for (k, &(start, len)) in blocks.iter().enumerate() {
            if image_embeds[k].dim(0)? != len {
                return Err(CandleCoreError::Msg(format!(
                    "krea te: reference {k} has {} vision tokens but its image block is {len}",
                    image_embeds[k].dim(0)?
                )));
            }
            let img = image_embeds[k].unsqueeze(0)?.to_dtype(hidden.dtype())?;
            hidden = replace_seq(&hidden, &img, start, start + len, s)?;
        }

        // 3-D interleaved MRoPE positions (`i32` rows for `TapPositions::MropeInterleaved`).
        let (pt_u, ph_u, pw_u) = mrope_positions(&ids, self.image_token_id, grids);
        let pt: Vec<i32> = pt_u.into_iter().map(|v| v as i32).collect();
        let ph: Vec<i32> = ph_u.into_iter().map(|v| v as i32).collect();
        let pw: Vec<i32> = pw_u.into_iter().map(|v| v as i32).collect();

        // DeepStack features concatenated per layer across references in block order.
        let visual_pos_mask: Vec<bool> = ids.iter().map(|&id| id == self.image_token_id).collect();
        let max_ds_depth = deepstack.iter().map(Vec::len).max().unwrap_or(0);
        let hidden_dim = self.lm.config().hidden_size as usize;
        let mut ds_layers = Vec::with_capacity(max_ds_depth);
        for layer_idx in 0..max_ds_depth {
            let mut parts: Vec<Tensor> = Vec::with_capacity(blocks.len());
            for (k, &(_, len)) in blocks.iter().enumerate() {
                if let Some(feat) = deepstack.get(k).and_then(|d| d.get(layer_idx)) {
                    parts.push(feat.to_dtype(hidden.dtype())?);
                } else {
                    parts.push(Tensor::zeros(
                        (len, hidden_dim),
                        hidden.dtype(),
                        hidden.device(),
                    )?);
                }
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            ds_layers.push(Tensor::cat(&refs, 0)?);
        }
        let ds_opt = (!ds_layers.is_empty()).then_some(DeepStackFeatures {
            visual_pos_mask: &visual_pos_mask,
            features: &ds_layers,
        });

        self.lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::MropeInterleaved {
                    positions: [&pt, &ph, &pw],
                    sections: Some(self.mrope_section),
                },
                AttnMask::Causal,
                ds_opt,
                None,
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    /// The RMS-norm eps (exposed for the parity harness); the config value threaded at load.
    pub fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_layers_map_to_zero_indexed_outputs() {
        let cfg = KreaTeConfig::qwen3_vl_4b();
        assert_eq!(cfg.select_hidden.len(), 12);
        assert_eq!(cfg.select_hidden.first().copied(), Some(2));
        assert_eq!(cfg.select_hidden.last().copied(), Some(35));
        let out: Vec<usize> = cfg.select_hidden.iter().map(|s| s - 1).collect();
        assert_eq!(out.first().copied(), Some(1));
        assert_eq!(out.last().copied(), Some(34));
        assert!(*out.iter().max().unwrap() < cfg.num_layers);
    }

    fn te_snapshot_tmp(tmp: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
        let tmp = tmp
            .path()
            .join(format!("krea_te_{name}_{:?}", std::thread::current().id()));
        std::fs::create_dir_all(tmp.join("text_encoder")).unwrap();
        std::fs::write(
            tmp.join("text_encoder").join("config.json"),
            br#"{"image_token_id":151655,"text_config":{"hidden_size":2560,"intermediate_size":9728,"vocab_size":151936,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":0.000001,"rope_parameters":{"mrope_section":[24,20,20]}}}"#,
        )
        .unwrap();
        tmp
    }

    #[test]
    fn from_snapshot_defaults_select_when_model_index_absent() {
        let tmp = tempfile::tempdir().unwrap();
        let tmp = te_snapshot_tmp(&tmp, "idx_absent");
        let cfg = KreaTeConfig::from_snapshot(&tmp).unwrap();
        assert_eq!(cfg.select_hidden, KreaTeConfig::qwen3_vl_4b().select_hidden);
    }

    #[test]
    fn from_snapshot_reads_present_select_layers() {
        let tmp = tempfile::tempdir().unwrap();
        let tmp = te_snapshot_tmp(&tmp, "idx_present");
        std::fs::write(
            tmp.join("model_index.json"),
            br#"{"text_encoder_select_layers": [1, 2, 3]}"#,
        )
        .unwrap();
        let cfg = KreaTeConfig::from_snapshot(&tmp).unwrap();
        assert_eq!(cfg.select_hidden, vec![1, 2, 3]);
    }

    #[test]
    fn from_snapshot_errors_on_corrupt_model_index() {
        let tmp = tempfile::tempdir().unwrap();
        let tmp = te_snapshot_tmp(&tmp, "idx_corrupt");
        std::fs::write(tmp.join("model_index.json"), b"{ not json").unwrap();
        assert!(KreaTeConfig::from_snapshot(&tmp).is_err());
    }

    #[test]
    fn from_snapshot_rejects_missing_architecture_scalar() {
        let tmp = tempfile::tempdir().unwrap();
        let tmp = te_snapshot_tmp(&tmp, "missing_hidden");
        let path = tmp.join("text_encoder/config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        config["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("hidden_size");
        std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        let error = KreaTeConfig::from_snapshot(&tmp).unwrap_err().to_string();
        assert!(error.contains("hidden_size"), "{error}");
    }

    #[test]
    fn te_config_carries_grounding_defaults() {
        let c = KreaTeConfig::qwen3_vl_4b();
        assert_eq!(c.image_token_id, 151655);
        assert_eq!(c.mrope_section, [24, 20, 20]);
    }

    const IMG: u32 = 151655;

    #[test]
    fn image_blocks_finds_runs_in_order() {
        let ids = [9u32, 9, IMG, IMG, IMG, IMG, 9, IMG, IMG, 9];
        assert_eq!(image_blocks(&ids, IMG), vec![(2, 4), (7, 2)]);
    }

    #[test]
    fn mrope_positions_advance_across_two_images() {
        let ids = [9u32, 9, IMG, IMG, IMG, IMG, 9, IMG, IMG, 9];
        let grids = [[1, 4, 4], [1, 4, 2]];
        let (pt, ph, pw) = mrope_positions(&ids, IMG, &grids);
        assert_eq!(pt.len(), ids.len());
        assert_eq!((pt[0], pt[1]), (0, 1));
        assert_eq!(&pt[2..6], &[2, 2, 2, 2]);
        assert_eq!(&ph[2..6], &[2, 2, 3, 3]);
        assert_eq!(&pw[2..6], &[2, 3, 2, 3]);
        assert_eq!(pt[6], 4);
        assert_eq!(&pt[7..9], &[5, 5]);
        assert_eq!(&ph[7..9], &[5, 6]);
        assert_eq!(&pw[7..9], &[5, 5]);
        assert_eq!(pt[9], 7);
    }

    fn tiny_te_map() -> (std::collections::HashMap<String, Tensor>, KreaTeConfig) {
        let cfg = KreaTeConfig {
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_hidden: vec![1, 2],
            prefix_tokens: 1,
            image_token_id: IMG,
            mrope_section: [24, 20, 20],
        };
        let (hidden, inter, vocab) = (6usize, 8usize, 12usize);
        let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let bf16 = |shape: &[usize]| {
            Tensor::randn(0f32, 0.5f32, shape, &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let mut t = std::collections::HashMap::new();
        t.insert(
            "language_model.embed_tokens.weight".to_string(),
            bf16(&[vocab, hidden]),
        );
        for i in 0..cfg.num_layers {
            let p = format!("language_model.layers.{i}");
            t.insert(format!("{p}.input_layernorm.weight"), bf16(&[hidden]));
            t.insert(
                format!("{p}.post_attention_layernorm.weight"),
                bf16(&[hidden]),
            );
            t.insert(
                format!("{p}.self_attn.q_proj.weight"),
                bf16(&[nh * hd, hidden]),
            );
            t.insert(
                format!("{p}.self_attn.k_proj.weight"),
                bf16(&[nkv * hd, hidden]),
            );
            t.insert(
                format!("{p}.self_attn.v_proj.weight"),
                bf16(&[nkv * hd, hidden]),
            );
            t.insert(
                format!("{p}.self_attn.o_proj.weight"),
                bf16(&[hidden, nh * hd]),
            );
            t.insert(format!("{p}.self_attn.q_norm.weight"), bf16(&[hd]));
            t.insert(format!("{p}.self_attn.k_norm.weight"), bf16(&[hd]));
            t.insert(format!("{p}.mlp.gate_proj.weight"), bf16(&[inter, hidden]));
            t.insert(format!("{p}.mlp.up_proj.weight"), bf16(&[inter, hidden]));
            t.insert(format!("{p}.mlp.down_proj.weight"), bf16(&[hidden, inter]));
        }
        (t, cfg)
    }

    fn save_tiny_te(
        tmp: &tempfile::TempDir,
        map: &std::collections::HashMap<String, Tensor>,
        tag: &str,
    ) -> std::path::PathBuf {
        let path = tmp.path().join(format!(
            "krea_te_bf16_{tag}_{:?}.safetensors",
            std::thread::current().id()
        ));
        candle_gen::candle_core::safetensors::save(map, &path).unwrap();
        path
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn bf16_store_forward_is_bit_identical_to_f32_store() {
        let tmp = tempfile::tempdir().unwrap();
        let (map, cfg) = tiny_te_map();
        let path = save_tiny_te(&tmp, &map, "biteq");
        let ids = Tensor::from_vec(vec![1u32, 5, 3, 9], (1, 4), &Device::Cpu).unwrap();

        let w_f32 = Weights::from_file(&path, &Device::Cpu, DType::F32).unwrap();
        let te_f32 = KreaTextEncoder::load(&w_f32, "language_model", &cfg, 64).unwrap();
        let out_f32 = te_f32.forward(&ids).unwrap();

        let w_bf16 = Weights::from_file(&path, &Device::Cpu, DType::BF16).unwrap();
        let te_bf16 = KreaTextEncoder::load(&w_bf16, "language_model", &cfg, 64).unwrap();
        let out_bf16 = te_bf16.forward(&ids).unwrap();

        assert_eq!(out_f32.dtype(), DType::F32);
        assert_eq!(out_bf16.dtype(), DType::F32);
        assert_eq!(out_f32.dims(), &[1, 3, 2, 6]);
        let a = out_f32.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = out_bf16.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(a.iter().all(|x| x.is_finite()), "context must be finite");
        assert_eq!(
            a, b,
            "bf16-store forward must be bit-identical to the f32-store forward"
        );

        let q = "language_model.layers.0.self_attn.q_proj.weight";
        assert_eq!(w_bf16.get(q).unwrap().dtype(), DType::BF16);
        assert_eq!(w_f32.get(q).unwrap().dtype(), DType::F32);

        let _ = std::fs::remove_file(&path);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::bf16_store_forward_is_bit_identical_to_f32_store");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn bf16_store_grounded_is_bit_identical_to_f32_store() {
        let tmp = tempfile::tempdir().unwrap();
        let (map, mut cfg) = tiny_te_map();
        cfg.image_token_id = 0;
        let path = save_tiny_te(&tmp, &map, "grounded");
        let dev = Device::Cpu;

        let ids = Tensor::from_vec(vec![1u32, 0, 0, 0, 0, 1], (1, 6), &dev).unwrap();
        let (n, hidden) = (4usize, 6usize);
        let embeds = vec![(Tensor::ones((n, hidden), DType::F32, &dev).unwrap() * 0.5).unwrap()];
        let deepstack = vec![(0..3)
            .map(|k| {
                (Tensor::ones((n, hidden), DType::F32, &dev).unwrap() * (0.01 * (k + 1) as f64))
                    .unwrap()
            })
            .collect::<Vec<_>>()];
        let grids = [[1i32, 4, 4]];

        let run = |store: DType| -> Tensor {
            let w = Weights::from_file(&path, &dev, store).unwrap();
            KreaTextEncoder::load(&w, "language_model", &cfg, 64)
                .unwrap()
                .forward_with_images(&ids, &embeds, &deepstack, &grids)
                .unwrap()
        };
        let out_f32 = run(DType::F32);
        let out_bf16 = run(DType::BF16);

        assert_eq!(out_bf16.dtype(), DType::F32);
        assert_eq!(out_f32.dims(), &[1, 5, 2, 6]);
        let a = out_f32.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = out_bf16.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(
            a, b,
            "bf16-store grounded context must be bit-identical to the f32-store forward"
        );

        let _ = std::fs::remove_file(&path);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::bf16_store_grounded_is_bit_identical_to_f32_store");
    }

    #[test]
    fn runtime_quantize_onto_preserves_weight_only_projections() {
        let cfg = KreaTeConfig {
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_hidden: vec![1, 2],
            prefix_tokens: 1,
            image_token_id: IMG,
            mrope_section: [24, 20, 20],
        };
        let (hidden, inter, vocab) = (32usize, 64usize, 12usize);
        let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let bf16 = |shape: &[usize]| {
            Tensor::randn(0f32, 0.25f32, shape, &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let mut map = HashMap::new();
        map.insert(
            "language_model.embed_tokens.weight".to_string(),
            bf16(&[vocab, hidden]),
        );
        for i in 0..cfg.num_layers {
            let p = format!("language_model.layers.{i}");
            map.insert(format!("{p}.input_layernorm.weight"), bf16(&[hidden]));
            map.insert(
                format!("{p}.post_attention_layernorm.weight"),
                bf16(&[hidden]),
            );
            map.insert(
                format!("{p}.self_attn.q_proj.weight"),
                bf16(&[nh * hd, hidden]),
            );
            map.insert(
                format!("{p}.self_attn.k_proj.weight"),
                bf16(&[nkv * hd, hidden]),
            );
            map.insert(
                format!("{p}.self_attn.v_proj.weight"),
                bf16(&[nkv * hd, hidden]),
            );
            map.insert(
                format!("{p}.self_attn.o_proj.weight"),
                bf16(&[hidden, nh * hd]),
            );
            map.insert(format!("{p}.self_attn.q_norm.weight"), bf16(&[hd]));
            map.insert(format!("{p}.self_attn.k_norm.weight"), bf16(&[hd]));
            map.insert(format!("{p}.mlp.gate_proj.weight"), bf16(&[inter, hidden]));
            map.insert(format!("{p}.mlp.up_proj.weight"), bf16(&[inter, hidden]));
            map.insert(format!("{p}.mlp.down_proj.weight"), bf16(&[hidden, inter]));
        }

        let tmp = tempfile::tempdir().unwrap();
        let path = save_tiny_te(&tmp, &map, "quant_weight_only");
        for quant in [
            candle_gen::gen_core::Quant::Q4,
            candle_gen::gen_core::Quant::Q8,
        ] {
            let w = Weights::from_file(&path, &Device::Cpu, DType::BF16).unwrap();
            let mut te = KreaTextEncoder::load(&w, "language_model", &cfg, 64).unwrap();
            te.quantize_onto(quant, &Device::Cpu).unwrap();
            let census = te.lm.weight_census().projections;
            let expected = (cfg.num_layers * 7) as u64;
            assert_eq!(census.ggml.count, expected, "{quant:?}");
            assert_eq!(
                census.ggml_weight_only, expected,
                "runtime quantization ({quant:?}) must install weight-only dequantized projections"
            );
            assert_eq!(census.dense.count, 0, "{quant:?}");
        }
    }

    #[test]
    fn native_projections_construct_without_dense_coefficient_reads() {
        struct RefusingDenseNative {
            dims: (usize, usize),
            device: Device,
        }

        impl NativeLinearWeight for RefusingDenseNative {
            fn forward(&self, _x: &Tensor, _bias: Option<&Tensor>) -> Result<Tensor> {
                unreachable!("constructor-only test never executes forward")
            }
            fn dense_weight(&self) -> Result<Tensor> {
                panic!("native Krea projection must not materialize dense_weight during load");
            }
            fn compute_dtype(&self) -> DType {
                DType::F32
            }
            fn format_id(&self) -> &'static str {
                "fp8-e4m3-scalar-v1"
            }
            fn resident_bytes(&self) -> u64 {
                (self.dims.0 * self.dims.1) as u64
            }
            fn dims(&self) -> (usize, usize) {
                self.dims
            }
            fn device(&self) -> &Device {
                &self.device
            }
        }

        struct RefusingDenseKreaSource {
            dense: HashMap<String, Tensor>,
            native: HashMap<String, Arc<RefusingDenseNative>>,
            device: Device,
        }

        impl KreaTeWeightSource for RefusingDenseKreaSource {
            fn native_projection_weight(
                &self,
                base: &str,
            ) -> Result<Option<Arc<dyn NativeLinearWeight>>> {
                Ok(self
                    .native
                    .get(&format!("{base}.weight"))
                    .map(|op| Arc::clone(op) as Arc<dyn NativeLinearWeight>))
            }
            fn load_stored_ggml(&self, _base: &str, _device: &Device) -> Result<Option<QTensor>> {
                Ok(None)
            }
            fn contains(&self, name: &str) -> bool {
                self.dense.contains_key(name) || self.native.contains_key(name)
            }
            fn get(&self, name: &str) -> Result<Tensor> {
                assert!(
                    !self.native.contains_key(name),
                    "native Krea projection `{name}` bypassed native_projection_weight via get()"
                );
                self.dense
                    .get(name)
                    .cloned()
                    .ok_or_else(|| CandleCoreError::Msg(format!("missing {name}")))
            }
            fn get_cpu(&self, name: &str) -> Result<Tensor> {
                self.get(name)
            }
            fn get_f32(&self, name: &str) -> Result<Tensor> {
                self.get(name)?.to_dtype(DType::F32)
            }
            fn shape(&self, name: &str) -> Option<Vec<usize>> {
                if let Some(op) = self.native.get(name) {
                    return Some(vec![op.dims.0, op.dims.1]);
                }
                self.dense.get(name).map(|t| t.dims().to_vec())
            }
            fn packed(&self) -> Option<PackedConfig> {
                None
            }
            fn device(&self) -> &Device {
                &self.device
            }
            fn dtype(&self) -> DType {
                DType::BF16
            }
        }

        let cfg = KreaTeConfig {
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            select_hidden: vec![1, 2],
            prefix_tokens: 1,
            image_token_id: IMG,
            mrope_section: [24, 20, 20],
        };
        let (hidden, inter, vocab) = (6usize, 8usize, 12usize);
        let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let dev = Device::Cpu;
        let mut dense = HashMap::new();
        let mut native = HashMap::new();
        dense.insert(
            "language_model.embed_tokens.weight".to_string(),
            Tensor::zeros((vocab, hidden), DType::BF16, &dev).unwrap(),
        );
        for i in 0..cfg.num_layers {
            let p = format!("language_model.layers.{i}");
            dense.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones(hidden, DType::F32, &dev).unwrap(),
            );
            dense.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::ones(hidden, DType::F32, &dev).unwrap(),
            );
            dense.insert(
                format!("{p}.self_attn.q_norm.weight"),
                Tensor::ones(hd, DType::F32, &dev).unwrap(),
            );
            dense.insert(
                format!("{p}.self_attn.k_norm.weight"),
                Tensor::ones(hd, DType::F32, &dev).unwrap(),
            );
            for (proj, dims) in [
                ("self_attn.q_proj", (nh * hd, hidden)),
                ("self_attn.k_proj", (nkv * hd, hidden)),
                ("self_attn.v_proj", (nkv * hd, hidden)),
                ("self_attn.o_proj", (hidden, nh * hd)),
                ("mlp.gate_proj", (inter, hidden)),
                ("mlp.up_proj", (inter, hidden)),
                ("mlp.down_proj", (hidden, inter)),
            ] {
                native.insert(
                    format!("{p}.{proj}.weight"),
                    Arc::new(RefusingDenseNative {
                        dims,
                        device: dev.clone(),
                    }),
                );
            }
        }

        let source = RefusingDenseKreaSource {
            dense,
            native,
            device: dev,
        };
        let te = KreaTextEncoder::load_from_source(&source, "language_model", &cfg).unwrap();
        let census = te.lm.weight_census().projections;
        assert_eq!(census.fp8_e4m3.count, (cfg.num_layers * 7) as u64);
        assert_eq!(census.dense.count, 0);
    }

    #[test]
    fn catmull_rom_resize_matches_image_crate_bit_for_bit() {
        use candle_llm::core_llm::vision_preprocess::resize_catmull_rom_u8;
        use image::{imageops::FilterType, RgbImage};

        // High-contrast nonuniform fixture: sharp 0/255 step edges, diagonal checkerboard, and
        // smooth gradients designed to trigger cubic overshoot (< 0 and > 255) in the vertical
        // intermediate pass.
        let make_fixture = |h: usize, w: usize| -> Vec<u8> {
            let mut buf = vec![0u8; h * w * 3];
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 3;
                    buf[i] = if (x + y) % 2 == 0 { 255 } else { 0 };
                    buf[i + 1] = if y < h / 2 {
                        if x % 3 == 0 {
                            255
                        } else {
                            4
                        }
                    } else {
                        ((x * 17 + y * 31) % 256) as u8
                    };
                    buf[i + 2] = if x * 3 < w {
                        255
                    } else if x * 3 < 2 * w {
                        0
                    } else {
                        250
                    };
                }
            }
            buf
        };

        for (in_h, in_w, out_h, out_w) in [
            (17usize, 23usize, 35usize, 41usize), // upscale both
            (37, 29, 13, 19),                     // downscale both
            (19, 31, 32, 14),                     // upscale vertical, downscale horizontal
            (24, 15, 11, 28),                     // downscale vertical, upscale horizontal
            (12, 12, 12, 12),                     // identity
        ] {
            let src = make_fixture(in_h, in_w);
            let actual = resize_catmull_rom_u8(&src, in_h, in_w, out_h, out_w).unwrap();
            let img = RgbImage::from_raw(in_w as u32, in_h as u32, src).unwrap();
            let expected =
                image::imageops::resize(&img, out_w as u32, out_h as u32, FilterType::CatmullRom);
            let expected_f32: Vec<f32> = expected.as_raw().iter().map(|&b| b as f32).collect();
            assert_eq!(
                actual, expected_f32,
                "Catmull-Rom resize mismatch for {in_w}x{in_h} -> {out_w}x{out_h}"
            );
        }
    }
}
