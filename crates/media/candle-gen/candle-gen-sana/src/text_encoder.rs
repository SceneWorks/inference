//! SANA **text conditioning** — a thin wrapper that REUSES PiD's native gemma-2-2b-it CHI caption
//! encoder (sc-11779, the Windows/CUDA + Linux sibling of mlx-gen-sana's sc-8488 / mlx-gen #614).
//!
//! SANA and PiD share the **exact same** text-conditioning lineage: a fixed Complex-Human-Instruction
//! (CHI) prompt is prepended to the user caption, the pair is tokenized (`add_special_tokens=True` →
//! leading `<bos>`) and right-padded/truncated to `num_chi_tokens + max_sequence_length − 2`, the
//! gemma-2-2b-it **decoder** is run in encoder/feature-extraction mode (its **last-hidden** states,
//! NOT generation logits — diffusers `_get_gemma_prompt_embeds` does `prompt_embeds[0]`, i.e.
//! `last_hidden_state`), and finally `select_index = [0] + range(−(max_seq_len − 1), 0)` gathers
//! exactly `max_sequence_length` tokens → `[1, 300, 2304]`.
//!
//! That is **byte-for-byte** [`candle_gen_pid::CaptionEncoder`]'s algorithm (the same encoder body,
//! padding-mask handling, last-hidden extraction, and [`candle_gen_pid::caption::select_index`]
//! token-selection policy that PiD uses). The two diverge in exactly **one** place: the CHI prompt
//! text. PiD's released `_CHI_PROMPT` wraps `Enhanced prompt` in escaped **double**-quotes; SANA's
//! `complex_human_instruction` list (diffusers `pipeline_sana.py`, NVlabs/Sana) wraps it in
//! **single**-quotes. Everything else in the joined string — wording, the two examples, the trailing
//! `"User Prompt: "`, the `\n` joins — is identical. Because the quote difference changes the
//! tokenization, we do NOT reuse PiD's CHI text: we pass SANA's exact text via
//! [`candle_gen_pid::CaptionEncoder::with_chi_prompt`].
//!
//! Reuse seam: `candle-gen-sana` depends on `candle-gen-pid` and constructs a [`CaptionEncoder`] with
//! [`SANA_CHI_PROMPT`]. The Gemma-2 forward, padding-mask handling, and token-selection policy live
//! once, in `candle-gen-pid`; nothing is copy-pasted here.
//!
//! ## Mask handling
//! `_get_gemma_prompt_embeds` returns `(prompt_embeds, prompt_attention_mask)` and `encode_prompt`
//! gathers the **same** `select_index` from both. [`SanaTextEncoder::encode_with_mask`] preserves that
//! paired `[1, 300, 2304]` / `[1, 300]` result for every Base and Sprint cross-attention route. This
//! intentionally differs from PiD's inference net, which discards `emb_masks`.

use std::path::Path;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::{sorted_safetensors, Result, Weights};
use candle_gen_pid::{CaptionEncoder, Gemma2, Gemma2Config};

/// SANA's max caption sequence length (`max_sequence_length=300` in diffusers `SanaPipeline`). Also
/// the token count of the [`SanaTextEncoder::encode`] output's sequence axis (`[1, 300, 2304]`).
pub const MAX_SEQUENCE_LENGTH: i32 = 300;

/// The merged single-file gemma-2-2b-it checkpoint name (matches PiD's `GEMMA_MERGED_FILE` and the
/// un-gated `SceneWorks/gemma-2-2b-it` mirror layout).
const GEMMA_MERGED_FILE: &str = "gemma-2-2b-it.safetensors";

/// SANA's Complex-Human-Instruction (CHI) prompt: `"\n".join(complex_human_instruction)` from
/// diffusers `pipeline_sana.py` (matching NVlabs/Sana). Identical to PiD's
/// [`candle_gen_pid::caption::CHI_PROMPT`] template **except** `Enhanced prompt` is wrapped in
/// single-quotes here (PiD uses double-quotes); the difference is load-bearing because it changes the
/// tokenization. The user caption is appended directly after the trailing `"User Prompt: "`.
pub const SANA_CHI_PROMPT: &str = "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:\n- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.\n- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.\nHere are examples of how to transform or refine prompts:\n- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.\n- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.\nPlease generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:\nUser Prompt: ";

/// SANA Gemma-2 CHI text encoder: prompt → `[1, 300, 2304]` caption embedding for the SANA trunk's
/// `attn2` cross-attention. A thin wrapper over the reused [`candle_gen_pid::CaptionEncoder`], wired
/// with [`SANA_CHI_PROMPT`].
pub struct SanaTextEncoder {
    inner: CaptionEncoder,
}

impl SanaTextEncoder {
    /// Build from a constructed [`Gemma2`] decoder (loaded from the un-gated
    /// `SceneWorks/gemma-2-2b-it` mirror) and the gemma `tokenizer.json` path. Uses SANA's
    /// [`SANA_CHI_PROMPT`] via the shared [`CaptionEncoder::with_chi_prompt`] seam — no encoder body
    /// is duplicated.
    pub fn new(gemma: Gemma2, tokenizer_json: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            inner: CaptionEncoder::with_chi_prompt(gemma, tokenizer_json, SANA_CHI_PROMPT)?,
        })
    }

    /// Load gemma-2-2b-it from a snapshot directory and build the SANA text encoder. Prefers the
    /// merged single-file checkpoint (`<dir>/gemma-2-2b-it.safetensors`), else loads the snapshot's
    /// sharded `*.safetensors`. The gemma decoder runs f32 (the parity target + the dense-GEMM-safe
    /// path), mirroring [`candle_gen_pid::PidEngine::load`].
    pub fn from_snapshot(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let merged = dir.join(GEMMA_MERGED_FILE);
        let gw = if merged.is_file() {
            Weights::from_file(&merged, device, DType::F32)?
        } else {
            let files = sorted_safetensors(dir, "sana gemma text encoder")?;
            Weights::from_files(&files, device, DType::F32)?
        };
        // A Candle-native stored-GGML encoder's declared widths (SW-7285): its blocks are admitted
        // against the marker's `bits` plus any `overrides`, not a uniform width.
        let declared = candle_gen::quant::stored_ggml::StoredGgmlWidths::from_component_dir(dir)
            .map_err(|e| candle_gen::CandleError::Msg(e.to_string()))?;
        let gemma = Gemma2::from_weights_declared(
            &gw,
            "model.",
            &Gemma2Config::gemma_2_2b(),
            declared.as_ref(),
        )?;
        Self::new(gemma, dir.join("tokenizer.json"))
    }

    /// CHI-prompt token count (`num_chi_prompt_tokens = len(tokenizer.encode(chi_prompt))` in the
    /// reference — includes the leading `<bos>`).
    pub fn num_chi_tokens(&self) -> i32 {
        self.inner.num_chi_tokens()
    }

    /// The padded `(input_ids, attention_mask)` for a caption (length `num_chi_tokens + 300 − 2`,
    /// before token selection). This is Gemma's input mask, exposed for tokenizer/CHI parity. The
    /// public render contract is [`Self::encode_with_mask`]: it gathers the released `select_index`
    /// from both last-hidden states and this mask, then every Base and Sprint route threads the
    /// returned `[1, 300]` mask into transformer `attn2`.
    pub fn token_ids(&self, caption: &str) -> Result<(Vec<i32>, Vec<i32>)> {
        self.inner.token_ids(&preprocess(caption))
    }

    /// Encode one caption to the SANA caption embedding `[1, 300, 2304]` (gemma last-hidden,
    /// `select_index`-gathered). Byte/shape-compatible with
    /// [`crate::transformer::SanaTransformer::forward`]'s `caption` argument.
    pub fn encode(&self, caption: &str) -> Result<Tensor> {
        self.inner.encode(&preprocess(caption))
    }

    /// Encode one caption to `([1, 300, 2304]` embeddings, `[1, 300]` padding mask`)`. Both tensors
    /// use the same released `select_index`; SANA's Base and Sprint transformer routes apply the mask
    /// to cross-attention while PiD's mask-free consumer continues to use [`Self::encode`].
    pub fn encode_with_mask(&self, caption: &str) -> Result<(Tensor, Tensor)> {
        self.inner.encode_with_mask(&preprocess(caption))
    }
}

/// SANA prompt preprocessing — diffusers `SanaPipeline._text_preprocessing(clean_caption=False)` runs
/// `text.lower().strip()` on the user prompt before prepending the CHI instruction. Keep this local to
/// SANA: the shared PiD encoder intentionally preserves raw case for its own checkpoint contract.
fn preprocess(caption: &str) -> String {
    caption.trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::preprocess;

    fn braced_item<'a>(source: &'a str, marker: &str) -> &'a str {
        let start = source.find(marker).unwrap();
        let open = source[start..].find('{').unwrap() + start;
        let mut depth = 0usize;
        for (offset, byte) in source[open..].bytes().enumerate() {
            match byte {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &source[start..open + offset + 1];
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced item {marker}")
    }

    /// Each function that must pass on a preprocessed caption, and the call that does.
    type Calls = &'static [(&'static str, &'static str)];

    const CANDLE_CALLS: Calls = &[
        (
            "pub fn token_ids(",
            "self.inner.token_ids(&preprocess(caption))",
        ),
        ("pub fn encode(", "self.inner.encode(&preprocess(caption))"),
        (
            "pub fn encode_with_mask(",
            "self.inner.encode_with_mask(&preprocess(caption))",
        ),
    ];

    /// MLX's `encode_with_mask` is its cancelable form without a cancel flag (SW-5375), and that
    /// one preprocesses.
    const MLX_CALLS: Calls = &[
        (
            "pub fn token_ids(",
            "self.inner.token_ids(&preprocess(caption))",
        ),
        ("pub fn encode(", "self.inner.encode(&preprocess(caption))"),
        (
            "pub fn encode_with_mask(",
            "self.encode_with_mask_cancelable(caption, None)",
        ),
        (
            "pub(crate) fn encode_with_mask_cancelable(",
            "self.inner.encode_with_mask_cancelable(&preprocess(caption), cancel)",
        ),
    ];

    fn check_public_preprocessing(source: &str, calls: Calls) -> Result<(), String> {
        for (marker, call) in calls {
            // Without whitespace, since rustfmt breaks a long call chain over lines.
            let squeeze = |text: &str| text.split_whitespace().collect::<String>();
            if !squeeze(braced_item(source, marker)).contains(&squeeze(call)) {
                return Err(format!("{marker} must apply canonical SANA preprocessing"));
            }
        }
        Ok(())
    }

    #[test]
    fn preprocess_lowercases_and_trims() {
        // Keep this fixture byte-for-byte aligned with mlx-gen-sana's sibling test: both backends
        // must feed identical user text into their shared PiD-derived caption encoder.
        assert_eq!(
            preprocess("  Fox Watching From The Edge  "),
            "fox watching from the edge"
        );
        assert_eq!(preprocess("A FOX"), "a fox");
        assert_eq!(preprocess("already lower"), "already lower");
        assert_eq!(preprocess(""), "");

        let candle = include_str!("text_encoder.rs");
        let mlx = include_str!("../../../mlx-gen/mlx-gen-sana/src/text_encoder.rs");
        for (whole, calls) in [(candle, CANDLE_CALLS), (mlx, MLX_CALLS)] {
            check_public_preprocessing(whole, calls).unwrap();
            let preprocessing = calls
                .iter()
                .filter(|(_, call)| call.contains("&preprocess(caption)"));
            assert_eq!(preprocessing.clone().count(), 3);
            for (marker, _) in preprocessing {
                let item = braced_item(whole, marker);
                let mutated = item.replacen("&preprocess(caption)", "caption", 1);
                assert_ne!(item, mutated);
                let start = whole.find(marker).unwrap();
                let source = format!(
                    "{}{}{}",
                    &whole[..start],
                    mutated,
                    &whole[start + item.len()..]
                );
                assert!(
                    check_public_preprocessing(&source, calls).is_err(),
                    "{marker}: bypassing SANA preprocessing must fail"
                );
            }
        }
    }
}
