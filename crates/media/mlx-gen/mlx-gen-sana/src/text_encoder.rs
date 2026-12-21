//! SANA **text conditioning** — a thin wrapper that REUSES PiD's native gemma-2-2b-it CHI caption
//! encoder (epic 8485, story sc-8488).
//!
//! SANA and PiD share the **exact same** text-conditioning lineage: a fixed Complex-Human-Instruction
//! (CHI) prompt is prepended to the user caption, the pair is tokenized (`add_special_tokens=True` →
//! leading `<bos>`) and right-padded/truncated to `num_chi_tokens + max_sequence_length − 2`, the
//! gemma-2-2b-it **decoder** is run in encoder/feature-extraction mode (its **last-hidden** states,
//! NOT generation logits — diffusers `_get_gemma_prompt_embeds` does `prompt_embeds[0]`, i.e.
//! `last_hidden_state`), and finally `select_index = [0] + range(-(max_seq_len − 1), 0)` gathers
//! exactly `max_sequence_length` tokens → `[1, 300, 2304]`.
//!
//! That is **byte-for-byte** [`mlx_gen_pid::CaptionEncoder`]'s algorithm (verified against the frozen
//! `mflux` reference and against diffusers `SanaPipeline.encode_prompt` /
//! `_get_gemma_prompt_embeds`). The two diverge in exactly **one** place: the CHI prompt text. PiD's
//! released `_CHI_PROMPT` wraps `Enhanced prompt` in escaped **double**-quotes; SANA's
//! `complex_human_instruction` list (diffusers `pipeline_sana.py`, NVlabs/Sana) wraps it in
//! **single**-quotes. Everything else in the joined string — wording, the two examples, the trailing
//! `"User Prompt: "`, the `\n` joins — is identical. Because the quote difference changes the
//! tokenization, we do NOT reuse PiD's CHI text: we pass SANA's exact text via
//! [`mlx_gen_pid::CaptionEncoder::with_chi_prompt`].
//!
//! Reuse seam: `mlx-gen-sana` depends on `mlx-gen-pid` and constructs a [`CaptionEncoder`] with
//! [`SANA_CHI_PROMPT`]. The Gemma-2 forward, padding-mask handling, and token-selection policy live
//! once, in `mlx-gen-pid`; nothing is copy-pasted here.
//!
//! ## Mask handling
//! `_get_gemma_prompt_embeds` returns `(prompt_embeds, prompt_attention_mask)` and `encode_prompt`
//! gathers the **same** `select_index` from both. [`SanaTextEncoder::encode_with_mask`] returns both
//! gathered arrays; the pipeline threads `caption_mask` through the internal
//! `SanaTransformer::forward_with_memory` path into every block's `attn2` cross-attention.
//! This is required for correctness: short captions leave most of the 300 positions padded, and
//! attending to those padding embeddings would swamp the real conditioning.

use std::path::Path;

use mlx_rs::Array;

use mlx_gen::Result;
use mlx_gen_pid::CaptionEncoder;
pub use mlx_gen_pid::{Gemma2, Gemma2Config};

/// SANA's max caption sequence length (`max_sequence_length=300` in diffusers `SanaPipeline`).
pub const MAX_SEQUENCE_LENGTH: i32 = 300;

/// SANA's Complex-Human-Instruction (CHI) prompt: `"\n".join(complex_human_instruction)` from
/// diffusers `pipeline_sana.py` (matching NVlabs/Sana). Identical to PiD's CHI template **except**
/// `Enhanced prompt` is wrapped in single-quotes here (PiD uses double-quotes); the difference is
/// load-bearing because it changes the tokenization. The user caption is appended directly after the
/// trailing `"User Prompt: "`.
pub const SANA_CHI_PROMPT: &str = "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:\n- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.\n- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.\nHere are examples of how to transform or refine prompts:\n- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.\n- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.\nPlease generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:\nUser Prompt: ";

/// SANA Gemma-2 CHI text encoder: prompt → `[1, 300, 2304]` caption embedding for the SANA trunk's
/// `attn2` cross-attention. A thin wrapper over the reused [`mlx_gen_pid::CaptionEncoder`], wired with
/// [`SANA_CHI_PROMPT`].
pub struct SanaTextEncoder {
    inner: CaptionEncoder,
}

impl SanaTextEncoder {
    /// Build from a constructed [`Gemma2`] decoder (loaded from the un-gated
    /// `SceneWorks/gemma-2-2b-it` mirror, epic 7840) and the gemma `tokenizer.json` path. Uses SANA's
    /// [`SANA_CHI_PROMPT`].
    pub fn new(gemma: Gemma2, tokenizer_json: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            inner: CaptionEncoder::with_chi_prompt(gemma, tokenizer_json, SANA_CHI_PROMPT)?,
        })
    }

    /// Load gemma-2-2b-it from a snapshot directory (`<dir>/gemma-2-2b-it.safetensors` +
    /// `<dir>/tokenizer.json`) and build the SANA text encoder.
    pub fn from_snapshot(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_snapshot_with_window(dir, None)
    }

    pub(crate) fn from_snapshot_with_window(
        dir: impl AsRef<Path>,
        window: Option<usize>,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let file = dir.join("gemma-2-2b-it.safetensors");
        let source = mlx_gen::WeightsSource::File(file.clone());
        let plan = mlx_gen::gen_core::weight_plan::WeightPlan::new(
            "sana_text_encoder_mlx",
            vec![crate::weight_plan::sana_text_encoder_component_plan()],
        );
        let cancel = mlx_gen::CancelFlag::new();
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let gemma = mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
            &plan,
            "text_encoder",
            &source,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| mlx_gen::weights::Weights::from_file(&file),
            |_compiled, w| Ok(w),
            |_compiled, w| Ok(w),
            |_compiled, w| Ok(w),
            |_compiled, w| {
                let config = Gemma2Config::gemma_2_2b();
                if let Some(window) = window {
                    Gemma2::from_streamed_source(w, &file, "model.", &config, window)
                } else {
                    let gemma = Gemma2::from_weights(&w, "model.", &config)?;
                    // Materialize the resident caption encoder at load (sc-24245).
                    w.materialize_accessed()?;
                    Ok(gemma)
                }
            },
            |_compiled, gemma| Ok(gemma),
            |gemma, _receipt| Ok(gemma),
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
    /// from both last-hidden states and this mask, then every base and Sprint route threads the
    /// returned `[1, 300]` mask into transformer `attn2`.
    pub fn token_ids(&self, caption: &str) -> Result<(Vec<i32>, Vec<i32>)> {
        self.inner.token_ids(&preprocess(caption))
    }

    /// Encode one caption to the SANA caption embedding `[1, 300, 2304]` (gemma last-hidden,
    /// `select_index`-gathered). Byte/shape-compatible with
    /// [`crate::transformer::SanaTransformer::forward`]'s `caption` argument.
    pub fn encode(&self, caption: &str) -> Result<Array> {
        self.inner.encode(&preprocess(caption))
    }

    /// Encode one caption to `([1, 300, 2304]` embeddings, `[1, 300]` padding mask`)`. Both arrays use
    /// the same released `select_index = [0] + range(-(300 - 1), 0)`; this is not the longer Gemma
    /// input mask returned by [`Self::token_ids`]. Every advertised SANA base and Sprint render route
    /// applies this gathered mask in transformer `attn2` cross-attention (diffusers passes it as
    /// `prompt_attention_mask`). Required for correctness: a short caption leaves the 300 slots mostly
    /// PAD, so without the mask the padding embeddings swamp the real conditioning.
    pub fn encode_with_mask(&self, caption: &str) -> Result<(Array, Array)> {
        self.encode_with_mask_cancelable(caption, None)
    }

    pub(crate) fn verify_streamed_layers(&self, passes: usize) -> Result<(usize, usize, usize)> {
        let Some(observed) = self.inner.streamed_layers() else {
            return Err(mlx_gen::Error::Unsupported(
                "SANA requested a caption encoder window but did not load the streamed decoder"
                    .into(),
            ));
        };
        let layers = passes * Gemma2Config::gemma_2_2b().num_layers as usize;
        if observed != (passes, layers, layers) {
            return Err(mlx_gen::Error::Msg(format!("SANA caption window expected {passes} passes and {layers} materialized/released layers, observed {observed:?}")));
        }
        Ok(observed)
    }

    pub(crate) fn set_stream_window_size(&self, window: usize) -> Result<()> {
        self.inner.set_stream_window_size(window)
    }

    pub(crate) fn encode_with_mask_cancelable(
        &self,
        caption: &str,
        cancel: Option<&mlx_gen::CancelFlag>,
    ) -> Result<(Array, Array)> {
        self.inner
            .encode_with_mask_cancelable(&preprocess(caption), cancel)
    }
}

/// SANA prompt preprocessing — diffusers `SanaPipeline._text_preprocessing(clean_caption=False)` runs
/// `text.lower().strip()` on the user prompt BEFORE prepending the CHI instruction (sc-9927). SANA is
/// conditioned entirely on lowercased captions, so skipping this feeds the gemma out-of-distribution
/// mixed-case tokens (e.g. `" Fox"` vs `" fox"`): the single differing token at the caption boundary
/// propagates through the gemma's causal attention into a ~13% caption-embedding divergence and a
/// visibly over-saturated / stylized result. The CHI prefix is applied downstream and is NOT lowered.
fn preprocess(caption: &str) -> String {
    caption.trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::preprocess;

    #[test]
    fn preprocess_lowercases_and_trims() {
        // Matches diffusers `_text_preprocessing(clean_caption=False)` = `text.lower().strip()`
        // (sc-9927). A mixed-case prompt must reach the gemma lowercased or SANA is conditioned OOD.
        assert_eq!(
            preprocess("  Fox Watching From The Edge  "),
            "fox watching from the edge"
        );
        assert_eq!(preprocess("A FOX"), "a fox");
        assert_eq!(preprocess("already lower"), "already lower");
        assert_eq!(preprocess(""), "");
    }
}
