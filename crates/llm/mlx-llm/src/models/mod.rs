//! Concrete model decoders built on the [`crate::primitives`].
//!
//! Story 7156 ships the generic Llama decoder. Each decoder uses an **immutable `&self` forward**
//! and a `from_weights` constructor — deliberately *not* mlx-rs's `&mut self` `Module` trait, so a
//! single loaded model can be shared and driven concurrently in the batch dimension later. The only
//! mutable state in a forward pass is the KV cache, threaded in as `&mut dyn KvCache`.

pub mod block_draft;
pub mod deepstack;
pub mod dflash2;
pub mod dspine;
pub mod gemma4_assistant;
pub mod gemma4_mm;
pub mod gemma4_vision;
pub(crate) mod glimmer_vision;
pub mod gpt_bigcode;
pub mod llama;
pub(crate) mod nemochonk;
pub mod qwen25_vision;
pub mod qwen35;
pub mod qwen35_vision;
pub mod siglip;
pub mod starcoder2;
pub mod starvector_vision;

pub use block_draft::{
    BlockDraft, BlockDraftContext, BlockDraftIdentity, BlockDraftPrefixSnapshot,
};
pub use dflash2::DFlash2Draft;
pub use dspine::{DSpineBlock, DSpineDraft};
pub use gemma4_assistant::{
    is_gemma4_assistant_dir, read_num_assistant_tokens, Gemma4AssistantConfig,
    Gemma4AssistantDraft, Gemma4AssistantMaskedEmbedder, Gemma4AssistantSharedKv,
    Gemma4AssistantTextConfig, DEFAULT_NUM_ASSISTANT_TOKENS,
};
pub use gemma4_mm::{
    Gemma4AudioConfig, Gemma4AudioEmbedder, Gemma4Layout, Gemma4Mm, Gemma4MmConfig,
    Gemma4VisionConfig, Gemma4VisionEmbedder,
};
pub use gemma4_vision::{
    aspect_ratio_preserving_size, preprocess_gemma4_image, soft_token_geometry,
    Gemma4PreprocessedPatches, Gemma4VisionEmbedder as Gemma4VitEmbedder, Gemma4VisionGeometry,
    Gemma4VisionModel, Gemma4VisionTokens, Gemma4VisionTower,
};
pub use gpt_bigcode::{GptBigCode, GptBigCodeConfig};
pub use llama::{CausalLm, DecoderLayer, DeepStackFeatures, TapOutput, TapPositions};
pub use qwen25_vision::{
    split_vit_features as split_qwen25_vit_features, CuSeqlensMode, Qwen25VisionConfig,
    Qwen25VisionModel, VisionGrid,
};
pub use qwen35::{Qwen35Cache, Qwen35Config, Qwen35Model};
pub use qwen35_vision::{
    Qwen35VisionConfig, Qwen35VisionModel, Qwen35VisionOutput, Qwen3VLVisionConfig,
    Qwen3VLVisionModel, Qwen3VLVisionOutput,
};
pub use siglip::{SiglipVisionConfig, SiglipVisionTower};
pub use starcoder2::{StarCoder2, StarCoder2Config};
pub use starvector_vision::{StarVectorAdapter, StarVectorClipVision, IMAGE_SIZE, IMAGE_TOKENS};

use mlx_rs::Array;

use crate::decode::Decode;
use crate::error::Result;
use crate::models::deepstack::MropePositions;
use crate::primitives::kv_cache::KvCache;

/// The multimodal (Qwen-VL) decoder seam: everything the provider needs to build an image/video
/// prefill and decode, independent of which backbone powers the VLM — the Qwen3.6 hybrid
/// ([`Qwen35Model`], Gated-DeltaNet linear attention) or the generic full-attention decoder
/// ([`CausalLm`], which serves Qwen3-VL).
///
/// Both backbones share the *same* vision tower (`Qwen3VLVisionModel == Qwen35VisionModel`) and the
/// *same* multimodal conventions (interleaved M-RoPE + DeepStack); only the decoder math differs.
/// This trait lets the provider drive vision **once** through `&dyn VlmDecode` instead of forking on
/// the concrete decoder type. The method bodies remain the decoders' own (backend- and
/// architecture-specific inherent methods); the trait just unifies the dispatch.
pub trait VlmDecode: Decode {
    /// Embed token ids `[1, S]` → `[1, S, hidden]` in the compute dtype — the splice point where the
    /// multimodal path overwrites placeholder rows with the vision tower's merged patch features.
    fn embed_input_ids(&self, input_ids: &Array) -> Result<Array>;

    /// Replace every row whose id is any of `placeholder_tokens` (`<|image_pad|>` / `<|video_pad|>`)
    /// with the next `vision_features` row, in sequence order — the mixed image+video splice.
    fn splice_vision_features(
        &self,
        embeds: &Array,
        input_ids: &[i32],
        vision_features: &Array,
        placeholder_tokens: &[i32],
    ) -> Result<Array>;

    /// Interleaved-M-RoPE 3-D position rows (temporal/height/width) + the `mrope_delta`, computed
    /// over the image **and** video grids.
    #[allow(clippy::too_many_arguments)]
    fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions>;

    /// Prefill precomputed `embeds` `[1, S, hidden]` with interleaved M-RoPE from the explicit 3-D
    /// `positions` **and DeepStack feature fusion**, returning last-position logits `[1, vocab]`.
    /// `cache` is the decoder's own cache (from [`Decode::make_cache`]); each impl downcasts it
    /// internally. Unifies the two backbones' deepstack-prefill methods under one name.
    ///
    /// `input_ids` are the tokens `embeds` stand for, visual rows as their placeholder tokens.
    /// Qwen4's lookup hashes them; every other decoder ignores them.
    fn prefill_with_deepstack(
        &self,
        input_ids: &[i32],
        embeds: &Array,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Array],
    ) -> Result<Array>;
}
