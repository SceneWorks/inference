//! Concrete model decoders built on the [`crate::primitives`].
//!
//! The generic Llama decoder uses an **immutable `&self` forward** and a `from_weights`
//! constructor, so a single loaded model can be shared and driven concurrently in the batch
//! dimension later. The only mutable state in a forward pass is the KV cache, threaded in as
//! `&mut dyn KvCache`.

pub mod block_draft;
pub mod deepstack;
pub mod gemma4_assistant;
pub mod gemma4_mm;
pub mod gemma4_vision;
pub(crate) mod glimmer_source;
pub(crate) mod glimmer_vision;
pub mod llama;
pub(crate) mod nemochonk;
pub mod qwen25_vision;
pub mod qwen35;
pub mod qwen35_vision;
pub mod siglip;
pub mod starcoder2;

use candle_core::Tensor;

use crate::decode::stream::Decode;
use crate::error::Result;
use crate::primitives::kv_cache::KvCache;

pub use block_draft::{
    BlockDraft, BlockDraftContext, BlockDraftIdentity, BlockDraftPrefixSnapshot, DFlash2Draft,
    DSpineDraft, DraftSource,
};
pub use deepstack::MropePositions;
pub use gemma4_assistant::{
    auto_prefers_gemma4_assistant, gemma4_assistant_load_memory_estimate,
    gemma4_assistant_request_bytes, gemma4_shared_kv_donor_layers, is_gemma4_assistant_dir,
    is_gemma4_assistant_json, Gemma4Assistant, Gemma4AssistantConfig,
    Gemma4AssistantMaskedEmbedder, Gemma4AssistantStepOutput, Gemma4SharedKv,
};
pub use gemma4_mm::{
    Gemma4AudioConfig, Gemma4AudioEmbedder, Gemma4Layout, Gemma4Mm, Gemma4MmConfig,
    Gemma4VisionConfig, Gemma4VisionEmbedder,
};
pub use gemma4_vision::{
    aspect_preserving_resize_dims, concat_projected as concat_gemma4_vision_projected,
    preprocess_gemma4_image, validate_soft_token_budget, Gemma4ProcessedImage, Gemma4VisionModel,
    DEFAULT_VIDEO_SOFT_TOKEN_BUDGET,
};
pub use llama::{shard_plan, CausalLm, DeepStackFeatures, RopeTables, TapOutput, TapPositions};
pub mod starvector;
pub use qwen25_vision::{
    split_vit_features as split_qwen25_vit_features, CuSeqlensMode, Qwen25VisionConfig,
    Qwen25VisionModel, VisionGrid,
};
pub use qwen35::{
    training as qwen_training, Qwen35Cache, Qwen35Config, Qwen35Model, Qwen35Mtp, Qwen35MtpCache,
    Qwen35PrefixState,
};
pub use qwen35_vision::{
    Qwen35VisionConfig, Qwen35VisionModel, Qwen35VisionOutput, Qwen35VisionWeights,
    Qwen3VLVisionConfig, Qwen3VLVisionModel, Qwen3VLVisionOutput,
};
pub use siglip::{
    select_vision_feature, SiglipVisionConfig, SiglipVisionOutput, SiglipVisionTower,
};
pub use starcoder2::{StarCoder2, StarCoder2Config};
pub use starvector::{
    StarVectorAdapter, StarVectorClip, StarVectorDecoder, StarVectorDecoderGeometry,
    StarVectorModel,
};

/// Split a decoder-layer checkpoint key `{root}.layers.{i}.{suffix}` into its root, layer index
/// and suffix (`model.layers.3.mlp.up_proj.weight` → `("model", 3, "mlp.up_proj.weight")`), or
/// `None` for a key outside a `layers.{i}` block (embeddings, the head, final norms, a vision
/// tower's `blocks.{i}`). The loaders' projection rules ([`llama::quantizes_layer_tensor`],
/// [`qwen35::quantizes_tensor`]) and load admission read keys through this one split (sc-24140).
pub(crate) fn split_layer_key(key: &str) -> Option<(&str, usize, &str)> {
    let (root, rest) = key.split_once(".layers.")?;
    let (index, suffix) = rest.split_once('.')?;
    Some((root, index.parse().ok()?, suffix))
}

/// The backend-neutral multimodal seam over a loaded decoder. Both Qwen-VL backbones — the Qwen3.6
/// hybrid linear/full-attention decoder ([`Qwen35Model`]) and the generic Qwen3-VL causal decoder
/// ([`CausalLm`]) — implement it, so the provider drives the image/video prefill + decode through
/// one trait object (`as_vlm`) rather than forking on the concrete decoder type (sc-8080, mirroring
/// mlx-llm's sc-8314 `VlmDecode` refactor). The [`Decode`] supertrait provides the post-prompt
/// continuation step (each decoder downcasts its own cache inside `step`).
pub trait VlmDecode: Decode {
    /// Embed token ids `[1, S]` → `[1, S, hidden]` in the compute dtype — the splice point where the
    /// multimodal path overwrites placeholder rows with the vision tower's merged patch features.
    fn embed_input_ids(&self, input_ids: &Tensor) -> Result<Tensor>;

    /// Replace every row of `embeds` `[1, S, hidden]` whose id is any of `placeholder_tokens`
    /// (`<|image_pad|>` / `<|video_pad|>`) with the next `vision_features` `[num_vision_tokens,
    /// hidden]` row, in sequence order — the mixed image+video splice.
    fn splice_vision_features(
        &self,
        embeds: &Tensor,
        input_ids: &[i32],
        vision_features: &Tensor,
        placeholder_tokens: &[i32],
    ) -> Result<Tensor>;

    /// Interleaved-M-RoPE 3-D position rows (temporal/height/width) + the `mrope_delta`, computed
    /// over the image **and** video grids (the `get_rope_index` port).
    fn mrope_positions_mm(
        &self,
        input_ids: &[i32],
        image_grid_thw: &[[i32; 3]],
        image_token_id: i32,
        video_grid_thw: &[[i32; 3]],
        video_token_id: i32,
        spatial_merge_size: i32,
    ) -> Result<MropePositions>;

    /// Prefill precomputed `embeds` `[1, S, hidden]` (with vision features spliced in) using
    /// interleaved M-RoPE from the explicit 3-D `positions` **and** DeepStack feature fusion: after
    /// decoder layer `i` (for `i < deepstack.len()`) the `i`-th tapped/merged ViT feature set is
    /// added to the `visual_pos_mask` rows. Returns last-position logits `[1, vocab]`.
    fn prefill_with_deepstack(
        &self,
        embeds: &Tensor,
        positions: [&[i32]; 3],
        cache: &mut dyn KvCache,
        visual_pos_mask: &[bool],
        deepstack: &[Tensor],
    ) -> Result<Tensor>;
}
