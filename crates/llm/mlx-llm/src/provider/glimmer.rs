//! Bind the shared Glimmer prompt, processor and grammar to the causal provider.
use super::*;
pub(super) mod draft;
#[cfg(all(test, unix))]
#[path = "../../../test-support/glimmer_draft_source.rs"]
mod draft_source;
pub(crate) mod packed;
use crate::models::{glimmer_vision::Tower, llama::Tile, qwen35::qwen4};
use core_llm::glimmer as g;
use mlx_rs::ops::indexing::TryIndexOp;

use crate::primitives::glimmer_lora::{Factors, Memory};
use crate::residency::WeightsSource;
use core_llm::adapter::glimmer::{validate_adapter_load, verify_base, Adapter, Base, Variant};
use core_llm::adapter::AdapterIdentity;
use std::{ops::Range, path::PathBuf};

/// Where every MLX build cuts a prefill: at 128 tokens, then every 512.
///
/// A product's rounding can depend on how many rows it computes, so these cuts depend on the
/// position alone: not on a stored prefix, a draft, the group or the free memory. A snapshot ends
/// on a cut, so a request that restores one goes on with the pieces of a cold request. Media do not
/// move the cuts, and no snapshot ends inside an item.
///
/// 512 is the piece a request short of memory already used, so nothing that fitted is refused. The
/// first cut lets a prompt under 512 tokens reuse a prefix at all.
const FIRST_CUT: usize = 128;
pub(super) const CUT: usize = qwen4::SMALL_PREFILL_TOKENS as usize;

fn last_cut(position: usize) -> usize {
    match position {
        0..FIRST_CUT => 0,
        FIRST_CUT..CUT => FIRST_CUT,
        _ => position - position % CUT,
    }
}

/// The pieces a prefill of `start..end` runs in. `fixed` takes the cuts of [`CUT`].
pub(super) fn prefill_pieces(fixed: bool, start: usize, end: usize) -> Vec<Range<usize>> {
    if !fixed {
        return qwen4::prefill_pieces((end - start) as i32)
            .map(|r| start + r.start as usize..start + r.end as usize)
            .collect();
    }
    let mut left = start;
    std::iter::from_fn(|| {
        let next = match left {
            0..FIRST_CUT => FIRST_CUT,
            _ => left - left % CUT + CUT,
        };
        let piece = left..next.min(end);
        left = piece.end;
        (!piece.is_empty()).then_some(piece)
    })
    .collect()
}

/// Move every snapshot down to a cut that is outside the media.
pub(super) fn align_to_cuts(
    candidates: &mut BoundaryCandidates,
    policy: PrefixCheckpointPolicy,
    media: &[g::Media<'_>],
) {
    let align = |position: Option<usize>| {
        let mut p = last_cut(position?);
        while let Some(m) = media
            .iter()
            .find(|m| m.tokens.start < p && p < m.tokens.end)
        {
            p = last_cut(m.tokens.start);
        }
        (p > 0).then_some(p)
    };
    let (root, end) = (candidates.shared_root, candidates.conversation_end);
    for position in [
        &mut candidates.document,
        &mut candidates.shared_root,
        &mut candidates.prev_message,
        &mut candidates.conversation_end,
    ] {
        *position = align(*position);
    }
    // The planner takes a root that ends the conversation for no root. Keep one that only the
    // alignment moved there, because it is protected from eviction.
    if policy.is_active()
        && root != end
        && candidates.shared_root.is_some()
        && candidates.shared_root == candidates.conversation_end
    {
        candidates.conversation_end = None;
    }
}

/// Keep the exact request renderer beside its expanded prompt for the
/// prefix planner and policy identity, including on dated replay.
pub(super) fn render<'a>(
    req: &'a TextLlmRequest,
    tokenizer: &core_llm::Tokenizer,
) -> CoreResult<(g::Chat, g::Prompt<'a>)> {
    let chat = g::Chat::for_request(req)?;
    let prompt = chat.encode(req, tokenizer)?;
    Ok((chat, prompt))
}

pub(crate) fn is_vision(name: &str) -> bool {
    [
        "model.vision_tower",
        "model.vision_adapter",
        "model.vision_projection",
    ]
    .iter()
    .any(|prefix| is_vision_tensor_for(name, prefix))
}

pub(crate) fn verify(spec: &LoadSpec) -> CoreResult<Base> {
    let base = verify_base(spec, Variant::Bf16)?;
    validate_sidecars(spec)?;
    Ok(base)
}

fn validate_sidecars(spec: &LoadSpec) -> CoreResult<()> {
    let read = |name| {
        read_json(spec.source_path(), name)
            .ok_or_else(|| CoreError::Load(format!("Glimmer requires valid {name}")))
    };
    g::Config::validate_processor(&read("processor_config.json")?)?;
    g::Config::validate_generation(&read("generation_config.json")?)
}

/// Seals retain absolute lexical filenames, including Hub symlinks. Keep
/// the parent comparison strict without resolving a symlink into its blob.
pub(super) fn streamed_source(
    root: &Path,
    shards: Vec<PathBuf>,
) -> CoreResult<crate::residency::StreamedWeightsSource> {
    Ok(crate::residency::StreamedWeightsSource::validated_dir(
        &std::path::absolute(root)?,
        shards,
    ))
}

/// Open only the sealed inventory, omitting independently staged components.
pub(super) fn open_weights(
    shards: &[PathBuf],
    stream: Option<&crate::residency::WeightsSource>,
    stage_vision: bool,
    plan: Option<&std::sync::Arc<g::source::Plan>>,
) -> CoreResult<Weights> {
    if let Some(plan) = plan {
        plan.base().ensure_unchanged()?;
        let weights = Weights::from_selected_with_plan(
            shards,
            |key| {
                !(stage_vision && is_vision(key)
                    || stream.is_some() && crate::residency::layer_index_of(key).is_some())
            },
            Some(plan),
        )
        .map_err(to_core)?;
        plan.base().ensure_unchanged()?;
        core_llm::check_load_canceled()?;
        return Ok(weights);
    }
    let excluded = |key: &str| stage_vision && is_vision(key);
    match stream {
        Some(source) => source.open_non_layer_excluding(excluded),
        None => Weights::from_selected_shards(shards, |key| !excluded(key)),
    }
    .map_err(to_core)
}

/// A validated pairing. There is deliberately no constructor from caller-supplied
/// factor names, identities, or an unverified in-memory weight map.
pub struct GlimmerLoraPlan {
    adapter: Adapter,
    packed: Option<std::sync::Arc<g::source::Plan>>,
    memory: Memory,
    stream: Option<WeightsSource>,
    stage_vision: bool,
    cancel: Option<core_llm::CancelFlag>,
}

impl GlimmerLoraPlan {
    /// Resolve and seal both sources before allocating device storage.
    pub fn validate(spec: &LoadSpec, variant: Variant) -> CoreResult<Self> {
        if matches!(variant, Variant::MlxQ8 | Variant::Int4) {
            if spec.adapter.is_none() {
                return Err(CoreError::Load("missing Glimmer adapter".into()));
            }
            return packed::admit(spec, None)?
                .and_then(|p| p.adapter)
                .filter(|a| a.base().variant() == variant)
                .ok_or_else(|| CoreError::Load("wrong Glimmer adapter base".into()));
        }
        Self::validate_pair(spec, variant)
    }

    fn validate_pair(spec: &LoadSpec, variant: Variant) -> CoreResult<Self> {
        let _guard = core_llm::install_load_cancel(spec.cancel.clone());
        core_llm::check_load_canceled()?;
        if !matches!(variant, Variant::Bf16 | Variant::MlxQ8 | Variant::Int4) {
            return Err(CoreError::Unsupported(format!(
                "Glimmer {variant:?} is not an MLX LoRA base"
            )));
        }
        let adapter = validate_adapter_load(spec, variant)?
            .ok_or_else(|| CoreError::Load("missing Glimmer adapter".into()))?;
        if adapter.identity.mapped_projection_count != adapter.projections.len() {
            return Err(CoreError::Load(
                "inconsistent Glimmer projection count".into(),
            ));
        }
        let memory = Memory::checked(
            &adapter.projections,
            adapter.identity.adapter_weight_bytes,
            adapter.identity.tensor_count,
        )?;
        let stream = spec
            .layer_residency
            .is_sequential()
            .then(|| {
                streamed_source(
                    spec.source_path(),
                    adapter.geometry.shards().map(ToOwned::to_owned).collect(),
                )
            })
            .transpose()?;
        Ok(Self {
            adapter,
            packed: None,
            memory,
            stream,
            stage_vision: spec.offload_policy.is_sequential(),
            cancel: spec.cancel.clone(),
        })
    }

    pub fn base(&self) -> &Base {
        &self.adapter.geometry
    }

    pub fn identity(&self) -> &AdapterIdentity {
        &self.adapter.identity
    }

    pub fn memory(&self) -> Memory {
        self.memory
    }

    /// After admission, open only the requested frozen residency and materialize
    /// the compact A/B banks once. Layer views never reopen the adapter file.
    pub fn open(&self) -> CoreResult<(Weights, Option<WeightsSource>)> {
        let _guard = core_llm::install_load_cancel(self.cancel.clone());
        core_llm::check_load_canceled()?;
        self.base().ensure_unchanged()?;
        let factors = Factors::read(&self.adapter, self.stream.as_ref(), self.cancel.as_ref())?;
        let shards: Vec<_> = self.base().shards().map(ToOwned::to_owned).collect();
        let mut weights = open_weights(
            &shards,
            self.stream.as_ref(),
            self.stage_vision,
            self.packed.as_ref(),
        )?;
        self.base().ensure_unchanged()?;
        core_llm::check_load_canceled()?;
        weights.glimmer_lora = Some(Box::new(factors));
        Ok((weights, self.stream.clone()))
    }
}

fn stack_bytes(layer: u64, window: Option<usize>) -> u64 {
    layer * window.unwrap_or_default().min(g::NUM_LAYERS) as u64
}

enum Encoder {
    Resident(Box<Tower>),
    Staged {
        config: g::Config,
        shards: Vec<PathBuf>,
        bytes: u64,
    },
}

pub(super) struct Runtime {
    encoder: Encoder,
    layer_bytes: u64,
    plan: Option<std::sync::Arc<g::source::Plan>>,
    adapter_memory: Option<Memory>,
    pub(super) draft: Option<g::draft::VerifiedDraft>,
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(super) admission: Option<LoadMemoryEstimate>,
    #[cfg(test)]
    pub(super) staged_loads: std::cell::Cell<usize>,
    pub(super) source: Option<Base>,
    pub(super) visual_ids: [i32; 2],
}

impl Runtime {
    pub(super) fn load(
        base: Base,
        cfg: &serde_json::Value,
        weights: &Weights,
        stage: bool,
        packed: Option<&packed::Admission>,
    ) -> CoreResult<Box<Self>> {
        let config = match packed {
            Some(p) => p.plan.config(),
            None => crate::config::glimmer_bf16(cfg).map_err(to_core)?,
        };
        let encoder = if let Some(p) = packed.filter(|_| stage) {
            Encoder::Staged {
                config,
                shards: p.vision_shards.clone(),
                bytes: p.vision_bytes,
            }
        } else if stage {
            let (shards, tensors) = vision_tower::vision_shards(
                base.shards().map(Path::to_owned).collect(),
                is_vision,
            )?;
            Encoder::Staged {
                config,
                shards,
                bytes: tensors.values().sum(),
            }
        } else {
            Encoder::Resident(Box::new(Tower::load(weights, config).map_err(to_core)?))
        };
        base.ensure_unchanged()?;
        Ok(Box::new(Self {
            encoder,
            layer_bytes: packed.map_or_else(
                || crate::load_memory::glimmer_decoder_layer_bytes(config),
                |p| p.layer_bytes,
            ),
            plan: packed
                .filter(|p| p.plan.mode() != g::source::Mode::Bf16)
                .map(|p| p.plan.clone()),
            draft: None,
            #[cfg(all(test, feature = "model-inference-proof"))]
            admission: packed.map(|p| p.estimate),
            adapter_memory: packed
                .and_then(|p| p.adapter.as_ref())
                .map(GlimmerLoraPlan::memory),
            #[cfg(test)]
            staged_loads: Default::default(),
            source: Some(base),
            visual_ids: [g::IMAGE_TOKEN_ID as i32, g::VIDEO_TOKEN_ID as i32],
        }))
    }

    #[cfg(test)]
    pub(super) fn tiny(tower: Tower) -> Self {
        Self {
            encoder: Encoder::Resident(Box::new(tower)),
            layer_bytes: 0,
            plan: None,
            draft: None,
            adapter_memory: None,
            #[cfg(feature = "model-inference-proof")]
            admission: None,
            staged_loads: Default::default(),
            source: None,
            visual_ids: [254, 255],
        }
    }

    /// A runtime for prompts without media, whose tower is never read.
    #[cfg(test)]
    pub(super) fn tiny_staged() -> Self {
        let config = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        Self {
            encoder: Encoder::Staged {
                config: g::Config::parse(&config).unwrap(),
                shards: Vec::new(),
                bytes: 0,
            },
            layer_bytes: 0,
            plan: None,
            draft: None,
            adapter_memory: None,
            #[cfg(feature = "model-inference-proof")]
            admission: None,
            staged_loads: Default::default(),
            source: None,
            visual_ids: [254, 255],
        }
    }

    pub(super) fn mode(&self) -> g::source::Mode {
        self.plan
            .as_ref()
            .map_or(g::source::Mode::Bf16, |p| p.mode())
    }

    /// Charged once per forward, including when all live lanes share a stack.
    pub(super) fn stack_bytes(&self, model: &CausalLm) -> u64 {
        stack_bytes(self.layer_bytes, model.stream_window_size())
    }

    pub(super) fn encoder_resident(&self) -> bool {
        matches!(self.encoder, Encoder::Resident(_))
    }

    /// Staged decoder layers and the on-demand tower use only the sealed
    /// shard inventory. Recheck file identity before and after reading.
    pub(super) fn check_source(&self) -> CoreResult<()> {
        if let Some(base) = &self.source {
            base.ensure_unchanged()?;
        }
        if let Some(draft) = &self.draft {
            draft.ensure_unchanged()?;
        }
        Ok(())
    }

    pub(super) fn vision_workspace(&self, media: &[g::Media<'_>]) -> CoreResult<u64> {
        let bytes = match &self.encoder {
            Encoder::Staged { bytes, .. } if !media.is_empty() => *bytes,
            _ => 0,
        };
        // vision_workspace already counts FP32 inputs and outputs. Affine
        // projection also upcasts scale, offset and additive bias per group.
        let affine = if !media.is_empty() && self.mode() == g::source::Mode::MlxQ8 {
            affine_vision_bytes()
        } else {
            0
        };
        vision_workspace(media)?
            .checked_add(affine)
            .and_then(|v| v.checked_add(bytes))
            .ok_or_else(|| CoreError::InvalidRequest("Glimmer staged encoder size overflow".into()))
    }

    /// Materialize one bounded decoder tile at a time. A large image can
    /// straddle two tiles, but each independent pair is encoded only once.
    pub(super) fn prefill(
        &self,
        model: &CausalLm,
        cache: &mut dyn KvCache,
        ids: &[i32],
        media: &[g::Media<'_>],
        start: usize,
    ) -> crate::Result<Array> {
        self.prefill_with(model, cache, ids, media, start, |_| Ok(()))
    }

    pub(super) fn prefill_with(
        &self,
        model: &CausalLm,
        cache: &mut dyn KvCache,
        ids: &[i32],
        media: &[g::Media<'_>],
        start: usize,
        mut observe: impl FnMut(&Array) -> crate::Result<()>,
    ) -> crate::Result<Array> {
        let fixed = model.decodes_by_row();
        if media.is_empty() && !fixed {
            return model.decode_logits(&input_ids(&ids[start..]), cache, start as i32);
        }
        let mut logits = None;
        self.for_each_tile(
            model,
            ids,
            media,
            start,
            self.passes(model, prefill_pieces(fixed, start, ids.len()), 0),
            |_, a| observe(a),
            |tiles, end| {
                let last = model.decode_logits_from_tiles(tiles, cache)?;
                if end < ids.len() {
                    MlxExecPolicy::new().materialize(&last)?;
                } else {
                    logits = Some(last);
                }
                Ok(())
            },
        )?;
        let logits =
            logits.ok_or_else(|| crate::Error::Msg("empty Glimmer prefill suffix".into()))?;
        if fixed {
            end_prefill(&[&logits])?;
        }
        Ok(logits)
    }

    /// The pieces that run through the decoder together. Resident layers take one at a time.
    /// Streamed layers are read from disk in every pass, so a pass takes as many as the request's
    /// price holds the rows of, with those of `taps` layers beside them.
    pub(super) fn passes(
        &self,
        model: &CausalLm,
        pieces: Vec<Range<usize>>,
        taps: usize,
    ) -> Vec<Vec<Range<usize>>> {
        let most = match model.stream_window_size() {
            Some(_) => streamed_rows(taps),
            None => 0,
        };
        let mut passes: Vec<Vec<Range<usize>>> = Vec::new();
        for piece in pieces {
            match passes.last_mut() {
                Some(pass) if piece.end - pass[0].start <= most => pass.push(piece),
                _ => passes.push(vec![piece]),
            }
        }
        passes
    }

    /// Serving and sequence scoring use the same ordered embedding slices.
    /// Consume a pass before another encoder pair can displace its buffers.
    /// `passes` covers `start..ids.len()` ([`Self::passes`]), and `consume` gets
    /// each one's embedded pieces and its end. Every prefill comes here, so
    /// this is where a target pass becomes a [`PrefillPiece`].
    ///
    /// [`PrefillPiece`]: crate::models::llama::PrefillPiece
    #[allow(clippy::too_many_arguments)]
    pub(super) fn for_each_tile(
        &self,
        model: &CausalLm,
        ids: &[i32],
        media: &[g::Media<'_>],
        start: usize,
        passes: Vec<Vec<Range<usize>>>,
        mut observe: impl FnMut(&[f32], &Array) -> crate::Result<()>,
        mut consume: impl FnMut(Vec<Tile>, usize) -> crate::Result<()>,
    ) -> crate::Result<()> {
        crate::decode::cancel::check_prefill()?;
        let begin = media.partition_point(|m| m.tokens.end <= start);
        let end = media.partition_point(|m| m.tokens.start < ids.len());
        let media = &media[begin..end];
        let staged;
        let tower = match &self.encoder {
            _ if media.is_empty() => None,
            Encoder::Resident(t) => Some(t.as_ref()),
            Encoder::Staged { config, shards, .. } => {
                let _load_cancel = crate::decode::cancel::prefill_load()?;
                let weights =
                    Weights::from_selected_with_plan(shards, is_vision, self.plan.as_ref())?;
                staged = Tower::load(&weights, *config)?;
                self.check_source()
                    .map_err(|e| crate::Error::Msg(e.to_string()))?;
                #[cfg(test)]
                self.staged_loads.set(self.staged_loads.get() + 1);
                Some(&staged)
            }
        };
        let mut cursor = 0;
        let mut current = None;
        for pass in passes {
            let mut tiles = Vec::with_capacity(pass.len());
            let end = pass.last().map_or(0, |piece| piece.end);
            let several = pass.len() > 1;
            for Range {
                start: left,
                end: right,
            } in pass
            {
                crate::decode::cancel::check_prefill()?;
                let tokens = &ids[left..right];
                let mut features = Vec::new();
                while let Some(item) = media.get(cursor) {
                    if item.tokens.start >= right {
                        break;
                    }
                    let encoded = match current.take() {
                        Some(a) => a,
                        None => {
                            let (pixels, a) =
                                tower.expect("non-empty Glimmer media").encode(item)?;
                            observe(&pixels, &a)?;
                            a
                        }
                    };
                    let a = left.saturating_sub(item.tokens.start) as i32;
                    let b = (right.min(item.tokens.end) - item.tokens.start) as i32;
                    features.push(encoded.try_index((a..b, ..))?);
                    if item.tokens.end > right {
                        current = Some(encoded);
                        break;
                    }
                    cursor += 1;
                }
                let mut x = model.embed_input_ids(&input_ids(tokens))?;
                if !features.is_empty() {
                    let refs: Vec<_> = features.iter().collect();
                    let rows = concatenate_axis(&refs, 0)?;
                    x = model.splice_vision_features(&x, tokens, &rows, &self.visual_ids)?;
                }
                if several {
                    // Hold the piece's rows alone while the encoder makes those of the next one.
                    MlxExecPolicy::new().materialize(&x)?;
                    drop(features);
                    qwen4::between_pieces()?;
                }
                tiles.push((x, left));
            }
            settled({
                let _piece = crate::models::llama::PrefillPiece::begin();
                consume(tiles, end)
            })?;
            if end < ids.len() {
                qwen4::between_pieces()?;
            }
        }
        Ok(())
    }
}

/// A pass of a prompt or a request that failed or was cancelled can leave products, launches of attention
/// and whole layers unfinished. MLX keeps the error of a command buffer until a wait on the stream reports
/// it, and the next request on that stream would get it. So wait here, for what little was submitted, and
/// keep only the pass's own error.
pub(super) fn settled<T, E>(pass: std::result::Result<T, E>) -> std::result::Result<T, E> {
    if pass.is_err() {
        #[cfg(test)]
        if tests::recorded(EndPrefill::Wait) {
            return pass;
        }
        let stream = mlx_rs::Stream::task_local_or_default();
        let _ = crate::primitives::synchronize_stream(&stream);
    }
    pass
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum EndPrefill {
    Evaluate(usize),
    Wait,
    Release,
}

/// Return the last piece's scratch to the system before the first step runs. [`request_bytes`]
/// prices the two apart. MLX keeps freed buffers, and a step can rarely reuse a piece's.
///
/// `kept` is all that the caller still reads from the piece. Its evaluation alone is not enough:
/// it can return before Metal's completion handler has freed the last command buffer's arrays.
pub(super) fn end_prefill(kept: &[&Array]) -> crate::Result<()> {
    let policy = MlxExecPolicy::new();
    for part in [
        EndPrefill::Evaluate(kept.len()),
        EndPrefill::Wait,
        EndPrefill::Release,
    ] {
        #[cfg(test)]
        if tests::recorded(part) {
            continue;
        }
        match part {
            EndPrefill::Evaluate(_) => settled(
                policy
                    .materialize_all(kept.iter().copied())
                    .map_err(crate::Error::from),
            )?,
            EndPrefill::Wait => policy.synchronize()?,
            EndPrefill::Release => {
                mlx_rs::memory::clear_cache();
                crate::decode::step_memory::forget();
            }
        }
    }
    Ok(())
}

impl ConstraintMask for g::Mask<'_> {
    fn allowed(&mut self) -> &[bool] {
        self.allowed()
    }
    fn allowed_packed_cached(
        &mut self,
        vocab: usize,
    ) -> (std::borrow::Cow<'_, [u32]>, Option<u64>, bool) {
        self.allowed_packed_cached(vocab)
    }
    fn accept(&mut self, token: i32) {
        self.accept(token);
    }
}
impl RewindableConstraintMask for g::Mask<'_> {
    fn checkpoint(&self) -> usize {
        self.checkpoint()
    }
    fn rewind(&mut self, checkpoint: usize) {
        self.rewind(checkpoint);
    }
    fn forced_tokens(&mut self, len: usize) -> Vec<i32> {
        self.forced_tokens(len)
    }
}

pub(super) fn affine_vision_bytes() -> u64 {
    4 * (2 * g::VISION_HIDDEN_SIZE * g::VISION_INTERMEDIATE_SIZE / g::q8::MLX_GROUP_SIZE
        + g::VISION_INTERMEDIATE_SIZE) as u64
}

pub(super) fn vision_workspace(media: &[g::Media<'_>]) -> CoreResult<u64> {
    let Some(n) = media.iter().map(|m| m.grid.height * m.grid.width).max() else {
        return Ok(0);
    };
    // One pair at a time. Count the FP32 resize, patch, position gather,
    // largest activation workspace and projections held for one decoder tile.
    // Twelve FP32 hidden planes also cover attention: up to 4 for BF16
    // residual, normed input, QKV, rotated Q/K and the segment output,
    // 2 for widened K/V, 2 for a contiguous copy of each, 2 for the
    // FP32 query and output tile, and 2 for reassembly. Segments replace
    // a dense mask. Price the three FP32 score buffers separately below.
    let n = n as u64;
    let h = g::VISION_HIDDEN_SIZE as u64;
    let attention = batched_vision_attention_bytes(
        1,
        n as usize,
        g::VISION_HEADS as i32,
        g::VISION_HEADS as i32,
        (g::VISION_HIDDEN_SIZE / g::VISION_HEADS) as i32,
    )
    .ok_or_else(|| CoreError::InvalidRequest("Glimmer vision attention overflow".into()))?;
    let features = (2 * g::MAX_IMAGE_TOKENS as u64 + qwen4::prefill_tokens() as u64)
        * g::HIDDEN_SIZE as u64
        * 2;
    Ok(attention
        + 4 * n * (3 * g::PATCH_FEATURES as u64 + 12 * h + 2 * g::VISION_INTERMEDIATE_SIZE as u64)
        + features)
}

pub(super) fn kv_bytes(
    cfg: &ModelConfig,
    positions: u64,
    element: u64,
    runtime: Option<&Runtime>,
) -> Option<u64> {
    if let Some(plan) = runtime
        .and_then(|r| r.plan.as_ref())
        .filter(|p| p.mode().kv(g::Attention::Global) == g::source::Kv::Int4)
    {
        return crate::primitives::kv_cache::ContiguousKvCache::glimmer_int4_bytes(
            plan.config(),
            1,
            usize::try_from(positions).ok()?,
        )
        .ok()
        .map(|n| n as u64);
    }
    let block = crate::primitives::kv_cache::KV_BLOCK_TOKENS as u64;
    let global = round_up(positions, block)?;
    (0..cfg.num_layers).try_fold(0_u64, |sum, i| {
        let attn = cfg.layer_attention(i);
        let rows = attn.sliding_window.map_or(global, |w| global.min(w as u64));
        sum.checked_add(checked_product([
            rows,
            attn.num_kv_heads as u64,
            attn.head_dim as u64,
            2,
            element,
        ])?)
    })
}

/// Includes the old K/V beside the growing global buffers and the local
/// tile before compaction. This is an allocation bound, not measured capacity.
pub(super) fn request_bytes(
    cfg: &ModelConfig,
    prompt: usize,
    new: u32,
    geometry: LlmMemoryGeometry,
    vision: u64,
    width: u32,
    glimmer: Option<&Runtime>,
) -> Option<u64> {
    let mode = glimmer.map_or(g::source::Mode::Bf16, Runtime::mode);
    let total = (prompt as u64).checked_add(new as u64)?;
    let keys = total.checked_add(width as u64)?;
    let active = prefill_rows(prompt, width);
    let packed = packed::workspace(mode, active, keys)?;
    let prefill = phase_bytes(cfg, total, active, geometry, vision, width, glimmer, packed)?;
    if mode != g::source::Mode::MlxQ8 {
        return Some(prefill);
    }
    // Its steps only submit their work, so they hold several layers' scratch,
    // but none of the prefill's: `end_prefill` returns that first.
    let step = step_bytes(cfg, total, geometry, width, glimmer)?;
    Some(prefill.max(step))
}

/// A verified block can hold more rows than a short prompt.
fn prefill_rows(prompt: usize, width: u32) -> usize {
    prompt
        .min(qwen4::prefill_tokens() as usize)
        .max(width as usize + 1)
}

/// The MLX Q8 request while it decodes steps of `width + 1` rows.
pub(super) fn step_bytes(
    cfg: &ModelConfig,
    total: u64,
    geometry: LlmMemoryGeometry,
    width: u32,
    glimmer: Option<&Runtime>,
) -> Option<u64> {
    let rows = width as usize + 1;
    let packed = packed::step_workspace(rows as u64, total.checked_add(width as u64)?)?;
    phase_bytes(cfg, total, rows, geometry, 0, width, glimmer, packed)
}

/// What the steps of an MLX Q8 request may leave in MLX's cache beside the rest of its price, for
/// [`StepMemory`](crate::decode::step_memory::StepMemory). `draft` is the plan of the block draft
/// that proposes for it.
pub(super) fn step_prices(
    cfg: &ModelConfig,
    prompt: usize,
    new: u32,
    geometry: LlmMemoryGeometry,
    width: u32,
    glimmer: Option<&Runtime>,
    draft: Option<&core_llm::glimmer::draft::DraftPlan>,
) -> Option<crate::decode::step_memory::Prices> {
    let mode = g::source::Mode::MlxQ8;
    let total = (prompt as u64).checked_add(new as u64)?;
    let keys = total.checked_add(width as u64)?;
    let rows = width as u64 + 1;
    let active = prefill_rows(prompt, width);
    let packed = packed::workspace(mode, active, keys)?;
    let prefill = phase_bytes(cfg, total, active, geometry, 0, width, glimmer, packed)?;
    let step = step_bytes(cfg, total, geometry, width, glimmer)?;
    let of_rows = |n| phase_bytes(cfg, total, n, geometry, 0, width, None, 0);
    let mut row = of_rows(2)?.checked_sub(of_rows(1)?)?;
    if let Some(m) = glimmer.and_then(|r| r.adapter_memory) {
        row = row.checked_add(m.workspace_bytes(MLX_EVAL_BUFFER_WINDOW as usize).ok()?)?;
    }
    // The rows' logits, and the copy of a full local window that the price holds beside the K/V.
    let logits = checked_product([geometry.vocab_size, 2 * rows + 4])?;
    let window = packed::window_bytes(g::SLIDING_WINDOW as u64)?;
    let mut limit = checked_sum([
        logits,
        window,
        prefill.saturating_sub(step),
        packed::step_workspace(rows, keys)?,
        retired_bytes(cfg, total, mode)?,
        checked_product([rows, row])?,
    ])?;
    let [mut draft_row, mut draft_key] = [0; 2];
    if let Some(plan) = draft {
        (draft_row, draft_key) = plan.step_bytes()?;
        draft_row = draft_row.checked_add(checked_product([geometry.vocab_size, 16])?)?;
        // The draft's price holds three copies of its whole context, one of them with a block's
        // rows, and its largest block.
        let most = u64::from(new.min(plan.config().max_depth())) + 1;
        let keys = 3 * plan.config().context_rows()? as u64 + plan.config().block_size as u64;
        limit = checked_sum([
            limit,
            checked_product([keys, draft_key])?,
            checked_product([most, draft_row])?,
        ])?;
    }
    Some(crate::decode::step_memory::Prices {
        limit,
        row,
        logits: LOGIT_BYTES.checked_mul(geometry.vocab_size)?,
        draft_row,
        draft_key,
        step: packed::step_parts,
    })
}

/// Of a row's logits: three FP32 copies, which the output multiplier and the soft cap leave.
const LOGIT_BYTES: u64 = 12;

/// The global K/V that the layers of one window outgrow together.
fn retired_bytes(cfg: &ModelConfig, total: u64, mode: g::source::Mode) -> Option<u64> {
    let global = (0..cfg.num_layers)
        .filter(|&i| cfg.layer_sliding_window(i).is_none())
        .count() as u64;
    checked_product([
        global.min(MLX_EVAL_BUFFER_WINDOW),
        mode.kv(g::Attention::Global).row_bytes() as u64,
        round_up(total, crate::primitives::kv_cache::KV_BLOCK_TOKENS as u64)?,
    ])
}

/// The rows whose adapter work one forward of `active` rows can keep alive. A decode step of the BF16
/// and MLX Q8 builds only submits its work, so a window of its layers can be alive. An INT4 step
/// holds one layer beside those that its packed workspace pays for.
fn adapter_rows(mode: g::source::Mode, active: usize, width: u32) -> Option<usize> {
    if matches!(mode, g::source::Mode::Int4 { .. }) {
        return Some(active);
    }
    let step = (width as usize + 1).checked_mul(MLX_EVAL_BUFFER_WINDOW as usize)?;
    Some(active.max(step))
}

/// The rows that a pass over streamed layers may keep between two layers, with those of `taps` layers
/// beside them. The price of a full piece's scratch counts the layers of a whole evaluation window
/// ([`MLX_EVAL_BUFFER_WINDOW`]) beside the one that runs. Streamed layers are evaluated one by one,
/// so all but one of them are free to hold rows. A shorter prompt has room for all of its rows.
fn streamed_rows(taps: usize) -> usize {
    let scratch = |layers| {
        let geometry = LlmMemoryGeometry {
            layers,
            ..geometry()
        };
        let fused = CUT.min(SDPA_MAX_FUSED_QLEN as usize) as u64;
        mlx_runtime_request_bytes_with_kv_position(CUT, 0, 0, fused, geometry, 0, false)
    };
    let free = scratch(g::NUM_LAYERS as u64)
        .zip(scratch(2))
        .and_then(|(all, one)| all.checked_sub(one))
        .unwrap_or(0);
    free as usize / (2 * g::HIDDEN_SIZE * (1 + taps))
}

/// A request of `total` positions while one forward holds `active` rows and
/// `packed` bytes of scratch for packed projections.
#[allow(clippy::too_many_arguments)]
fn phase_bytes(
    cfg: &ModelConfig,
    total: u64,
    active: usize,
    geometry: LlmMemoryGeometry,
    vision: u64,
    width: u32,
    glimmer: Option<&Runtime>,
    packed: u64,
) -> Option<u64> {
    let kv = kv_bytes(cfg, total, geometry.element_bytes, glimmer)?;
    let attention = prefill_attention_tile_bytes(
        total,
        geometry.query_heads,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.score_element_bytes,
    )?;
    let base = core_llm::estimate_tiled_request_bytes_with_kv_bytes(
        active, geometry, vision, width, attention, 1, kv,
    )?;
    let runtime = mlx_runtime_request_bytes_with_kv_position(
        active,
        total,
        width as u64,
        (active as u64).min(SDPA_MAX_FUSED_QLEN as u64),
        geometry,
        0,
        false,
    )?;
    let row = checked_product([
        2,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.element_bytes,
    ])?;
    let global = (0..cfg.num_layers)
        .filter(|&i| cfg.layer_sliding_window(i).is_none())
        .count() as u64;
    let mode = glimmer.map_or(g::source::Mode::Bf16, Runtime::mode);
    let retired = retired_bytes(cfg, total, mode)?;
    let local = checked_product([
        cfg.num_layers as u64 - global,
        row,
        g::SLIDING_WINDOW as u64 + active as u64,
    ])?;
    let gate = checked_product([active as u64, geometry.query_heads, geometry.head_dim, 4, 3])?;
    let adapter = match glimmer.and_then(|r| r.adapter_memory) {
        Some(m) => m.workspace_bytes(adapter_rows(mode, active, width)?).ok()?,
        None => 0,
    };
    checked_sum([
        base,
        runtime,
        retired,
        local,
        gate,
        geometry.vocab_size * 4,
        adapter,
        packed,
    ])
}

#[cfg(test)]
pub(crate) fn test_step_prices(
    prompt: usize,
    new: u32,
    width: u32,
    draft: Option<&g::draft::DraftPlan>,
) -> crate::decode::step_memory::Prices {
    let raw = serde_json::from_str(include_str!(
        "../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let cfg = ModelConfig::from_json(&raw).unwrap();
    step_prices(&cfg, prompt, new, proof_geometry(), width, None, draft).unwrap()
}

/// The price of a BF16 or INT4 text request beside its global K/V and the driver's share. With a
/// `draft`, as [`LlamaProvider::speculative_request_bytes`] adds it.
#[cfg(test)]
pub(crate) fn test_step_price(
    mode: g::source::Mode,
    prompt: usize,
    new: u32,
    width: u32,
    draft: Option<&g::draft::DraftPlan>,
) -> u64 {
    let raw = serde_json::from_str(include_str!(
        "../../../../contracts/core-llm/src/glimmer/config.json"
    ))
    .unwrap();
    let cfg = ModelConfig::from_json(&raw).unwrap();
    let total = prompt as u64 + u64::from(new);
    let rows = prefill_rows(prompt, width);
    let scratch = packed::workspace(mode, rows, total + u64::from(width)).unwrap();
    let price = request_bytes(&cfg, prompt, new, proof_geometry(), 0, width, None).unwrap();
    let globals = kv_bytes(&cfg, total, 2, None).unwrap()
        - packed::window_bytes(total.min(g::SLIDING_WINDOW as u64)).unwrap();
    // What the outgrown global K/V take less than in BF16.
    let retired = |mode| retired_bytes(&cfg, total, mode).unwrap();
    let smaller = retired(g::source::Mode::Bf16) - retired(mode);
    let drafted = draft.map_or(0, |plan| {
        let taps = prompt.min(g::SLIDING_WINDOW) * plan.config().tap_width() * 2 * 2;
        let head = plan.config().block_size * g::VOCAB_SIZE * 16;
        let own = crate::models::BlockDraft::glimmer_request_bytes(plan, new).unwrap();
        own + (taps + head) as u64
    });
    price + scratch + drafted - smaller - globals - MLX_REQUEST_WAKE_BYTES
}

/// The price of an MLX Q8 text prompt while it is read.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(super) fn q8_prefill_bytes(cfg: &ModelConfig, prompt: usize) -> Option<u64> {
    let (rows, total) = (prefill_rows(prompt, 0), prompt as u64 + 1);
    let packed = packed::workspace(g::source::Mode::MlxQ8, rows, total)?;
    phase_bytes(cfg, total, rows, proof_geometry(), 0, 0, None, packed)
}

#[cfg(test)]
pub(super) use geometry as proof_geometry;

/// The frozen decoder's.
pub(super) fn geometry() -> LlmMemoryGeometry {
    LlmMemoryGeometry {
        query_heads: g::NUM_HEADS as u64,
        kv_heads: g::KV_HEADS as u64,
        head_dim: g::HEAD_DIM as u64,
        layers: g::NUM_LAYERS as u64,
        element_bytes: 2,
        score_element_bytes: EAGER_SCORE_ELEMENT_BYTES,
        hidden_size: g::HIDDEN_SIZE as u64,
        intermediate_size: g::INTERMEDIATE_SIZE as u64,
        vocab_size: g::VOCAB_SIZE as u64,
        recurrent_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static ENDS: std::cell::RefCell<Option<Vec<EndPrefill>>> = const { std::cell::RefCell::new(None) };
    }

    /// While a test records, the end of a prefill computes and releases nothing.
    pub(super) fn recorded(part: EndPrefill) -> bool {
        ENDS.with_borrow_mut(|ends| ends.as_mut().map(|e| e.push(part)).is_some())
    }

    /// Nothing is computed. A prefill's last piece ends with one release, after everything that
    /// is read later (the logits, and the draft's rows) is evaluated and the device is idle.
    #[test]
    fn glimmer_q8_prefill_returns_its_scratch_before_the_first_step() {
        use crate::models::{dflash2::tests as tiny, llama::glimmer_row_choice::lazy_model};
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let model = crate::provider::tests::synthetic_causal_model(8, 1, 2, 1, 4);
            let model = lazy_model(model, g::source::Mode::MlxQ8).unwrap();
            let runtime = Runtime::tiny_staged();
            let ends = |run: &dyn Fn()| {
                ENDS.set(Some(Vec::new()));
                run();
                ENDS.take().unwrap()
            };
            let ids = [1; 5];
            let plain = ends(&|| {
                let mut cache = model.new_cache();
                runtime.prefill(&model, &mut cache, &ids, &[], 0).unwrap();
            });
            let released = |kept| {
                [
                    EndPrefill::Evaluate(kept),
                    EndPrefill::Wait,
                    EndPrefill::Release,
                ]
            };
            assert_eq!(plain, released(1));

            let mut config = tiny::tiny_config();
            config.target_layer_ids = vec![0];
            let draft = crate::models::BlockDraft::DFlash2(tiny::tiny_draft_with(config, None));
            let drafted = ends(&|| {
                let mut cache = ContiguousKvCache::new(1);
                let mut prefill = draft::Prefill {
                    draft: &draft,
                    context: draft.new_context(0),
                    captured: Vec::new(),
                    retain: false,
                };
                let out = prefill
                    .segment(&runtime, &model, &mut cache, &ids, &[], 0..ids.len())
                    .unwrap();
                assert_eq!(out.hidden.unwrap().shape()[1], 5);
            });
            assert_eq!(drafted, released(2));
        });
    }

    /// The cuts depend on the position alone, so a request that restores any cut runs the rest of
    /// a cold request's pieces.
    #[test]
    fn glimmer_q8_prefill_restores_onto_the_pieces_of_a_cold_request() {
        assert_eq!(prefill_pieces(true, 0, 128).len(), 1);
        assert_eq!(prefill_pieces(true, 0, 176), [0..128, 128..176]);
        assert_eq!(
            prefill_pieces(true, 0, 1300),
            [0..128, 128..512, 512..1024, 1024..1300]
        );
        for end in 1..2600 {
            let cold = prefill_pieces(true, 0, end);
            assert!(cold.iter().all(|p| !p.is_empty() && p.len() <= CUT));
            for (i, piece) in cold.iter().enumerate() {
                assert_eq!(last_cut(piece.start), piece.start);
                assert_eq!(prefill_pieces(true, piece.start, end), cold[i..]);
            }
            // Free memory chooses the other builds' pieces, never these.
            if end % 512 == 1 {
                let _small = qwen4::SmallPieces::begin();
                assert_eq!(prefill_pieces(true, 0, end), cold);
            }
        }
        assert_eq!(
            prefill_pieces(false, 10, 5010),
            [10..2058, 2058..4106, 4106..5010]
        );
    }

    fn int4_modes() -> [g::source::Mode; 4] {
        use g::{int4::Execution, source::Kv};
        [
            (Execution::W4A8, Kv::Int4),
            (Execution::W4A8, Kv::Bf16),
            (Execution::W4A16, Kv::Int4),
            (Execution::W4A16, Kv::Bf16),
        ]
        .map(|(activation, kv)| g::source::Mode::Int4 { activation, kv })
    }

    /// Every product is a recorder. A piece takes the prefill route from its place in the prompt,
    /// even with one row, plain or drafted, cold or after a restored prefix. The steps after it
    /// never do. A group prefills each sequence alone through the same call.
    #[test]
    fn glimmer_pieces_take_the_prefill_route_whatever_their_length() {
        use crate::models::llama::glimmer_row_choice::{lazy_model, record_pieces};
        let check = |mode| {
            let model = crate::provider::tests::synthetic_causal_model(8, 1, 2, 1, 4);
            let model = lazy_model(model, mode).unwrap();
            let runtime = Runtime::tiny_staged();
            let run = |drafted: bool, start: usize, end: usize| {
                let ids = vec![1; end];
                let mut cache = model.new_cache();
                if start > 0 {
                    let prefix = Array::zeros::<half::bf16>(&[1, 1, start as i32, 4]).unwrap();
                    cache.update(0, &prefix, &prefix).unwrap();
                }
                let mut rows = Vec::new();
                let ((), seen) = record_pieces(|| {
                    let pieces = prefill_pieces(true, start, end);
                    let passes = runtime.passes(&model, pieces, 0);
                    let consume = |tiles: Vec<Tile>, _: usize| {
                        rows.extend(tiles.iter().map(|(x, _)| x.shape()[1]));
                        if drafted {
                            model.forward_tapped_tiles(tiles, &mut cache, &[0], None)?;
                        } else {
                            model.decode_logits_from_tiles(tiles, &mut cache)?;
                        }
                        Ok(())
                    };
                    runtime
                        .for_each_tile(&model, &ids, &[], start, passes, |_, _| Ok(()), consume)
                        .unwrap();
                });
                // Eight projections and one attention in each piece.
                assert_eq!(seen, vec![(false, true); 9 * rows.len()]);
                let next = input_ids(&[1]);
                let (step, seen) = record_pieces(|| {
                    if drafted {
                        model.forward_tapped(&next, &mut cache, end as i32, &[0], None, true)?;
                    } else {
                        model.decode_logits(&next, &mut cache, end as i32)?;
                    }
                    crate::Result::Ok(())
                });
                step.unwrap();
                assert_eq!(seen, [(false, false); 9]);
                rows
            };
            for drafted in [false, true] {
                assert_eq!(run(drafted, 0, 1), [1]);
                assert_eq!(run(drafted, 0, 129), [128, 1]);
                assert_eq!(run(drafted, 128, 129), [1]);
                assert_eq!(run(drafted, 0, 140), [128, 12]);
                assert_eq!(run(drafted, 128, 140), [12]);
            }
        };
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            check(g::source::Mode::MlxQ8);
            check(g::source::Mode::Bf16);
            int4_modes().into_iter().for_each(check);
        });
    }

    /// Streamed layers are read from disk in every pass, so a prompt's pieces share one. Every
    /// product is a recorder, and the layers are tiny.
    #[test]
    fn glimmer_streamed_prefill_reads_the_layers_once_for_many_pieces() {
        use crate::models::llama::glimmer_row_choice as rows;
        let check = |mode| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("model.safetensors");
            let [_, model] = crate::provider::tests::synthetic_streamed_model(&path, 8, 2, 4);
            let model = rows::with_mode(model, mode);
            let runtime = Runtime::tiny_staged();
            let stream = model.stream_observation().unwrap().clone();
            let passes = |run: &dyn Fn(&mut ContiguousKvCache) -> crate::Result<()>| {
                let before = [stream.passes(), stream.layers_materialized()];
                let mut cache = model.new_cache();
                let (out, _) = rows::record_pieces(|| run(&mut cache));
                let passes = stream.passes() - before[0];
                assert_eq!(stream.layers_materialized() - before[1], 2 * passes);
                assert_eq!(stream.view_drains(), stream.layers_materialized());
                (out, passes, cache.offset() as usize)
            };
            for (prompt, plain, drafted) in [(156, 1, 1), (2048, 1, 1), (17161, 1, 3)] {
                let ids = vec![1; prompt];
                let (out, seen, end) = passes(&|cache| {
                    let logits = runtime.prefill(&model, cache, &ids, &[], 0)?;
                    assert_eq!(logits.shape(), [1, 32]);
                    Ok(())
                });
                out.unwrap();
                assert_eq!((seen, end), (plain, prompt), "{mode:?}");

                // Five tapped layers hold six times the rows. Each piece's taps come in order.
                let pieces = prefill_pieces(true, 0, prompt);
                let groups = runtime.passes(&model, pieces.clone(), 5);
                let (out, seen, end) = passes(&|cache| {
                    let mut lengths = Vec::new();
                    runtime.for_each_tile(
                        &model,
                        &ids,
                        &[],
                        0,
                        groups.clone(),
                        |_, _| Ok(()),
                        |tiles, _| {
                            let tapped = [0, 0, 0, 1, 1];
                            let out = model.forward_tapped_tiles(tiles, cache, &tapped, None)?;
                            lengths.extend(out.iter().map(|(taps, logits)| {
                                assert_eq!(logits.shape(), [1, 32]);
                                assert_eq!(taps.shape()[2], 5 * 8);
                                taps.shape()[1] as usize
                            }));
                            Ok(())
                        },
                    )?;
                    assert!(lengths.into_iter().eq(pieces.iter().map(Range::len)));
                    Ok(())
                });
                out.unwrap();
                assert_eq!((seen, end), (drafted, prompt), "{mode:?}");
            }
            // A cancelled request loads no further layer.
            let cancel = core_llm::CancelFlag::new();
            let _watch = crate::decode::cancel::watch_prefill(&cancel);
            let before = [stream.passes(), stream.layers_materialized()];
            let mut cache = model.new_cache();
            let out = runtime.for_each_tile(
                &model,
                &[1; 700],
                &[],
                0,
                vec![prefill_pieces(true, 0, 700)],
                |_, _| Ok(()),
                |tiles, _| {
                    assert_eq!(tiles.len(), 3);
                    cancel.cancel();
                    model.decode_logits_from_tiles(tiles, &mut cache).map(drop)
                },
            );
            assert!(matches!(out, Err(crate::Error::Canceled)));
            assert_eq!(cache.offset(), 0);
            assert_eq!([stream.passes(), stream.layers_materialized()], before);
        };
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            check(g::source::Mode::Bf16);
            check(g::source::Mode::MlxQ8);
            int4_modes().into_iter().for_each(check);
        });
    }

    /// The rows that a streamed pass holds fit beside one layer's scratch in what the request's
    /// price has for the scratch of a window of layers. A resident decoder keeps one piece a pass.
    #[test]
    fn glimmer_streamed_passes_hold_rows_inside_the_price() {
        assert_eq!([streamed_rows(0), streamed_rows(5)], [51_456, 8_576]);
        let geometry = proof_geometry();
        let price = |rows: usize, layers| {
            let geometry = LlmMemoryGeometry { layers, ..geometry };
            let fused = rows.min(SDPA_MAX_FUSED_QLEN as usize) as u64;
            mlx_runtime_request_bytes_with_kv_position(rows, 0, 0, fused, geometry, 0, false)
                .unwrap()
        };
        for taps in [0, 5] {
            let row = 2 * (g::HIDDEN_SIZE * (1 + taps)) as u64;
            for prompt in 1..=CUT {
                assert!(price(prompt, 2) + prompt as u64 * row <= price(prompt, 52));
            }
            assert!(price(CUT, 2) + streamed_rows(taps) as u64 * row <= price(CUT, 52));
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let models = crate::provider::tests::synthetic_streamed_model(&path, 8, 1, 4);
        let runtime = Runtime::tiny_staged();
        let most = g::MAX_POSITION_EMBEDDINGS;
        for (start, end) in [(0, 156), (512, 17_161), (0, most), (most - 1, most)] {
            let pieces = prefill_pieces(true, start, end);
            for taps in [0, 5] {
                let [resident, streamed] =
                    [&models[0], &models[1]].map(|m| runtime.passes(m, pieces.clone(), taps));
                assert!(resident.iter().all(|pass| pass.len() == 1));
                for passes in [resident, streamed.clone()] {
                    assert_eq!(passes.concat(), pieces);
                }
                let rows = |pass: &Vec<Range<usize>>| pass.iter().map(Range::len).sum::<usize>();
                assert!(streamed.iter().all(|p| rows(p) <= streamed_rows(taps)));
                if (start, end) == (0, most) {
                    assert_eq!(streamed.len(), [21, 128][taps / 5]);
                }
            }
        }
    }

    /// The unfinished weight and key tiles of an INT4 prefill have their own bytes in the price, beside
    /// those that hold the rows of a streamed pass.
    #[test]
    fn glimmer_int4_tiles_and_streamed_rows_fit_the_price_together() {
        use g::int4::Execution::{W4A16, W4A8};
        use g::source::{Kv, Mode};
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let cfg = ModelConfig::from_json(&raw).unwrap();
        for (activation, kv) in [
            (W4A8, Kv::Bf16),
            (W4A8, Kv::Int4),
            (W4A16, Kv::Bf16),
            (W4A16, Kv::Int4),
        ] {
            let mode = Mode::Int4 { activation, kv };
            for total in [CUT, 17_161, g::MAX_POSITION_EMBEDDINGS] {
                let price = |layers, packed| {
                    let geometry = LlmMemoryGeometry {
                        layers,
                        ..proof_geometry()
                    };
                    phase_bytes(&cfg, total as u64, CUT, geometry, 0, 0, None, packed).unwrap()
                };
                let full = price(
                    g::NUM_LAYERS as u64,
                    packed::workspace(mode, CUT, total as u64).unwrap(),
                );
                let mut tiles = crate::models::llama::INT4_SCRATCH;
                if kv == Kv::Int4 {
                    tiles += crate::primitives::kv_cache::GLIMMER_KEY_TILE_BYTES as u64;
                }
                for taps in [0, 5] {
                    let held = streamed_rows(taps) * 2 * g::HIDDEN_SIZE * (1 + taps);
                    let need = price(2, tiles) + held as u64;
                    println!(
                        "{mode:?} {total} {taps}: {} MB free",
                        (full - need) / 1_000_000
                    );
                    assert!(need <= full, "{mode:?} {total} {taps}");
                }
            }
        }
    }

    /// What the products of an MLX Q8 piece can add beside [`PRODUCTS_AHEAD`] unfinished ones, down to a
    /// prompt of one token. Three of each size are counted: the one that is built, the unfinished one, and
    /// one whose buffers Metal has not returned yet. Freed buffers stay in MLX's cache for the rest of the
    /// piece, and a buffer serves only about its own size, so all sizes are counted together.
    ///
    /// The price has room for a window of unfinished layers and for the grouped attention. A piece needs
    /// neither: it waits for the product before the last, and its attention reads K/V in place. A streamed
    /// pass keeps its pieces' rows in the first room. The price also copies full local windows, and a short
    /// prompt has only its own keys. One layer's activations, K/V and adapter work, and MLX's page
    /// rounding, have their own bytes in `price(1, _)`.
    ///
    /// [`PRODUCTS_AHEAD`]: mlx_layers::glimmer_q8::PRODUCTS_AHEAD
    #[test]
    fn glimmer_q8_unfinished_products_fit_the_price() {
        use mlx_layers::glimmer_q8::PRODUCTS_AHEAD;
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let cfg = ModelConfig::from_json(&raw).unwrap();
        let mut runtime = Runtime::tiny_staged();
        let sizes = [
            g::INTERMEDIATE_SIZE,
            g::NUM_HEADS * g::HEAD_DIM,
            g::KV_HEADS * g::HEAD_DIM,
        ];
        for adapter in [None, Some(Memory::of_row(1000))] {
            runtime.adapter_memory = adapter;
            let mut least = (u64::MAX, 0);
            for prompt in (1..=CUT).chain([8_576, 17_161, 51_456, g::MAX_POSITION_EMBEDDINGS - 1]) {
                // The price counts more rows than a piece has.
                let rows = prefill_rows(prompt, 0);
                let piece = rows.min(CUT);
                let price = |layers, packed| {
                    let geometry = LlmMemoryGeometry {
                        layers,
                        ..proof_geometry()
                    };
                    let total = prompt as u64 + 1;
                    phase_bytes(&cfg, total, rows, geometry, 0, 0, Some(&runtime), packed).unwrap()
                };
                let full = price(
                    g::NUM_LAYERS as u64,
                    packed::workspace(g::source::Mode::MlxQ8, rows, prompt as u64 + 1).unwrap(),
                );
                let scratch: u64 = sizes
                    .iter()
                    .map(|&n| {
                        let one = packed::q8_product_bytes(piece as u64, n as u64).unwrap();
                        (PRODUCTS_AHEAD as u64 + 2) * (one + (piece * n * 2) as u64)
                    })
                    .sum();
                let window = |keys: usize| packed::window_bytes(keys as u64).unwrap();
                let unused = window(g::SLIDING_WINDOW) - window(prompt.min(g::SLIDING_WINDOW));
                for taps in [0, 5] {
                    // The rows of a streamed pass. A resident one holds a single piece's.
                    let held = prompt.min(streamed_rows(taps)) * 2 * g::HIDDEN_SIZE * (1 + taps);
                    let need = price(1, scratch) + held as u64 - unused;
                    assert!(need <= full, "{prompt} {taps}: {need} > {full}");
                    least = least.min((full - need, prompt));
                }
            }
            println!("{} MB free at {} tokens", least.0 / 1_000_000, least.1);
        }
    }

    /// A cache whose request is cancelled between the K/V products of a layer and its attention.
    struct Cancelling(ContiguousKvCache, Option<core_llm::CancelFlag>);

    impl KvCache for Cancelling {
        fn update(&mut self, i: usize, k: &Array, v: &Array) -> crate::Result<(Array, Array)> {
            if let Some(cancel) = &self.1 {
                cancel.cancel();
            }
            self.0.update(i, k, v)
        }
        fn offset(&self) -> i32 {
            self.0.offset()
        }
        fn batch_size(&self) -> i32 {
            self.0.batch_size()
        }
        fn num_layers(&self) -> usize {
            self.0.num_layers()
        }
        fn retain_sequences(&mut self, keep: &[i32]) -> crate::Result<()> {
            self.0.retain_sequences(keep)
        }
        fn truncate(&mut self, len: i32) -> crate::Result<()> {
            self.0.truncate(len)
        }
        fn reset(&mut self) -> crate::Result<()> {
            self.0.reset()
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    /// An MLX Q8 prompt that is cancelled at its first attention, after three submitted products, and one
    /// whose product fails wait once for the stream and return their own error. The CPU computes a few
    /// zeros. The other builds have the same wait. Here a pass stops after a submission, as between two
    /// launches of attention (`a_prompt_piece_stops_between_two_launches`), which the CPU does not have.
    #[test]
    fn a_failed_glimmer_pass_waits_for_its_unfinished_work() {
        use crate::models::llama::glimmer_row_choice::lazy_model;
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let model = crate::provider::tests::synthetic_causal_model(8, 1, 2, 1, 4);
            let model = lazy_model(model, g::source::Mode::MlxQ8).unwrap();
            let runtime = Runtime::tiny_staged();
            let cancel = core_llm::CancelFlag::new();
            let _watch = crate::decode::cancel::watch_prefill(&cancel);
            for cancelled in [false, true] {
                let flag = cancelled.then(|| cancel.clone());
                let mut cache = Cancelling(model.new_cache(), flag);
                ENDS.set(Some(Vec::new()));
                let out = runtime.for_each_tile(
                    &model,
                    &[1; 5],
                    &[],
                    0,
                    runtime.passes(&model, prefill_pieces(true, 0, 5), 0),
                    |_, _| Ok(()),
                    |mut tiles, _| {
                        if !cancelled {
                            // The first product refuses rows of another width.
                            tiles[0].0 = Array::zeros::<half::bf16>(&[1, 5, 7])?;
                        }
                        model.decode_logits_from_tiles(tiles, &mut cache).map(drop)
                    },
                );
                assert_eq!(ENDS.take().unwrap(), [EndPrefill::Wait]);
                let error = out.unwrap_err();
                assert_eq!(
                    matches!(error, crate::Error::Canceled),
                    cancelled,
                    "{error}"
                );
                // The first attention had its keys already, or there was no product of them.
                assert_eq!(cache.offset(), if cancelled { 5 } else { 0 });
            }
            let late = core_llm::CancelFlag::new();
            let _watch = crate::decode::cancel::watch_prefill(&late);
            let launch = Array::zeros::<f32>(&[4]).unwrap();
            ENDS.set(Some(Vec::new()));
            let out = runtime.for_each_tile(
                &model,
                &[1; 5],
                &[],
                0,
                vec![prefill_pieces(true, 0, 5)],
                |_, _| Ok(()),
                |_, _| {
                    mlx_rs::transforms::async_eval([&launch])?;
                    late.cancel();
                    crate::decode::cancel::check_prefill()
                },
            );
            assert!(matches!(out, Err(crate::Error::Canceled)));
            assert_eq!(ENDS.take().unwrap(), [EndPrefill::Wait]);
        });
    }

    /// Requests with and without drafts, a group and a comparison that are cancelled at any check of their
    /// decode steps wait for the stream before they return, so nothing that a step submitted reaches the
    /// next request. One that finishes has no such wait. The CPU computes a few zeros.
    #[test]
    fn a_cancelled_glimmer_step_waits_for_its_unfinished_work() {
        use crate::decode::cancel::cancelled_after;
        use crate::models::llama::glimmer_row_choice::lazy_model;
        use crate::provider::tests::{synthetic_causal_model, word_tokenizer};
        use core_llm::{Message, Speculative, SpeculativeProposer, TextLlm as _};
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let model = synthetic_causal_model(8, 1, 2, 1, 4);
            let model = lazy_model(model, g::source::Mode::MlxQ8).unwrap();
            let mut provider = LlamaProvider::from_parts(model, word_tokenizer(24), vec![]);
            provider.glimmer = Some(Box::new(Runtime::tiny_staged()));
            let request = |speculative| {
                let mut request = TextLlmRequest::new(vec![Message::user("t1 t2")], 12);
                request.speculative = Some(speculative);
                request
            };
            let plain = request(Speculative::Off);
            let drafted = request(Speculative::proposer(SpeculativeProposer::PromptLookup, 2));
            let ends: [(&str, &dyn Fn() -> CoreResult<()>); 4] = [
                ("steps", &|| {
                    provider.generate(&plain, &mut |_| {}).map(drop)
                }),
                ("blocks", &|| {
                    let out = provider.generate(&drafted, &mut |_| {})?;
                    let decode = out.decode.expect("a report");
                    assert!(decode.proposed_tokens > 0);
                    Ok(())
                }),
                ("group", &|| {
                    let both = [plain.clone(), plain.clone()];
                    let outs = provider.generate_batch(&both, &mut |_, _| {});
                    outs.into_iter().try_for_each(|out| out.map(drop))
                }),
                ("comparison", &|| {
                    provider
                        .sequence_logits(&plain, &[1, 2, 3], &mut |_| {})
                        .map(drop)
                }),
            ];
            for (name, run) in ends {
                let mut after_the_prompt = 0;
                for checks in 0.. {
                    ENDS.set(Some(Vec::new()));
                    let (out, cancelled) = cancelled_after(checks, run);
                    let ends = ENDS.take().unwrap();
                    let released = ends.iter().rposition(|&e| e == EndPrefill::Release);
                    if !cancelled {
                        out.unwrap();
                        assert_eq!(released, Some(ends.len() - 1), "{name}: {ends:?}");
                        break;
                    }
                    assert!(out.is_err(), "{name}, {checks} checks");
                    // A prompt that is cancelled before its first pass has submitted nothing.
                    if released.is_some() {
                        assert_eq!(ends.last(), Some(&EndPrefill::Wait), "{name}, {checks}");
                        after_the_prompt += 1;
                    }
                }
                assert!(after_the_prompt > 1, "{name}");
            }
        });
    }

    #[test]
    fn glimmer_q8_snapshots_end_on_cuts_outside_the_media() {
        let frame = ImageRef {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        let item = |tokens| g::Media {
            grid: g::Grid {
                height: 1,
                width: 1,
                video: false,
            },
            frames: [&frame, &frame],
            tokens,
        };
        let policy = PrefixCheckpointPolicy::auto();
        let align = |policy, root, end, media: &[g::Media<'_>]| {
            let mut c = BoundaryCandidates {
                shared_root: root,
                conversation_end: end,
                ..Default::default()
            };
            align_to_cuts(&mut c, policy, media);
            (c.shared_root, c.conversation_end)
        };
        assert_eq!(align(policy, None, Some(1500), &[]), (None, Some(1024)));
        assert_eq!(align(policy, None, Some(175), &[]), (None, Some(128)));
        assert_eq!(align(policy, None, Some(127), &[]), (None, None));
        // Step back over items until a cut is outside all of them; an item's ends are outside.
        let media = [item(400..900), item(1000..1600)];
        assert_eq!(align(policy, None, Some(1700), &media), (None, Some(128)));
        assert_eq!(
            align(policy, None, Some(1700), &[item(1536..1600)]),
            (None, Some(1536))
        );
        // Two boundaries that meet on one cut keep the protected root.
        assert_eq!(align(policy, Some(600), Some(900), &[]), (Some(512), None));
        assert_eq!(
            align(policy, Some(600), Some(600), &[]),
            (Some(512), Some(512))
        );
        let off = PrefixCheckpointPolicy::off();
        assert_eq!(align(off, Some(600), Some(900), &[]).1, Some(512));
    }

    #[test]
    fn glimmer_serving_and_scoring_render_exact_schema_ids_after_the_clock_changes() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/glimmer/chat_oracle.json"))
                .unwrap();
        let case = &fixtures["schema"];
        let input = &case["inputs"];
        let schema = &input["response_format"]["json_schema"]["schema"];
        let date = input["current_date"].as_str().unwrap();
        let user = input["messages"][0]["content"].as_str().unwrap();
        let mut req = TextLlmRequest::new(vec![Message::user(user)], 64);
        req.constraint = Some(core_llm::Constraint::JsonSchema(
            core_llm::JsonSchema::compile(schema).unwrap(),
        ));
        req.policy_trace_context = Some(core_llm::PolicyTraceContext {
            template: Some(core_llm::TemplateIdentity::official_glimmer(date).unwrap()),
            ..Default::default()
        });
        let tokenizer = core_llm::Tokenizer::from_json(include_str!(
            "../../../testdata/glimmer/tokenizer_subset.json"
        ))
        .unwrap();
        let (chat, prompt) =
            core_llm::template::with_template_clock(0, || render(&req, &tokenizer)).unwrap();
        assert_eq!(chat.date(), date);
        assert_eq!(serde_json::json!(prompt.ids), case["ids"]);
    }

    #[test]
    fn glimmer_staged_load_propagates_prefill_cancellation_to_shards_and_verification() {
        use crate::decode::cancel::{prefill_load, watch_prefill};
        let request = core_llm::CancelFlag::new();
        let _request = watch_prefill(&request);
        let _ambient = core_llm::install_load_cancel(None);
        {
            let _stage = prefill_load().unwrap();
            request.cancel();
            assert!(matches!(
                Weights::from_selected_shards(&[PathBuf::from("unread.safetensors")], is_vision),
                Err(crate::Error::Canceled)
            ));
            let weights = Weights::from_map(Default::default());
            let flag = core_llm::active_load_cancel();
            assert!(matches!(
                weights.verify_accessed_gpu_view_with_cancel(flag.as_ref()),
                Err(crate::Error::Canceled)
            ));
            let raw = serde_json::from_str(include_str!(
                "../../../../contracts/core-llm/src/glimmer/config.json"
            ))
            .unwrap();
            let config = g::Config::parse(&raw).unwrap();
            assert!(matches!(
                Tower::load(&weights, config),
                Err(crate::Error::Canceled)
            ));
        }
        assert!(core_llm::active_load_cancel().is_none());
        assert!(matches!(prefill_load(), Err(crate::Error::Canceled)));
    }

    #[test]
    fn glimmer_relative_snapshot_preserves_the_sealed_inventory() {
        let root = Path::new("relative/model");
        let sealed = std::path::absolute(root.join("model.safetensors")).unwrap();
        let source = streamed_source(root, vec![sealed.clone()]).unwrap();
        source.resolve_shard_plan().unwrap();
        let wrong = streamed_source(Path::new("other"), vec![sealed]).unwrap();
        assert!(wrong.resolve_shard_plan().is_err());
    }

    #[test]
    fn glimmer_rejects_foreign_sources_missing_adapter_and_cancellation_before_load() {
        let spec = LoadSpec::dense("absent-glimmer-base");
        assert!(GlimmerLoraPlan::validate(&spec, Variant::Bf16).is_err());
        let spec = spec.with_adapter("absent-adapter");
        for variant in [Variant::Nvfp4, Variant::CandleQ8] {
            assert!(matches!(
                GlimmerLoraPlan::validate(&spec, variant),
                Err(CoreError::Unsupported(_))
            ));
        }
        let cancel = CancelFlag::new();
        cancel.cancel();
        assert!(matches!(
            GlimmerLoraPlan::validate(&spec.with_cancel(cancel), Variant::Bf16),
            Err(CoreError::Canceled)
        ));
    }

    #[test]
    fn glimmer_provider_routes_bf16_adapters_for_both_residencies() {
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&raw).unwrap(),
        )
        .unwrap();
        let spec = LoadSpec::dense(dir.path().display().to_string());
        for spec in [
            spec.clone(),
            spec.with_layer_residency(core_llm::LayerResidency::Sequential),
        ] {
            assert!(glimmer_route(&spec, &raw));
            assert!(can_load(&spec) && weightless_vision(&spec));
            let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/peft");
            let adapted = spec
                .clone()
                .with_adapter(fixture.join("bf16").display().to_string());
            let allowed = |draft, adapter| {
                g::qualification::require(
                    core_llm::DecodeBackend::Mlx,
                    g::source::Mode::Bf16,
                    draft,
                    adapter,
                )
                .is_ok()
            };
            assert_eq!(can_load(&adapted), allowed(false, true));
            assert_eq!(weightless_vision(&adapted), allowed(false, true));
            assert!(!can_load(
                &spec
                    .clone()
                    .with_adapter(fixture.join("int4").display().to_string())
            ));
            let draft = tempfile::tempdir().unwrap();
            #[cfg(unix)]
            draft_source::write_metadata(draft.path(), g::draft::DraftTier::Bf16);
            for mut request in [spec, adapted] {
                let adapter = request.adapter.is_some();
                for paired in [false, true] {
                    request.block_draft_source = paired.then(|| draft.path().display().to_string());
                    assert_eq!(
                        can_load(&request),
                        allowed(paired, adapter) && (!paired || cfg!(unix))
                    );
                    #[cfg(unix)]
                    if paired {
                        assert!(super::draft::probe(&request, Variant::Bf16).unwrap() > 0);
                    }
                    if !allowed(paired, adapter) {
                        assert!(
                            matches!(LlamaProvider::load_memory_estimate(&request),Err(CoreError::Unsupported(message)) if message.contains("native qualification"))
                        );
                    }
                }
                request.draft_lm_head_quantize = Some(core_llm::Quantize::Q4);
                assert!(!can_load(&request));
            }
            #[cfg(unix)]
            {
                let mut broken = LoadSpec::dense(dir.path().display().to_string());
                broken.block_draft_source = Some(draft.path().display().to_string());
                std::fs::write(draft.path().join("model.safetensors"), b"truncated").unwrap();
                assert!(!can_load(&broken) && !weightless_vision(&broken));
                assert!(super::draft::probe(&broken, Variant::Bf16).is_err());
                assert!(LlamaProvider::load_memory_estimate(&broken).is_err());
            }
        }
    }

    /// A loaded BF16 decoder and every layer of it take the BF16 build's arithmetic. The weights are
    /// those of the frozen inventory in a file without contents, read by the loader's own functions.
    /// Nothing is computed. A draft or an adapter changes only what `packed` says of the config.
    #[test]
    fn glimmer_bf16_decoder_knows_its_mode_however_it_is_loaded() {
        use crate::models::llama::glimmer_row_choice::layer_modes;
        use g::source::Mode;
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        crate::load_memory::write_empty_glimmer_weights(&path);
        let shards = [path];
        let spec = LoadSpec::dense(dir.path().display().to_string());
        for streamed in [false, true] {
            let stream = streamed.then(|| streamed_source(dir.path(), shards.to_vec()).unwrap());
            let weights = open_weights(&shards, stream.as_ref(), true, None).unwrap();
            for packed in [None, Some((&spec, Mode::Bf16))] {
                let cfg = ModelConfig::from_selected_json(&raw, packed).unwrap();
                let model = causal_decoder(&weights, stream.clone(), cfg, None).unwrap();
                let context = format!("streamed {streamed}, packed {}", packed.is_some());
                assert_eq!(model.stream_window_size().is_some(), streamed);
                assert_eq!(model.glimmer_kernels(), Some(Mode::Bf16), "{context}");
                assert!(model.decodes_by_row(), "{context}");
                let layers = layer_modes(&model);
                assert_eq!(layers.len(), if streamed { 1 } else { g::NUM_LAYERS });
                assert!(layers.iter().flatten().all(|&m| m == Some(Mode::Bf16)));
            }
        }
    }

    /// The largest block of drafts counts its own rows when the prompt is shorter.
    #[test]
    fn glimmer_prices_every_row_of_a_verified_block() {
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let cfg = ModelConfig::from_json(&raw).unwrap();
        let bytes = |prompt: usize, width| {
            let new = 100 - prompt as u32;
            request_bytes(&cfg, prompt, new, proof_geometry(), 0, width, None).unwrap()
        };
        let most = core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH;
        assert_eq!(bytes(5, most), bytes(most as usize + 1, most));
        for depth in 1..most {
            assert!(bytes(5, depth) < bytes(5, depth + 1));
        }
    }

    /// Only the MLX Q8 build holds its steps inside a price: its steps submit without waiting.
    #[test]
    fn glimmer_q8_requests_hold_their_steps_inside_the_price() {
        use crate::models::llama::glimmer_row_choice::lazy_model;
        use crate::provider::tests::{synthetic_causal_model, word_tokenizer};
        use g::source::Mode;
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let modes = [Mode::MlxQ8, Mode::Bf16].into_iter().chain(int4_modes());
            for mode in modes.map(Some).chain([None]) {
                let mut model = synthetic_causal_model(8, 1, 2, 1, 4);
                if let Some(mode) = mode {
                    model = lazy_model(model, mode).unwrap();
                }
                let mut provider = LlamaProvider::from_parts(model, word_tokenizer(24), vec![]);
                provider.glimmer = Some(Box::new(Runtime::tiny_staged()));
                for route in [
                    SpeculativeRoute::Plain,
                    SpeculativeRoute::PromptLookup { width: 3 },
                    SpeculativeRoute::BlockDraft { width: 3 },
                ] {
                    let held = provider.step_memory([(20, 64), (30, 9)], route).unwrap();
                    assert_eq!(
                        held.is_some(),
                        mode == Some(Mode::MlxQ8),
                        "{mode:?} {route:?}"
                    );
                }
            }
        });
    }

    /// A short prompt has fewer rows than the layers of a step keep alive.
    #[test]
    fn glimmer_prices_the_adapter_work_of_every_live_layer() {
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let cfg = ModelConfig::from_json(&raw).unwrap();
        let mut runtime = Runtime::tiny_staged();
        for (prompt, width, rows) in [(5, 0, 11), (5, 3, 44), (300, 3, 300)] {
            let mut bytes = |adapter| {
                runtime.adapter_memory = adapter;
                request_bytes(&cfg, prompt, 9, proof_geometry(), 0, width, Some(&runtime)).unwrap()
            };
            let adapted = bytes(Some(Memory::of_row(1000)));
            assert_eq!(adapted - bytes(None), 1000 * rows);
        }
        for int4 in int4_modes() {
            assert_eq!(adapter_rows(int4, 5, 3), Some(5));
        }
        assert_eq!(adapter_rows(g::source::Mode::MlxQ8, 5, 3), Some(44));
    }

    #[test]
    fn glimmer_prices_actual_resident_layers_without_claiming_device_capacity() {
        let raw = serde_json::from_str(include_str!(
            "../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let cfg = ModelConfig::from_json(&raw).unwrap();
        let contract = g::Config::parse(&raw).unwrap();
        let cap = descriptor_for(&cfg).capabilities;
        assert_eq!(cap.max_context_tokens, g::MAX_POSITION_EMBEDDINGS);
        assert!(!cap.supports_lora_adapter);
        assert_eq!(core_llm::verify_depth_bound(&cap), 1);
        assert!(
            cap.supports_vision
                && cap.supports_video
                && cap.supports_tools
                && cap.supports_commentary
                && cap.always_on_reasoning
        );
        assert_eq!(cfg.rope_theta, g::ROPE_THETA as f32);
        assert_eq!(
            cfg.final_logit_softcap,
            Some(g::FINAL_LOGIT_SOFTCAPPING as f32)
        );
        for i in 0..cfg.num_layers {
            let layer = cfg.layer_attention(i);
            assert_eq!(layer.num_kv_heads, 2);
            assert_eq!(layer.head_dim, 128);
            assert_eq!(
                layer.sliding_window,
                contract.attention(i).unwrap().rope_theta().map(|_| 2048)
            );
        }
        assert_eq!(
            kv_bytes(&cfg, 1 << 20, 2, None),
            Some((13 * (1 << 20) + 39 * 2048) * 1024)
        );
        assert_eq!(
            kv_bytes(&cfg, 16384, 2, None),
            Some((13 * 16384 + 39 * 2048) * 1024)
        );
        assert_eq!(kv_bytes(&cfg, u64::MAX, 2, None), None);
        let geometry = super::proof_geometry();
        let request = request_bytes(&cfg, 16384, 64, geometry, 0, 0, None).unwrap();
        assert!(request > kv_bytes(&cfg, 16448, 2, None).unwrap());
        let layer = crate::load_memory::glimmer_decoder_layer_bytes(contract);
        assert!(layer >= 967_888_896);
        let resident = request + stack_bytes(layer, None);
        let streamed = request + stack_bytes(layer, Some(1));
        assert_eq!(resident, request);
        assert_eq!(stack_bytes(layer, Some(2)), 2 * layer);
        let available = resident + layer / 2;
        let admit = |n| {
            core_llm::admit_request_memory_with_geometry(
                16384,
                64,
                cap.max_context_tokens,
                n,
                available,
            )
        };
        assert!(admit(resident).is_ok());
        assert!(matches!(
            admit(streamed),
            Err(CoreError::RequestResourceExhausted(_))
        ));

        assert!(request_bytes(&cfg, 16384, 64, geometry, 1 << 30, 0, None).unwrap() > request);
        assert!(request_bytes(&cfg, 16384, 64, geometry, u64::MAX, 0, None).is_none());
        assert!(
            validate_context_window(cap.max_context_tokens, cap.max_context_tokens - 1, 1).is_ok()
        );
        assert!(
            validate_context_window(cap.max_context_tokens, cap.max_context_tokens - 1, 2).is_err()
        );
    }
}
