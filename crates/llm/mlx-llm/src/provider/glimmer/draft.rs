//! Optional, source-sealed DFlash2 admission. Never reinterpret an official
//! assistant as a generic decoder or synthesize a shadow projection.
use super::*;
use crate::models::BlockDraft;
use g::draft::{verify_draft, DraftTier, VerifiedDraft};

pub(in crate::provider) struct Pair {
    source: String,
    dedicated: bool,
    decision: Decision<Box<VerifiedDraft>>,
}

enum Decision<T> {
    Install { draft: T, bytes: u64 },
    Capacity(String),
}

impl<T> Decision<T> {
    /// Verification precedes the capacity decision. Only lack of room for
    /// the optional weights can yield a usable standalone target.
    fn admit(verified: CoreResult<(T, u64)>, target: u64, available: u64) -> CoreResult<Self> {
        core_llm::check_load_canceled()?;
        let (draft, bytes) = verified?;
        Ok(
            match core_llm::admit_draft_load(target, bytes, available)? {
                Some(reason) => Self::Capacity(reason),
                None => Self::Install { draft, bytes },
            },
        )
    }
}

fn check_request(spec: &LoadSpec) -> CoreResult<()> {
    if spec.draft_source.is_some() && spec.block_draft_source.is_some() {
        return Err(CoreError::InvalidRequest(
            "Glimmer accepts a single official DFlash2 source, not two drafts".into(),
        ));
    }
    if spec.draft_quantize.is_some() || spec.draft_lm_head_quantize.is_some() {
        return Err(CoreError::Unsupported(
            "Glimmer DFlash2 requires original draft precision and the raw target head".into(),
        ));
    }
    Ok(())
}

/// Verify the sidecars and tensor header before reporting a route, load
/// estimate or capacity fallback. Pair::admit also seals the payload.
pub(in crate::provider) fn probe(
    spec: &LoadSpec,
    target: core_llm::adapter::glimmer::Variant,
) -> CoreResult<u64> {
    let Some(source) = spec
        .block_draft_source
        .as_ref()
        .or(spec.draft_source.as_ref())
    else {
        return Ok(0);
    };
    check_request(spec)?;
    let plan = g::draft::probe_draft(target, core_llm::DecodeBackend::Mlx, Path::new(source))?;
    draft_bytes(&plan)
}

fn draft_bytes(plan: &g::draft::DraftPlan) -> CoreResult<u64> {
    BlockDraft::glimmer_load_bytes(plan)
        .ok_or_else(|| CoreError::Load("Glimmer draft load estimate overflow".into()))
}

impl Pair {
    pub(in crate::provider) fn admit(
        spec: &LoadSpec,
        base: &Base,
        target: u64,
        available: u64,
    ) -> CoreResult<Option<Self>> {
        let Some(source) = spec
            .block_draft_source
            .as_ref()
            .or(spec.draft_source.as_ref())
        else {
            return Ok(None);
        };
        check_request(spec)?;
        let verified = verify_draft(spec, base, core_llm::DecodeBackend::Mlx, Path::new(source))
            .and_then(|draft| {
                let size = draft_bytes(draft.plan())?;
                Ok((Box::new(draft), size))
            });
        let decision = Decision::admit(verified, target, available)?;
        Ok(Some(Self {
            source: source.clone(),
            dedicated: spec.block_draft_source.is_some(),
            decision,
        }))
    }

    pub(in crate::provider) fn bytes(&self) -> u64 {
        match &self.decision {
            Decision::Install { bytes, .. } => *bytes,
            Decision::Capacity(_) => 0,
        }
    }

    pub(in crate::provider) fn attach(self, provider: &mut LlamaProvider) -> CoreResult<()> {
        core_llm::check_load_canceled()?;
        let outcome = match self.decision {
            Decision::Capacity(reason) => {
                let mode = provider
                    .glimmer_mode()
                    .ok_or_else(|| CoreError::Load("missing Glimmer draft target".into()))?;
                g::qualification::require(
                    core_llm::DecodeBackend::Mlx,
                    mode,
                    false,
                    provider.adapter_identity.is_some(),
                )?;
                Err(reason)
            }
            Decision::Install {
                draft: verified, ..
            } => {
                let precision = match verified.plan().tier() {
                    DraftTier::Bf16 => "bf16",
                    DraftTier::Int4 => "int4-w4a16",
                    DraftTier::Nvfp4 => {
                        return Err(CoreError::Unsupported(
                            "unsupported MLX Glimmer draft tier".into(),
                        ))
                    }
                };
                let runtime = provider.glimmer.as_mut().ok_or_else(|| {
                    CoreError::Load("Glimmer draft requires a Glimmer decoder".into())
                })?;
                let model = BlockDraft::load_glimmer(&verified);
                core_llm::check_load_canceled()?;
                let model = model.map_err(|why| CoreError::Load(why.to_string()))?;
                if model.glimmer_identity() != Some(verified.identity())
                    || runtime.source.as_ref().map(Base::variant) != Some(verified.plan().target())
                {
                    return Err(CoreError::Load(
                        "Glimmer draft identity changed during load".into(),
                    ));
                }
                runtime.draft = Some(*verified);
                Ok(ResidentBlockDraft {
                    report: core_llm::DecodeDraft {
                        source: self.source.clone(),
                        format: model.config().format.label().into(),
                        precision: precision.into(),
                    },
                    model,
                    shadow_head: None,
                })
            }
        };
        provider.record_block_load(self.source, self.dedicated, outcome);
        Ok(())
    }
}

/// Keep the expanded token positions unchanged. Reserve an impossible text
/// token and eight words for a full SHA256 over the overwritten IDs and the
/// exact image/video inputs. Only boundaries after this header can be stored.
pub(in crate::provider) const MEDIA_HEADER: usize = 9;
/// Drop the snapshots a fused prompt cannot key: inside the header or a media run.
pub(in crate::provider) fn retain_outside_media(
    captures: &mut Vec<core_llm::PlannedBoundary>,
    media: &[g::Media<'_>],
) {
    captures.retain(|b| {
        b.position >= MEDIA_HEADER
            && !media
                .iter()
                .any(|m| m.tokens.start < b.position && b.position < m.tokens.end)
    });
}
pub(in crate::provider) fn media_key(
    ids: &[i32],
    media: &[g::Media<'_>],
    videos: &[&VideoRef],
) -> CoreResult<Vec<i32>> {
    use sha2::{Digest, Sha256};
    let Some(prefix) = ids.get(..MEDIA_HEADER) else {
        return Err(CoreError::InvalidRequest(
            "truncated Glimmer media prompt".into(),
        ));
    };
    let mut hash = Sha256::new();
    hash.update(b"Glimmer fused media v1");
    for id in prefix {
        hash.update(id.to_le_bytes());
    }
    hash.update(media.len().to_le_bytes());
    for item in media {
        crate::decode::cancel::check_prefill().map_err(to_core)?;
        hash.update([u8::from(item.grid.video)]);
        for part in [
            item.tokens.start,
            item.tokens.end,
            item.grid.width,
            item.grid.height,
        ] {
            hash.update(part.to_le_bytes());
        }
        for frame in item.frames {
            hash.update(frame.width.to_le_bytes());
            hash.update(frame.height.to_le_bytes());
            hash.update(&frame.pixels);
        }
    }
    for video in videos {
        hash.update(video.timestamps.len().to_le_bytes());
        for t in &video.timestamps {
            hash.update(t.to_le_bytes());
        }
    }
    let mut key = ids.to_owned();
    key[0] = -1;
    for (dst, src) in key[1..MEDIA_HEADER]
        .iter_mut()
        .zip(hash.finalize().chunks_exact(4))
    {
        *dst = i32::from_le_bytes(src.try_into().expect("i32 word"));
    }
    Ok(key)
}

/// Stream every tapped tile into the draft's own bounded context. Leave
/// exactly the final tile for the ordinary engine warm-up, which appends it
/// at its absolute offset. Capture each earlier window before advancing.
pub(in crate::provider) struct Prefill<'a> {
    pub draft: &'a BlockDraft,
    pub context: crate::models::BlockDraftContext,
    pub captured: Vec<BlockDraftPrefixSnapshot>,
    pub retain: bool,
}

impl Prefill<'_> {
    pub(in crate::provider) fn segment(
        &mut self,
        runtime: &Runtime,
        model: &CausalLm,
        cache: &mut ContiguousKvCache,
        ids: &[i32],
        media: &[g::Media<'_>],
        range: std::ops::Range<usize>,
    ) -> crate::Result<crate::decode::TargetOutput> {
        let mut last = None;
        let policy = MlxExecPolicy::new();
        let layers = &self.draft.config().target_layer_ids;
        let pieces = super::prefill_pieces(model.decodes_by_row(), range.start, range.end);
        runtime.for_each_tile(
            model,
            &ids[..range.end],
            media,
            range.start,
            runtime.passes(model, pieces, layers.len()),
            |_, _| Ok(()),
            |tiles, _| {
                let mut end = tiles[0].1;
                if cache.offset() != end as i32 || self.context.next_position() != cache.offset() {
                    return Err(crate::Error::Msg(
                        "Glimmer draft and target prefill positions differ".into(),
                    ));
                }
                for (hidden, logits) in model.forward_tapped_tiles(tiles, cache, layers, None)? {
                    end += hidden.shape()[1] as usize;
                    if end == ids.len() {
                        last = Some(crate::decode::TargetOutput {
                            logits,
                            hidden: Some(hidden),
                        });
                        continue;
                    }
                    self.draft.append_context(&mut self.context, &hidden)?;
                    policy.materialize_all(self.context.arrays().chain([&logits]))?;
                    if end == range.end {
                        if self.retain {
                            self.captured
                                .push(self.draft.snapshot_context(&self.context)?);
                        }
                        last = Some(crate::decode::TargetOutput {
                            logits,
                            hidden: None,
                        });
                    } else {
                        qwen4::between_pieces()?;
                    }
                }
                Ok(())
            },
        )?;
        let last = last.ok_or_else(|| crate::Error::Msg("empty Glimmer draft segment".into()))?;
        // The engine still appends the final tile's rows to the draft's context. The draft's own
        // price covers that and stays in both phases.
        if model.decodes_by_row() {
            let kept: Vec<&Array> = std::iter::once(&last.logits).chain(&last.hidden).collect();
            super::end_prefill(&kept)?;
        }
        Ok(last)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn glimmer_pair_never_accepts_conversion_shadow_or_two_sources() {
        let mut spec = LoadSpec::dense("target");
        spec.block_draft_source = Some("draft".into());
        assert!(check_request(&spec).is_ok());
        spec.draft_source = Some("generic".into());
        assert!(matches!(
            check_request(&spec),
            Err(CoreError::InvalidRequest(_))
        ));
        spec.draft_source = None;
        spec.draft_quantize = Some(Quantize::Q8);
        assert!(check_request(&spec).is_err());
        spec.draft_lm_head_quantize = spec.draft_quantize.take();
        assert!(check_request(&spec).is_err());
    }

    #[test]
    fn glimmer_plans_pair_exact_raw_taps_and_budget() {
        use core_llm::{glimmer::draft::DraftPlan, DecodeBackend};
        let bf16 = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../contracts/core-llm/src/glimmer/draft/bf16.json"
        ));
        let int4 = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../contracts/core-llm/src/glimmer/draft/int4.json"
        ));
        for (target, tier, source) in [
            (Variant::Bf16, DraftTier::Bf16, bf16),
            (Variant::MlxQ8, DraftTier::Bf16, bf16),
            (Variant::Int4, DraftTier::Int4, int4),
        ] {
            let config = serde_json::from_str(source).unwrap();
            let plan = DraftPlan::new(target, DecodeBackend::Mlx, tier, &config).unwrap();
            let wrong = if tier == DraftTier::Bf16 {
                DraftTier::Int4
            } else {
                DraftTier::Bf16
            };
            assert!(DraftPlan::new(target, DecodeBackend::Mlx, wrong, &config).is_err());
            assert_eq!(plan.config().target_layer_ids, [1, 13, 25, 37, 49]);
            assert_eq!(plan.config().context_rows(), Some(g::SLIDING_WINDOW - 1));
            let cost = BlockDraft::glimmer_load_bytes(&plan).unwrap();
            let base = 1 << 30;
            assert!(
                matches!(Decision::admit(Ok((&plan,cost)),base,base+cost),Ok(Decision::Install{bytes,..}) if bytes==cost)
            );
            assert!(
                matches!(Decision::admit(Ok((&plan,cost)),base,base+cost-1),Ok(Decision::Capacity(reason)) if reason.contains("draft model"))
            );
            assert!(Decision::admit(Ok((&plan, cost)), base, base - 1).is_err());
            let mismatch =
                DraftPlan::new(target, DecodeBackend::Mlx, wrong, &config).map(|v| (v, cost));
            assert!(matches!(
                Decision::admit(mismatch, base, base),
                Err(CoreError::Unsupported(_))
            ));
            let corrupted = Err(CoreError::Load("draft payload digest mismatch".into()));
            assert!(matches!(
                Decision::<VerifiedDraft>::admit(corrupted, base, base),
                Err(CoreError::Load(_))
            ));
            assert!(matches!(
                Decision::<VerifiedDraft>::admit(Err(CoreError::Canceled), base, base),
                Err(CoreError::Canceled)
            ));
        }
    }

    #[test]
    fn glimmer_window_reuse_needs_the_same_digest_complete_context_and_adapter() {
        use crate::decode::prefix::Boundary;
        use crate::models::block_draft::identity_from_config;
        use core_llm::{DecodeBackend, PrefixKind};
        use g::draft::{DraftIdentity, DraftPlan};
        let raw = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../contracts/core-llm/src/glimmer/draft/bf16.json"
        )))
        .unwrap();
        let plan =
            DraftPlan::new(Variant::Bf16, DecodeBackend::Mlx, DraftTier::Bf16, &raw).unwrap();
        let identity = |hash| {
            identity_from_config(
                plan.config(),
                None,
                0,
                Some(DraftIdentity {
                    tier: DraftTier::Bf16,
                    target: Variant::Bf16,
                    backend: DecodeBackend::Mlx,
                    target_repository: g::Tier::Bf16.repository().into(),
                    target_revision: g::Tier::Bf16.revision().into(),
                    target_config_sha256: "fixture".into(),
                    weight_sha256: [hash; 32],
                }),
            )
        };
        let desired = identity(1);
        let n = 2060;
        let prompt = vec![71; n + 1];
        let mut cache = ContiguousKvCache::with_windows(vec![Some(2048), None]);
        let ones = Array::ones::<f32>(&[1, 1, n as i32, 1]).unwrap();
        for i in 0..2 {
            cache.update(i, &ones, &ones).unwrap();
        }
        let mut store =
            PrefixCache::with_budget(1 << 20).with_active_adapter(Some("adapter-a".into()));
        for rows in [None, Some(2046), Some(2047)] {
            let paired = rows == Some(2047);
            let snap = rows.map(|count| {
                BlockDraftPrefixSnapshot::dummy_for_test(desired.clone(), 1, 1, count, 1, n as i32)
            });
            store.store_for_adapter_with_draft(
                Some("adapter-a"),
                &prompt,
                &[],
                cache.clone(),
                Some(Boundary::new(
                    n,
                    cache.clone(),
                    PrefixKind::Conversation,
                    false,
                )),
                None,
                snap,
            );
            assert_eq!(store.peek_paired(&prompt, &desired).is_some(), paired);
            assert!(store.peek_paired(&prompt[..n], &desired).is_none());
            assert!(store.peek_paired(&prompt, &identity(2)).is_none());
            assert!(store
                .restore_with_diagnostic_for_adapter_with_draft::<ContiguousKvCache>(
                    None,
                    &prompt,
                    false,
                    Some(&desired)
                )
                .unwrap()
                .restored
                .is_none());
            let hit = store
                .restore_with_diagnostic_with_draft::<ContiguousKvCache>(
                    &prompt,
                    false,
                    Some(&desired),
                )
                .unwrap()
                .restored;
            assert_eq!(hit.is_some(), paired);
            if let Some(r) = hit {
                let draft = r.block_draft.unwrap();
                assert_eq!(draft.next_position(), r.cache.offset());
                assert_eq!(draft.rows(), 2047);
            }
        }
    }
    #[test]
    fn glimmer_fused_key_seals_pixels_timestamps_and_positions() {
        let mut video = VideoRef {
            frames: vec![ImageRef::new(112, 112, vec![10; 112 * 112 * 3]).unwrap(); 2],
            timestamps: vec![0.0, 0.5],
        };
        let ids = [123; 32];
        let key = |v: &VideoRef, start: usize| {
            let grid = g::Grid::new(112, 112, true).unwrap();
            media_key(
                &ids,
                &[g::Media {
                    frames: [&v.frames[0], &v.frames[1]],
                    tokens: start..start + grid.tokens(),
                    grid,
                }],
                &[v],
            )
            .unwrap()
        };
        let first = key(&video, 10);
        assert_eq!(first[0], -1);
        assert_eq!(&first[MEDIA_HEADER..], &ids[MEDIA_HEADER..]);
        assert_eq!(first, key(&video, 10));
        assert_ne!(first, key(&video, 11));
        video.timestamps[1] = 0.75;
        assert_ne!(first, key(&video, 10));
        video.timestamps[1] = 0.5;
        video.frames[1].pixels[0] = 9;
        assert_ne!(first, key(&video, 10));
    }
}
