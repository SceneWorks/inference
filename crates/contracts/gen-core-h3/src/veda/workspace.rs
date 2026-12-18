//! Explicit request bounds for Veda. No allocator/free-memory query, predictor load or device work.
//! Bounds sum overlapping owned lifetimes conservatively, including lazy graph intermediates.
use super::{
    contract::{Layout, Plan, TileShape, FROZEN_PLANS, TILE},
    VedaBudget, VedaRequest,
};
pub use gen_core::veda::workspace::{
    Backend, Chunk, Request, WorkspaceBound, WorkspaceLifetimes, WorkspacePoolBytes,
    CUDA_DENSE_SCORE_ELEMENTS,
};
use gen_core::{Conditioning, Error, GenerationRequest, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub copies: u64,
    pub attention: u64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            copies: 512 << 20,
            attention: 16 * CUDA_DENSE_SCORE_ELEMENTS,
        }
    }
}
impl Limits {
    /// Allowances a backend's runtime batches heads under; one score readback per batch. CUDA: 4
    /// GiB for a batch's gather/scorer copies plus its kernel scratch. MLX (sc-26214): 4 GiB for a
    /// batch's scorer state; its attention is one layer-sized launch per tile shape reading Q/K/V
    /// in place, charged per layer rather than batched under an allowance.
    pub fn for_backend(backend: Backend) -> Self {
        match backend {
            Backend::Mlx => Self {
                copies: 4 << 30,
                ..Self::default()
            },
            Backend::Cuda => Self {
                copies: 4 << 30,
                ..Self::default()
            },
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct LayoutSize {
    pub seq: usize,
    pub slots: usize,
    pub video: usize,
    pub reference: usize,
    pub ref_tokens: usize,
    pub target_tokens: usize,
}
impl From<&Layout> for LayoutSize {
    fn from(l: &Layout) -> Self {
        Self {
            seq: l.seq,
            slots: l.perm.len(),
            video: l.video,
            reference: l.reference,
            ref_tokens: l.ref_tokens,
            target_tokens: l.target_tokens,
        }
    }
}
fn bad(s: &str) -> Error {
    Error::Msg(format!("Veda workspace: {s}"))
}
fn bytes(n: u128) -> Result<u64> {
    u64::try_from(n).map_err(|_| bad("size overflow"))
}
fn keys(b: VedaBudget, tokens: usize, cols: usize) -> usize {
    if cols == 0 {
        return 0;
    }
    let n = tokens.div_ceil(TILE) as f64;
    let cost = match b {
        VedaBudget::SparsityPercent(p) => (1. - p / 100.) * n * n / cols as f64,
        VedaBudget::KeyTiles(n) => n as f64,
    };
    // Fractional selector can select floor+1 even near an integer boundary. Dense 0% is exact.
    if matches!(b, VedaBudget::SparsityPercent(0.)) {
        cols
    } else {
        ((cost.floor() as usize).saturating_add(1)).clamp(1, cols)
    }
}
/// All temporary copies/pooling/scoring per head, before its first allocation.
fn copy_cost(l: LayoutSize, d: usize, element: usize) -> Result<u64> {
    let (s, v, d, e) = (l.slots as u128, l.video as u128, d as u128, element as u128);
    // Original-head gather, padded gather, masked tile, casts, +/- infinity where operands,
    // pooled mean/max/min/concat, projections/residuals, logits + downloaded host scores.
    bytes(
        16 * s
            + 8 * l.seq as u128
            + 64
            + 12 * s * d * e
            + 16 * v * TILE as u128 * d
            + 80 * v * d
            + 12 * v * v
            + 48 * d * d,
    )
}
fn sparse_row_cost(l: LayoutSize, h: usize, k: usize, d: usize, element: usize) -> Result<u64> {
    let (h, k, d, e, t) = (
        h as u128,
        k as u128,
        d as u128,
        element as u128,
        TILE as u128,
    );
    let _ = l;
    // K/V gather, query/returned output, host/device indices and validity, additive masks,
    // conservative SDPA scores/probabilities/workspace even when fused kernel avoids them.
    bytes(h * (2 * k * t * d * e + 2 * t * d * e + 12 * k + 2 * k * t + 12 * t * k * t))
}
fn global_row_cost(l: LayoutSize, h: usize, d: usize, element: usize) -> Result<u64> {
    bytes(
        h as u128
            * (12 * TILE as u128 * l.slots as u128
                + 2 * TILE as u128 * d as u128 * element as u128)
            + 2 * l.slots as u128,
    )
}
/// MLX per-head scorer state of one batch: pooled Q/K features, projected features, device
/// logits and their host copy, and the key-tile lists/counts on host and device.
fn mlx_scorer_cost(l: LayoutSize, d: usize, k: usize) -> Result<u64> {
    let (v, d, k) = (l.video as u128, d as u128, k as u128);
    bytes(32 * v * d + 8 * v * v + 8 * v * k + 16 * v)
}
/// MLX per-head attention bytes of one layer. The Metal route sizes its attention buffers by
/// the layer's total heads (never by a shape's per-layer head count, which would leave MLX's
/// buffer cache a distinct size to hold for every layer), so `bound` charges this times every
/// head, once per tile shape: the kernel's tiled video output, the global query rows with their
/// output and join, the native-order result and its head-masked merge, and the key-tile lists.
/// Q/K/V are read in place, so nothing else scales with the selected keys.
fn mlx_attention_cost(l: LayoutSize, d: usize, element: usize, k: usize) -> Result<u64> {
    let (video, globals) = (
        (l.video * TILE) as u128,
        l.slots.saturating_sub(l.video * TILE) as u128,
    );
    bytes(
        element as u128 * d as u128 * (2 * video + 3 * globals + 2 * l.seq as u128)
            + 4 * l.video as u128 * (k as u128 + 1),
    )
}
/// The smallest batch is always priced even when it exceeds an allowance. Refusal is an outcome,
/// not an excuse to charge zero bytes; callers check it BEFORE gather/pooling allocation.
pub fn chunk(
    l: LayoutSize,
    group: usize,
    dim: usize,
    element: usize,
    backend: Backend,
    request: &VedaRequest,
    limits: Limits,
) -> Result<Chunk> {
    if group == 0
        || group > 65535
        || dim == 0
        || dim > 128
        || l.seq == 0
        || l.seq > i32::MAX as usize
        || l.slots > i32::MAX as usize
        || l.slots < l.seq
        || l.video == 0
        || l.reference >= l.video
        || !l.slots.is_multiple_of(TILE)
        || l.video > l.slots / TILE
        || !matches!(element, 2 | 4)
    {
        return Err(bad("invalid layout/dtype"));
    }
    let k = keys(request.reference, l.ref_tokens, l.reference)
        + keys(request.generated, l.target_tokens, l.video - l.reference)
        + l.slots / TILE
        - l.video;
    if backend == Backend::Mlx {
        let scorer = mlx_scorer_cost(l, dim, k)?;
        let attention = mlx_attention_cost(l, dim, element, k)?;
        // Only the scorer is batched (and padded to this batch, so its sizes repeat per layer);
        // attention is one layer-sized launch per shape, charged in `bound` for every head.
        let h = (limits.copies / scorer.max(1)).min(group as u64).max(1) as usize;
        let refusal = (scorer > limits.copies)
            .then(|| "minimum tile/scorer head exceeds copy allowance".into());
        return Ok(Chunk {
            heads: h,
            query_tiles: l.video,
            global_tiles: l.slots / TILE - l.video,
            selected_keys: k,
            copies_bytes: scorer.saturating_mul(h as u64),
            attention_bytes: attention.saturating_mul(h as u64),
            minimum_copies_bytes: scorer,
            minimum_attention_bytes: attention,
            refusal,
        });
    }
    let copy = copy_cost(l, dim, element)?;
    // A CUDA batch's kernel scratch grows with its heads too, so the copy allowance sizes the
    // batch over both; the scratch itself is charged once, in `bound`'s `kernel_scratch_bytes`.
    let per_head = copy
        .checked_add(cuda_kernel_scratch(l, dim)?)
        .ok_or_else(|| bad("size overflow"))?;
    let h = (limits.copies / per_head.max(1)).min(group as u64).max(1) as usize;
    let row = sparse_row_cost(l, h, k, dim, element)?;
    let global = global_row_cost(l, h, dim, element)?;
    let qr = (limits.attention / row.max(1)).min(l.video as u64).max(1) as usize;
    let ng = l.slots / TILE - l.video;
    let gr = if ng == 0 {
        0
    } else {
        (limits.attention / global.max(1)).min(ng as u64).max(1) as usize
    };
    // CUDA's kernel launch has no attention allowance; its scratch is charged in `bound`.
    let refusal = (per_head > limits.copies)
        .then(|| "minimum tile/scorer head exceeds copy allowance".into());
    Ok(Chunk {
        heads: h,
        query_tiles: qr,
        global_tiles: gr,
        selected_keys: k,
        copies_bytes: copy.saturating_mul(h as u64),
        attention_bytes: 0,
        minimum_copies_bytes: copy,
        minimum_attention_bytes: 0,
        refusal,
    })
}
/// Per-head CUDA kernel scratch: FP32 conversion inputs/output, INT8 Q/K and scales, and the
/// expanded CSR 64-key masks on host and device.
fn cuda_kernel_scratch(l: LayoutSize, dim: usize) -> Result<u64> {
    let (s, n) = (l.slots as u128, (l.slots / TILE) as u128);
    bytes(20 * s * dim as u128 + 32 * n * n + 64 * n)
}
/// Sum full-layer lifetimes rather than treating one gather allowance as the layer bound.
#[allow(clippy::too_many_arguments)]
pub fn bound(
    request: &VedaRequest,
    backend: Backend,
    plan: &Plan,
    grid: [usize; 3],
    layouts: &BTreeMap<TileShape, LayoutSize>,
    layers: usize,
    heads: usize,
    dim: usize,
    batch: usize,
    element: usize,
    limits: Limits,
) -> Result<WorkspaceBound> {
    request.validate(layers, usize::MAX).map_err(Error::Msg)?;
    if layouts.is_empty()
        || batch == 0
        || batch > u32::MAX as usize
        || heads == 0
        || heads > 65535
        || plan.heads.len() != layers
        || plan
            .heads
            .iter()
            .any(|row| row.len() != heads || row.iter().any(|&s| s >= plan.shapes.len()))
    {
        return Err(bad("empty problem"));
    }
    let seq = layouts.values().next().unwrap().seq;
    let mut chunks = BTreeMap::new();
    let (mut gather, mut selector, mut scratch, mut device, mut layout_bytes) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    for (&shape, &l) in layouts {
        if l.seq != seq {
            return Err(bad("layout sequence mismatch"));
        }
        let group = plan
            .heads
            .iter()
            .map(|row| row.iter().filter(|&&s| plan.shapes[s] == shape).count())
            .max()
            .unwrap_or(heads)
            .max(1);
        let c = chunk(l, group, dim, element, backend, request, limits)?;
        let (s, n, h, d) = (
            l.slots as u128,
            (l.slots / TILE) as u128,
            c.heads as u128,
            dim as u128,
        );
        layout_bytes = layout_bytes
            .checked_add(bytes(8 * s + 16 * n + 4 * seq as u128 + 256)?)
            .ok_or_else(|| bad("size overflow"))?;
        gather = if backend == Backend::Mlx {
            // Every shape's layer-sized output may be live before its eval.
            gather
                .checked_add(c.minimum_attention_bytes.saturating_mul(heads as u64))
                .ok_or_else(|| bad("size overflow"))?
        } else {
            gather.max(c.attention_bytes)
        };
        // selected rows Vec + indices, per-column topk candidates, scores owned host/device.
        selector = selector.max(bytes(
            16 * h * n * n + 48 * h * n + 24 * n + 8 * h * (l.video as u128).pow(2),
        )?);
        // CUDA decodes a batch's FP32 projections per call; MLX keeps every layer's BF16 Q/K
        // projections device-resident, charged once below.
        if backend == Backend::Cuda {
            device = device.max(bytes(24 * h * d * d)?);
        }
        // CUDA kernel scratch for every head of one batched launch, charged only here.
        if backend == Backend::Cuda {
            scratch = scratch.max(bytes(h * cuda_kernel_scratch(l, dim)? as u128 + 64)?);
        }
        chunks.insert(shape, c);
    }
    let construction = layouts
        .values()
        .map(|l| 8 * l.slots as u128 + 16 * (l.slots / TILE) as u128 + 16 * l.seq as u128 + 1024)
        .max()
        .unwrap_or(0);
    layout_bytes = layout_bytes
        .checked_add(bytes(construction)?)
        .ok_or_else(|| bad("size overflow"))?;
    let predictor_host = bytes(12 * layers as u128 * heads as u128 * (dim as u128).pow(2))?;
    if backend == Backend::Mlx {
        // Resident BF16 Q/K projections of every layer, plus one layer's first-call upload
        // transients (host FP32 vector and device FP32 array, for Q and for K).
        device = predictor_host
            .checked_add(bytes(48 * heads as u128 * (dim as u128).pow(2))?)
            .ok_or_else(|| bad("size overflow"))?;
    }
    let plans = 32 * FROZEN_PLANS.len() as u64;
    let load = 275_415_649 + plans + bytes(24 * heads as u128 * (dim as u128).pow(2))?;
    let position = bytes(6 * 24 * seq as u128)?; // packed layout/model clones, including Vec growth capacity
                                                 // CUDA's eager runtime retains native-order head results, their concatenation and
                                                 // head-order reconstruction simultaneously. Samples are dropped before the bounded
                                                 // finite-output scan. MLX retains its original conservative lazy/cache allowance.
    let output_copies = if backend == Backend::Cuda { 3 } else { 12 };
    let outputs = bytes(
        output_copies * batch as u128 * heads as u128 * seq as u128 * dim as u128 * element as u128,
    )?;
    // MLX narrows FP32 Q/K/V to BF16 once per layer for its 16-bit NAX products.
    let narrowed = if backend == Backend::Mlx && element == 4 {
        3 * 2 * batch as u128 * heads as u128 * seq as u128 * dim as u128
    } else {
        0
    };
    let inputs = bytes(
        3 * batch as u128 * heads as u128 * seq as u128 * dim as u128 * element as u128 + narrowed,
    )?;
    let self_test = match backend {
        Backend::Cuda => bytes(64 * 512 * dim as u128 + 12 * 512 * 512 + 64 * 512)?,
        Backend::Mlx => bytes(128 * 1024 * dim as u128 + 32 * 2 * 1024 * 1024 + 256 * 1024)?,
    };
    // A failed route keeps predictor/layouts alive while executing dense. Price explicit eager
    // score/probabilities, masks, output/casts. MLX fused execution may use less; never assumes it.
    let fallback = match backend {
        Backend::Mlx => outputs
            .checked_add(inputs)
            .ok_or_else(|| bad("size overflow"))?,
        // Runtime refuses before allocation if one query row cannot fit this allowance.
        // This prices the materializing path even when the actual device can use FlashAttention.
        Backend::Cuda => {
            let row = batch as u128 * heads as u128 * seq as u128;
            let score_elements = (limits.attention / 16).min(CUDA_DENSE_SCORE_ELEMENTS);
            if row == 0 || row > score_elements as u128 {
                return Err(bad(
                    "minimum dense attention row exceeds workspace allowance",
                ));
            }
            let rows = (score_elements as u128 / row).min(seq as u128);
            // Original strided QKV is caller-owned. The materializing helper makes
            // contiguous Q/V and transposed K copies while those originals remain live.
            bytes(16 * row * rows + outputs as u128 + 2 * inputs as u128)?
        }
    };
    // MLX's Metal route builds no tile-order copy of Q/K/V: its kernels read them in place.
    let tile_bytes = layouts
        .iter()
        .filter(|_| backend == Backend::Cuda)
        .map(|(shape, l)| {
            12 * l.slots as u128 * dim as u128 * element as u128 * chunks[shape].heads as u128
        })
        .max()
        .unwrap_or(0);
    let tile_bytes = bytes(tile_bytes)?;
    let scorer_bytes = layouts
        .iter()
        .map(|(shape, l)| {
            if backend == Backend::Mlx {
                return Ok(chunks[shape].copies_bytes);
            }
            // veda_score::launch: one video Q/K FP32 cast, TripPool features and
            // projected output (the previous Q output remains while K is scored),
            // OR the two projected outputs plus the device logits. Projection
            // uploads are separate `predictor_device_bytes`, host readback is selector.
            let (v, d, h, n) = (
                l.video as u128,
                dim as u128,
                chunks[shape].heads as u128,
                (l.slots / TILE) as u128,
            );
            bytes(h * ((4 * v * TILE as u128 * d + 20 * v * d).max(8 * v * d + 4 * v * v)) + 4 * n)
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .max()
        .unwrap_or(0);
    let total = bytes(
        predictor_host as u128
            + device as u128
            + load as u128
            + layout_bytes as u128
            + plans as u128
            + position as u128
            + tile_bytes as u128
            + scorer_bytes as u128
            + selector as u128
            + gather as u128
            + scratch as u128
            + outputs as u128
            + inputs as u128
            + self_test as u128
            + fallback as u128,
    )?;
    let persistent_host =
        bytes(predictor_host as u128 + layout_bytes as u128 + plans as u128 + position as u128)?;
    let lifetimes = if backend == Backend::Cuda {
        // Predictor checkpoint bytes coexist with decoded host projections during load.
        // Scorer/selection host vectors and CUDA CSR uploads are charged independently:
        // selector owns retained-key Vecs/readback; the CSR expansion remains while its
        // device copy and attention kernel run. Neither host-only pool is VRAM.
        let mask_host = layouts
            .iter()
            .map(|(shape, l)| {
                let n = (l.slots / TILE) as u128;
                bytes(32 * chunks[shape].heads as u128 * n * n + 64 * n)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        let retained_tiles = tile_bytes / 4; // three Q/K/V buffers within the 12-copy gather allowance
        let sparse_scratch = (tile_bytes as u128)
            .max(retained_tiles as u128 + scorer_bytes as u128 + device as u128)
            .max(retained_tiles as u128 + scratch as u128);
        let projection_host = layouts
            .iter()
            .map(|(shape, l)| {
                let h = chunks[shape].heads as u128;
                bytes(24 * h * (dim as u128).pow(2) + 4 * h * (l.video as u128).pow(2))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0);
        WorkspaceLifetimes {
            predictor_load: WorkspacePoolBytes {
                host: bytes(persistent_host as u128 + load as u128)?,
                ..Default::default()
            },
            self_test: WorkspacePoolBytes {
                // The self-test's tiny CPU oracles coexist with its device fixtures.
                host: bytes(persistent_host as u128 + self_test as u128)?,
                device: bytes(inputs as u128 + self_test as u128)?,
                shared_device: inputs,
            },
            sparse: WorkspacePoolBytes {
                host: bytes(
                    persistent_host as u128
                        + (selector as u128 + mask_host as u128).max(projection_host as u128),
                )?,
                device: bytes(inputs as u128 + outputs as u128 + sparse_scratch + gather as u128)?,
                shared_device: inputs,
            },
            dense_fallback: WorkspacePoolBytes {
                // Rust unwinds failed sparse-call locals before calling dense SDPA.
                // Prepared host predictor/layouts remain; scratch, uploads and masks do not.
                host: persistent_host,
                device: fallback,
                shared_device: inputs,
            },
        }
    } else {
        // Unified memory and MLX's lazy graph/cache semantics keep the historical bound.
        let pool = WorkspacePoolBytes {
            host: total,
            device: total,
            shared_device: 0,
        };
        WorkspaceLifetimes {
            predictor_load: pool,
            self_test: pool,
            sparse: pool,
            dense_fallback: pool,
        }
    };
    Ok(WorkspaceBound {
        backend,
        plan: plan.name.clone(),
        execution_grid: grid,
        plan_grid: plan.grid,
        predictor_host_bytes: predictor_host,
        predictor_device_bytes: device,
        predictor_load_bytes: load,
        layout_host_bytes: layout_bytes + plans,
        position_rows_bytes: position,
        tile_order_bytes: tile_bytes,
        scorer_bytes,
        selector_bytes: selector,
        gather_bytes: gather,
        kernel_scratch_bytes: scratch,
        retained_output_bytes: outputs,
        input_qkv_bytes: inputs,
        self_test_bytes: self_test,
        dense_fallback_bytes: fallback,
        chunks,
        total_bytes: total,
        lifetimes,
    })
}
/// Choose from the exact immutable checkpoint plan table without reading weights.
pub fn frozen_plan(grid: [usize; 3]) -> Result<Plan> {
    if grid.contains(&0) {
        return Err(bad("empty patch grid"));
    }
    let plans: serde_json::Value =
        serde_json::from_str(FROZEN_PLANS).map_err(|_| bad("frozen plans"))?;
    let bundle = super::contract::Bundle {
        identity: String::new(),
        layers: 50,
        heads: 56,
        dim: 128,
        plans: plans
            .as_object()
            .unwrap()
            .values()
            .map(|p| Plan::parse(p, 50, 56))
            .collect::<Result<_>>()?,
        q: vec![],
        k: vec![],
    };
    Ok(bundle.choose(grid))
}

/// Published spatial patch; compatibility entry points preserve this default.
const STOCK_PATCH: [usize; 3] = [1, 2, 2];
pub fn for_request(req: &GenerationRequest, backend: Backend) -> Result<Option<WorkspaceBound>> {
    for_video_request(Request::from(req), backend)
}
/// Admission before prompt encoding/packing. Byte-tokenized prompt is bounded by UTF-8 bytes;
/// grounded image tokens use the native vision processor's 16,777,216 pixel cap / 32² merger.
/// Reference image grids follow short-edge stride rounding; clips use the full generated duration
/// at their own aspect. These upper envelopes intentionally exceed actual encoded layouts.
pub fn for_video_request(req: Request<'_>, backend: Backend) -> Result<Option<WorkspaceBound>> {
    for_video_request_with_patch(req, backend, STOCK_PATCH)
}

/// Price the selected partition's patch geometry, with actual per-reference audio channels.
pub fn for_video_request_with_patch(
    req: Request<'_>,
    backend: Backend,
    patch: [usize; 3],
) -> Result<Option<WorkspaceBound>> {
    for_video_request_with_patch_and_limits(req, backend, patch, Limits::for_backend(backend))
}

/// The caller and runtime must use the same selected per-call allowances.
pub fn for_video_request_with_patch_and_limits(
    req: Request<'_>,
    backend: Backend,
    patch: [usize; 3],
    limits: Limits,
) -> Result<Option<WorkspaceBound>> {
    let Some(r) = req.veda.filter(|r| r.enabled) else {
        return Ok(None);
    };
    let (plan, grid, layouts) = price_layouts_with_patch(req, patch)?;
    bound(
        r,
        backend,
        &plan,
        grid,
        &layouts,
        50,
        56,
        128,
        req.count.max(1) as usize,
        2,
        limits,
    )
    .map(Some)
}
/// Upper-envelope native layout sizes for an enabled request, in DiT patch units.
/// Packed and conditioning row upper bounds, independent of sparse plan selection. The global
/// row envelope includes prompt framing, visual tokens and audio; using it for the refiner is
/// conservative (audio rows do not enter that refiner) without a second set of tokenization rules.
pub fn h3_row_bound(req: Request<'_>) -> Result<(u64, u64)> {
    h3_row_bound_with_patch(req, STOCK_PATCH)
}

///
/// An active NAG request (SW-7522) packs its negative caption's rows too, and its attention runs a
/// second branch: the packed bound adds [`crate::h3_image_nag::video_nag_workspace_rows`].
pub fn h3_row_bound_with_patch(req: Request<'_>, patch: [usize; 3]) -> Result<(u64, u64)> {
    let (grid, _, globals, seq) = layout_envelope_with_patch(req, patch)?;
    let packed = match req.nag_negative_prompt {
        Some(negative) => {
            let target = grid
                .iter()
                .try_fold(1u64, |n, &axis| n.checked_mul(axis as u64))
                .ok_or_else(|| bad("grid size overflow"))?;
            let negative = crate::h3_image_nag::video_negative_rows_bound(negative) as u64;
            (seq as u64).saturating_add(crate::h3_image_nag::video_nag_workspace_rows(
                seq as u64, target, negative,
            ))
        }
        None => seq as u64,
    };
    Ok((packed, globals as u64))
}

/// Target followed by ordered visual reference grids in DiT patch units. Audio-only carriers
/// contribute no visual grid. Shared with H3's native encoder/decoder workspace accounting.
pub fn h3_visual_grids(req: Request<'_>) -> Result<([u64; 3], Vec<[u64; 3]>)> {
    h3_visual_grids_with_patch(req, STOCK_PATCH)
}

/// Tensor-neutral selected-patch grids. Audio rows use each carrier's own channel count;
/// generated audio remains stereo. Media normalization still uses its stride-32 pixel lattice.
pub fn h3_visual_grids_with_patch(
    req: Request<'_>,
    patch: [usize; 3],
) -> Result<([u64; 3], Vec<[u64; 3]>)> {
    let (grid, spans, _, _) = layout_envelope_with_patch(req, patch)?;
    let refs = spans[..spans.len() - 1]
        .iter()
        .map(|g| g.map(|n| n as u64))
        .collect();
    Ok((grid.map(|n| n as u64), refs))
}

type LayoutEnvelope = ([usize; 3], Vec<[usize; 3]>, usize, usize);

fn layout_envelope_with_patch(req: Request<'_>, patch: [usize; 3]) -> Result<LayoutEnvelope> {
    if patch.contains(&0) {
        return Err(bad("invalid native H3 patch geometry"));
    }
    let pixel_h = 16usize
        .checked_mul(patch[1])
        .ok_or_else(|| bad("patch size overflow"))?;
    let pixel_w = 16usize
        .checked_mul(patch[2])
        .ok_or_else(|| bad("patch size overflow"))?;
    let frames = req.frames as usize;
    if frames < 5 || req.width == 0 || req.height == 0 {
        return Err(bad("admission requires resolved geometry"));
    }
    // Veda tiles the DiT *patch* grid, as runtime and upstream `h3_layout.py` do: the VAE's
    // 16x spatial latent divided by the DiT's 2x2 spatial patch, i.e. pixels / 32.
    let grid = [
        (frames - 5).div_ceil(17) * 5 + 2,
        req.height as usize / pixel_h,
        req.width as usize / pixel_w,
    ];
    let mut spans = vec![grid];
    let mut globals = req.prompt.len().saturating_add(512).saturating_add(
        (frames * 40)
            .div_ceil(24)
            .saturating_mul(crate::h3_memory::AUDIO_OUTPUT_CHANNELS as usize),
    );
    if req.trailing_scene {
        let scene_rows = grid[1]
            .checked_mul(grid[2])
            .ok_or_else(|| bad("trailing scene grid overflows"))?;
        globals = globals
            .checked_add(scene_rows)
            .ok_or_else(|| bad("trailing scene rows overflow"))?;
    }
    let image_grid = |w: u32, h: u32| -> Result<[usize; 3]> {
        if w == 0 || h == 0 {
            return Err(bad("empty reference image"));
        }
        // The engine's own resolver (sc-26691), so admission prices the plate the render encodes.
        let (rw, rh) = crate::resolve_reference_image_size(
            w,
            h,
            req.width,
            req.height,
            req.reference_image_resize_mode.unwrap_or_default(),
            req.reference_image_short_edge
                .unwrap_or(gen_core::REFERENCE_IMAGE_SHORT_EDGE_DEFAULT),
            crate::h3_reference::REFERENCE_IMAGE_MULTIPLE,
        )
        .map_err(|e| bad(&e.to_string()))?;
        // Stride-32 lattice in pixels == one DiT patch per 32 pixels.
        Ok([
            1,
            (rh as usize).div_ceil(pixel_h),
            (rw as usize).div_ceil(pixel_w),
        ])
    };
    // Same factor/min/max geometry as native Qwen3-VL preprocessing. Extreme aspects
    // can exceed its nominal max area because each dimension retains at least one factor;
    // price those actual snapped dimensions rather than treating MAX_PIXELS as an absolute cap.
    let vision_tokens = |height: usize, width: usize| -> Result<usize> {
        let (h, w) = (height as f64, width as f64);
        if h <= 0. || w <= 0. {
            return Err(bad("empty vision image"));
        }
        let (mut rh, mut rw) = (
            (h / 32.).round_ties_even() * 32.,
            (w / 32.).round_ties_even() * 32.,
        );
        if rh * rw > 16_777_216. {
            let scale = (h * w / 16_777_216.).sqrt();
            rh = (h / scale / 32.).floor().max(1.) * 32.;
            rw = (w / scale / 32.).floor().max(1.) * 32.;
        } else if rh * rw < 65_536. {
            let scale = (65_536. / (h * w)).sqrt();
            rh = (h * scale / 32.).ceil() * 32.;
            rw = (w * scale / 32.).ceil() * 32.;
        }
        let tokens = rh / 32. * (rw / 32.);
        if !tokens.is_finite() || tokens >= usize::MAX as f64 {
            return Err(bad("vision size overflow"));
        }
        Ok(tokens as usize)
    };
    let audio_rows = |a: &gen_core::AudioTrack| -> Result<usize> {
        if a.sample_rate == 0 || a.channels == 0 {
            return Err(bad("invalid reference audio"));
        }
        // sc-26691: the engine truncates a reference soundtrack to the generated duration.
        let per_channel = (a.samples.len() / a.channels as usize).min(
            crate::h3_reference::reference_audio_max_samples_per_channel(
                frames,
                24.0,
                a.sample_rate,
            ),
        );
        Ok(((per_channel as u128 * 40).div_ceil(a.sample_rate as u128))
            .saturating_mul(a.channels as u128)
            .min(usize::MAX as u128) as usize)
    };
    for c in req.conditioning {
        match c {
            Conditioning::Reference { image, .. } => {
                let g = image_grid(image.width, image.height)?;
                spans.insert(spans.len() - 1, g);
                globals = globals.saturating_add(
                    vision_tokens(
                        g[1].checked_mul(pixel_h)
                            .ok_or_else(|| bad("image size overflow"))?,
                        g[2].checked_mul(pixel_w)
                            .ok_or_else(|| bad("image size overflow"))?,
                    )? + 64,
                );
            }
            Conditioning::MultiReference { images } => {
                for image in images {
                    let g = image_grid(image.width, image.height)?;
                    spans.insert(spans.len() - 1, g);
                    globals = globals.saturating_add(
                        vision_tokens(
                            g[1].checked_mul(pixel_h)
                                .ok_or_else(|| bad("image size overflow"))?,
                            g[2].checked_mul(pixel_w)
                                .ok_or_else(|| bad("image size overflow"))?,
                        )? + 64,
                    );
                }
            }
            Conditioning::Keyframe { .. } => {
                spans.insert(spans.len() - 1, [1, grid[1], grid[2]]);
                globals = globals
                    .saturating_add(vision_tokens(req.height as usize, req.width as usize)? + 64);
            }
            Conditioning::ReferenceVideo {
                frames: refs,
                audio,
                ..
            } => {
                // Native clip fit never exceeds the 1,032,192-pixel canvas. Square envelope
                // prices padding for every shape, without relying on reference carrier counts.
                let first = refs.first().ok_or_else(|| bad("empty reference video"))?;
                let w = first.width.max(1) as f64;
                let h = first.height.max(1) as f64;
                let scale = (1_032_192. / (w * h)).sqrt();
                let g = [
                    grid[0],
                    ((h * scale / 32.).ceil() as usize + 1)
                        .saturating_mul(32)
                        .div_ceil(pixel_h),
                    ((w * scale / 32.).ceil() as usize + 1)
                        .saturating_mul(32)
                        .div_ceil(pixel_w),
                ];
                spans.insert(spans.len() - 1, g);
                // 2-fps samples of a 24-fps normalized clip, temporally merged in pairs.
                let blocks = frames.div_ceil(12).div_ceil(2);
                globals = globals.saturating_add(
                    blocks.saturating_mul(
                        vision_tokens(
                            g[1].checked_mul(pixel_h)
                                .ok_or_else(|| bad("image size overflow"))?,
                            g[2].checked_mul(pixel_w)
                                .ok_or_else(|| bad("image size overflow"))?,
                        )? + 64,
                    ),
                );
                if let Some(a) = audio {
                    globals = globals.saturating_add(audio_rows(a)?);
                }
            }
            Conditioning::ReferenceAudio { audio, .. } => {
                globals = globals.saturating_add(audio_rows(audio)?)
            }
            // RefMods (SW-6056) are priced after the loop: the engines pack them after every
            // native reference, and they carry no vision or text tokens.
            Conditioning::RefModLatent { .. } => {}
            // A guide clip (SW-6060) packs its kept frames on the target canvas and its soundtrack
            // as condition audio rows; it never reaches the vision tower.
            Conditioning::GuideClip {
                frames: guide,
                audio,
                ..
            } => {
                let latents = crate::h3_task::video_latents_for_frames(
                    crate::h3_task::guide_kept_frames(guide.len()),
                );
                if latents > 0 {
                    spans.insert(spans.len() - 1, [latents, grid[1], grid[2]]);
                }
                if let Some(a) = audio {
                    globals = globals.saturating_add(audio_rows(a)?);
                }
            }
            _ => return Err(bad("unsupported H3 conditioning carrier")),
        }
    }
    // Each effective RefMod is one latent-only span at its stored geometry, in DiT patch units,
    // packed after the native references (which is also what `h3_conditioning_memory` relies on to
    // exclude them from VAE-encode pricing).
    // The shared, validating resolver (strength in 0..=1, zero dropped, copies expanded, axes and
    // scramble applied, the expanded-token ceiling enforced; keyframes and guide clips compose
    // beside it, SW-6060), so the pricer admits exactly the blocks the engines pack.
    let refmods = crate::h3_refmod::request_refmods(req.conditioning, req.refmods)
        .map_err(|e| bad(&e.to_string()))?;
    for r in &refmods {
        spans.insert(
            spans.len() - 1,
            [
                r.latent.frames(),
                r.latent.height().div_ceil(patch[1]),
                r.latent.width().div_ceil(patch[2]),
            ],
        );
    }
    // SW-7522: an active NAG request appends its negative caption's own rows after the generated
    // video; they are text rows like the prompt's.
    if let Some(negative) = req.nag_negative_prompt {
        globals = globals.saturating_add(crate::h3_image_nag::video_negative_rows_bound(negative));
    }
    let volume = |g: &[usize; 3]| {
        g.iter()
            .try_fold(1usize, |n, &axis| n.checked_mul(axis))
            .ok_or_else(|| bad("grid size overflow"))
    };
    let target = volume(&grid)?;
    let refs = spans[..spans.len() - 1].iter().try_fold(0usize, |n, g| {
        n.checked_add(volume(g)?)
            .ok_or_else(|| bad("reference size overflow"))
    })?;
    let seq = target
        .checked_add(refs)
        .and_then(|n| n.checked_add(globals))
        .ok_or_else(|| bad("size overflow"))?;
    Ok((grid, spans, globals, seq))
}

#[cfg(test)]
fn price_layouts(req: Request<'_>) -> Result<(Plan, [usize; 3], BTreeMap<TileShape, LayoutSize>)> {
    price_layouts_with_patch(req, STOCK_PATCH)
}

fn price_layouts_with_patch(
    req: Request<'_>,
    patch: [usize; 3],
) -> Result<(Plan, [usize; 3], BTreeMap<TileShape, LayoutSize>)> {
    let (grid, spans, globals, seq) = layout_envelope_with_patch(req, patch)?;
    let volume = |g: &[usize; 3]| {
        g.iter()
            .try_fold(1usize, |n, &axis| n.checked_mul(axis))
            .ok_or_else(|| bad("grid size overflow"))
    };
    let target = volume(&grid)?;
    let refs = spans[..spans.len() - 1].iter().try_fold(0usize, |n, g| {
        n.checked_add(volume(g)?)
            .ok_or_else(|| bad("reference size overflow"))
    })?;
    let plan = frozen_plan(grid)?;
    let layouts = plan
        .shapes
        .iter()
        .map(|&s| {
            let tiles = |g: &[usize; 3]| {
                (0..3)
                    .try_fold(1usize, |n, i| n.checked_mul(g[i].div_ceil(s.0[i])))
                    .ok_or_else(|| bad("tile size overflow"))
            };
            let reference = spans[..spans.len() - 1].iter().try_fold(0usize, |n, g| {
                n.checked_add(tiles(g)?)
                    .ok_or_else(|| bad("reference tile overflow"))
            })?;
            let video = reference
                .checked_add(tiles(&grid)?)
                .ok_or_else(|| bad("tile size overflow"))?;
            Ok((
                s,
                LayoutSize {
                    seq,
                    slots: video
                        .checked_add(globals.div_ceil(TILE))
                        .and_then(|n| n.checked_mul(TILE))
                        .ok_or_else(|| bad("padding size overflow"))?,
                    video,
                    reference,
                    ref_tokens: refs,
                    target_tokens: target,
                },
            ))
        })
        .collect::<Result<_>>()?;
    Ok((plan, grid, layouts))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn req() -> GenerationRequest {
        GenerationRequest {
            width: 1344,
            height: 768,
            frames: Some(124),
            extensions: gen_core::FamilyExtensions {
                h3: Some(gen_core::H3Extension {
                    veda: Some(VedaRequest {
                        enabled: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }
    /// SW-7522: an active NAG request prices its negative caption's rows as packed text rows and
    /// its second attention branch as the declared workspace's rows; NAG off prices nothing.
    #[test]
    fn active_nag_prices_the_negative_caption_rows_and_nag_off_prices_nothing() {
        let plain = req();
        let base = h3_row_bound((&plain).into()).unwrap();
        let mut guided = req();
        guided.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blurry, distorted".into(),
            ..Default::default()
        });
        let rows = crate::h3_image_nag::video_negative_rows_bound("blurry, distorted") as u64;
        let (target, _) = h3_visual_grids((&plain).into()).unwrap();
        let workspace = crate::h3_image_nag::video_nag_workspace_rows(
            base.0 + rows,
            target.iter().product(),
            rows,
        );
        assert_eq!(
            h3_row_bound((&guided).into()).unwrap(),
            (base.0 + rows + workspace, base.1 + rows)
        );
        // The visual grids, and so Veda's tiling, do not move.
        assert_eq!(
            h3_visual_grids((&guided).into()).unwrap(),
            h3_visual_grids((&plain).into()).unwrap()
        );
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let nag = guided.features.nag.as_mut().unwrap();
            (nag.phi, nag.alpha) = (phi, alpha);
            assert_eq!(Request::from(&guided).nag_negative_prompt, None);
            assert_eq!(h3_row_bound((&guided).into()).unwrap(), base);
        }
    }

    #[test]
    fn trailing_scene_is_shared_context_in_the_packed_nag_price() {
        use gen_core::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};

        let mut plain = req();
        plain.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            trailing: Some(H3SceneAnchor {
                frame: H3SceneFrame::Tail,
                start_step: 0,
            }),
            ..Default::default()
        }));
        let base = h3_row_bound((&plain).into()).unwrap();
        let (target, _) = h3_visual_grids((&plain).into()).unwrap();
        let mut no_scene = plain.clone();
        no_scene.extensions.h3_mut().protection = None;
        let without_scene = h3_row_bound((&no_scene).into()).unwrap();
        let trailing_rows = target[1] * target[2];
        assert_eq!(
            base,
            (
                without_scene.0 + trailing_rows,
                without_scene.1 + trailing_rows
            )
        );

        let prompt = "blurry";
        plain.features.nag = Some(gen_core::NagConfig {
            negative_prompt: prompt.into(),
            ..Default::default()
        });
        let negative_rows = crate::h3_image_nag::video_negative_rows_bound(prompt) as u64;
        let expected = base.0
            + negative_rows
            + crate::h3_image_nag::video_nag_workspace_rows(
                base.0 + negative_rows,
                target.iter().product(),
                negative_rows,
            );
        assert_eq!(
            h3_row_bound((&plain).into()).unwrap(),
            (expected, base.1 + negative_rows)
        );
    }

    /// sc-26691: a duration-only request is priced at the frame count the engine resolves from
    /// that duration (aligned upward onto the lattice), not at the 124-frame floor.
    #[test]
    fn a_duration_only_request_prices_the_engines_resolved_frame_count() {
        // Clip length is request data; these assertions never read a wall clock.
        let mut by_clip = req();
        by_clip.frames = None;
        by_clip.duration = Some(10.0); // 240 frames requested -> the 243 rung
        assert_eq!(Request::from(&by_clip).frames, 243);
        let mut by_frames = req();
        by_frames.frames = Some(243);
        let price = |r: &GenerationRequest| {
            let bound = for_request(r, Backend::Cuda)
                .unwrap()
                .expect("veda enabled");
            (
                bound.execution_grid,
                bound.total_bytes,
                format!("{bound:?}"),
            )
        };
        assert_eq!(
            price(&by_clip),
            price(&by_frames),
            "a duration prices exactly as its resolved frame count"
        );
        let (floor_grid, floor_bytes, _) = price(&req());
        let (grid, bytes, _) = price(&by_clip);
        assert!(
            grid[0] > floor_grid[0] && bytes > floor_bytes,
            "a 10 s clip must not be priced as the 124-frame floor: {grid:?}/{bytes} vs \
             {floor_grid:?}/{floor_bytes}"
        );
        // `frames` wins over `duration`; neither is the floor; a refused duration prices the ceiling.
        by_frames.duration = Some(14.0);
        assert_eq!(Request::from(&by_frames).frames, 243);
        let mut neither = req();
        neither.frames = None;
        assert_eq!(Request::from(&neither).frames, 124);
        neither.duration = Some(30.0);
        assert_eq!(Request::from(&neither).frames, 481);
        by_clip.duration = Some(20.0);
        by_frames.frames = Some(481);
        assert_eq!(Request::from(&by_clip).frames, 481);
        assert_eq!(price(&by_clip), price(&by_frames));
    }

    #[test]
    fn selected_unit_patch_prices_all_visual_carriers_without_changing_pixels() {
        let mut r = req();
        r.conditioning = vec![
            Conditioning::Keyframe {
                image: gen_core::Image {
                    width: 1344,
                    height: 768,
                    pixels: vec![],
                },
                frame_idx: 0,
                strength: 0.999,
            },
            Conditioning::Reference {
                image: gen_core::Image {
                    width: 320,
                    height: 576,
                    pixels: vec![],
                },
                strength: None,
            },
            Conditioning::ReferenceVideo {
                frames: vec![gen_core::Image {
                    width: 640,
                    height: 480,
                    pixels: vec![],
                }],
                fps: 24.,
                audio: None,
            },
        ];
        let (stock, stock_refs) = h3_visual_grids(Request::from(&r)).unwrap();
        let (unit, unit_refs) = h3_visual_grids_with_patch(Request::from(&r), [1, 1, 1]).unwrap();
        assert_eq!(unit, [stock[0], stock[1] * 2, stock[2] * 2]);
        assert_eq!(unit_refs.len(), 3);
        for (a, b) in stock_refs.iter().zip(&unit_refs) {
            assert_eq!(*b, [a[0], a[1] * 2, a[2] * 2]);
        }
        let (_, _, stock_globals, stock_seq) =
            layout_envelope_with_patch(Request::from(&r), STOCK_PATCH).unwrap();
        let (_, _, unit_globals, unit_seq) =
            layout_envelope_with_patch(Request::from(&r), [1, 1, 1]).unwrap();
        assert_eq!(
            stock_globals, unit_globals,
            "vision/text/audio operate on physical pixels, not DiT patch count"
        );
        assert_eq!(unit_seq - unit_globals, 4 * (stock_seq - stock_globals));
    }

    #[test]
    fn mixed_reference_audio_prices_its_own_channels_not_generated_stereo() {
        let mut r = req();
        let audio = |channels| gen_core::AudioTrack {
            samples: vec![0.; 32_000 * channels as usize],
            sample_rate: 32_000,
            channels,
            stems: vec![],
        };
        let baseline = h3_row_bound_with_patch(Request::from(&r), [1, 1, 1]).unwrap();
        r.conditioning.push(Conditioning::ReferenceAudio {
            audio: audio(1),
            strength: None,
        });
        let mono = h3_row_bound_with_patch(Request::from(&r), [1, 1, 1]).unwrap();
        assert_eq!(mono.1 - baseline.1, 40);
        r.conditioning.push(Conditioning::ReferenceAudio {
            audio: audio(2),
            strength: None,
        });
        let mixed = h3_row_bound_with_patch(Request::from(&r), [1, 1, 1]).unwrap();
        assert_eq!(mixed.1 - mono.1, 80);
        r.conditioning.reverse();
        assert_eq!(
            mixed,
            h3_row_bound_with_patch(Request::from(&r), [1, 1, 1]).unwrap()
        );
    }

    fn fixture_choice(grid: [usize; 3]) -> [usize; 3] {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../gen-core/tests/fixtures/veda/frozen.json"
        ))
        .unwrap();
        let choice = fixture["choices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["grid"] == serde_json::json!(grid))
            .expect("fixture choice for the priced grid");
        assert_eq!(choice["exact"], true);
        serde_json::from_value(choice["plan_grid"].clone()).unwrap()
    }
    #[test]
    fn reference_and_keyframe_spans_are_priced_in_patch_units() {
        // A 320x576 reference at the `diffusers` 2048 short edge is 2048x3680 px on the
        // stride-32 lattice: 64x115 patches, i.e. 7,360 reference tokens.
        let base = for_request(&req(), Backend::Cuda).unwrap().unwrap();
        let mut refs = req();
        refs.extensions
            .h3
            .as_mut()
            .unwrap()
            .reference_image_resize_mode = Some(gen_core::ReferenceImageResizeMode::Diffusers);
        refs.conditioning.push(Conditioning::Reference {
            image: gen_core::Image {
                width: 320,
                height: 576,
                pixels: vec![],
            },
            strength: None,
        });
        let rb = for_request(&refs, Backend::Cuda).unwrap().unwrap();
        let sizes = |r: &GenerationRequest| {
            let (_, _, layouts) = price_layouts(Request::from(r)).unwrap();
            *layouts.values().next().unwrap()
        };
        let (b, r) = (sizes(&req()), sizes(&refs));
        assert_eq!(b.ref_tokens, 0);
        assert_eq!(b.target_tokens, 37 * 24 * 42);
        assert_eq!(r.ref_tokens, 115 * 64);
        assert_eq!(r.target_tokens, b.target_tokens);
        // sc-26691: under the default `match` the plate is below the canvas area and is priced at
        // its own 320x576 (10x18 patches).
        let mut matched = refs.clone();
        matched
            .extensions
            .h3
            .as_mut()
            .unwrap()
            .reference_image_resize_mode = None;
        assert_eq!(sizes(&matched).ref_tokens, 10 * 18);
        let mut keyframe = req();
        keyframe.conditioning.push(Conditioning::Keyframe {
            image: gen_core::Image {
                width: 1344,
                height: 768,
                pixels: vec![],
            },
            frame_idx: 0,
            strength: 1.0,
        });
        assert_eq!(sizes(&keyframe).ref_tokens, 24 * 42);
        assert!(rb.total_bytes > base.total_bytes);
    }
    #[test]
    fn malformed_huge_request_is_refused_without_allocating_or_panicking() {
        let mut r = req();
        r.width = u32::MAX;
        r.height = u32::MAX;
        r.frames = Some(u32::MAX);
        assert!(for_request(&r, Backend::Mlx).is_err());
    }

    #[test]
    fn off_never_prices_or_parses_sparse_state() {
        let mut r = GenerationRequest::default();
        for b in [Backend::Mlx, Backend::Cuda] {
            assert!(for_request(&r, b).unwrap().is_none());
            r.extensions.h3 = Some(gen_core::H3Extension {
                veda: Some(VedaRequest::default()),
                ..Default::default()
            });
            assert!(for_request(&r, b).unwrap().is_none());
        }
    }
    #[test]
    fn request_bound_owns_full_lifetimes_and_no_free_memory_axis() {
        for backend in [Backend::Mlx, Backend::Cuda] {
            let b = for_request(&req(), backend).unwrap().unwrap();
            assert!(b.predictor_host_bytes > 500_000_000);
            // MLX's Metal route builds no tile-order Q/K/V copy (sc-26214).
            assert_eq!(b.tile_order_bytes == 0, backend == Backend::Mlx);
            for cost in [
                b.predictor_device_bytes,
                b.predictor_load_bytes,
                b.layout_host_bytes,
                b.position_rows_bytes,
                b.scorer_bytes,
                b.selector_bytes,
                b.retained_output_bytes,
                b.input_qkv_bytes,
                b.self_test_bytes,
                b.dense_fallback_bytes,
            ] {
                assert!(cost > 0);
            }
            let sum = b.predictor_host_bytes
                + b.predictor_device_bytes
                + b.predictor_load_bytes
                + b.layout_host_bytes
                + b.position_rows_bytes
                + b.tile_order_bytes
                + b.scorer_bytes
                + b.selector_bytes
                + b.gather_bytes
                + b.kernel_scratch_bytes
                + b.retained_output_bytes
                + b.input_qkv_bytes
                + b.self_test_bytes
                + b.dense_fallback_bytes;
            assert_eq!(sum, b.total_bytes);
            assert_eq!(
                for_request(&req(), backend).unwrap().unwrap().total_bytes,
                b.total_bytes
            );
            assert!(!b.plan.is_empty());
            // Patch grid (pixels / 32), the same grid runtime packs and the frozen
            // fixture chooses an exact plan for.
            assert_eq!(b.execution_grid, [37, 24, 42]);
            assert_eq!(b.plan_grid, fixture_choice([37, 24, 42]));
            assert_eq!(b.plan, frozen_plan([37, 24, 42]).unwrap().name);
        }
    }
    #[test]
    fn cuda_pool_boundaries_are_independent_and_phases_are_alternatives() {
        let mut r = req();
        r.frames = Some(345);
        let b = for_request(&r, Backend::Cuda).unwrap().unwrap();
        let host = b.host_peak_bytes();
        let device = b.device_peak_bytes();
        let reserve = 1 << 30;
        assert!(b.fits_pools(host, device + reserve, reserve));
        assert!(!b.fits_pools(host - 1, device + reserve, reserve));
        assert!(!b.fits_pools(host, device + reserve - 1, reserve));
        assert!(!b.fits_pools(u64::MAX, u64::MAX, u64::MAX));
        assert_eq!(
            b.lifetimes.predictor_load.device, 0,
            "predictor decode is host-only"
        );
        assert!(b.lifetimes.predictor_load.host >= b.predictor_host_bytes + b.predictor_load_bytes);
        assert!(
            device < b.total_bytes,
            "host and successive phases are not incremental VRAM"
        );
        assert_eq!(
            device,
            b.lifetimes.phases().iter().map(|p| p.device).max().unwrap()
        );
        assert_eq!(b.incremental_device_peak_bytes(0).unwrap(), device);
        let shared = b.input_qkv_bytes;
        let incremental = b.incremental_device_peak_bytes(shared).unwrap();
        assert_eq!(
            incremental + shared,
            device,
            "caller QKV is credited once per overlapping phase"
        );
        assert_eq!(
            b.incremental_device_peak_bytes(u64::MAX).unwrap(),
            incremental,
            "unproven weights/output credit cannot reduce the bound"
        );
    }

    #[test]
    fn constrained_materializing_fallback_prices_the_runtime_score_domain() {
        let r = req();
        let default = for_request(&r, Backend::Cuda).unwrap().unwrap();
        let small = for_video_request_with_patch_and_limits(
            Request::from(&r),
            Backend::Cuda,
            STOCK_PATCH,
            Limits {
                attention: 16 * (CUDA_DENSE_SCORE_ELEMENTS / 2),
                ..Limits::for_backend(Backend::Cuda)
            },
        )
        .unwrap()
        .unwrap();
        assert!(small.dense_fallback_bytes < default.dense_fallback_bytes);
        let refused = for_video_request_with_patch_and_limits(
            Request::from(&r),
            Backend::Cuda,
            STOCK_PATCH,
            Limits {
                attention: 1,
                ..Limits::for_backend(Backend::Cuda)
            },
        )
        .unwrap_err()
        .to_string();
        assert!(refused.contains("minimum dense attention row"));
        let mlx = for_request(&r, Backend::Mlx).unwrap().unwrap();
        assert_eq!(mlx.unified_peak_bytes(), mlx.total_bytes);
        assert_eq!(
            mlx.device_peak_bytes(),
            mlx.total_bytes,
            "CUDA pool separation cannot remove MLX's shared physical memory"
        );
    }

    #[test]
    fn unknown_and_overflowing_raw_allocation_facts_are_not_zero() {
        let malformed = LayoutSize {
            seq: usize::MAX,
            slots: usize::MAX,
            video: 1,
            reference: 0,
            ref_tokens: 0,
            target_tokens: 1,
        };
        assert!(chunk(
            malformed,
            1,
            128,
            2,
            Backend::Cuda,
            req().extensions.h3.as_ref().unwrap().veda.as_ref().unwrap(),
            Limits::default()
        )
        .is_err());
        let mut b = for_request(&req(), Backend::Cuda).unwrap().unwrap();
        b.lifetimes.sparse.shared_device = b.lifetimes.sparse.device + 1;
        assert!(b.incremental_device_peak_bytes(1).is_err());
    }
    #[test]
    fn cuda_cold_envelope_prices_every_control_budget_and_forced_fallback() {
        let base = for_request(&req(), Backend::Cuda)
            .unwrap()
            .unwrap()
            .total_bytes;
        for generated in [
            VedaBudget::SparsityPercent(0.),
            VedaBudget::KeyTiles(1),
            VedaBudget::KeyTiles(u32::MAX),
        ] {
            let mut r = req();
            let controls = r.extensions.h3.as_mut().unwrap().veda.as_mut().unwrap();
            controls.generated = generated;
            controls.reference = generated;
            controls.full_attention_layers = vec![0, 49];
            controls.full_attention_steps = vec![0];
            assert_eq!(
                for_request(&r, Backend::Cuda).unwrap().unwrap().total_bytes,
                base
            );
        }
    }

    #[test]
    fn cuda_batches_heads_within_its_copy_allowance() {
        let cuda = for_request(&req(), Backend::Cuda).unwrap().unwrap();
        let mlx = for_request(&req(), Backend::Mlx).unwrap().unwrap();
        for (shape, c) in &cuda.chunks {
            eprintln!(
                "cuda {shape:?}: {} heads, {} bytes",
                c.heads, c.copies_bytes
            );
            assert!(c.heads > 1, "{shape:?} CUDA batches several heads");
            assert!(c.copies_bytes <= Limits::for_backend(Backend::Cuda).copies);
            assert!(c.refusal.is_none());
        }
        for c in mlx.chunks.values() {
            let limits = Limits::for_backend(Backend::Mlx);
            assert!(c.copies_bytes <= limits.copies.max(c.minimum_copies_bytes));
        }
        // The batched launch's conversion/quant scratch is priced for every head of the batch.
        let r = req();
        let (plan, grid, layouts) = price_layouts(Request::from(&r)).unwrap();
        let single = bound(
            r.extensions.h3.as_ref().unwrap().veda.as_ref().unwrap(),
            Backend::Cuda,
            &plan,
            grid,
            &layouts,
            50,
            56,
            128,
            1,
            2,
            Limits::default(),
        )
        .unwrap();
        assert!(single.chunks.values().all(|c| c.heads == 1));
        let heads = cuda.chunks.values().map(|c| c.heads as u64).max().unwrap();
        assert!(cuda.kernel_scratch_bytes > 10 * single.kernel_scratch_bytes);
        assert!(cuda.kernel_scratch_bytes <= heads * single.kernel_scratch_bytes);
        // Charged once: the kernel scratch sizes the batch but is not also inside the copies
        // (scorer) bytes, which are the per-head gather/scorer copy cost times the batch.
        let mut scratch = 0;
        for (shape, c) in &cuda.chunks {
            assert_eq!(
                c.minimum_copies_bytes,
                copy_cost(layouts[shape], 128, 2).unwrap()
            );
            assert_eq!(c.copies_bytes, c.heads as u64 * c.minimum_copies_bytes);
            let kernel = cuda_kernel_scratch(layouts[shape], 128).unwrap();
            assert!(
                c.copies_bytes + c.heads as u64 * kernel
                    <= Limits::for_backend(Backend::Cuda).copies
            );
            scratch = scratch.max(c.heads as u64 * kernel + 64);
        }
        assert_eq!(cuda.kernel_scratch_bytes, scratch);
    }
    /// sc-26214: the MLX route batches most of a layer's same-shape heads per scorer readback, keeps
    /// every layer's BF16 Q/K projections device-resident, prices its attention per layer for all
    /// heads, and its attention bytes grow with the selected keys only by their key-tile lists.
    #[test]
    fn mlx_batches_heads_with_resident_projections_and_in_place_keys() {
        let mlx = for_request(&req(), Backend::Mlx).unwrap().unwrap();
        for c in mlx.chunks.values() {
            assert!(c.heads >= 16, "MLX batches {} heads", c.heads);
            assert!(c.refusal.is_none());
            assert_eq!(c.copies_bytes, c.heads as u64 * c.minimum_copies_bytes);
            assert_eq!(
                c.attention_bytes,
                c.heads as u64 * c.minimum_attention_bytes
            );
        }
        assert_eq!(
            mlx.predictor_device_bytes,
            mlx.predictor_host_bytes + 48 * 56 * 128 * 128
        );
        assert_eq!(mlx.predictor_host_bytes, 12 * 50 * 56 * 128 * 128);
        let mut dense = req();
        dense.extensions.h3.as_mut().unwrap().veda = Some(VedaRequest {
            enabled: true,
            generated: VedaBudget::SparsityPercent(0.),
            reference: VedaBudget::SparsityPercent(0.),
            ..Default::default()
        });
        let db = for_request(&dense, Backend::Mlx).unwrap().unwrap();
        for (shape, c) in &db.chunks {
            let sparse = &mlx.chunks[shape];
            assert!(c.selected_keys > sparse.selected_keys);
            // Only the key-tile lists grow with the selected keys; K/V are read in place.
            assert_eq!(
                c.minimum_attention_bytes - sparse.minimum_attention_bytes,
                4 * sparse_layout_video(&db, shape)
                    * (c.selected_keys - sparse.selected_keys) as u64
            );
            assert!(c.minimum_copies_bytes > sparse.minimum_copies_bytes);
        }
        // Attention is charged per layer for every head, once per shape.
        assert_eq!(
            mlx.gather_bytes,
            mlx.chunks
                .values()
                .map(|c| 56 * c.minimum_attention_bytes)
                .sum::<u64>()
        );
    }
    fn sparse_layout_video(b: &WorkspaceBound, shape: &TileShape) -> u64 {
        b.chunks[shape].query_tiles as u64
    }
    #[test]
    fn tiny_limits_price_minimum_batch_and_refuse_before_gather() {
        let l = LayoutSize {
            seq: 15000,
            slots: 16384,
            video: 110,
            reference: 60,
            ref_tokens: 7200,
            target_tokens: 5200,
        };
        let r = VedaRequest {
            enabled: true,
            reference: VedaBudget::SparsityPercent(0.),
            ..Default::default()
        };
        for backend in [Backend::Mlx, Backend::Cuda] {
            let tiny = chunk(
                l,
                56,
                128,
                2,
                backend,
                &r,
                Limits {
                    copies: 1,
                    attention: 1,
                },
            )
            .unwrap();
            assert_eq!(tiny.heads, 1);
            assert!(tiny.minimum_copies_bytes > 1);
            assert!(tiny.refusal.is_some());
            let normal = chunk(l, 56, 128, 2, backend, &r, Limits::default()).unwrap();
            assert!(normal.heads >= tiny.heads);
            assert!(normal.copies_bytes >= tiny.minimum_copies_bytes);
            if backend == Backend::Mlx {
                assert!(tiny.minimum_attention_bytes > 1);
            }
        }
    }
    #[test]
    fn long_nearest_reference_and_dense_fallback_are_priced() {
        let base = for_request(&req(), Backend::Cuda).unwrap().unwrap();
        let mut long = req();
        long.frames = Some(345);
        let b = for_request(&long, Backend::Cuda).unwrap().unwrap();
        assert!(b.total_bytes > base.total_bytes);
        assert!(b.position_rows_bytes > base.position_rows_bytes);
        long.frames = Some(141);
        let nearest = for_request(&long, Backend::Mlx).unwrap().unwrap();
        assert_ne!(nearest.execution_grid, nearest.plan_grid);
        let mut refs = req();
        refs.conditioning.push(Conditioning::Reference {
            image: gen_core::Image {
                width: 320,
                height: 576,
                pixels: vec![],
            },
            strength: None,
        });
        let rb = for_request(&refs, Backend::Cuda).unwrap().unwrap();
        assert!(rb.total_bytes > base.total_bytes);
        assert!(rb.dense_fallback_bytes >= base.dense_fallback_bytes);
        assert!(rb.position_rows_bytes > base.position_rows_bytes);
        let mut dense = req();
        dense
            .extensions
            .h3
            .as_mut()
            .unwrap()
            .veda
            .as_mut()
            .unwrap()
            .generated = VedaBudget::SparsityPercent(0.);
        let db = for_request(&dense, Backend::Mlx).unwrap().unwrap();
        let sparse = for_request(&req(), Backend::Mlx).unwrap().unwrap();
        for (shape, chunk) in &db.chunks {
            assert!(chunk.selected_keys >= sparse.chunks[shape].selected_keys);
        }
        assert!(db.dense_fallback_bytes > 0);
    }
}
