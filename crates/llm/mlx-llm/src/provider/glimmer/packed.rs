//! Admission of native packed Glimmer packages and paired BF16 loads. A
//! single verified plan stays with resident, streamed and vision views.
use super::*;
use core_llm::glimmer::source::{Component, Header, Mode, Plan};
use mlx_layers::gen_core::weightsmeta::safetensors_path_tensor_headers;
use std::sync::Arc;

pub(crate) struct Admission {
    pub plan: Arc<Plan>,
    pub estimate: LoadMemoryEstimate,
    /// Kept separate because load may decline the optional draft for capacity.
    pub draft_bytes: u64,
    pub layer_bytes: u64,
    pub vision_bytes: u64,
    pub vision_shards: Vec<PathBuf>,
    pub adapter: Option<GlimmerLoraPlan>,
}

pub(crate) fn selection(
    spec: &LoadSpec,
    raw: &serde_json::Value,
    requested: Option<Mode>,
) -> CoreResult<(g::source::Package, Mode)> {
    if spec.quantize.is_some() || spec.projector_source.is_some() {
        return Err(CoreError::Unsupported(
            "Glimmer requires its native package without conversion or separate projector".into(),
        ));
    }
    crate::config::glimmer_selection(raw, requested, Some(spec))
}

/// Select arithmetic before reading any shards. The same constructor
/// handles a proof's explicit mode and the package's default.
pub(crate) fn admit(spec: &LoadSpec, requested: Option<Mode>) -> CoreResult<Option<Admission>> {
    let Some(raw) = read_json(spec.source_path(), "config.json").filter(g::Config::recognizes)
    else {
        if requested.is_some() {
            return Err(CoreError::Unsupported("expected a Glimmer package".into()));
        }
        return Ok(None);
    };
    let (package, mode) = selection(spec, &raw, requested)?;
    if mode == Mode::Bf16
        && spec.adapter.is_none()
        && spec.draft_source.is_none()
        && spec.block_draft_source.is_none()
    {
        return Ok(None);
    }
    let _guard = core_llm::install_load_cancel(spec.cancel.clone());
    core_llm::check_load_canceled()?;
    let draft_bytes = super::draft::probe(spec, package.variant())?;
    let mut adapter = spec
        .adapter
        .as_ref()
        .map(|_| GlimmerLoraPlan::validate_pair(spec, package.variant()))
        .transpose()?;
    let bare;
    let base = match &adapter {
        Some(a) => a.base(),
        None => {
            bare = verify_base(spec, package.variant())?;
            &bare
        }
    };
    validate_sidecars(spec)?;
    let mut inventory = Vec::new();
    for shard in base.shards() {
        core_llm::check_load_canceled()?;
        let tensors =
            safetensors_path_tensor_headers(shard).map_err(|e| CoreError::Load(e.to_string()))?;
        inventory.extend(tensors.into_iter().map(|t| (shard, t)));
    }
    let entries = inventory
        .iter()
        .map(|(shard, t)| Header {
            shard,
            name: &t.name,
            dtype: t.dtype.as_str(),
            shape: &t.shape,
            bytes: t.data_bytes,
        })
        .collect::<Vec<_>>();
    let plan = Plan::new(
        base,
        &raw,
        core_llm::DecodeBackend::Mlx,
        Some(mode),
        &entries,
        |_| {
            Err(CoreError::Unsupported(
                "MLX does not support ModelOpt scales".into(),
            ))
        },
    )?;
    let mut vision_shards = std::collections::BTreeSet::new();
    let mut counts = [0usize; 3];
    for h in &entries {
        match h.component()? {
            Component::Fixed => counts[0] += 1,
            Component::Vision => {
                counts[1] += 1;
                vision_shards.insert(h.shard.to_owned());
            }
            Component::Layer(0) => counts[2] += 1,
            Component::Layer(_) => (),
        }
    }
    let tokenizer = std::fs::metadata(spec.source_path().join("tokenizer.json"))?.len();
    let (mut required, layer_bytes, vision_bytes) =
        crate::load_memory::packed_glimmer_bytes(spec, plan.layout(), counts, tokenizer)?;
    if mode == Mode::Bf16 {
        // Keep the ordinary dense peak bound as well as the sealed physical
        // layout. Price the validated factor bank separately exactly once.
        let mut dense = spec.clone();
        dense.adapter = None;
        required = required.max(crate::load_memory::required_bytes(&dense)?);
    }
    if let Some(a) = &adapter {
        required = required
            .checked_add(a.memory.load_peak_bytes()?)
            .ok_or_else(|| CoreError::Load("Glimmer adapter load overflow".into()))?;
    }
    base.ensure_unchanged()?;
    core_llm::check_load_canceled()?;
    let plan = Arc::new(plan);
    if let Some(a) = adapter.as_mut().filter(|_| mode != Mode::Bf16) {
        a.packed = Some(plan.clone());
    }
    Ok(Some(Admission {
        plan,
        draft_bytes,
        estimate: LoadMemoryEstimate {
            required_bytes: required,
            without_mtp_head_bytes: None,
            working_room_bytes: 0,
        },
        layer_bytes,
        vision_bytes,
        vision_shards: vision_shards.into_iter().collect(),
        adapter,
    }))
}

/// One decoder layer in four attends to every key, the others to a window.
const GLOBAL_EVERY: u64 = 4;

/// What the MLX Q8 products and attentions of a decode step of `rows` rows hold.
///
/// A step only submits them. MLX waits once more than ten unfinished command buffers have reached
/// its size limit, and the buffer that ends a submission does not count. The size is the number of
/// elements that the kernels bind (`needs_commit`): more than 50 Mi, or 40 Mi on a base chip. The
/// fixed-order kernel binds the arrays of MLX's own product: 39.6 Mi for the largest packed matrix
/// of a layer, which ends its own submission, and 126.8 Mi for `down`. Only `down` is sure to reach
/// the limit in every layer, so the layers of a whole window can be alive. Keep the BF16 inputs and
/// outputs of their packed projections, twice for the layouts, and their attentions. The kernel has
/// no other scratch.
pub(in crate::provider) fn step_workspace(rows: u64, keys: u64) -> Option<u64> {
    let layers = MLX_EVAL_BUFFER_WINDOW;
    let [h, n] = [g::HIDDEN_SIZE, g::INTERMEDIATE_SIZE].map(|n| n as u64);
    let [heads, kv_heads, dim] = [g::NUM_HEADS, g::KV_HEADS, g::HEAD_DIM].map(|n| n as u64);
    let outputs = checked_sum([2 * n, 2 * heads * dim, 2 * kv_heads * dim])?;
    let products = checked_product([rows, checked_sum([6 * h, outputs])?, 2, 2, layers])?;
    let attention =
        |keys| mlx_layers::attention::grouped_fp32_workspace(rows, keys, heads, kv_heads, dim);
    let window = keys.min((g::SLIDING_WINDOW as u64).checked_add(rows)?);
    let global = layers.div_ceil(GLOBAL_EVERY);
    checked_sum([
        products,
        checked_product([global, attention(keys)?])?,
        checked_product([layers - global, attention(window)?])?,
    ])
}

/// The K/V of every local layer at `keys` keys. A step writes them into new buffers.
pub(in crate::provider) fn window_bytes(keys: u64) -> Option<u64> {
    let layers = g::NUM_LAYERS as u64;
    let locals = layers - layers.div_ceil(GLOBAL_EVERY);
    checked_product([locals, 2, 2, g::KV_HEADS as u64, g::HEAD_DIM as u64, keys])
}

/// `[widened, outgrown, window, rest]`: the widened K/V of [`step_workspace`], the global K/V that a
/// cache frees when it grows to `keys`, the local K/V and the rest of the workspace.
pub(in crate::provider) fn step_parts(rows: u64, keys: u64) -> Option<[u64; 4]> {
    let [kv_heads, dim] = [g::KV_HEADS, g::HEAD_DIM].map(|n| n as u64);
    let layers = MLX_EVAL_BUFFER_WINDOW;
    let global = layers.div_ceil(GLOBAL_EVERY);
    let window = keys.min((g::SLIDING_WINDOW as u64).checked_add(rows)?);
    let widened = |keys| mlx_layers::attention::grouped_fp32_key_bytes(keys, kv_heads, dim);
    let widened = checked_sum([
        checked_product([global, widened(keys)?])?,
        checked_product([layers - global, widened(window)?])?,
    ])?;
    let rest = step_workspace(rows, keys)?.checked_sub(widened)?;
    let globals = (g::NUM_LAYERS as u64).div_ceil(GLOBAL_EVERY);
    let outgrown = checked_product([globals, 2, 2, kv_heads, dim, keys])?;
    let window = window_bytes(keys.min(g::SLIDING_WINDOW as u64))?;
    Some([widened, outgrown, window, rest])
}

/// The scratch of one packed product with `n` outputs for a piece of `rows` rows of an MLX Q8 prefill.
/// The existing decoder estimate owns the BF16 activations and KV.
pub(super) fn q8_product_bytes(rows: u64, n: u64) -> Option<u64> {
    let h = g::HIDDEN_SIZE as u64;
    let table = checked_product([h / g::q8::MLX_GROUP_SIZE as u64, n, 2, 4])?;
    let limit = mlx_layers::glimmer_q8::VECTOR_ROWS as u64;
    let activations = checked_product([rows.min(limit), checked_sum([h, n])?, 4])?;
    // Allow for flattening non-contiguous BF16 inputs and reassembling
    // the narrowed outputs if a batch spans several vector windows.
    let reshape = checked_product([rows, if rows > limit { h + n } else { h }, 2])?;
    checked_sum([table, activations, reshape])
}

/// Price the peak bounded weight tile, activation conversion and online
/// attention intermediates in addition to the ordinary BF16 decoder. On MLX Q8
/// this is a prefill piece's; [`step_workspace`] prices a step.
pub(in crate::provider) fn workspace(mode: Mode, active: usize, keys: u64) -> Option<u64> {
    if mode == Mode::MlxQ8 {
        // The MLP expansion has the largest output and group table.
        // A piece also leaves one product unfinished while it builds the next.
        // `glimmer_q8_unfinished_products_fit_the_price` counts that one.
        let rows = active as u64;
        let [heads, kv_heads, dim] = [g::NUM_HEADS, g::KV_HEADS, g::HEAD_DIM].map(|n| n as u64);
        return checked_sum([
            q8_product_bytes(rows, g::INTERMEDIATE_SIZE as u64)?,
            mlx_layers::attention::grouped_fp32_workspace(rows, keys, heads, kv_heads, dim)?,
        ]);
    }
    // A prefill waits for the weight tiles of a matrix before the next one, so the tiles of one layer are
    // alive at a time. Attention reads packed K/V in place, in launches whose sums have two megabytes a
    // row. Those of a piece fit beside the weight tiles, which MLX may keep in its cache
    // (`glimmer_int4_prompt_attention_fits_the_price`). A padded batch unpacks K/V tiles, up to seven of
    // them unfinished, inside the attention bytes below. A step holds a few layers' rows and their
    // attention sums. Waiting frees a tile's buffers but leaves them in MLX's cache until the periodic
    // release. Tiles that repeat their size reuse them, and those of the last keys grow with the reply.
    // `drafted_steps_stay_inside_the_price` counts both.
    let Mode::Int4 { activation, kv } = mode else {
        return Some(0);
    };
    let rows = active as u64;
    // Packed::tiles limits a single FP32 plane to 16 MiB. Four are alive at a time, with their
    // products and the tiles of other sizes that MLX keeps.
    let weights = crate::models::llama::INT4_SCRATCH;
    let dynamic = if activation == g::int4::Execution::W4A8 {
        checked_product([rows, g::INTERMEDIATE_SIZE as u64, 4, 8])?
    } else {
        0
    };
    let attention = if kv == g::source::Kv::Int4 {
        let tile = g::int4::KV_TILE as u64;
        // Each row of a block decodes its own part of the last key tile.
        let block = u64::from(core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH) + 1;
        let row_tiles = [
            rows.min(block),
            tile,
            g::KV_HEADS as u64,
            g::HEAD_DIM as u64,
        ];
        // FP32 logits, masking, exponentials, sums, decoded K/V and
        // numerator accumulation. Packed codes are stored by the cache.
        checked_sum([
            checked_product([rows.min(tile), tile, g::NUM_HEADS as u64, 4, 6])?,
            checked_product([rows, g::KV_HEADS as u64, g::HEAD_DIM as u64, 2, 4, 12])?,
            checked_product([tile, g::NUM_HEADS as u64, g::HEAD_DIM as u64, 4, 4])?,
            checked_product(row_tiles.into_iter().chain([2, 4, 4]))?,
        ])?
    } else {
        0
    };
    checked_sum([weights, dynamic, attention])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::glimmer_package;
    use g::{
        int4::Execution::{W4A16, W4A8},
        source::Kv,
    };
    use serde_json::{json, Value};

    #[test]
    fn glimmer_native_package_routing_and_qualification() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../testdata/glimmer/geometry.json"))
                .unwrap();
        let raw = |tier: &str| fixture["publisher"][tier]["config"].clone();
        let mut q8 = raw("bf16");
        assert!(can_load_value(&q8));
        assert!(glimmer_package(&q8, Some(Mode::MlxQ8)).is_err());
        q8["quantization"] = json!({"bits":8,"group_size":32});
        let int4 = raw("int4");
        let permitted = |mode, draft, adapter| {
            g::qualification::require(core_llm::DecodeBackend::Mlx, mode, draft, adapter).is_ok()
        };
        let mut spec = LoadSpec::dense("glimmer");
        for (source, mode) in [
            (&q8, Mode::MlxQ8),
            (
                &int4,
                Mode::Int4 {
                    activation: W4A8,
                    kv: Kv::Int4,
                },
            ),
        ] {
            let enabled = permitted(mode, false, false);
            assert_eq!(can_load_value(source), enabled);
            assert_eq!(glimmer_route(&spec, source), enabled);
            assert_eq!(ModelConfig::from_json(source).is_ok(), enabled);
            assert_eq!(
                glimmer_package(source, None).ok().map(|(_, m)| m),
                enabled.then_some(mode)
            );
            assert!(crate::config::glimmer_bf16(source).is_err());
            for wrong in [
                Mode::Bf16,
                Mode::CandleQ8W8A16,
                Mode::Int4 {
                    activation: W4A8,
                    kv: Kv::Nvfp4,
                },
            ] {
                assert!(glimmer_package(source, Some(wrong)).is_err());
            }
            let origin = if mode == Mode::MlxQ8 { "bf16" } else { "int4" };
            let adapter = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../testdata/glimmer/peft")
                .join(origin);
            let adapted = spec.clone().with_adapter(adapter.display().to_string());
            let paired = permitted(mode, false, true);
            assert_eq!(glimmer_route(&adapted, source), paired);
            let streamed = adapted.with_layer_residency(core_llm::LayerResidency::Sequential);
            assert_eq!(glimmer_route(&streamed, source), paired);
            assert!(!glimmer_route(&spec.clone().with_adapter("absent"), source));
            spec.quantize = Some(core_llm::Quantize::Q4);
            assert!(!glimmer_route(&spec, source));
            spec.quantize = None;
        }
        if permitted(Mode::MlxQ8, false, false) {
            let quant = ModelConfig::from_json(&q8).unwrap().quantization.unwrap();
            assert_eq!((quant.bits, quant.group_size), (8, 32));
        }
        if permitted(
            Mode::Int4 {
                activation: W4A8,
                kv: Kv::Int4,
            },
            false,
            false,
        ) {
            assert!(ModelConfig::from_json(&int4)
                .unwrap()
                .quantization
                .is_none());
        }
        for activation in [W4A8, W4A16] {
            for kv in [Kv::Bf16, Kv::Int4] {
                let mode = Mode::Int4 { activation, kv };
                assert_eq!(
                    glimmer_package(&int4, Some(mode)).is_ok(),
                    permitted(mode, false, false)
                );
                assert!(glimmer_package(&q8, Some(mode)).is_err());
            }
        }
        assert!(glimmer_package(&int4, Some(Mode::MlxQ8)).is_err());
        assert!(!can_load_value(&raw("nvfp4")));
        for invalid in [
            json!({"bits":8,"storage":"ggml"}),
            json!({"bits":8,"group_size":64}),
            json!({"bits":4,"group_size":64}),
        ] {
            q8["quantization"] = invalid;
            assert!(!can_load_value(&q8));
            assert!(ModelConfig::from_json(&q8).is_err());
        }
    }

    #[test]
    fn glimmer_native_workspace_accounts_for_mode_without_dense_expansion() {
        let cost = |activation, kv| workspace(Mode::Int4 { activation, kv }, 256, 2048).unwrap();
        let base = cost(W4A16, Kv::Bf16);
        assert_eq!(workspace(Mode::Bf16, 256, 2048), Some(0));
        let q8 = |rows| workspace(Mode::MlxQ8, rows, 2048);
        assert_eq!(q8(1), Some(43_373_568));
        assert_eq!(q8(256), Some(131_006_464));
        assert_eq!(q8(512), Some(161_677_312));
        assert!(workspace(Mode::MlxQ8, usize::MAX, 1).is_none());
        assert!(workspace(Mode::MlxQ8, 1, u64::MAX).is_none());
        // Eleven consecutive layers never hold more than three global ones.
        let raw = include_str!("../../../../../contracts/core-llm/src/glimmer/config.json");
        let cfg = g::Config::parse(&serde_json::from_str(raw).unwrap()).unwrap();
        let global = |i: usize| cfg.attention(i).unwrap() == g::Attention::Global;
        let window = MLX_EVAL_BUFFER_WINDOW as usize;
        let most = (0..=g::NUM_LAYERS - window)
            .map(|first| (first..first + window).filter(|&i| global(i)).count())
            .max();
        assert_eq!(
            most,
            Some(MLX_EVAL_BUFFER_WINDOW.div_ceil(GLOBAL_EVERY) as usize)
        );
        assert_eq!(step_workspace(1, 2048), Some(114_194_432));
        assert_eq!(step_workspace(1, 19_210), Some(364_661_248));
        assert_eq!(step_workspace(16, 19_210), Some(731_471_872));
        assert!(step_workspace(1, u64::MAX).is_none());
        assert!(step_workspace(u64::MAX, 1).is_none());
        assert_eq!(
            cost(W4A8, Kv::Bf16) - base,
            256 * g::INTERMEDIATE_SIZE as u64 * 4 * 8
        );
        assert!(cost(W4A8, Kv::Int4) > cost(W4A8, Kv::Bf16));
        let serving = Mode::Int4 {
            activation: W4A8,
            kv: Kv::Int4,
        };
        let block = core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH as usize + 1;
        // K and V of two heads, decoded through four FP32 copies.
        let tile = [2, g::KV_HEADS, g::int4::KV_TILE, g::HEAD_DIM, 4, 4];
        let tile = tile.into_iter().product::<usize>() as u64;
        let bytes = |rows| workspace(serving, rows, 2048).unwrap();
        for rows in 1..block {
            assert!(bytes(rows + 1) - bytes(rows) > tile);
        }
        assert!(bytes(block + 1) - bytes(block) < tile);
        // The price of a step holds what each row's attention keeps between its two launches.
        let dense = Mode::Int4 {
            activation: W4A8,
            kv: Kv::Bf16,
        };
        for rows in 1..=block {
            let held = rows * mlx_layers::glimmer_attention::ROW_BYTES;
            assert!(bytes(rows) - workspace(dense, rows, 2048).unwrap() >= held as u64);
        }
        assert_eq!(
            cost(W4A8, Kv::Int4) - cost(W4A16, Kv::Int4),
            cost(W4A8, Kv::Bf16) - base
        );
        assert!(workspace(
            Mode::Int4 {
                activation: W4A8,
                kv: Kv::Int4
            },
            usize::MAX,
            2048
        )
        .is_none());
    }
}
