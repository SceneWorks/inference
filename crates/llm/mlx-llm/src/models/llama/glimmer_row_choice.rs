//! Test-only: follow the row choice of a verified block and of a group's step
//! through one layer, every product replaced by unevaluated zeros while
//! [`record`] runs. The model proof also computes one layer at full size.
use super::*;
use std::cell::RefCell;

#[cfg(feature = "model-inference-proof")]
mod step_probe;

thread_local! {
    /// `(by_row, inside a prefill piece)` of each product and attention.
    static SEEN: RefCell<Option<Vec<(bool, bool)>>> = const { RefCell::new(None) };
}

pub(super) fn note(by_row: bool) -> bool {
    SEEN.with_borrow_mut(|seen| {
        seen.as_mut()
            .map(|s| s.push((by_row, PrefillPiece::active())))
            .is_some()
    })
}

pub(super) fn zeros(p: &Projection, x: &Array) -> Result<Array> {
    let Projection::Dense { weight, .. } = p else {
        panic!("expected a dense stand-in")
    };
    let mut shape = x.shape().to_vec();
    *shape.last_mut().unwrap() = weight.shape()[0];
    Ok(Array::zeros::<half::bf16>(&shape)?)
}

pub(super) fn record<T>(f: impl FnOnce() -> T) -> (T, Vec<bool>) {
    let (out, seen) = record_pieces(f);
    (out, seen.into_iter().map(|(by_row, _)| by_row).collect())
}

pub(crate) fn record_pieces<T>(f: impl FnOnce() -> T) -> (T, Vec<(bool, bool)>) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            SEEN.take();
        }
    }
    let _clear = Clear;
    SEEN.set(Some(Vec::new()));
    let out = f();
    (out, SEEN.take().unwrap())
}

/// A layer over `[q, k, v, attention gate, o, MLP gate, up, down]`.
pub(super) fn layer(
    mode: Option<glimmer::source::Mode>,
    [q, k, v, attention_gate, o, gate, up, down]: [Projection; 8],
    [heads, num_kv_heads, head_dim, hidden]: [i32; 4],
    sliding_window: Option<i32>,
) -> Result<LlamaLayer> {
    let unit = Array::ones::<f32>(&[hidden])?;
    Ok(LlamaLayer {
        input_ln: unit.clone(),
        post_ln: unit.clone(),
        pre_ff_ln: Some(unit.clone()),
        post_ff_ln: Some(unit),
        attn: Attention::Gqa(LlamaAttention {
            qkv: QkvWeights::Separate {
                q,
                kv: Some(KvProjection::separate(k, v)),
            },
            glimmer_gate: Some(Box::new(attention_gate)),
            glimmer_mode: mode,
            glimmer_training: false,
            o,
            q_norm: None,
            k_norm: None,
            v_norm: false,
            num_heads: heads,
            num_kv_heads,
            head_dim,
            scale: 1. / (head_dim as f32).sqrt(),
            eps: 1e-5,
            softcap: None,
            rope_interleaved: false,
            sliding_window,
            bidirectional_sliding: false,
            kind: LayerAttentionType::Full,
            stores_kv: false,
            upcast: false,
        }),
        ffn: Ffn::Dense(LlamaMlp {
            glimmer_mode: mode,
            gate_up: GateUp::Separate { gate, up },
            down,
            activation: DenseActivation::SiluFp32,
            upcast: false,
        }),
        eps: 1e-5,
        post_eps: 1e-5,
        layer_scalar: None,
        rope_slot: RopeSlot::Primary,
    })
}

/// A layer whose operands are unevaluated zeros: two heads of width 4, one K/V
/// head, hidden width 8 and MLP width 16.
pub(super) fn lazy_layer(mode: glimmer::source::Mode) -> Result<LlamaLayer> {
    lazy_layer_of(mode, [2, 1, 4])
}

/// [`lazy_layer`] with these heads, K/V heads and head width.
pub(super) fn lazy_layer_of(
    mode: glimmer::source::Mode,
    [heads, kv_heads, dim]: [i32; 3],
) -> Result<LlamaLayer> {
    let [q, kv] = [heads * dim, kv_heads * dim];
    let op = |out: i32, input: i32| -> Result<Projection> {
        Ok(Projection::Dense {
            weight: Array::zeros::<half::bf16>(&[out, input])?,
            bias: None,
        })
    };
    let projections = [
        op(q, 8)?,
        op(kv, 8)?,
        op(kv, 8)?,
        op(q, 8)?,
        op(8, q)?,
        op(16, 8)?,
        op(16, 8)?,
        op(8, 16)?,
    ];
    layer(Some(mode), projections, [heads, kv_heads, dim, 8], None)
}

/// The attention of a layer of `mode` over BF16 K/V: in a piece of a prompt, for the rows of a block or a
/// group, or for one pass outside both.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn attend(
    mode: glimmer::source::Mode,
    [q, k, v]: [&Array; 3],
    window: Option<i32>,
    scale: f32,
    [piece, by_row]: [bool; 2],
) -> Result<Array> {
    let dims = [glimmer::NUM_HEADS, glimmer::KV_HEADS, glimmer::HEAD_DIM];
    let mut layer = lazy_layer_of(mode, dims.map(|n| n as i32))?;
    let Attention::Gqa(attention) = &mut layer.attn else {
        unreachable!()
    };
    (attention.sliding_window, attention.scale) = (window, scale);
    let (rows, keys) = (q.shape()[2], k.shape()[2]);
    let mut buf = None;
    let causal = (AttnMask::Causal, MaskNarrowing::Causal);
    let mask = attention.windowed(causal.0, causal.1, rows, keys, q.dtype(), &mut buf)?;
    let _piece = piece.then(PrefillPiece::begin);
    attention.attend(q, k, v, mask, by_row)
}

/// `model` as the `mode` build, with a [`lazy_layer`] as its only layer.
pub(crate) fn lazy_model(mut model: CausalLm, mode: glimmer::source::Mode) -> Result<CausalLm> {
    model.stack = Stack::Resident(vec![lazy_layer(mode)?]);
    model.glimmer_mode = Some(mode);
    Ok(model)
}

/// Four layers of the `mode` build with the model's attention, two of them global, over seeded weights of a
/// small width, and an empty cache for them.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn seeded_model(
    mode: glimmer::source::Mode,
    noise: &mut dyn FnMut(&[i32]) -> Result<Array>,
) -> Result<(CausalLm, impl Fn() -> ContiguousKvCache)> {
    const HIDDEN: i32 = 64;
    let [heads, kv_heads, dim] =
        [glimmer::NUM_HEADS, glimmer::KV_HEADS, glimmer::HEAD_DIM].map(|n| n as i32);
    let (q, kv, inter) = (heads * dim, kv_heads * dim, 2 * HIDDEN);
    let local = Some(glimmer::SLIDING_WINDOW as i32);
    let windows = vec![local, None, local, None];
    let layers = windows
        .iter()
        .map(|&window| {
            let shapes = [
                [q, HIDDEN],
                [kv, HIDDEN],
                [kv, HIDDEN],
                [q, HIDDEN],
                [HIDDEN, q],
                [inter, HIDDEN],
                [inter, HIDDEN],
                [HIDDEN, inter],
            ];
            let projections = shapes
                .iter()
                .map(|shape| -> Result<Projection> {
                    Ok(Projection::Dense {
                        weight: noise(shape)?,
                        bias: None,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let projections = projections.try_into().expect("eight projections");
            layer(
                Some(mode),
                projections,
                [heads, kv_heads, dim, HIDDEN],
                window,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut model = crate::provider::tests::synthetic_causal_model(HIDDEN, 1, heads, kv_heads, dim);
    model.stack = Stack::Resident(layers);
    model.glimmer_mode = Some(mode);
    let packed = mode.kv(glimmer::Attention::Global) == glimmer::source::Kv::Int4;
    let cache = move || match packed {
        true => ContiguousKvCache::glimmer_int4_windows(windows.clone()),
        false => ContiguousKvCache::with_windows(windows.clone()),
    };
    Ok((model, cache))
}

/// The MLX Q8 build at full size, without a model file. Its layers share the arrays of one local and one
/// global layer, and its vocabulary is small.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn q8_model(
    mut cfg: ModelConfig,
    words: impl Fn(i32, i32) -> Array,
) -> Result<CausalLm> {
    const BF16: Dtype = Dtype::Bfloat16;
    let [heads, kv_heads, dim, hidden] = [
        glimmer::NUM_HEADS as i32,
        glimmer::KV_HEADS as i32,
        glimmer::HEAD_DIM as i32,
        glimmer::HIDDEN_SIZE as i32,
    ];
    let (inter, all) = (glimmer::INTERMEDIATE_SIZE as i32, heads * dim);
    let small = |shape: &[i32]| Array::full::<f32>(shape, Array::from_f32(1e-3))?.as_dtype(BF16);
    // Every product but the two that lead back to the hidden size is packed.
    let shapes = [
        (all, hidden),
        (kv_heads * dim, hidden),
        (kv_heads * dim, hidden),
        (all, hidden),
        (hidden, all),
        (inter, hidden),
        (inter, hidden),
        (hidden, inter),
    ];
    let mut weights = Vec::new();
    for _ in 0..2 {
        let layer = shapes
            .iter()
            .map(|&(n, k)| -> Result<Vec<Array>> {
                Ok(if n == hidden {
                    vec![small(&[n, k])?]
                } else {
                    let table = [n, k / 32];
                    vec![words(n, k), small(&table)?, small(&table)?]
                })
            })
            .collect::<Result<Vec<_>>>()?;
        mlx_rs::transforms::eval(layer.iter().flatten())?;
        weights.push(layer);
    }
    let layers = (0..cfg.num_layers)
        .map(|i| {
            let window = cfg.layer_sliding_window(i);
            let projections = weights[usize::from(window.is_none())]
                .iter()
                .map(|arrays| -> Result<Projection> {
                    Ok(match arrays.as_slice() {
                        [w, s, b] => {
                            let [w, s, b] = [w, s, b].map(Array::clone);
                            Projection::Quantized(mlx_layers::QuantizedLinear::from_stored(
                                w, s, b, 32, 8, None, BF16,
                            )?)
                        }
                        w => Projection::Dense {
                            weight: w[0].clone(),
                            bias: None,
                        },
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let projections = projections.try_into().expect("eight projections");
            let mode = Some(glimmer::source::Mode::MlxQ8);
            layer(mode, projections, [heads, kv_heads, dim, hidden], window)
        })
        .collect::<Result<Vec<_>>>()?;
    // Its own decoder layer is dropped, but the embedding, the norm and the head stay.
    let mut model = crate::provider::tests::synthetic_causal_model(hidden, 1, heads, kv_heads, dim);
    cfg.vocab_size = model.cfg.vocab_size;
    model.cfg = cfg;
    model.rope = Rope::glimmer(dim, glimmer::ROPE_THETA as f32)?;
    model.stack = Stack::Resident(layers);
    model.glimmer_mode = Some(glimmer::source::Mode::MlxQ8);
    Ok(model)
}

/// `model` as the `mode` build. Its streamed layers take the mode when they load.
pub(crate) fn with_mode(mut model: CausalLm, mode: glimmer::source::Mode) -> CausalLm {
    model.glimmer_mode = Some(mode);
    if let Stack::Sequential(stack) = &mut model.stack {
        stack.layer_plan_mut().glimmer_mode = Some(mode);
    }
    model
}

/// The mode of each layer's attention and MLP. Layers that are loaded later take their plan's.
pub(crate) fn layer_modes(model: &CausalLm) -> Vec<[Option<glimmer::source::Mode>; 2]> {
    match &model.stack {
        Stack::Resident(layers) => layers
            .iter()
            .map(|l| match (&l.attn, &l.ffn) {
                (Attention::Gqa(a), Ffn::Dense(mlp)) => [a.product_mode(), mlp.glimmer_mode],
                _ => panic!("expected Glimmer layers"),
            })
            .collect(),
        Stack::Sequential(stack) => vec![[stack.layer_plan().glimmer_mode; 2]],
    }
}

/// Every product is a recorder and nothing is evaluated: this follows the
/// row choice from the layer entry to its eight projections and attention.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn verify() -> Result<()> {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let (hidden, layer) = (8, lazy_layer(glimmer::source::Mode::MlxQ8)?);
        let x = Array::zeros::<half::bf16>(&[1, 2, hidden])?;
        // A global layer applies no RoPE, so the tables stay unread.
        let unread = Array::ones::<f32>(&[hidden])?;
        let ropes = RopeTables::uniform(unread.clone(), unread);
        for (narrowing, by_row) in [
            (MaskNarrowing::Causal, false),
            (MaskNarrowing::CausalByRow, true),
        ] {
            let (out, seen) = record(|| {
                layer.forward(
                    &x,
                    &ropes,
                    AttnMask::Causal,
                    narrowing,
                    None,
                    0,
                    &mut SharedKv::default(),
                )
            });
            assert_eq!(out?.shape(), x.shape());
            assert_eq!(seen, [by_row; 9]);
        }
        // One token of each sequence. Attention sees each sequence alone, as a
        // lone step does, so only the eight projections need the choice.
        for group in 1..=4 {
            let x = Array::zeros::<half::bf16>(&[group, 1, hidden])?;
            let mut caches: Vec<_> = (0..group).map(|_| ContiguousKvCache::new(1)).collect();
            let mut caches: Vec<_> = caches.iter_mut().map(|c| c as &mut dyn KvCache).collect();
            let (out, seen) = record(|| layer.forward_per_seq(&x, &ropes, &mut caches, 0));
            assert_eq!(out?.shape(), x.shape());
            let mut expected = vec![group > 1; 8];
            expected.splice(3..3, vec![false; group as usize]);
            assert_eq!(seen, expected);
        }
        Ok(())
    })
}

/// Seeded INT4 operands of an `[n, k]` projection: every code, FP16 scales of
/// both signs, and offsets around the middle code.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn int4(
    execution: glimmer::int4::Execution,
    [n, k]: [i32; 2],
    mut noise: impl FnMut(&[i32], Dtype) -> Result<Array>,
) -> Result<mlx_layers::glimmer_int4::Packed> {
    let words: Vec<u32> = (0..(n * k / 8) as u32)
        .map(|i| (i ^ (i >> 15)).wrapping_mul(0x9e37_79b1) ^ (i >> 7))
        .collect();
    let codes = Array::from_slice(&words, &[n, k / 8]).view::<u8>()?;
    let table = [n, k / glimmer::int4::Format::FractionalQ4.group() as i32];
    let scales = noise(&table, Dtype::Float16)?;
    let offsets = noise(&table, Dtype::Float32)?
        .subtract(Array::from_f32(7.5))?
        .as_dtype(Dtype::Float16)?;
    mlx_rs::transforms::eval([&codes, &offsets])?;
    let packed = mlx_layers::glimmer_int4::Packed::synthetic(execution, [codes, scales, offsets]);
    Ok(packed)
}

/// Add rows to one layer of a cache as the attention of `mode` stores them.
#[cfg(feature = "model-inference-proof")]
fn append(
    cache: &mut ContiguousKvCache,
    layer: usize,
    global: bool,
    kv: [&Array; 2],
) -> Result<()> {
    if global && cache.is_glimmer_int4() {
        cache.append_glimmer_global(layer, kv[0], kv[1])?;
    } else {
        cache.update(layer, kv[0], kv[1])?;
    }
    Ok(())
}

/// An empty cache of `mode` for layers with these windows.
#[cfg(feature = "model-inference-proof")]
fn empty_cache(
    mode: Option<glimmer::source::Mode>,
    windows: Vec<Option<i32>>,
) -> ContiguousKvCache {
    use glimmer::source::{Kv, Mode};
    if matches!(mode, Some(Mode::Int4 { kv: Kv::Int4, .. })) {
        ContiguousKvCache::glimmer_int4_windows(windows)
    } else {
        ContiguousKvCache::with_windows(windows)
    }
}

/// Compute a full-size local or global layer for blocks of 2, 4 and 13 rows and
/// for groups of two, three and four sequences whose caches hold different
/// numbers of keys, on both sides of the 2,047 and 4,096 key kernels. Each row
/// must repeat its own ordinary step.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn compare_group(
    name: &str,
    mode: glimmer::source::Mode,
    projections: [Projection; 8],
    local: bool,
    noise: impl Fn(&[i32]) -> Result<Array>,
) -> Result<()> {
    use mlx_rs::ops::indexing::TryIndexOp as _;
    let dims = [
        glimmer::NUM_HEADS as i32,
        glimmer::KV_HEADS as i32,
        glimmer::HEAD_DIM as i32,
        glimmer::HIDDEN_SIZE as i32,
    ];
    let window = local.then_some(glimmer::SLIDING_WINDOW as i32);
    let layer = layer(Some(mode), projections, dims, window)?;
    let rope = Rope::glimmer(dims[2], glimmer::ROPE_THETA as f32)?;
    let cached = if local {
        [2047, 9, 2046, 3000]
    } else {
        [4096, 2047, 4095, 9]
    };
    // The anchor and the most drafts a block may hold.
    let most = core_llm::BLOCK_DRAFT_BF16_MAX_RECOMMENDED_DEPTH as i32 + 1;
    let x = noise(&[most, 1, dims[3]])?;
    let kv = cached
        .iter()
        .map(|&n| Ok((noise(&[1, 2, n, dims[2]])?, noise(&[1, 2, n, dims[2]])?)))
        .collect::<Result<Vec<_>>>()?;
    let cache = |i: usize| -> Result<ContiguousKvCache> {
        let mut cache = empty_cache(Some(mode), vec![window]);
        append(&mut cache, 0, !local, [&kv[i].0, &kv[i].1])?;
        Ok(cache)
    };
    let bits = |a: &Array| -> Result<Vec<u32>> {
        let a = a.as_dtype(Dtype::Float32)?;
        a.eval()?;
        Ok(a.as_slice::<f32>().iter().map(|x| x.to_bits()).collect())
    };
    let steps = (0..4)
        .map(|i| {
            let (cos, sin) = rope.cos_sin(1, cached[i], Dtype::Float32)?;
            let out = layer.forward(
                &x.try_index((i as i32..i as i32 + 1, .., ..))?,
                &RopeTables::uniform(cos, sin),
                AttnMask::Causal,
                MaskNarrowing::Causal,
                Some(&mut cache(i)?),
                0,
                &mut SharedKv::default(),
            )?;
            bits(&out)
        })
        .collect::<Result<Vec<_>>>()?;
    assert!(steps
        .iter()
        .flatten()
        .all(|x| f32::from_bits(*x).is_finite()));
    let rows = x.transpose_axes(&[1, 0, 2])?;
    for i in [0, 2] {
        let mut alone = cache(i)?;
        let run = |cache: &mut ContiguousKvCache, range: std::ops::Range<i32>, narrowing| {
            let (cos, sin) =
                rope.cos_sin(range.len() as i32, cached[i] + range.start, Dtype::Float32)?;
            bits(&layer.forward(
                &rows.try_index((.., range, ..))?,
                &RopeTables::uniform(cos, sin),
                AttnMask::Causal,
                narrowing,
                Some(cache),
                0,
                &mut SharedKv::default(),
            )?)
        };
        let mut lone = Vec::new();
        for row in 0..most {
            lone.extend(run(&mut alone, row..row + 1, MaskNarrowing::Causal)?);
        }
        for n in [2, 4, most] {
            let block = run(&mut cache(i)?, 0..n, MaskNarrowing::CausalByRow)?;
            let differ = block.iter().zip(&lone).filter(|(a, b)| a != b).count();
            assert_eq!(block.len(), (n * dims[3]) as usize);
            assert_eq!(differ, 0, "{name}: a block of {n} after {} keys", cached[i]);
        }
    }
    for group in 2..=4 {
        let (cos, sin) = rope.cos_sin_at(&cached[..group], Dtype::Float32)?;
        let shape = [group as i32, 1, dims[2]];
        let ropes = RopeTables::uniform(cos.reshape(&shape)?, sin.reshape(&shape)?);
        let mut caches = (0..group).map(cache).collect::<Result<Vec<_>>>()?;
        let mut caches: Vec<_> = caches.iter_mut().map(|c| c as &mut dyn KvCache).collect();
        let out = layer.forward_per_seq(
            &x.try_index((..group as i32, .., ..))?,
            &ropes,
            &mut caches,
            0,
        )?;
        for (i, row) in bits(&out)?.chunks_exact(dims[3] as usize).enumerate() {
            assert_eq!(caches[i].offset(), cached[i] + 1);
            let differ = row.iter().zip(&steps[i]).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{name}: sequence {i} of {group} left its step");
        }
    }
    println!(
        "Glimmer {name}: blocks of up to {most} rows and groups of up to 4 repeat their lone steps"
    );
    Ok(())
}
