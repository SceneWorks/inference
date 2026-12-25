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

thread_local! {
    static SHARED_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(super) fn shared_rows() -> Option<usize> {
    SHARED_ROWS.get()
}

/// Run `f` with at most `rows` prompt rows together in a layer, to compare and time other groups.
pub(crate) fn with_shared_rows<T>(rows: usize, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SHARED_ROWS.set(self.0);
        }
    }
    let _restore = Restore(SHARED_ROWS.replace(Some(rows)));
    f()
}

thread_local! {
    /// A request to cancel, and the products and attentions that still run before that.
    static CANCEL: RefCell<Option<(usize, core_llm::CancelFlag)>> = const { RefCell::new(None) };
}

/// Set `flag` while the `n`th product or attention from here runs.
pub(crate) fn cancel_at(n: usize, flag: &core_llm::CancelFlag) {
    CANCEL.set(Some((n, flag.clone())));
}

pub(super) fn note(by_row: bool) -> bool {
    CANCEL.with_borrow_mut(|c| {
        if let Some((n, flag)) = c {
            *n = n.saturating_sub(1);
            if *n == 0 {
                flag.cancel();
                *c = None;
            }
        }
    });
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

/// `model` as the `mode` build, with a [`lazy_layer`] as its only layer.
pub(crate) fn lazy_model(mut model: CausalLm, mode: glimmer::source::Mode) -> Result<CausalLm> {
    model.stack = Stack::Resident(vec![lazy_layer(mode)?]);
    model.glimmer_mode = Some(mode);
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

/// The rows in the K/V before a prompt, and those of each of its pieces.
#[cfg(feature = "model-inference-proof")]
pub(crate) type Prompt = (i32, &'static [i32]);

/// [`compare_pieces`] over seeded matrices of these `[heads, K/V heads, head width, hidden]` and this
/// MLP width, each with a LoRA.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn check_shared_pieces(
    mode: glimmer::source::Mode,
    dims: [i32; 4],
    inter: i32,
    prompts: &[Prompt],
) -> Result<()> {
    let glimmer::source::Mode::Int4 { activation, .. } = mode else {
        return Err(Error::Config("only INT4 pieces share an unpacking".into()));
    };
    let seed = std::cell::Cell::new(0);
    let noise = |shape: &[i32], dtype: Dtype| -> Result<Array> {
        seed.set(seed.get() + 1);
        let key = mlx_rs::random::key(seed.get())?;
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?.as_dtype(dtype)?;
        x.eval()?;
        Ok(x)
    };
    let [q, kv, hidden] = [dims[0] * dims[2], dims[1] * dims[2], dims[3]];
    let shapes = [
        [q, hidden],
        [kv, hidden],
        [kv, hidden],
        [q, hidden],
        [hidden, q],
        [inter, hidden],
        [inter, hidden],
        [hidden, inter],
    ];
    let build = || {
        let projections = shapes
            .iter()
            .map(|&[n, k]| {
                let packed = Box::new(int4(activation, [n, k], noise)?);
                let mut base = mlx_layers::AdaptableLinear::from_native(
                    mlx_layers::NativeProjection::GlimmerInt4(packed),
                );
                base.push_peft_lora_fp32(
                    noise(&[k, 16], Dtype::Float32)?,
                    noise(&[16, n], Dtype::Float32)?,
                    1.,
                );
                Ok(Projection::Adapted(Box::new(base)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(projections.try_into().expect("eight projections"))
    };
    let rows = |shape: &[i32]| noise(shape, Dtype::Bfloat16);
    compare_pieces(&format!("{mode:?}"), mode, dims, prompts, build, rows)
}

/// Two layers, one local and one global, over a prompt in pieces: however many of them share an
/// unpacking, every piece leaves with the bits, taps and K/V of a pass of its own, cold and after a
/// restored prefix. `build` gives the eight matrices of a layer.
#[cfg(feature = "model-inference-proof")]
pub(crate) fn compare_pieces(
    name: &str,
    mode: glimmer::source::Mode,
    dims: [i32; 4],
    prompts: &[Prompt],
    mut build: impl FnMut() -> Result<[Projection; 8]>,
    noise: impl Fn(&[i32]) -> Result<Array>,
) -> Result<()> {
    use mlx_layers::glimmer_int4::tiles_unpacked;
    let [heads, kv_heads, width, hidden] = dims;
    let window = glimmer::SLIDING_WINDOW as i32;
    let windows = [Some(window), None];
    let mut model =
        crate::provider::tests::synthetic_causal_model(hidden, 2, heads, kv_heads, width);
    model.stack = Stack::Resident(
        windows
            .iter()
            .map(|w| layer(Some(mode), build()?, dims, *w))
            .collect::<Result<_>>()?,
    );
    model.glimmer_mode = Some(mode);
    let kv = |n| {
        let shape = [1, kv_heads, n, width];
        Ok::<_, Error>([noise(&shape)?, noise(&shape)?])
    };
    let bits = |a: &Array| -> Result<Vec<u32>> {
        let a = a.as_dtype(Dtype::Float32)?;
        Ok(a.reshape(&[-1])?
            .as_slice::<f32>()
            .iter()
            .map(|x| x.to_bits())
            .collect())
    };
    for &(start, lengths) in prompts {
        let prefix = (start > 0).then(|| kv(start)).transpose()?;
        let mut left = start as usize;
        let tiles = lengths
            .iter()
            .map(|&n| {
                left += n as usize;
                Ok((noise(&[1, n, hidden])?, left - n as usize))
            })
            .collect::<Result<Vec<Tile>>>()?;
        let step = noise(&[1, 1, hidden])?;
        // The rows of every piece with their taps, and of a step over the K/V that they left.
        let run = |groups: &[usize]| -> Result<(Vec<Vec<u32>>, usize)> {
            let mut cache = empty_cache(Some(mode), windows.to_vec());
            if let Some([k, v]) = &prefix {
                for (i, w) in windows.iter().enumerate() {
                    append(&mut cache, i, w.is_none(), [k, v])?;
                }
            }
            let mut out = Vec::new();
            let before = tiles_unpacked();
            let mut rest = tiles.clone();
            for &n in groups {
                let _piece = PrefillPiece::begin();
                let pass = rest.drain(..n).collect();
                for (h, taps) in model.run_tiles(pass, &mut cache, Some((&[0, 1], None)))? {
                    out.push(bits(&h)?);
                    out.push(bits(&taps.expect("two taps"))?);
                }
            }
            let tiles = tiles_unpacked() - before;
            let next = (step.clone(), cache.offset() as usize);
            let (h, _) = model.run_tiles(vec![next], &mut cache, None)?.remove(0);
            out.push(bits(&h)?);
            Ok((out, tiles))
        };
        let (alone, unpacked) = run(&vec![1; tiles.len()])?;
        assert!(alone.iter().flatten().any(|x| *x != 0));
        assert!(alone
            .iter()
            .flatten()
            .all(|x| f32::from_bits(*x).is_finite()));
        let mut last = None;
        for rows in [512, 1024, 2048] {
            let groups = with_shared_rows(rows, || together(&tiles));
            if last.replace(groups.clone()).as_ref() == Some(&groups) {
                continue;
            }
            // A piece of one row has nothing to share.
            let several = |group: &std::ops::Range<usize>| {
                let lengths = &lengths[group.clone()];
                lengths.iter().filter(|&&n| n > 1).count() > 1
            };
            let shares = groups.iter().any(several);
            let (together, shared) = with_shared_rows(rows, || run(&[tiles.len()]))?;
            for (i, (a, b)) in alone.iter().zip(&together).enumerate() {
                assert!(a == b, "{name}: output {i} after {start} keys, {rows} rows");
            }
            println!("glimmer_pieces {name}: {rows} rows together after {start} keys exact, {shared} tiles unpacked instead of {unpacked}");
            assert_eq!(shared < unpacked, shares, "{name}: {rows} rows");
        }
    }
    Ok(())
}
