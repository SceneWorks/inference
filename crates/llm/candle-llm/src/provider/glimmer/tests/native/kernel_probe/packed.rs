//! The packed kernel probe (SW-7688): the loaded model's own weight products and its packed
//! global cache, on the routes that decode steps and prompts take. It reports counts and
//! times and never judges them.
use super::*;
use candle_layers::attention::{causal_mask_chunk, sliding_causal_mask_chunk};
use candle_layers::glimmer_int4::fp64_proof;
use candle_layers::llm_projection::{Projection, ProjectionKind};

/// A tile of every W4A4 product and more rows than a fixed-order launch takes.
const TILE: usize = 16;
/// A whole piece of a long prompt, and the keys its attention decodes at once.
const PIECE: usize = 256;
const KEY_TILES: [usize; 2] = [256, 2048];
/// Row counts of the repeated attention timing, in three orders. A time that follows the kernel
/// belongs to a row count, and one that follows the device's clock belongs to a place in time.
const SWEEPS: [[usize; 8]; 3] = [
    [5, 1, 8, 3, 6, 2, 7, 4],
    [2, 7, 4, 8, 1, 5, 3, 6],
    [8, 6, 3, 1, 7, 4, 2, 5],
];
/// Attention calls between two device waits.
const BURST: usize = 8;
/// Name, keys and window of the masks of a prompt's last piece.
const MASKS: [(&str, usize, Option<usize>); 2] = [
    ("global", 17_161, None),
    ("local", 2_303, Some(g::SLIDING_WINDOW)),
];
/// Name and positions before the step of the generated packed caches.
const PACKED_CACHES: [(&str, usize); 2] = [("global_short", 600), ("global_long", 17_161)];
/// One product per shape and format of a decoder step.
const PRODUCTS: [&str; 6] = [
    "q_proj", "k_proj", "o_proj", "mlp_gate", "mlp_down", "lm_head",
];
/// The first layer with a packed cache.
const GLOBAL_LAYER: usize = 3;
const MOST: usize = SHARED_ROWS[SHARED_ROWS.len() - 1];

pub(super) fn selected(proof: &NativeProof) -> bool {
    proof.plan["kernel_probe"].get("products").is_some()
}

pub(super) fn validate(proof: &NativeProof, cases: Value) {
    let build = proof.request["build"].as_str().unwrap();
    assert_eq!(
        proof.plan["kernel_probe"],
        json!({"products":PRODUCTS,"tile_products":tile_products(build),"cases":cases,
            "samples":SAMPLES,"inputs":INPUTS,"shared_rows":SHARED_ROWS,"tile":TILE,
            "piece":PIECE,"key_tiles":KEY_TILES,"sweeps":SWEEPS,"burst":BURST,
            "attention":PACKED_CACHES.map(|(name, _)| name),"masks":MASKS.map(|(name, ..)| name)})
    );
}

/// The W4A4 products, whose launches always have whole tiles of rows.
fn tile_products(build: &str) -> &'static [&'static str] {
    match build {
        "int4" => &[],
        "nvfp4" => &["mlp_gate", "mlp_down"],
        other => panic!("unexpected packed probe build {other}"),
    }
}

/// The packed products, caches and masks.
pub(super) fn measure(proof: &NativeProof, model: &CausalLm, device: &Device) -> [Value; 3] {
    let tiles = tile_products(proof.request["build"].as_str().unwrap());
    let products: Vec<_> = PRODUCTS
        .into_iter()
        .zip(model.glimmer_probe_products())
        .map(|(name, projection)| {
            let result = product(device, name, projection, tiles.contains(&name));
            println!("GLIMMER_KERNEL_PROBE {result}");
            result
        })
        .collect();
    let caches = PACKED_CACHES.map(|cache| {
        let result = attention(device, model, cache);
        println!("GLIMMER_KERNEL_PROBE {result}");
        result
    });
    let masks = MASKS.map(|case| {
        let result = mask(device, case);
        println!("GLIMMER_KERNEL_PROBE {result}");
        result
    });
    [json!(products), json!(caches), json!(masks)]
}

/// The mask that the device builds for a prompt's last piece, against the host's.
fn mask(device: &Device, (name, keys, window): (&str, usize, Option<usize>)) -> Value {
    let build = |device: &Device| {
        match window {
            None => causal_mask_chunk(0, PIECE, PIECE, keys, DType::F32, device, None),
            Some(w) => {
                sliding_causal_mask_chunk(0, PIECE, PIECE, keys, w as i32, DType::F32, device)
            }
        }
        .unwrap()
    };
    let bits = |t: Tensor| -> Vec<u32> {
        let values = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        values.into_iter().map(f32::to_bits).collect()
    };
    let (built, expected) = (bits(build(device)), bits(build(&Device::Cpu)));
    assert_eq!(built.len(), expected.len());
    let differing = built.iter().zip(&expected).filter(|(a, b)| a != b).count();
    json!({"mask":name,"keys":keys,"values":built.len(),"differing":differing,
        "timing":time(device, 0, || vec![build(device)]),
        "timing_kept":time_kept(device, 0, || vec![build(device)])})
}

/// One product of the loaded model. A decode step takes it through `forward_fixed_order`. A
/// drafter's block, here of all the inputs, and a piece of a prompt take it through `forward`.
fn product(device: &Device, name: &str, projection: &Projection, tiles: bool) -> Value {
    let (n, k) = projection.dims();
    let bytes = projection.resident_bytes().unwrap() as usize;
    let x = inputs(k, device);
    let run = |x: &Tensor| projection.forward_fixed_order(x).unwrap();
    let prompt = |x: &Tensor| {
        let y = projection.forward(&x.unsqueeze(0).unwrap()).unwrap();
        y.squeeze(0).unwrap()
    };
    let one: Vec<_> = (0..INPUTS)
        .map(|row| host(&run(&rows(&x, row, 1))))
        .collect();
    let (mut compared, mut timed) = (serde_json::Map::new(), serde_json::Map::new());
    for count in SHARED_ROWS {
        let name = format!("{count}_rows");
        timed.insert(
            name.clone(),
            time(device, bytes, || vec![run(&rows(&x, 0, count))]),
        );
        compared.insert(
            name,
            compare(&one, |first| run(&rows(&x, first, count)), count),
        );
        for neighbours in NEIGHBOURS {
            for position in 0..count {
                let one_of = |row| {
                    let block = run(&among(&x, row, position, count, neighbours));
                    rows(&block, position, 1)
                };
                compared.insert(
                    format!("{count}_rows_{neighbours}_{position}"),
                    compare(&one, one_of, 1),
                );
            }
        }
    }
    let piece = Tensor::cat(&[&x; PIECE / INPUTS], 0).unwrap();
    compared.insert(
        "draft_tile".into(),
        compare(&one, |first| prompt(&rows(&x, first, TILE)), TILE),
    );
    compared.insert(
        "prompt_piece".into(),
        compare(&one, |_| rows(&prompt(&piece), 0, INPUTS), INPUTS),
    );
    // How far each route is from the FP64 sum of the same operands. NVFP4 has no such reference.
    let errors = (projection.kind() == ProjectionKind::GlimmerInt4).then(|| {
        let exact = fp64_proof::run(|| prompt(&x)).flatten_all().unwrap();
        let exact = exact.to_vec1::<f64>().unwrap();
        let of = |actual: &[bf16]| rounding(actual, &exact);
        json!({"blocks":of(&one.concat()),"piece":of(&host(&rows(&prompt(&piece), 0, INPUTS)))})
    });
    // The piece also takes the route of a decode step, eight rows at a time, to compare times.
    for (name, seconds) in [
        ("draft_tile", time(device, bytes, || vec![prompt(&x)])),
        ("prompt_piece", time(device, bytes, || vec![prompt(&piece)])),
        (
            "prompt_piece_kept",
            time_kept(device, bytes, || vec![prompt(&piece)]),
        ),
        (
            "prompt_piece_in_blocks_kept",
            time_kept(device, bytes, || vec![run(&piece)]),
        ),
        (
            "prompt_piece_in_blocks",
            time(device, bytes, || vec![run(&piece)]),
        ),
    ] {
        timed.insert(name.into(), seconds);
    }
    if tiles {
        for neighbours in NEIGHBOURS {
            for position in 0..TILE {
                let one_of = |row| {
                    let tile = prompt(&among(&x, row, position, TILE, neighbours));
                    rows(&tile, position, 1)
                };
                compared.insert(
                    format!("tile_{neighbours}_{position}"),
                    compare(&one, one_of, 1),
                );
            }
        }
    }
    json!({"product":name,"rows":n,"columns":k,"weight_bytes":bytes,
        "comparisons":compared,"timings":timed,"errors":errors})
}

/// The distance of BF16 values from their FP64 references, and how many are not the nearest one.
fn rounding(actual: &[bf16], exact: &[f64]) -> Value {
    assert_eq!(actual.len(), exact.len());
    let (mut wrong, mut squares, mut largest) = (0usize, 0f64, 0f64);
    for (&value, &exact) in actual.iter().zip(exact) {
        let error = (value.to_f64() - exact).abs();
        wrong += usize::from(value != bf16::from_f64(exact));
        squares += error * error;
        largest = largest.max(error);
    }
    json!({"values":exact.len(),"not_nearest":wrong,"max_abs":largest,
        "rms":(squares / exact.len() as f64).sqrt()})
}

#[test]
fn glimmer_rounding_counts_values_that_are_not_the_nearest() {
    // BF16 has steps of 1/128 above one.
    let actual = [1., 1. + 1. / 128., -2.].map(bf16::from_f64);
    let report = rounding(&actual, &[1. + 1. / 512., 1. + 1. / 512., -2.]);
    let largest = 3. / 512.;
    let rms = ((1f64 / 512.).powi(2) + largest * largest) / 3.;
    assert_eq!(
        report,
        json!({"values":3,"not_nearest":1,"max_abs":largest,"rms":rms.sqrt()})
    );
}

/// The packed attention on generated rows that a cache of the model packs. A query of a
/// block, whose cache already holds later rows, is compared with its own step. That step is
/// also compared with the BF16 kernel over the decoded rows, and with the tiled attention
/// that decode steps used before.
fn attention(device: &Device, model: &CausalLm, (name, base): (&str, usize)) -> Value {
    let mut normal = Normal(7688);
    let mut generated = |heads: usize, positions: usize| {
        let values: Vec<_> = (0..heads * positions * g::HEAD_DIM)
            .map(|_| bf16::from_f32(normal.sample()))
            .collect();
        Tensor::from_vec(values, (1, heads, positions, g::HEAD_DIM), device).unwrap()
    };
    let all = base + MOST;
    let q = generated(g::NUM_HEADS, MOST);
    let (k, v) = (generated(g::KV_HEADS, all), generated(g::KV_HEADS, all));
    let mut cache = model.new_static_cache_batched(1, all).unwrap();
    let kv = cache.append_glimmer_global(GLOBAL_LAYER, &k, &v).unwrap();
    let spec = DecodeAttnSpec {
        scale: (g::HEAD_DIM as f32).sqrt().recip(),
        softcap: None,
        window: None,
    };
    let part =
        |t: &Tensor, at: usize, count: usize| t.narrow(2, at, count).unwrap().contiguous().unwrap();
    let start = |at: usize| Tensor::new(&[at as u32], device).unwrap();
    let stored = kv.stored();
    // The cache holds the rows up to `held`.
    let attend = |q: &Tensor, at: usize, held: usize| {
        let held = HeldColumns { at: 0, len: held };
        let packed = (&stored.keys, &stored.values);
        AttentionOp::attend_decode_packed(q, packed, held, &start(at), None, spec).unwrap()
    };
    let (decoded_k, decoded_v): (Vec<_>, Vec<_>) = (0..all)
        .step_by(g::int4::KV_TILE)
        .map(|at| kv.decode_tile(at..all.min(at + g::int4::KV_TILE)).unwrap())
        .unzip();
    let decoded = [decoded_k, decoded_v].map(|tiles| Tensor::cat(&tiles, 2).unwrap());
    let dense = |q: &Tensor, at: usize, held: usize| {
        let [k, v] = decoded.each_ref().map(|t| part(t, 0, held));
        AttentionOp::attend_decode_from(q, &k, &v, &start(at), 0, None, spec).unwrap()
    };
    let tiled = |row: usize| {
        AttentionOp::attend_llm_gqa_tiled(
            &part(&q, row, 1),
            g::KV_HEADS,
            base + row + 1,
            spec.scale,
            AttnMask::Causal,
            (1, g::int4::KV_TILE),
            |range| Ok(kv.decode_tile(range)?),
        )
        .unwrap()
    };
    let one: Vec<_> = (0..MOST)
        .map(|row| host(&attend(&part(&q, row, 1), base + row, base + row + 1)))
        .collect();
    let (mut compared, mut timed) = (serde_json::Map::new(), serde_json::Map::new());
    let mut against = |name: &str, other: &dyn Fn(usize) -> Tensor| {
        let mut difference = Difference::default();
        for (row, one) in one.iter().enumerate() {
            difference.add(one, &host(&other(row)));
        }
        compared.insert(name.into(), difference.json());
    };
    against("1_row_against_decoded_rows", &|row| {
        dense(&part(&q, row, 1), base + row, base + row + 1)
    });
    against("1_row_against_ordinary", &tiled);
    let large = (&q * 1e4).unwrap();
    for count in SHARED_ROWS {
        let block = part(&q, 0, count);
        timed.insert(
            format!("packed_{count}_rows"),
            time(device, 0, || vec![attend(&block, base, base + count)]),
        );
        timed.insert(
            format!("decoded_{count}_rows"),
            time(device, 0, || vec![dense(&block, base, base + count)]),
        );
        for (neighbours, others) in [("other", &q), ("large", &large)] {
            let mut difference = Difference::default();
            for (row, one) in one.iter().enumerate().take(count) {
                let block: Vec<_> = (0..count)
                    .map(|i| part(if i == row { &q } else { others }, i, 1))
                    .collect();
                let block = Tensor::cat(&block, 2).unwrap();
                difference.add(&host(&part(&attend(&block, base, all), row, 1)), one);
            }
            compared.insert(format!("{count}_rows_{neighbours}"), difference.json());
        }
    }
    timed.insert("ordinary_1_row".into(), time(device, 0, || vec![tiled(0)]));
    // Without and with the memory that the pool keeps during a request.
    let [sweeps, sweeps_kept] = [false, true].map(|kept| {
        let _pool = kept.then(|| glimmer::keep_pool(device));
        SWEEPS.map(|order| {
            order.map(|count| {
                let block = part(&q, 0, count);
                let step = || attend(&block, base, base + count);
                json!({"rows":count,"alone":time(device, 0, || vec![step()]),
                    "burst":time(device, 0, || (0..BURST).map(|_| step()).collect())})
            })
        })
    });
    // A prompt's last piece over the whole cache.
    let queries = generated(g::NUM_HEADS, PIECE);
    let read = |width: usize| {
        AttentionOp::attend_llm_gqa_tiled(
            &queries,
            g::KV_HEADS,
            all,
            spec.scale,
            AttnMask::Causal,
            (PIECE, width),
            |range| Ok(kv.decode_tile(range)?),
        )
        .unwrap()
    };
    let [narrow, wide] = KEY_TILES;
    let mut difference = Difference::default();
    difference.add(&host(&read(wide)), &host(&read(narrow)));
    compared.insert(
        "prompt_piece_against_narrow_tiles".into(),
        difference.json(),
    );
    for width in KEY_TILES {
        timed.insert(
            format!("prompt_piece_{width}_keys"),
            time(device, 0, || vec![read(width)]),
        );
        timed.insert(
            format!("prompt_piece_{width}_keys_kept"),
            time_kept(device, 0, || vec![read(width)]),
        );
    }
    json!({"cache":name,"held":base,"comparisons":compared,"timings":timed,"sweeps":sweeps,
        "sweeps_kept":sweeps_kept})
}
