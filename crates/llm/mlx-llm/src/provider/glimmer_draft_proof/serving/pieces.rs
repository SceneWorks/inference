//! Where the time of one piece of an MLX Q8 prompt goes, with the real weights. It accepts nothing: it
//! reports raw times, memory and whether each arm kept every bit of the logits and the K/V.
use super::speed::metal_work;
use super::*;
use crate::models::llama::PrefillPiece;
use crate::primitives::kv_cache::ContiguousKvCache;
use crate::primitives::nn::input_ids;
use mlx_layers::exec_policy::materialize;
use mlx_layers::proof_timing::{self as timing, Arm};
use mlx_rs::memory::{clear_cache, get_active_memory, get_peak_memory, reset_peak_memory};

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-pieces-cv-v1";
/// Starts of the pieces measured: a whole one with 8,704 keys, and the last one of the long prompt.
const STARTS: [usize; 2] = [8192, 16_896];
const TURNS: usize = 6;
const NONE: Arm = Arm {
    ahead: None,
    keep_tables: false,
    split: false,
};
/// Name, arm and whether MLX's freed buffers are released before the piece, as serving does.
const ARMS: [(&str, Arm, bool); 7] = [
    ("present", NONE, true),
    (
        "split",
        Arm {
            split: true,
            ..NONE
        },
        true,
    ),
    (
        "kept_tables",
        Arm {
            keep_tables: true,
            ..NONE
        },
        true,
    ),
    (
        "one_ahead",
        Arm {
            ahead: Some(1),
            ..NONE
        },
        true,
    ),
    (
        "two_ahead",
        Arm {
            ahead: Some(2),
            ..NONE
        },
        true,
    ),
    (
        "all_ahead",
        Arm {
            ahead: Some(1000),
            ..NONE
        },
        true,
    ),
    ("kept_buffers", NONE, false),
];

fn gpu() -> u64 {
    u64::try_from(metal_work::work(true).busy.as_nanos()).unwrap()
}

fn ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap()
}

/// One piece as serving runs it. Returns its logits and `[host, wall, gpu, kernels, command buffers]`.
fn piece(
    model: &CausalLm,
    cache: &mut ContiguousKvCache,
    ids: &[i32],
    start: usize,
) -> (Array, [u64; 5]) {
    let before = metal_work::work(true);
    let from = Instant::now();
    let logits = {
        let _piece = PrefillPiece::begin();
        let x = model.embed_input_ids(&input_ids(ids)).unwrap();
        model
            .decode_logits_from_tiles(vec![(x, start)], cache)
            .unwrap()
    };
    let host = ns(from);
    materialize(&logits).unwrap();
    let wall = ns(from);
    let work = metal_work::work(true) - before;
    let busy = u64::try_from(work.busy.as_nanos()).unwrap();
    (
        logits,
        [host, wall, busy, work.kernels, work.command_buffers],
    )
}

/// Every arm on one piece, in turns. The first turn is not kept.
fn arms(model: &CausalLm, seed: &ContiguousKvCache, ids: &[i32], start: usize) -> Value {
    let mut samples = vec![Vec::new(); ARMS.len()];
    let mut phases = Vec::new();
    let mut peaks = vec![0; ARMS.len()];
    let mut equal = vec![true; ARMS.len()];
    let mut first = seed.clone();
    let (logits, _) = piece(model, &mut first, ids, start);
    let expected = to_f32_host(&logits).unwrap();
    drop(logits);
    for turn in 0..TURNS {
        for at in 0..ARMS.len() {
            let at = (at + turn) % ARMS.len();
            let (_, arm, release) = ARMS[at];
            if release {
                clear_cache();
            }
            let mut cache = seed.clone();
            let before = get_active_memory();
            reset_peak_memory();
            let ((logits, sample), split) =
                timing::run(arm, gpu, || piece(model, &mut cache, ids, start));
            peaks[at] = peaks[at].max(get_peak_memory() - before);
            equal[at] &=
                to_f32_host(&logits).unwrap() == expected && cache.same_bits(&first).unwrap();
            if turn > 0 {
                samples[at].push(sample);
                if arm.split {
                    phases.push(
                        split
                            .iter()
                            .map(|(name, p)| (name.to_string(), json!([p.calls, p.before, p.own])))
                            .collect::<serde_json::Map<_, _>>(),
                    );
                }
            }
        }
    }
    timing::clear_tables();
    clear_cache();
    let rows: Vec<_> = (0..ARMS.len())
        .map(|at| {
            json!({"arm":ARMS[at].0,"samples":samples[at],"peak_bytes":peaks[at],"equal":equal[at]})
        })
        .collect();
    json!({"start":start,"rows":ids.len(),"arms":rows,"phases":phases})
}

pub(in super::super) fn diagnostic(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    assert!(model.decodes_by_row() && provider.adapter_identity().is_none());
    let input = &proof.reference.case("long").unwrap().input_ids;
    let ids: Vec<i32> = input.iter().map(|&id| id as i32).collect();
    let publish = crate::provider::glimmer_proof::record::speed::publish;

    // The whole request with one new token, before anything counts the GPU's work.
    provider.clear_prefix_cache();
    let mut req = request(&proof.reference, "long");
    (req.speculative, req.max_new_tokens) = (Some(Speculative::Off), 1);
    let (text, _, _, served) = observe(provider, &req, false);
    assert_eq!(text.usage.prompt_tokens as usize, ids.len());
    provider.clear_prefix_cache();
    clear_cache();
    publish("served", &json!(served));

    metal_work::count().unwrap();
    let mut cache = model.new_cache();
    let mut fill = Vec::new();
    let mut pieces = Vec::new();
    for range in glimmer::prefill_pieces(true, 0, ids.len()) {
        let start = range.start;
        let ids = &ids[range];
        if STARTS.contains(&start) {
            let part = arms(model, &cache, ids, start);
            publish("piece", &part);
            pieces.push(part);
        }
        let (logits, sample) = piece(model, &mut cache, ids, start);
        drop(logits);
        let from = Instant::now();
        clear_cache();
        fill.push(json!([start, ids.len(), sample, ns(from)]));
    }
    publish("fill", &json!(fill));
    assert_eq!(pieces.len(), STARTS.len());
    json!({"accepted":false,"served_ns":served,"fill":fill,"pieces":pieces})
}
