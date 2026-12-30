//! Manual MLX qualification. The paired oracle controller checks the raw
//! predictor rows, independently from normal generation on this same load.
use super::*;
use core_llm::glimmer::{
    int4::Execution::{W4A16, W4A8},
    source::{Kv, Mode},
};
use quant_native::NativeProof;
use serde_json::{json, Value};

pub(in crate::provider) const MODES: [(&str, &str, Mode); 5] = [
    ("mlx_q8", "native-bf16kv", Mode::MlxQ8),
    (
        "int4",
        "w4a8-q4kv",
        Mode::Int4 {
            activation: W4A8,
            kv: Kv::Int4,
        },
    ),
    (
        "int4",
        "w4a8-bf16kv",
        Mode::Int4 {
            activation: W4A8,
            kv: Kv::Bf16,
        },
    ),
    (
        "int4",
        "w4a16-q4kv",
        Mode::Int4 {
            activation: W4A16,
            kv: Kv::Int4,
        },
    ),
    (
        "int4",
        "w4a16-bf16kv",
        Mode::Int4 {
            activation: W4A16,
            kv: Kv::Bf16,
        },
    ),
];

pub(in crate::provider) trait TargetProof {
    fn inputs(&self, case: &Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]);
    fn diagnostic_projection(
        &self,
        _model: &CausalLm,
        _ids: &[i32],
        _fused: &Array,
    ) -> Option<Array> {
        None
    }
    fn row(&self, case: &Case, key: &str, values: &[f32]);
    fn chunks(&self, _case: &Case, _chunks: &[usize]) {}
}

impl TargetProof for NativeProof {
    fn inputs(&self, case: &Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        self.record_inputs(case, ids, positions, media).unwrap();
    }
    fn row(&self, case: &Case, key: &str, values: &[f32]) {
        self.write_rows(case, key, values).unwrap();
    }
}

pub(in crate::provider) fn observe(
    proof: &impl TargetProof,
    case: &Case,
    model: &CausalLm,
    runtime: &glimmer::Runtime,
    prompt: g::Prompt<'_>,
) {
    const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
    let ids = prompt.ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
    let ranges = prompt
        .media
        .iter()
        .map(|m| [m.tokens.start, m.tokens.end])
        .collect::<Vec<_>>();
    let mut positions = (0..ids.len() as u32).collect::<Vec<_>>();
    let mut projected = Vec::new();
    let mut logits = Vec::new();
    let mut chunks = Vec::new();
    let mut taps = TAPS.map(|_| Vec::new());
    let mut record = |(hidden, row): (Array, Array)| -> crate::Result<()> {
        let hidden = to_f32_host(&hidden)?;
        assert_eq!(hidden.len(), TAPS.len() * g::HIDDEN_SIZE);
        for (values, chunk) in taps.iter_mut().zip(hidden.chunks_exact(g::HIDDEN_SIZE)) {
            values.extend_from_slice(chunk);
        }
        logits.extend(to_f32_host(&row)?);
        Ok(())
    };
    let mut cache = model.new_cache();
    timed_prefill(model, &case.name, ids.len(), || {
        runtime
            .for_each_tile(
                model,
                &ids,
                &prompt.media,
                0,
                runtime.passes(
                    model,
                    glimmer::prefill_pieces(model.decodes_by_row(), 0, ids.len()),
                    TAPS.len(),
                ),
                |_, a| {
                    projected.extend(to_f32_host(a)?);
                    Ok(())
                },
                |mut tiles, end| {
                    assert_eq!(cache.offset() as usize, tiles[0].1);
                    for (x, _) in &mut tiles {
                        if let Some(replacement) = proof.diagnostic_projection(model, &ids, x) {
                            *x = replacement;
                        }
                        chunks.push(x.shape()[1] as usize);
                    }
                    if end == ids.len() {
                        let mut pieces =
                            model.forward_tapped_tiles(tiles, &mut cache, &TAPS, Some(1))?;
                        record(pieces.pop().unwrap())?;
                    } else {
                        model.decode_logits_from_tiles(tiles, &mut cache)?.eval()?;
                    }
                    Ok(())
                },
            )
            .unwrap()
    });
    for &id in &case.forced_ids {
        let pos = cache.offset();
        positions.push(pos as u32);
        chunks.push(1);
        record(
            model
                .forward_tapped(
                    &input_ids(&[id as i32]),
                    &mut cache,
                    pos,
                    &TAPS,
                    Some(1),
                    false,
                )
                .unwrap(),
        )
        .unwrap();
    }
    proof.inputs(case, &prompt.ids, &positions, &ranges);
    proof.chunks(case, &chunks);
    proof.row(case, "logits", &logits);
    if !ranges.is_empty() {
        proof.row(case, "projection", &projected);
    }
    for (n, values) in TAPS.into_iter().zip(taps) {
        proof.row(case, &format!("tap{n}"), &values);
    }
    let packed = runtime.mode().kv(g::Attention::Global) == Kv::Int4;
    assert_eq!(cache.is_glimmer_int4(), packed);
    let (bytes, end, capacity, element_bytes) = cache.retained_snapshot().unwrap().unwrap();
    assert_eq!(element_bytes, 2);
    let block = crate::primitives::kv_cache::KV_BLOCK_TOKENS as u64;
    assert_eq!(end, positions.len() as u64);
    let mut local = 0;
    for layer in 0..g::NUM_LAYERS {
        let (k, v) = cache.peek(layer).unwrap().unwrap();
        let window = model.config().layer_sliding_window(layer);
        let rows = window.map_or(end, |w| {
            local += 1;
            end.min(w as u64)
        });
        assert_eq!(k.shape()[2] as u64, rows);
        assert_eq!(v.shape()[2] as u64, rows);
        let types = if window.is_none() && packed {
            (Dtype::Uint8, Dtype::Float16)
        } else {
            (Dtype::Bfloat16, Dtype::Bfloat16)
        };
        assert_eq!((k.dtype(), v.dtype()), types);
    }
    assert_eq!(local, 39);
    assert_eq!(capacity, end.div_ceil(block) * block);
    let global = runtime.mode().kv(g::Attention::Global).row_bytes() as u64;
    assert_eq!(
        bytes,
        13 * capacity * global
            + 39 * capacity.min(g::SLIDING_WINDOW as u64) * Kv::Bf16.row_bytes() as u64
    );
    if packed && case.name == "window" {
        // Reject one provisional draw across a full local window, then replay
        // from the same absolute end. Mask the first global tile entirely,
        // as happens in a left-padded batch with unequal prompt lengths.
        let pos = cache.offset();
        let mut restored = cache.prefix(pos).unwrap();
        let mut padding = vec![0f32; pos as usize + 1];
        padding[..g::int4::KV_TILE].fill(f32::NEG_INFINITY);
        let mask = Array::from_slice(&padding, &[1, 1, 1, pos + 1])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let id = input_ids(&[case.forced_ids[0] as i32]);
        let step = |c: &mut crate::primitives::ContiguousKvCache| {
            let row = model
                .decode_logits_masked_at(&id, c, &[pos], &mask)
                .unwrap();
            to_f32_host(&row).unwrap()
        };
        restored.begin_speculation().unwrap();
        let trial = step(&mut restored);
        assert!(trial.iter().all(|x| x.is_finite()));
        restored.truncate(pos).unwrap();
        assert_eq!(trial, step(&mut restored));
        assert_eq!(cache.offset(), pos);
        assert_eq!(restored.offset(), pos + 1);
    }
    println!(
        "{} Glimmer KV bytes {bytes}, end {end}, capacity {capacity}",
        case.name
    );
}

fn generation(provider: &LlamaProvider, reference: &Reference) -> Value {
    let mut req = request(reference, "short");
    req.capture_policy_trace = true;
    let mut events = Vec::new();
    let run = || provider.generate_with_strict_tool_completion(&req, &mut |e| events.push(e));
    let out = timed(run, |r| r.iter().map(|r| &r.output).collect())
        .unwrap()
        .output;
    check_stream(&out, &events);
    assert!(out.text.contains("OK"));
    if provider.glimmer_mode().unwrap().kv(g::Attention::Global) == Kv::Int4 {
        assert!(
            out.kv_cache.is_none(),
            "hybrid Q4 must not be labeled dense or generic K8V8"
        );
    }
    let ids = &out.policy_trace.as_ref().unwrap().sampled_token_ids;
    assert_eq!(ids.len(), out.usage.generated_tokens as usize);
    req.capture_policy_trace = false;
    req.messages.extend(out.assistant_messages);
    req.messages.push(Message::user("Repeat the answer."));
    assert!(generate(provider, &req).decode.unwrap().prefix_hit_tokens > 0);
    let frozen = reference.case("long").unwrap();
    let long = generate(provider, &request(reference, "long"));
    assert_eq!(long.usage.prompt_tokens as usize, frozen.input_ids.len());
    assert!(frozen.input_ids.len() > g::SLIDING_WINDOW);
    assert_eq!(long.finish_reason, Some(CoreFinish::Stop));
    assert!(!long.text.trim().is_empty() && long.usage.generated_tokens > 0);
    let mut tool = request(reference, "tool");
    tool.messages = vec![Message::user(
        "Use the lookup tool once to look up record 7.",
    )];
    let result = generate(provider, &tool);
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].name, "lookup");
    assert_eq!(result.tool_calls[0].arguments["id"], 7);
    media_batch(provider, reference);
    json!({"case":"short","token_ids":ids,"text":out.text,"finish_reason":out.finish_reason,
        "done_events":events.iter().filter(|e|matches!(e,CoreEvent::Done{..})).count(),
        "prompt_tokens":out.usage.prompt_tokens,"generated_tokens":out.usage.generated_tokens,
        "target_forwards":out.decode.as_ref().unwrap().target_forwards,
        "long_prompt_tokens":long.usage.prompt_tokens,"long_generated_tokens":long.usage.generated_tokens,
        "long_text":long.text,"long_finish_reason":long.finish_reason})
}

// Only six tap37 and four residual rows leave memory, in guarded scratch to
// bind the diagnostic predictor to the same independently scored native tap.
struct Tool<'a>(&'a NativeProof);

impl TargetProof for Tool<'_> {
    fn inputs(&self, case: &Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        self.0.inputs(case, ids, positions, media);
    }
    fn row(&self, case: &Case, key: &str, values: &[f32]) {
        if key == "tap37" {
            self.0.row(case, key, values);
        }
    }
}

fn tool_components(
    proof: &NativeProof,
    provider: &LlamaProvider,
    model: &CausalLm,
    runtime: &glimmer::Runtime,
) {
    use crate::models::llama::glimmer_components as trace;
    use std::io::Write;
    let case = proof.reference.case("tool").unwrap();
    let input = case.request().unwrap();
    let prompt = g::Chat::for_request(&input)
        .unwrap()
        .encode(&input, &provider.tokenizer)
        .unwrap();
    assert!(prompt.media.is_empty());
    assert_eq!(prompt.ids.len(), trace::PROMPT);
    let (observed, adds) = trace::capture(|| observe(&Tool(proof), case, model, runtime, prompt));
    assert_eq!(adds.len(), 4 * g::HIDDEN_SIZE * 4);
    scratch(proof, "residuals.f32le").write_all(&adds).unwrap();
    serde_json::to_writer(scratch(proof, "components.json"), &observed).unwrap();
}

/// The rows of a pass that saves its steps. They must equal the ordinary rows of this load.
struct Again<'a>(&'a NativeProof);

impl TargetProof for Again<'_> {
    fn inputs(&self, case: &Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        case.verify_inputs(ids, positions, media).unwrap();
    }
    fn row(&self, case: &Case, key: &str, values: &[f32]) {
        let name = format!("{}.{key}.native.f32le", case.name);
        let ordinary = std::fs::read(self.0.output.join(&name)).unwrap();
        assert!(
            same_bits(&ordinary, values),
            "the step capture changed {name}"
        );
    }
}

fn same_bits(ordinary: &[u8], values: &[f32]) -> bool {
    ordinary.len() == 4 * values.len()
        && ordinary
            .chunks_exact(4)
            .zip(values)
            .all(|(a, b)| a == b.to_le_bytes())
}

#[test]
fn a_captured_row_must_equal_the_ordinary_row_in_every_bit() {
    let ordinary: Vec<u8> = [1f32, 0.].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(same_bits(&ordinary, &[1., 0.]));
    for values in [&[1., -0.][..], &[1.0000001, 0.], &[1.], &[1., 0., 0.]] {
        assert!(!same_bits(&ordinary, values), "{values:?}");
    }
}

fn scratch(proof: &NativeProof, name: &str) -> std::fs::File {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(proof.output.join(name))
        .unwrap()
}

struct DiagnosticArm<'a> {
    proof: &'a NativeProof,
    name: &'a str,
    chunks: &'a [usize],
    teacher: Option<&'a Array>,
    output: std::path::PathBuf,
}

impl TargetProof for DiagnosticArm<'_> {
    fn inputs(&self, case: &Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        assert_eq!(case.name, self.name);
        self.proof
            .reference
            .case(self.name)
            .unwrap()
            .verify_inputs(ids, positions, media)
            .unwrap();
    }

    fn diagnostic_projection(&self, model: &CausalLm, ids: &[i32], fused: &Array) -> Option<Array> {
        self.teacher.map(|teacher| {
            crate::provider::glimmer_draft_proof::image::swap(
                model,
                ids,
                fused,
                teacher,
                &self.output,
            )
        })
    }

    fn chunks(&self, _: &Case, chunks: &[usize]) {
        assert_eq!(chunks, self.chunks);
    }

    fn row(&self, case: &Case, key: &str, values: &[f32]) {
        use std::io::Write;
        assert_eq!(case.name, self.name);
        let predictors = case.forced_ids.len() + 1;
        let expected = match key {
            "logits" => predictors * g::VOCAB_SIZE,
            "projection" if self.name == "image" => 2 * g::HIDDEN_SIZE,
            "tap1" | "tap13" | "tap25" | "tap37" | "tap49" => predictors * g::HIDDEN_SIZE,
            _ => panic!("unexpected MLX diagnostic matrix"),
        };
        assert_eq!(values.len(), expected);
        assert!(values.iter().all(|v| v.is_finite()));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(
                self.output
                    .join(format!("{}.{key}.native.f32le", self.name)),
            )
            .unwrap();
        let mut stream = std::io::BufWriter::new(file);
        for v in values {
            stream.write_all(&v.to_le_bytes()).unwrap();
        }
        stream.flush().unwrap();
    }
}

fn tool_rope_components(
    proof: &NativeProof,
    tokenizer: &core_llm::Tokenizer,
    model: &mut CausalLm,
    runtime: &glimmer::Runtime,
) {
    use crate::models::llama::glimmer_rope_diagnostic as diagnostic;
    let case = proof.reference.case("tool").unwrap();
    let request = case.request().unwrap();
    let witness = diagnostic::compare(model, |model, arm| {
        let prompt = g::Chat::for_request(&request)
            .unwrap()
            .encode(&request, tokenizer)
            .unwrap();
        assert!(prompt.media.is_empty());
        assert_eq!((prompt.ids.len(), case.forced_ids.len()), (724, 5));
        let output = proof.output.join(arm);
        std::fs::create_dir(&output).unwrap();
        observe(
            &DiagnosticArm {
                proof,
                teacher: None,
                output,
                name: "tool",
                chunks: &diagnostic::CHUNKS,
            },
            case,
            model,
            runtime,
            prompt,
        );
    });
    serde_json::to_writer(scratch(proof, "frequencies.json"), &witness).unwrap();
}

// All arms run the native vision tower, ordered text RMS and six predictor
// rows. Only the separate projection-swap policy reads teacher features.
fn image_components(
    proof: &NativeProof,
    tokenizer: &core_llm::Tokenizer,
    model: &CausalLm,
    runtime: &glimmer::Runtime,
) {
    use crate::models::llama::glimmer_components;
    use crate::provider::glimmer_draft_proof::image;
    use std::fs::File;
    use std::io::Write;
    let case = proof.reference.case("image").unwrap();
    let input = case.request().unwrap();
    let prepare = |arm: &str| {
        let prompt = g::Chat::for_request(&input)
            .unwrap()
            .encode(&input, tokenizer)
            .unwrap();
        let rows = DiagnosticArm {
            proof,
            teacher: None,
            output: proof.output.join(arm),
            name: "image",
            chunks: &[159, 1, 1, 1, 1, 1],
        };
        std::fs::create_dir(&rows.output).unwrap();
        (prompt, rows)
    };
    if proof.request["policy"] == "glimmer-w4a8-vision-mlx-v1" {
        use crate::models::glimmer_vision::probe::{capture, Arm};
        for (name, arm) in [
            ("stock", Arm::Stock),
            ("device", Arm::Device),
            ("welford", Arm::Welford),
        ] {
            let (prompt, rows) = prepare(name);
            let output = File::create_new(rows.output.join("vision.bin")).unwrap();
            capture(arm, output, || observe(&rows, case, model, runtime, prompt));
            mlx_rs::memory::clear_cache();
        }
        return;
    }
    // The comparison controller pins both sibling directories to this job.
    let root = proof.output.parent().unwrap().join("quant-reference");
    let projection = image::projection(&root, "image.projection.primary.f32le", g::HIDDEN_SIZE);
    for (arm, teacher) in [("stock", None), ("teacher", Some(&projection))] {
        let (prompt, mut rows) = prepare(arm);
        rows.teacher = teacher;
        let (trace, adds) = glimmer_components::capture_packed_image(|| {
            observe(&rows, case, model, runtime, prompt)
        });
        File::create_new(rows.output.join("residuals.f32le"))
            .unwrap()
            .write_all(&adds)
            .unwrap();
        serde_json::to_writer(
            File::create_new(rows.output.join("components.json")).unwrap(),
            &trace,
        )
        .unwrap();
        mlx_rs::memory::clear_cache();
    }
}

fn rms_components(
    proof: &NativeProof,
    tokenizer: &core_llm::Tokenizer,
    model: &CausalLm,
    runtime: &glimmer::Runtime,
) {
    use crate::models::llama::glimmer_rms_diagnostic;
    for arm in ["stock", "vector"] {
        let output = proof.output.join(arm);
        std::fs::create_dir(&output).unwrap();
        for (name, n) in [("short", 156), ("image", 159), ("tool", 724)] {
            let case = proof.reference.case(name).unwrap();
            let request = case.request().unwrap();
            let prompt = g::Chat::for_request(&request)
                .unwrap()
                .encode(&request, tokenizer)
                .unwrap();
            assert_eq!((prompt.ids.len(), case.forced_ids.len()), (n, 5));
            let controls = (arm == "stock").then(|| scratch(proof, &format!("{name}.rms.f32le")));
            let rows = DiagnosticArm {
                proof,
                teacher: None,
                output: output.clone(),
                name,
                chunks: &[n, 1, 1, 1, 1, 1],
            };
            glimmer_rms_diagnostic::run(n, controls, || {
                observe(&rows, case, model, runtime, prompt)
            });
        }
    }
}

fn q8_components(
    proof: &NativeProof,
    tokenizer: &core_llm::Tokenizer,
    model: &CausalLm,
    runtime: &glimmer::Runtime,
) {
    use crate::models::llama::{glimmer_q8_diagnostic, glimmer_q8_equations};
    use std::io::Write;
    const CASES: [(&str, &[usize]); 2] = [
        ("short", &[156, 1, 1, 1, 1, 1]),
        ("window", &[2048, 313, 1, 1, 1, 1, 1, 1]),
    ];
    let estimate = runtime.admission.unwrap();
    let extra = proof.plan["q8_control"]["extra_bytes"].as_u64().unwrap();
    assert_eq!(extra, 1 << 30);
    assert!(
        estimate.required_bytes + estimate.working_room_bytes + extra
            <= proof.plan["policy"]["childFootprintCapBytes"]
                .as_u64()
                .unwrap()
    );
    let equations = proof.request["policy"] == "glimmer-q8-equations-mlx-cv-v1";
    let arms = if equations {
        glimmer_q8_equations::ARMS
    } else {
        &["stock", "wide"]
    };
    for &arm in arms {
        let output = proof.output.join(arm);
        std::fs::create_dir(&output).unwrap();
        for (name, chunks) in CASES {
            let case = proof.reference.case(name).unwrap();
            let request = case.request().unwrap();
            let prompt = g::Chat::for_request(&request)
                .unwrap()
                .encode(&request, tokenizer)
                .unwrap();
            assert!(prompt.media.is_empty());
            let rows = DiagnosticArm {
                proof,
                teacher: None,
                output: output.clone(),
                name,
                chunks,
            };
            let forward = || observe(&rows, case, model, runtime, prompt);
            if equations {
                let controls = glimmer_q8_equations::run(chunks, arm, forward);
                scratch(proof, &format!("{arm}/{name}.trace"))
                    .write_all(&controls)
                    .unwrap();
            } else {
                let controls = glimmer_q8_diagnostic::run(chunks, arm == "wide", forward);
                if arm == "wide" {
                    assert!(controls.is_empty());
                } else {
                    scratch(proof, &format!("{name}.projections"))
                        .write_all(&controls)
                        .unwrap();
                }
            }
            mlx_rs::memory::clear_cache();
        }
    }
}

/// Seeded codes of a packed `[n, k]` matrix.
fn q8_words(n: i32, k: i32) -> Array {
    let words: Vec<u32> = (0..(n * k / 4) as u32)
        .map(|i| i.wrapping_mul(0x9e37_79b1) ^ (i >> 7))
        .collect();
    Array::from_slice(&words, &[n, k / 4])
}

/// A verified two-row block, and a group of two, three or four sequences, must
/// repeat its one-token steps bit for bit. Dense operands have the real `o` and
/// `down` shapes; every operand is seeded noise. The printed count shows how
/// far the batched products are from those steps.
fn verify_q8_rows() -> crate::Result<()> {
    use mlx_layers::{
        attention::{AttentionOp, AttnMask},
        exec_policy::Unfinished,
        glimmer_q8::{decoder_projection, one_row, prefill_projection, PRODUCTS_AHEAD},
        AdaptableLinear, Projection, QuantizedLinear,
    };
    use mlx_rs::ops::{concatenate_axis, indexing::TryIndexOp};
    const BF16: Dtype = Dtype::Bfloat16;
    let seed = std::cell::Cell::new(0);
    let noise = |shape: &[i32], dtype: Dtype| -> crate::Result<Array> {
        seed.set(seed.get() + 1);
        let key = mlx_rs::random::key(seed.get())?;
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?.as_dtype(dtype)?;
        x.eval()?;
        Ok(x)
    };
    let check = |name: &str, block: &Array, steps: &[Array], batched: &Array, axis: i32| {
        let bits = |a: &Array| -> crate::Result<Vec<u32>> {
            Ok(to_f32_host(a)?.iter().map(|x| x.to_bits()).collect())
        };
        let steps = concatenate_axis(&steps.iter().collect::<Vec<_>>(), axis)?;
        assert_eq!(block.shape(), steps.shape(), "{name}");
        let (block, steps, batched) = (bits(block)?, bits(&steps)?, bits(batched)?);
        let differ = |a: &[u32]| a.iter().zip(&steps).filter(|(a, b)| a != b).count();
        assert!(steps.iter().all(|x| f32::from_bits(*x).is_finite()));
        assert_eq!(differ(&block), 0, "{name}: a verified row left its step");
        println!(
            "Glimmer Q8 {name}: exact; the other route differs in {} of {}",
            differ(&batched),
            steps.len()
        );
        crate::Result::Ok(())
    };

    let mut ahead = Unfinished::new(PRODUCTS_AHEAD);
    let hidden = g::HIDDEN_SIZE as i32;
    let (heads, inter) = (4096, 19_968);
    let dense = |n: i32, k: i32| noise(&[n, k], BF16);
    let affine = |n: i32| -> crate::Result<[Array; 3]> {
        Ok([
            q8_words(n, hidden),
            dense(n, hidden / 32)?,
            dense(n, hidden / 32)?,
        ])
    };
    let [words, scales, biases] = affine(heads)?;
    let lora = |mut base: AdaptableLinear, n: i32, k: i32| -> crate::Result<Projection> {
        base.push_peft_lora_fp32(
            noise(&[k, 16], Dtype::Float32)?,
            noise(&[16, n], Dtype::Float32)?,
            1.,
        );
        Ok(Projection::Adapted(Box::new(base)))
    };
    let bare = |weight| Projection::Dense { weight, bias: None };
    let sequences = |x: &Array, range: std::ops::Range<i32>| x.try_index((range, .., ..));
    for (name, p, k) in [
        ("o", bare(dense(hidden, heads)?), heads),
        ("down", bare(dense(hidden, inter)?), inter),
        (
            "o with LoRA",
            lora(
                AdaptableLinear::dense(dense(hidden, heads)?, None),
                hidden,
                heads,
            )?,
            heads,
        ),
        (
            "q with LoRA",
            lora(
                AdaptableLinear::from_quantized_parts(
                    words.clone(),
                    scales.clone(),
                    biases.clone(),
                    None,
                    32,
                    8,
                ),
                heads,
                hidden,
            )?,
            hidden,
        ),
    ] {
        let x = noise(&[1, 2, k], BF16)?;
        let step =
            |row| -> crate::Result<Array> { Ok(decoder_projection(&p, &one_row(&x, row)?)?) };
        check(
            name,
            &decoder_projection(&p, &x)?,
            &[step(0)?, step(1)?],
            &prefill_projection(&p, &x, &mut ahead)?,
            1,
        )?;
        let x = noise(&[4, 1, k], BF16)?;
        let steps = (0..4)
            .map(|i| Ok(decoder_projection(&p, &sequences(&x, i..i + 1)?)?))
            .collect::<crate::Result<Vec<_>>>()?;
        for group in 2..=4 {
            let x = sequences(&x, 0..group)?;
            check(
                &format!("{name}, group of {group}"),
                &decoder_projection(&p, &x)?,
                &steps[..group as usize],
                &prefill_projection(&p, &x, &mut ahead)?,
                0,
            )?;
        }
    }

    let head = Projection::Quantized(QuantizedLinear::from_stored(
        words, scales, biases, 32, 8, None, BF16,
    )?);
    // The first piece of a prompt, and short last ones. A piece repeats its bits
    // wherever its rows lie in a buffer, and with or without a wait after each product.
    for rows in [1, 57, 128] {
        let x = noise(&[1, rows + 3, hidden], BF16)?;
        let inside = x.try_index((.., 3.., ..))?;
        let alone = Array::from_slice(&to_f32_host(&inside)?, &[1, rows, hidden]).as_dtype(BF16)?;
        check(
            &format!("packed prefill piece of {rows}"),
            &prefill_projection(&head, &inside, &mut ahead)?,
            &[prefill_projection(&head, &alone, &mut Unfinished::new(0))?],
            &decoder_projection(&head, &alone)?,
            1,
        )?;
    }
    // A chain of large products has the same bits while the one before is unfinished.
    let [words, scales, biases] = affine(hidden)?;
    let square = Projection::Quantized(QuantizedLinear::from_stored(
        words, scales, biases, 32, 8, None, BF16,
    )?);
    let x = noise(&[1, 512, hidden], BF16)?;
    let chain = |ahead| -> crate::Result<Array> {
        let mut unfinished = Unfinished::new(ahead);
        let mut x = x.clone();
        for _ in 0..5 {
            x = prefill_projection(&square, &x, &mut unfinished)?;
        }
        x.eval()?;
        Ok(x)
    };
    let waited = chain(0)?;
    for _ in 0..4 {
        let ahead = chain(PRODUCTS_AHEAD)?;
        check(
            "chain of five products",
            &ahead,
            std::slice::from_ref(&waited),
            &waited,
            1,
        )?;
    }
    drop(square);
    // The head takes the same route.
    let x = noise(&[4, 1, hidden], BF16)?;
    let steps = (0..4)
        .map(|i| Ok(decoder_projection(&head, &sequences(&x, i..i + 1)?)?))
        .collect::<crate::Result<Vec<_>>>()?;
    for rows in 2..=4 {
        let group = sequences(&x, 0..rows)?;
        for (name, x) in [
            ("block", group.transpose_axes(&[1, 0, 2])?),
            ("group", group.clone()),
        ] {
            check(
                &format!("head, {name} of {rows}"),
                &decoder_projection(&head, &x)?.reshape(&[rows, 1, heads])?,
                &steps[..rows as usize],
                &prefill_projection(&head, &x, &mut ahead)?,
                0,
            )?;
        }
    }

    // A full local window, whose later row drops one key, and a global prefix
    // that crosses the 4096-key kernels between its two rows.
    let window = 2048;
    for (name, cached, mask, dropped) in [
        (
            "local attention",
            window - 1,
            AttnMask::SlidingCausal { window },
            1,
        ),
        ("global attention", 4095, AttnMask::Causal, 0),
    ] {
        let q = noise(&[1, 32, 2, 128], BF16)?;
        let keys = [1, 2, cached + 2, 128];
        let (k, v) = (noise(&keys, BF16)?, noise(&keys, BF16)?);
        let attend = |q: &Array, k: &Array, v: &Array, by_row| {
            let scale = 1. / 128f32.sqrt();
            AttentionOp::attend_grouped_fp32(q, k, v, scale, mask, by_row, || Ok(()))
        };
        let step = |row: i32| -> crate::Result<Array> {
            let seen = |a: &Array| a.try_index((.., .., dropped * row..cached + row + 1, ..));
            let q = q.try_index((.., .., row..row + 1, ..))?;
            Ok(attend(&q, &seen(&k)?, &seen(&v)?, false)?)
        };
        check(
            name,
            &attend(&q, &k, &v, true)?,
            &[step(0)?, step(1)?],
            &attend(&q, &k, &v, false)?,
            2,
        )?;
    }
    mlx_rs::memory::clear_cache();

    verify_layers(Mode::MlxQ8)
}

/// Every projection of a full-size layer: q, k, v, gate, o, MLP gate, up, down.
/// Blocks and groups must repeat the lone steps of a build that decodes by row.
pub(in crate::provider) fn verify_layers(mode: Mode) -> crate::Result<()> {
    use crate::models::llama::glimmer_row_choice;
    use mlx_layers::{
        glimmer_int4::Packed, AdaptableLinear, NativeProjection, Projection, QuantizedLinear,
    };
    const BF16: Dtype = Dtype::Bfloat16;
    let seed = std::cell::Cell::new(100);
    let noise = |shape: &[i32], dtype: Dtype| -> crate::Result<Array> {
        seed.set(seed.get() + 1);
        let key = mlx_rs::random::key(seed.get())?;
        let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?.as_dtype(dtype)?;
        x.eval()?;
        Ok(x)
    };
    let hidden = g::HIDDEN_SIZE as i32;
    let (heads, inter) = (4096, 19_968);
    let dense = |n: i32, k: i32| noise(&[n, k], BF16);
    let affine = |n: i32| -> crate::Result<[Array; 3]> {
        Ok([
            q8_words(n, hidden),
            dense(n, hidden / 32)?,
            dense(n, hidden / 32)?,
        ])
    };
    let lora = |mut base: AdaptableLinear, n: i32, k: i32| -> crate::Result<Projection> {
        base.push_peft_lora_fp32(
            noise(&[k, 16], Dtype::Float32)?,
            noise(&[16, n], Dtype::Float32)?,
            1.,
        );
        Ok(Projection::Adapted(Box::new(base)))
    };
    let kv = (g::KV_HEADS * g::HEAD_DIM) as i32;
    let int4 = |n, k| -> crate::Result<Option<Packed>> {
        let Mode::Int4 { activation, .. } = mode else {
            return Ok(None);
        };
        glimmer_row_choice::int4(activation, [n, k], noise).map(Some)
    };
    let packed = |n| {
        let operand = match mode {
            Mode::Int4 { .. } => Vec::new(),
            Mode::MlxQ8 => affine(n)?.to_vec(),
            _ => vec![dense(n, hidden)?],
        };
        Ok((n, hidden, operand, int4(n, hidden)?))
    };
    let plain = |k| {
        let int4 = int4(hidden, k)?;
        let operand = if int4.is_some() {
            Vec::new()
        } else {
            vec![dense(hidden, k)?]
        };
        Ok((hidden, k, operand, int4))
    };
    type Operand = (i32, i32, Vec<Array>, Option<Packed>);
    let operands: Vec<crate::Result<Operand>> = vec![
        packed(heads),
        packed(kv),
        packed(kv),
        packed(heads),
        plain(heads),
        packed(inter),
        packed(inter),
        plain(inter),
    ];
    let operands = operands.into_iter().collect::<crate::Result<Vec<_>>>()?;
    for adapted in [false, true] {
        for local in [true, false] {
            let projections = operands
                .iter()
                .map(|(n, k, operand, int4)| -> crate::Result<Projection> {
                    if let Some(p) = int4 {
                        let p = NativeProjection::GlimmerInt4(Box::new(p.clone()));
                        return if adapted {
                            lora(AdaptableLinear::from_native(p), *n, *k)
                        } else {
                            Ok(Projection::Native(p))
                        };
                    }
                    let operand = operand.clone();
                    Ok(match (<[Array; 3]>::try_from(operand), adapted) {
                        (Ok([w, s, b]), true) => {
                            let base = AdaptableLinear::from_quantized_parts(w, s, b, None, 32, 8);
                            lora(base, *n, *k)?
                        }
                        (Ok([w, s, b]), false) => {
                            let q = QuantizedLinear::from_stored(w, s, b, 32, 8, None, BF16)?;
                            Projection::Quantized(q)
                        }
                        (Err(w), true) => lora(AdaptableLinear::dense(w[0].clone(), None), *n, *k)?,
                        (Err(w), false) => Projection::Dense {
                            weight: w[0].clone(),
                            bias: None,
                        },
                    })
                })
                .collect::<crate::Result<Vec<_>>>()?;
            let name = format!(
                "{mode:?} {} layer{}",
                if local { "local" } else { "global" },
                if adapted { " with LoRA" } else { "" }
            );
            crate::primitives::nn::lone_rsqrt::on_cpu(|| {
                glimmer_row_choice::compare_group(
                    &name,
                    mode,
                    projections.try_into().expect("eight projections"),
                    local,
                    |shape| noise(shape, BF16),
                )
            })?;
        }
    }
    drop(operands);
    mlx_rs::memory::clear_cache();
    Ok(())
}

/// Manual device witnesses only. Detect BF16 rounding of the decoded
/// weight, and BF16 or TF32 rounding of the probability before the V dot.
pub(in crate::provider) fn verify_q8_rounding() -> crate::Result<()> {
    use mlx_layers::attention::{AttentionOp, AttnMask};
    use mlx_layers::prompt_attention::count_launches;
    use mlx_rs::ops::indexing::TryIndexOp as _;
    let bf = |v: &[f32], shape: &[i32]| Array::from_slice(v, shape).as_dtype(Dtype::Bfloat16);
    // Codes 0,1 give 1 and 1 + 2^-12, identical after BF16 or TF32 rounding.
    let matrix = mlx_layers::Projection::Quantized(mlx_layers::QuantizedLinear::from_stored(
        Array::from_slice(&vec![0x100u32; 256 * 128], &[256, 128]),
        bf(&vec![1. / 4096.; 256 * 16], &[256, 16])?,
        bf(&vec![1.; 256 * 16], &[256, 16])?,
        32,
        8,
        None,
        Dtype::Bfloat16,
    )?);
    let mut x = [0.; 512];
    x[..2].copy_from_slice(&[1., -1.]);
    for rows in [1, 2, 128, 2049] {
        let input = bf(&x.repeat(rows), &[1, rows as i32, 512])?;
        let y = mlx_layers::glimmer_q8::decoder_projection(&matrix, &input)?;
        assert_eq!(to_f32_host(&y)?, vec![-1. / 4096.; rows * 256]);
    }

    // Two batches with opposite signs. Group zero sees the first key,
    // group one the last. The second query attends the entire prefix.
    let q = bf(&vec![0.; 2 * 32 * 2 * 128], &[2, 32, 2, 128])?;
    let k = bf(&vec![0.; 2 * 2 * 9 * 128], &[2, 2, 9, 128])?;
    let mut v = vec![0.; 2 * 2 * 9 * 128];
    for b in 0..2 {
        let sign = if b == 0 { 1. } else { -1. };
        let offset = b * 18 * 128;
        v[offset..offset + 128].fill(sign * 1.0703125);
        v[offset + 17 * 128..offset + 18 * 128].fill(sign * 5.);
    }
    let v = bf(&v, k.shape())?;
    let mut mask = [0.; 2 * 2 * 9];
    for row in mask.chunks_exact_mut(9) {
        row[0] = -1e30;
    }
    let padding = bf(&mask, &[2, 1, 2, 9])?;
    for (mask, expected) in [
        (
            AttnMask::Causal,
            [[1.0703125 / 8., 244. / 2048.], [0., 142. / 256.]],
        ),
        (
            AttnMask::SlidingCausal { window: 3 },
            [[0., 0.], [0., 213. / 128.]],
        ),
        (AttnMask::Additive(&padding), [[0., 0.], [5. / 8., 5. / 8.]]),
    ] {
        for by_row in [false, true] {
            let out = AttentionOp::attend_grouped_fp32(&q, &k, &v, 1., mask, by_row, || Ok(()))?;
            let data = to_f32_host(&out)?;
            assert_eq!(out.shape(), q.shape());
            for (index, row) in data.chunks_exact(128).enumerate() {
                let sign = if index < 64 { 1. } else { -1. };
                let value = sign * expected[(index / 32) % 2][index % 2];
                assert!(row.iter().all(|x| *x == value));
            }
        }
        // A prompt piece rounds as they do. It holds one sequence.
        if mask.as_array().is_some() {
            continue;
        }
        for b in 0..2i32 {
            let one = |a: &Array| a.try_index((b..b + 1, .., .., ..));
            let (q, k, v) = (one(&q)?, one(&k)?, one(&v)?);
            let (out, launches) = count_launches(None, || {
                AttentionOp::attend_prompt(&q, &k, &v, 1., mask, || Ok(()))
            });
            let out = out?;
            assert_eq!(launches, 1, "the prompt kernel did not run");
            let sign = if b == 0 { 1. } else { -1. };
            for (index, row) in to_f32_host(&out)?.chunks_exact(128).enumerate() {
                let value = sign * expected[index / 32][index % 2];
                assert!(row.iter().all(|x| *x == value));
            }
        }
    }
    verify_prompt_pieces()?;
    verify_widened_blocks()?;
    crate::models::llama::glimmer_row_choice::verify()?;
    verify_q8_rows()?;
    println!("Glimmer Q8 packed projection, FP32 grouped attention and mask rounding verified");
    Ok(())
}

pub(super) fn seeded_normal(shape: &[i32], seed: u64) -> crate::Result<Array> {
    let key = mlx_rs::random::key(seed)?;
    Ok(mlx_rs::random::normal::<f32>(
        shape,
        None,
        None,
        Some(&key),
    )?)
}

/// The longest context, whose last rows take a launch for each block of 32.
pub(super) const LONGEST: i32 = g::MAX_POSITION_EMBEDDINGS as i32;
/// `(rows, keys, sliding window, launches)` of the prompt pieces checked on ordinary values.
const PROMPT_PIECES: [(i32, i32, bool, u64); 7] = [
    (1, 129, false, 1),
    (384, 512, false, 1),
    (265, 2047 + 265, true, 1),
    (512, 2047 + 512, true, 1),
    (265, 17_161, false, 1),
    (512, 17_408, false, 2),
    (64, LONGEST, false, 2),
];

/// A prompt piece reads its K/V in place. Neither the buffer that holds them nor keys that no row sees
/// nor the number of launches may change its bits, and its sums are those of FP64.
fn verify_prompt_pieces() -> crate::Result<()> {
    use mlx_layers::attention::{AttentionOp, AttnMask};
    use mlx_layers::prompt_attention::count_launches;
    use mlx_rs::memory::{get_active_memory, get_peak_memory, reset_peak_memory};
    use mlx_rs::ops::indexing::TryIndexOp as _;
    let bf = |v: &[f32], shape: &[i32]| Array::from_slice(v, shape).as_dtype(Dtype::Bfloat16);
    let seed = std::cell::Cell::new(200);
    let normal = |shape: &[i32]| -> crate::Result<Array> {
        seed.set(seed.get() + 1);
        let a = seeded_normal(shape, seed.get())?.as_dtype(Dtype::Bfloat16)?;
        a.eval()?;
        mlx_rs::memory::clear_cache();
        Ok(a)
    };
    let window = g::SLIDING_WINDOW as i32;
    let whole_peak = std::cell::Cell::new(0);
    for (rows, keys, sliding, launches) in PROMPT_PIECES {
        whole_peak.set(0);
        reset_peak_memory();
        let mask = match sliding {
            true => AttnMask::SlidingCausal { window },
            false => AttnMask::Causal,
        };
        let [before, after] = [77, 256];
        let q = normal(&[1, 32, rows, 128])?;
        let whole = [1, 2, before + keys + after, 128];
        let (k, v) = (normal(&whole)?, normal(&whole)?);
        let run = |from: i32, copy: bool, pairs: Option<usize>, launches: u64| {
            let held = |a: &Array| -> crate::Result<Array> {
                let a = a.try_index((.., .., from..before + keys, ..))?;
                Ok(if copy { a.add(bf(&[0.], &[1])?)? } else { a })
            };
            let (k, v) = (held(&k)?, held(&v)?);
            mlx_rs::Array::eval(&k)?;
            mlx_rs::Array::eval(&v)?;
            let before = get_active_memory();
            whole_peak.set(get_peak_memory().max(whole_peak.get()));
            reset_peak_memory();
            let start = std::time::Instant::now();
            let (out, found) = count_launches(pairs, || {
                AttentionOp::attend_prompt(&q, &k, &v, PROMPT_SCALE, mask, || Ok(()))
            });
            let out = out?;
            out.eval()?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(found, launches, "launches of {rows} rows of {keys} keys");
            // The kernel copies no key. It has its result, the parts that several launches join, and a few
            // small arrays and page ends.
            let extra = get_peak_memory().saturating_sub(before);
            let result = out.nbytes();
            assert!(
                extra <= 2 * result + (1 << 20),
                "{rows} of {keys} keys took {extra} bytes for a result of {result}"
            );
            crate::Result::Ok((out, ms))
        };
        let host = |(a, _): (Array, f64)| to_f32_host(&a);
        let (out, _) = run(before, false, None, launches)?;
        let view = to_f32_host(&out)?;
        let name = format!("{rows} of {keys} keys");
        let copy = run(before, true, None, launches)?;
        assert_eq!(view, host(copy)?, "{name} in their own buffer");
        if sliding {
            let older = run(0, false, None, launches)?;
            assert_eq!(view, host(older)?, "{name} after older ones");
        }
        // One launch, unless that would hold the GPU for long, and one for each block of rows.
        if keys < LONGEST {
            let one = run(before, false, Some(usize::MAX), 1)?;
            assert_eq!(view, host(one)?, "{name} in one launch");
        }
        let blocks = (rows as u64).div_ceil(32);
        let split = run(before, false, Some(1), blocks)?;
        assert_eq!(view, host(split)?, "{name} in {blocks} launches");
        // The kernel is built and the operands are in memory by now.
        let mut times = Vec::new();
        for _ in 0..3 {
            let (again, ms) = run(before, false, None, launches)?;
            assert_eq!(view, to_f32_host(&again)?, "{name} again");
            times.push(ms);
        }
        times.sort_by(f64::total_cmp);

        let seen = |a: &Array| a.try_index((.., .., before..before + keys, ..));
        let (k, v) = (seen(&k)?, seen(&v)?);
        // The rows of the longest case have a million keys each, so it checks fewer heads.
        let heads = if keys < LONGEST { 1 } else { 8 };
        let exact = fp64_rows(&q, &k, &v, sliding.then_some(window), heads)?;
        let kernel = beyond_fp64(&exact, &out)?;
        // MLX's own attention. On the M5's own path its products of several rows keep less than FP32
        // precision, and the comparison must see that. One row takes MLX's kernel for one row, and an
        // older Mac has only FP32 products, so nothing is asked of those.
        let fused = AttentionOp::attend_llm(&q, &k, &v, PROMPT_SCALE, mask)?;
        let fused = beyond_fp64(&exact, &fused)?;
        println!(
            "Glimmer Q8 prompt kernel: {name}: {:.2} ms in {launches} launches ({:.2} to {:.2}); \
             beyond FP64 {:.3} of the limit ({}), MLX's fused attention {:.3}; \
             MLX's peak in this case {:.2} GB",
            times[1],
            times[0],
            times[2],
            kernel.worst,
            kernel.summary(),
            fused.worst,
            get_peak_memory().max(whole_peak.get()) as f64 / 1e9
        );
        assert!(
            kernel.worst <= 1.,
            "{name}: {:.3} at {:?}",
            kernel.worst,
            kernel.worst_location
        );
        if rows > 1 && super::app_build::accelerator() {
            assert!(
                fused.worst > 1.,
                "{name}: the comparison accepts reduced products: {:.3}",
                fused.worst
            );
        }
        mlx_rs::memory::clear_cache();
    }
    Ok(())
}

pub(super) const PROMPT_SCALE: f32 = 0.0884;

/// The FP64 attention of one row and head, and how far the kernel's FP32 result may be from each value.
pub(super) struct Fp64Row {
    pub(super) head: i32,
    pub(super) row: i32,
    pub(super) exact: [f64; 128],
    pub(super) limit: [f64; 128],
}

/// Three rows of every `step`th head.
///
/// The limit follows from the kernel's arithmetic and from the operands. No measured error is in it.
/// One FP32 rounding of `x` is taken as an independent error, uniform in `u|x|` with `u = 2^-24`, so its
/// variance is `(ux)^2 / 3`. With `w` for a key's weight relative to the peak, `W` for their sum and `y`
/// for the result, the variances of a value add up as follows:
///
/// 1. A score is 128 chained products and sums. Their partial sums `p` give it the variance
///    `u^2/3 * scale^2 * sum(p^2)`, and the scaling at most `(2us)^2`. The subtraction of the peak gives
///    `(u(s - peak))^2 / 3`. For `exp2` 4 units in the last place, `8u`, are assumed. An error `e` of a
///    score moves the result by `w e (v - y) / W`. The random V do not depend on the scores, so these
///    errors add as independent ones.
/// 2. The sum of `w v` is rounded after each key: `u^2/3 * sum(S^2) / W^2` over its partial sums `S`.
///    For random operands that is about `keys / 6 * (uy)^2`, and it dominates long pieces.
/// 3. The sum of `w` is rounded after each block of 16 keys, and the division once.
/// 4. A new peak rescales the sums so far by one `exp2`, again with an error of at most `8u`.
///
/// The limit is 6 standard deviations. Relative to a row's RMS it is about 4e-6 at 129 keys, 2e-5 at
/// 17,161 and 1.3e-4 at 1,048,576.
pub(super) fn fp64_rows(
    q: &Array,
    k: &Array,
    v: &Array,
    window: Option<i32>,
    step: usize,
) -> crate::Result<Vec<Fp64Row>> {
    use mlx_rs::ops::indexing::TryIndexOp as _;
    const U: f64 = 1. / (1u32 << 24) as f64;
    const THIRD: f64 = U * U / 3.;
    const EXP2: f64 = 64. * THIRD;
    let scale = f64::from(PROMPT_SCALE);
    let (rows, keys) = (q.shape()[2], k.shape()[2]);
    if step == 0 || rows <= 0 || keys < rows {
        return Err(crate::Error::Msg(format!(
            "invalid FP64 sampling geometry: rows={rows}, keys={keys}, step={step}"
        )));
    }
    let checked: std::collections::BTreeSet<_> = [0, rows / 3, rows - 1].into();
    let mut found = Vec::new();
    for group in 0..2 {
        let of = |a: &Array| to_f32_host(&a.try_index((0, group, .., ..))?);
        let (k, v) = (of(k)?, of(v)?);
        for head in (16 * group..16 * (group + 1)).step_by(step) {
            for &row in &checked {
                let q = to_f32_host(&q.try_index((0, head, row, ..))?)?;
                let end = (keys - rows + row + 1) as usize;
                let first = window.map_or(0, |w| end.saturating_sub(w as usize));
                // Each score and the variance of its products.
                let scores: Vec<(f64, f64)> = k[first * 128..end * 128]
                    .chunks_exact(128)
                    .map(|k| {
                        let (mut p, mut squares) = (0f64, 0f64);
                        for (a, b) in q.iter().zip(k) {
                            p += f64::from(*a) * f64::from(*b);
                            squares += p * p;
                        }
                        let s = p * scale;
                        let scaling = 2. * U * s;
                        (s, THIRD * scale * scale * squares + scaling * scaling)
                    })
                    .collect();
                let top = scores.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
                let (mut mass, mut masses, mut errors) = (0f64, 0f64, 0f64);
                let [mut sum, mut sums, mut linear, mut square] = [[0f64; 128]; 4];
                let (mut peak, mut peaks) = (f64::NEG_INFINITY, Vec::new());
                let mut at = first;
                while at < end {
                    // The kernel's blocks of keys start at multiples of 16.
                    let next = (at / 16 * 16 + 16).min(end);
                    let block = &scores[at - first..next - first];
                    let most = block.iter().map(|s| s.0).fold(peak, f64::max);
                    if most > peak {
                        peaks.push((mass, sum));
                        peak = most;
                    }
                    for ((s, variance), v) in block.iter().zip(v[at * 128..].chunks_exact(128)) {
                        let w = (s - top).exp();
                        let e = w * w * (variance + EXP2 + THIRD * (s - top) * (s - top));
                        mass += w;
                        errors += e;
                        for j in 0..128 {
                            let v = f64::from(v[j]);
                            sum[j] += w * v;
                            sums[j] += sum[j] * sum[j];
                            linear[j] += e * v;
                            square[j] += e * v * v;
                        }
                    }
                    masses += mass * mass;
                    at = next;
                }
                let exact = sum.map(|s| s / mass);
                let limit = std::array::from_fn(|j| {
                    let y = exact[j];
                    let scores = square[j] - 2. * y * linear[j] + y * y * errors;
                    let rescaled: f64 = peaks.iter().map(|(m, s)| (s[j] - y * m).powi(2)).sum();
                    let total = scores + THIRD * (sums[j] + y * y * masses) + EXP2 * rescaled;
                    6. * (total / (mass * mass) + THIRD * y * y).sqrt()
                });
                found.push(Fp64Row {
                    head,
                    row,
                    exact,
                    limit,
                });
            }
        }
    }
    Ok(found)
}

/// Result of comparing sampled attention rows against their FP64 references and limits.
#[derive(Debug, Clone)]
pub(super) struct BeyondReport {
    pub(super) worst: f64,
    pub(super) worst_location: (i32, i32, usize),
    pub(super) sampled_rows: usize,
    pub(super) heads: Vec<i32>,
    pub(super) rows: Vec<i32>,
}

impl BeyondReport {
    pub(super) fn summary(&self) -> String {
        format!(
            "{} sampled rows (heads {:?}, rows {:?})",
            self.sampled_rows, self.heads, self.rows
        )
    }
}

/// How far `out` is from the FP64 values beyond what its one rounding to BF16 explains, in units of the
/// limit. Refuses empty row sets, missing or out-of-bounds observations, and nonfinite values or limits.
pub(super) fn beyond_fp64(rows: &[Fp64Row], out: &Array) -> crate::Result<BeyondReport> {
    use mlx_rs::ops::indexing::TryIndexOp as _;
    if rows.is_empty() {
        return Err(crate::Error::Msg(
            "missing required attention observations: no sampled rows provided".into(),
        ));
    }
    let shape = out.shape();
    if shape.len() != 4 || shape[0] < 1 || shape[3] != 128 {
        return Err(crate::Error::Msg(format!(
            "unexpected attention output shape {shape:?}: expected [batch>=1, heads, rows, 128]"
        )));
    }
    let (num_heads, num_rows) = (shape[1], shape[2]);
    let mut worst = 0f64;
    let mut worst_location = (rows[0].head, rows[0].row, 0usize);
    let mut heads = std::collections::BTreeSet::new();
    let mut row_indices = std::collections::BTreeSet::new();
    for r in rows {
        if r.head < 0 || r.head >= num_heads || r.row < 0 || r.row >= num_rows {
            return Err(crate::Error::Msg(format!(
                "missing required attention observation at head {} row {} for output shape {shape:?}",
                r.head, r.row
            )));
        }
        heads.insert(r.head);
        row_indices.insert(r.row);
        let slice = to_f32_host(&out.try_index((0, r.head, r.row, ..))?)?;
        let (row_worst, col) = r.beyond_located(&slice)?;
        if row_worst > worst {
            worst = row_worst;
            worst_location = (r.head, r.row, col);
        }
    }
    Ok(BeyondReport {
        worst,
        worst_location,
        sampled_rows: rows.len(),
        heads: heads.into_iter().collect(),
        rows: row_indices.into_iter().collect(),
    })
}

impl Fp64Row {
    /// [`beyond_fp64`] for the 128 BF16 values of this row.
    /// Rejects nonfinite outputs, BF16-overflowing outputs, nonfinite reference values, and
    /// nonfinite or negative limits before BF16 rounding and maximum reduction.
    pub(super) fn beyond(&self, out: &[f32]) -> crate::Result<f64> {
        Ok(self.beyond_located(out)?.0)
    }

    /// Like [`Self::beyond`], also returning the column index of the worst ratio.
    pub(super) fn beyond_located(&self, out: &[f32]) -> crate::Result<(f64, usize)> {
        use half::bf16;
        if out.len() != 128 {
            return Err(crate::Error::Msg(format!(
                "missing required attention observation at head {} row {}: expected 128 values, got {}",
                self.head,
                self.row,
                out.len()
            )));
        }
        let mut worst = 0f64;
        let mut worst_col = 0usize;
        for (col, ((&raw, exact), limit)) in out.iter().zip(self.exact).zip(self.limit).enumerate()
        {
            if !raw.is_finite() {
                return Err(crate::Error::Msg(format!(
                    "nonfinite attention output at head {} row {} col {}: {raw}",
                    self.head, self.row, col
                )));
            }
            let rounded = bf16::from_f32(raw);
            if !rounded.is_finite() {
                return Err(crate::Error::Msg(format!(
                    "attention output overflows BF16 at head {} row {} col {}: {raw}",
                    self.head, self.row, col
                )));
            }
            if !exact.is_finite() {
                return Err(crate::Error::Msg(format!(
                    "nonfinite FP64 reference value at head {} row {} col {}: {exact}",
                    self.head, self.row, col
                )));
            }
            if !limit.is_finite() || limit < 0.0 {
                return Err(crate::Error::Msg(format!(
                    "invalid attention limit at head {} row {} col {}: {limit}",
                    self.head, self.row, col
                )));
            }
            let value = f64::from(raw);
            let bits = rounded.to_bits();
            let half = |neighbor: u16| (f64::from(bf16::from_bits(neighbor)) - value).abs() / 2.;
            let mag = bits & 0x7fff;
            let edge = if mag == 0 {
                f64::from(bf16::from_bits(1)) / 2.
            } else if mag == 0x7f7f {
                // Both sides of ±bf16::MAX have the same half-ULP (2^119); bits + 1 would be infinity.
                half(bits - 1)
            } else if (value > 0.0 && exact < value) || (value < 0.0 && exact > value) {
                half(bits - 1)
            } else {
                half(bits + 1)
            };
            let excess = (exact - value).abs() - edge;
            if !excess.is_finite() {
                return Err(crate::Error::Msg(format!(
                    "nonfinite attention error at head {} row {} col {}: exact={exact}, value={value}",
                    self.head, self.row, col
                )));
            }
            let ratio = if excess <= 0.0 {
                0.0
            } else if limit == 0.0 {
                f64::INFINITY
            } else {
                excess / limit
            };
            if ratio > worst {
                worst = ratio;
                worst_col = col;
            }
        }
        Ok((worst, worst_col))
    }
}

/// The FP64 comparison accepts FP32 sums, rounded once. It refuses the error that MLX's fused attention
/// had on an M5 over random operands: 1.2e-4 to 1.4e-4 of the RMS at 128 to 17,161 keys (run
/// 51768275784). The limit does not use that number. The CPU takes the grouped route.
#[test]
fn prompt_pieces_are_compared_with_fp64() -> crate::Result<()> {
    use mlx_layers::attention::{AttentionOp, AttnMask};
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let bf = |a: Array| a.as_dtype(Dtype::Bfloat16);
        let q = seeded_normal(&[1, 32, 40, 128], 1)?;
        let k = bf(seeded_normal(&[1, 2, 100, 128], 2)?)?;
        let v = bf(seeded_normal(&[1, 2, 100, 128], 3)?)?;
        let sliding = (AttnMask::SlidingCausal { window: 30 }, Some(30));
        for ((mask, window), spread) in [
            ((AttnMask::Causal, None), 1.),
            ((AttnMask::Causal, None), 8.),
            (sliding, 1.),
            (sliding, 8.),
        ] {
            let q = bf(q.multiply(Array::from_f32(spread))?)?;
            let exact = fp64_rows(&q, &k, &v, window, 1)?;
            let out = AttentionOp::attend_prompt(&q, &k, &v, PROMPT_SCALE, mask, || Ok(()))?;
            let found = beyond_fp64(&exact, &out)?;
            assert!(found.worst <= 1., "{found:?}");
            assert_eq!(found.sampled_rows, exact.len());
            assert_eq!(found.rows, vec![0, 40 / 3, 39]);
            let wide = |a: &Array| a.as_dtype(Dtype::Float32);
            let sums =
                AttentionOp::attend_llm(&wide(&q)?, &wide(&k)?, &wide(&v)?, PROMPT_SCALE, mask)?;
            let rms = sums.square()?.mean_axis(-1, true)?.sqrt()?;
            let error = seeded_normal(sums.shape(), 4)?
                .multiply(Array::from_f32(1.2e-4))?
                .multiply(&rms)?;
            let found = beyond_fp64(&exact, &bf(sums.add(&error)?)?)?;
            assert!(found.worst > 1., "{found:?}");
        }
        Ok(())
    })
}

#[test]
fn fp64_beyond_rejects_nonfinite_values_and_missing_observations() -> crate::Result<()> {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let base = Fp64Row {
            head: 7,
            row: 13,
            exact: [1.0; 128],
            limit: [1e-4; 128],
        };

        // Single NaN, all-NaN row, +inf, -inf, and BF16-overflowing finite output fail with location.
        let mut one_nan = [1.0f32; 128];
        one_nan[27] = f32::NAN;
        let err = base.beyond(&one_nan).unwrap_err().to_string();
        assert!(err.contains("head 7 row 13 col 27"), "{err}");

        let all_nan = [f32::NAN; 128];
        let err = base.beyond(&all_nan).unwrap_err().to_string();
        assert!(err.contains("head 7 row 13 col 0"), "{err}");

        for (label, bad) in [
            ("+inf", f32::INFINITY),
            ("-inf", f32::NEG_INFINITY),
            ("bf16 overflow", f32::MAX),
        ] {
            let mut out = [1.0f32; 128];
            out[55] = bad;
            let err = base.beyond(&out).unwrap_err().to_string();
            assert!(err.contains("head 7 row 13 col 55"), "{label}: {err}");
        }

        // Nonfinite reference values fail with location.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut row = Fp64Row {
                head: 2,
                row: 5,
                exact: [1.0; 128],
                limit: [1e-4; 128],
            };
            row.exact[18] = bad;
            let err = row.beyond(&[1.0f32; 128]).unwrap_err().to_string();
            assert!(err.contains("head 2 row 5 col 18"), "{bad}: {err}");
        }

        // Nonfinite or negative limits fail with location even when output equals exact.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-4] {
            let mut row = Fp64Row {
                head: 3,
                row: 9,
                exact: [1.0; 128],
                limit: [1e-4; 128],
            };
            row.limit[99] = bad;
            let err = row.beyond(&[1.0f32; 128]).unwrap_err().to_string();
            assert!(err.contains("head 3 row 9 col 99"), "{bad}: {err}");
        }

        // Missing or truncated observations fail with location.
        let err = base.beyond(&[1.0f32; 127]).unwrap_err().to_string();
        assert!(err.contains("head 7 row 13"), "{err}");

        let ok_tensor = Array::from_slice(&vec![1.0f32; 2 * 4 * 128], &[1, 2, 4, 128])
            .as_dtype(Dtype::Bfloat16)?;
        assert!(beyond_fp64(&[], &ok_tensor).is_err());

        let missing_row = Fp64Row {
            head: 1,
            row: 4,
            exact: [1.0; 128],
            limit: [1e-4; 128],
        };
        let err = beyond_fp64(&[missing_row], &ok_tensor)
            .unwrap_err()
            .to_string();
        assert!(err.contains("head 1 row 4"), "{err}");

        // Prefill beyond_fp64 also rejects a single NaN planted in a BF16 output tensor.
        let mut host = vec![1.0f32; 2 * 4 * 128];
        host[(1 * 4 + 2) * 128 + 31] = f32::NAN;
        let bad_tensor = Array::from_slice(&host, &[1, 2, 4, 128]).as_dtype(Dtype::Bfloat16)?;
        let target = Fp64Row {
            head: 1,
            row: 2,
            exact: [1.0; 128],
            limit: [1e-4; 128],
        };
        let err = beyond_fp64(&[target], &bad_tensor).unwrap_err().to_string();
        assert!(err.contains("head 1 row 2 col 31"), "{err}");
        Ok(())
    })
}

#[test]
fn fp64_rounding_envelope_boundaries() -> crate::Result<()> {
    use half::bf16;
    let lim = 1e-4;
    let check = |value: f32, exact: f64, limit: f64| -> crate::Result<f64> {
        let row = Fp64Row {
            head: 0,
            row: 0,
            exact: [exact; 128],
            limit: [limit; 128],
        };
        row.beyond(&[value; 128])
    };

    // Power-of-two boundary (+1.0 and -1.0): lower half-ULP is 2^-9, upper half-ULP is 2^-8.
    let lower_half = 2f64.powi(-9);
    let upper_half = 2f64.powi(-8);
    assert_eq!(check(1.0, 1.0 - lower_half, lim)?, 0.0);
    assert_eq!(check(1.0, 1.0 + upper_half, lim)?, 0.0);
    assert!(check(1.0, 1.0 - lower_half - lim * 0.99, lim)? <= 1.0);
    assert!(check(1.0, 1.0 - lower_half - lim * 1.01, lim)? > 1.0);
    assert!(check(1.0, 1.0 + upper_half + lim * 0.99, lim)? <= 1.0);
    assert!(check(1.0, 1.0 + upper_half + lim * 1.01, lim)? > 1.0);
    assert_eq!(check(-1.0, -1.0 + lower_half, lim)?, 0.0);
    assert_eq!(check(-1.0, -1.0 - upper_half, lim)?, 0.0);

    // Opposite sign uses the toward-zero neighbor (2^-9), not the away-from-zero neighbor (2^-8).
    let opp = check(1.0, -1.0, 1.0)?;
    assert_eq!(opp, 2.0 - lower_half);

    // Zero boundary: half of smallest positive BF16 subnormal.
    let zero_half = f64::from(bf16::from_bits(1)) / 2.0;
    assert_eq!(check(0.0, zero_half, lim)?, 0.0);
    assert_eq!(check(-0.0, -zero_half, lim)?, 0.0);
    assert!(check(0.0, zero_half + lim * 1.01, lim)? > 1.0);

    // ±bf16::MAX boundary: must not overflow bits+1 to infinity.
    let max_bf16 = bf16::MAX.to_f32();
    let max_f64 = f64::from(max_bf16);
    let max_half = 2f64.powi(119);
    let max_lim = 2f64.powi(116);
    assert_eq!(check(max_bf16, max_f64 + max_half, max_lim)?, 0.0);
    assert!(check(max_bf16, max_f64 + max_half + max_lim * 1.01, max_lim)? > 1.0);
    assert_eq!(check(-max_bf16, -max_f64 - max_half, max_lim)?, 0.0);
    assert!(check(-max_bf16, -max_f64 - max_half - max_lim * 1.01, max_lim)? > 1.0);

    // Zero limit: inside envelope passes (0.0), outside envelope fails (> 1.0).
    assert_eq!(check(0.0, 0.0, 0.0)?, 0.0);
    assert!(check(0.0, 1.0, 0.0)? > 1.0);
    Ok(())
}

/// A step reads its keys from a block of 256. It must repeat the products over K/V of exactly its
/// width, on both sides of the block and of the 4,096 key kernels.
fn verify_widened_blocks() -> crate::Result<()> {
    use mlx_layers::attention::{AttentionOp, AttnMask};
    let [heads, kv, dim] = [32, 2, 128];
    let seed = std::cell::Cell::new(300);
    let normal = |shape: &[i32]| -> crate::Result<Array> {
        seed.set(seed.get() + 1);
        Ok(seeded_normal(shape, seed.get())?.as_dtype(Dtype::Bfloat16)?)
    };
    for width in [1, 255, 256, 257, 2047, 2049, 4095, 4097, 19_211] {
        let q = normal(&[1, heads, 1, dim])?;
        let [k, v] = [normal(&[1, kv, width, dim])?, normal(&[1, kv, width, dim])?];
        let mask = AttnMask::Causal;
        let step = AttentionOp::attend_grouped_fp32(&q, &k, &v, 0.0884, mask, true, || Ok(()))?;
        let exact = AttentionOp::attend_gemv_fp32_post_scale_bhsd(
            &q.reshape(&[1, kv, heads / kv, dim])?,
            &k.as_dtype(Dtype::Float32)?,
            &v.as_dtype(Dtype::Float32)?,
            0.0884,
        )?;
        assert_eq!(to_f32_host(&step)?, to_f32_host(&exact)?, "{width} keys");
    }
    Ok(())
}

/// What MLX holds in whole prefills, freed buffers in its cache included, stays inside the price. The 52
/// layers have the model's shapes and share the weights of one local and one global layer. MLX gives
/// nothing back before the cache is cleared after a piece, so the sum before that is the piece's peak.
fn measure_q8_prefills() -> crate::Result<()> {
    use crate::{config::ModelConfig, models::llama::glimmer_row_choice};
    use mlx_rs::memory::{clear_cache, get_active_memory, get_cache_memory};
    let raw = include_str!("../../../../../contracts/core-llm/src/glimmer/config.json");
    let raw = serde_json::from_str(raw).unwrap();
    let cfg = ModelConfig::from_json(&raw).map_err(|e| crate::Error::Msg(e.to_string()))?;
    let model = glimmer_row_choice::q8_model(cfg.clone(), q8_words)?;
    let runtime = glimmer::Runtime::tiny_staged();
    for prompt in [1, 128, 17_161] {
        clear_cache();
        let weights = get_active_memory();
        let ids = vec![1; prompt];
        let mut cache = model.new_cache();
        let passes = runtime.passes(&model, glimmer::prefill_pieces(true, 0, prompt), 0);
        let (mut most, mut active) = (0, 0);
        let start = std::time::Instant::now();
        runtime.for_each_tile(
            &model,
            &ids,
            &[],
            0,
            passes,
            |_, _| Ok(()),
            |tiles, _| {
                let last = model.decode_logits_from_tiles(tiles, &mut cache)?;
                last.eval()?;
                active = active.max(get_active_memory());
                most = most.max(get_active_memory() + get_cache_memory());
                Ok(())
            },
        )?;
        let seconds = start.elapsed().as_secs_f64();
        glimmer::end_prefill(&[])?;
        let held = (most - weights) as u64;
        let price = glimmer::q8_prefill_bytes(&cfg, prompt).unwrap();
        println!(
            "Glimmer Q8 prefill of {prompt} tokens: {seconds:.2} s, MLX held {:.1} MB, {:.1} of them \
             in use, of a price of {:.1} MB",
            held as f64 / 1e6,
            (active - weights) as f64 / 1e6,
            price as f64 / 1e6
        );
        assert_eq!(cache.offset() as usize, prompt);
        assert!(held <= price, "{prompt} tokens: {held} > {price}");
    }
    Ok(())
}

/// The Q8 kernel checks alone, on every kernel path. They need no files and less than 8 GB.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_q8_kernels() {
    const FQN: &str = "provider::glimmer_proof::packed::glimmer_q8_kernels";
    if !super::app_build::on_every_kernel_path(FQN, || verify_q8_rounding().unwrap()) {
        return;
    }
    measure_q8_prefills().unwrap();
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_proof::packed::glimmer_q8_kernels"
    );
}

const PACKED_PROOF: &str = "provider::glimmer_proof::glimmer_packed_native_provider";

/// Check the rounding and the row independence of `mode` with the kernels of this Mac and with
/// those of older ones. False in the processes that only do the latter.
pub(in crate::provider) fn verify_kernels(fqn: &str, mode: Mode) -> bool {
    super::app_build::on_every_kernel_path(fqn, || check_kernels(mode))
}

fn check_kernels(mode: Mode) {
    super::verify_rounding().unwrap();
    if mode == Mode::MlxQ8 {
        verify_q8_rounding().unwrap();
    } else {
        verify_layers(mode).unwrap();
    }
}

/// The launches of the prompt kernel in [`super::restored_prefill`]. It runs every piece twice: all of
/// them cold, then the prefix and the last one. Each layer takes the kernel once for a piece while a
/// launch holds a whole piece.
fn prompt_launches(tokens: usize) -> u64 {
    assert!(
        tokens <= 16_384,
        "a piece of {tokens} tokens takes several launches"
    );
    (2 * glimmer::prefill_pieces(true, 0, tokens).len() * g::NUM_LAYERS) as u64
}

pub(super) fn run() {
    let proof = NativeProof::load("mlx").unwrap();
    let req = &proof.request;
    let (_, _, mode) = MODES
        .iter()
        .find(|(build, name, _)| req["build"] == *build && req["mode"] == *name)
        .unwrap();
    let mut spec = proof_spec(&proof.model_path);
    let placement = |sequential| if sequential { "sequential" } else { "resident" };
    if req["layer_residency"] == "resident" {
        spec.layer_residency = core_llm::LayerResidency::Resident;
    }
    if req["offload_policy"] == "resident" {
        spec.offload_policy = core_llm::OffloadPolicy::Resident;
    }
    assert_eq!(
        req["layer_residency"],
        placement(spec.layer_residency.is_sequential())
    );
    assert_eq!(
        req["offload_policy"],
        placement(spec.offload_policy.is_sequential())
    );
    assert!(matches!(
        mlx_rs::Stream::task_local_or_default()
            .get_device()
            .and_then(|d| d.get_type()),
        Ok(mlx_rs::DeviceType::Gpu)
    ));
    let q8_diagnostic = req["policy"] == "glimmer-q8-affine-mlx-cv-v1"
        || req["policy"] == "glimmer-q8-equations-mlx-cv-v1";
    if q8_diagnostic {
        // They turn MLX's reduced FP32 products off, which the app does not, and prove no build.
        check_kernels(*mode);
    } else if !verify_kernels(PACKED_PROOF, *mode) {
        return;
    }
    mlx_rs::memory::reset_peak_memory();
    let mut provider = LlamaProvider::load_glimmer(&spec, *mode).unwrap();
    let actual = provider.glimmer_mode().unwrap();
    assert_eq!(actual, *mode);
    decodes_by_row(&provider);
    let (build, name, _) = MODES.iter().find(|(_, _, m)| *m == actual).unwrap();
    let (layers, vision) = provider.glimmer_residency().unwrap();
    assert_eq!(
        (layers, vision),
        (spec.layer_residency, spec.offload_policy)
    );
    let rope_diagnostic = req["policy"] == "glimmer-w4a8-rope-mlx-v1";
    if rope_diagnostic {
        assert_eq!((*build, *name), ("int4", "w4a8-bf16kv"));
        assert!(!layers.is_sequential() && !vision.is_sequential());
        assert!(provider.is_quantized());
        let Decoder::Causal(model) = &mut provider.model else {
            panic!("expected causal Glimmer")
        };
        assert_eq!(model.compute_dtype(), Dtype::Bfloat16);
        tool_rope_components(
            &proof,
            &provider.tokenizer,
            model,
            provider.glimmer.as_ref().unwrap(),
        );
    }
    let base = provider.glimmer_base().unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal Glimmer")
    };
    assert!(provider.is_quantized());
    assert_eq!(model.compute_dtype(), Dtype::Bfloat16);
    let runtime = provider.glimmer.as_ref().unwrap();
    let diagnostic = req["policy"] == "glimmer-w4a8-components-mlx-v1";
    let mut resident = Vec::new();
    let policy = req["policy"].as_str().unwrap();
    let steps = ["glimmer-w4a8-steps-mlx-", "glimmer-w4a16-steps-mlx-"]
        .iter()
        .any(|route| policy.starts_with(route))
        .then(|| {
            assert!(!layers.is_sequential() && !vision.is_sequential());
            let root = proof.output.join("steps");
            std::fs::create_dir(&root).unwrap();
            root
        });
    let generated = if rope_diagnostic {
        None
    } else if q8_diagnostic {
        assert_eq!((*build, *name), ("mlx_q8", "native-bf16kv"));
        assert!(!layers.is_sequential() && !vision.is_sequential());
        q8_components(&proof, &provider.tokenizer, model, runtime);
        None
    } else if req["policy"] == "glimmer-w4a8-image-mlx-v1"
        || req["policy"] == "glimmer-w4a8-vision-mlx-v1"
    {
        assert_eq!(req["materialization"], "verified-local-int4-v1");
        assert_eq!((*build, *name), ("int4", "w4a8-bf16kv"));
        assert!(!layers.is_sequential() && !vision.is_sequential());
        image_components(&proof, &provider.tokenizer, model, runtime);
        None
    } else if req["policy"] == "glimmer-w4a8-rms-mlx-v1" {
        assert_eq!(req["materialization"], "verified-local-int4-v1");
        assert_eq!((*build, *name), ("int4", "w4a8-bf16kv"));
        assert!(!layers.is_sequential() && !vision.is_sequential());
        rms_components(&proof, &provider.tokenizer, model, runtime);
        None
    } else if diagnostic {
        assert_eq!((*build, *name), ("int4", "w4a8-bf16kv"));
        assert!(!layers.is_sequential() && !vision.is_sequential());
        tool_components(&proof, &provider, model, runtime);
        None
    } else {
        for case in &proof.reference.cases {
            let input = case.request().unwrap();
            let prompt = g::Chat::new().encode(&input, &provider.tokenizer).unwrap();
            let expected = usize::from(!prompt.media.is_empty() && vision.is_sequential());
            let before = runtime.staged_loads.get();
            observe(&proof, case, model, runtime, prompt);
            assert_eq!(runtime.staged_loads.get() - before, expected);
            mlx_rs::memory::clear_cache();
            if let Some(root) = &steps {
                let prompt = g::Chat::new().encode(&input, &provider.tokenizer).unwrap();
                crate::models::llama::glimmer_components::steps::capture(&case.name, root, || {
                    observe(&Again(&proof), case, model, runtime, prompt)
                });
                mlx_rs::memory::clear_cache();
            }
        }
        // The ordinary proof owns the generation and streaming checks. The step check claims none.
        Some(if steps.is_some() {
            Value::Null
        } else {
            for (name, least) in [("short", 2), ("window", 5)] {
                let case = proof.reference.case(name).unwrap();
                let (cold, launches) = mlx_layers::prompt_attention::count_launches(None, || {
                    super::restored_prefill(&provider, case)
                });
                assert_eq!(launches, prompt_launches(case.input_ids.len()));
                println!("Glimmer {name} prefills launched the prompt kernel {launches} times");
                resident.push((case, least, cold));
            }
            generation(&provider, &proof.reference)
        })
    };
    if let Some(stream) = provider.stream_observation() {
        assert!(stream.passes() > proof.reference.cases.len());
        assert_eq!(stream.layers_in_last_pass(), g::NUM_LAYERS);
    }
    base.ensure_unchanged().unwrap();
    let activation = match actual {
        Mode::MlxQ8 => "native",
        Mode::Int4 {
            activation: W4A8, ..
        } => "w4a8",
        Mode::Int4 {
            activation: W4A16, ..
        } => "w4a16",
        _ => unreachable!(),
    };
    let global = if actual.kv(g::Attention::Global) == Kv::Int4 {
        "q4"
    } else {
        "bf16"
    };
    let estimate = runtime.admission.unwrap();
    let observed = json!({"build":build,"mode":name,"repo":base.repository(),"revision":base.revision(),
        "load_required_bytes":estimate.required_bytes,"working_room_bytes":estimate.working_room_bytes,
        "peak_allocated_bytes":mlx_rs::memory::get_peak_memory(),
        "config_sha256":base.config_sha256(),"device":"mlx-metal","local_kv":"bf16","global_kv":global,
        "activation":activation,"layer_residency":placement(layers.is_sequential()),"offload_policy":placement(vision.is_sequential())});
    if let Some(generated) = generated {
        if !layers.is_sequential() && steps.is_none() {
            drop(provider);
            mlx_rs::memory::clear_cache();
            let streamed = LlamaProvider::load_glimmer(&proof_spec(&proof.model_path), *mode);
            let cases = resident.try_into().ok().expect("two text prompts");
            super::sequential_prefill(streamed.unwrap(), cases);
        }
        proof.finish(observed, generated).unwrap();
    } else {
        serde_json::to_writer(scratch(&proof, "runtime.json"), &observed).unwrap();
    }
}
