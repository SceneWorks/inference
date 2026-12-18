//! Explicit paired real-weight scene-protection evidence on MLX.

#![cfg(feature = "model-inference-proof")]

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gen_core_h3::h3_continuity::prepare;
use gen_core_h3::h3_protection_proof::{summarize_take, write_contact_sheet, write_float_wav};
use gen_core_testkit::long_chain::Arm;
use mlx_gen::gen_core::generator::{ExecutionFact, ExecutionIdentity};
use mlx_gen::gen_core::h3_continuity::{
    clock_boundary, H3CarryInput, H3CarryState, H3Continuity, H3EndAnchor,
};
use mlx_gen::gen_core::h3_protection::{
    H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame, H3SceneSource,
};
use mlx_gen::gen_core::{
    AudioTrack, GenerationMemory, GenerationOutput, GenerationRequest, Generator, H3Checkpoint,
    LoadShape, Progress, VedaRequest,
};
use mlx_gen::media::Image;
use serde_json::{json, Value};

use super::continuity_real::{
    capture, hex, packed_audio, proof_spec, request, required_path, same_bits, AUDIO_HOLD, FRAMES,
    HEIGHT, OVERLAP, REGENERATE, STEPS, WIDTH,
};

const PARENT_PROMPT: &str =
    "A person in a red coat walks toward the right as the camera tracks them. Natural indoor light. They speak calmly.";
const CONTINUATION_PROMPT: &str =
    "The person in the red coat walks to the right, turns to look over one shoulder, and keeps speaking. The camera follows.";
const REPEAT_PROMPT: &str =
    "The person in the red coat turns forward again and walks toward the doorway. The camera slowly pans closer as they speak.";

const RESET_PROMPT: &str =
    "The person leaves the doorway and crosses an outdoor stone courtyard. Daylight replaces the indoor lighting as the camera tracks sideways.";

struct RenderedTake {
    state: H3CarryState,
    audio: AudioTrack,
    scene_first: Option<Image>,
    last_retained: Image,
    preview: Vec<Image>,
    receipt: Value,
    metric_origin_digest: String,
    parent_rgb_sha256: Option<String>,
}

fn protection(context_noise: f32, attention: bool) -> H3Protection {
    H3Protection {
        scene: H3SceneSource::Inherit,
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: 2,
        }),
        trailing: Some(H3SceneAnchor {
            frame: H3SceneFrame::Tail,
            start_step: 0,
        }),
        context_noise,
        attention: attention.then(|| H3ProtectionAttention::lighting(10.0)),
    }
}

struct Take<'a> {
    name: &'a str,
    seed: u64,
    prompt: &'a str,
    from: Option<&'a RenderedTake>,
    end: Option<&'a H3CarryState>,
    protection: Option<H3Protection>,
}

impl Take<'_> {
    fn request(&self, state: &Arc<Mutex<Option<H3CarryState>>>) -> GenerationRequest {
        let mut request = request(
            self.prompt,
            self.seed,
            H3Continuity {
                input: self.from.map(|previous| H3CarryInput {
                    state: previous.state.clone(),
                    overlap_frames: OVERLAP,
                    regenerate_frames: REGENERATE,
                    audio_hold_frames: AUDIO_HOLD,
                }),
                end: self.end.map(|end| H3EndAnchor {
                    state: end.clone(),
                    frames: OVERLAP,
                    audio_hold_frames: 0,
                }),
                // A reset's unheld capstone at plane 24 lies outside the saved tail 25..37.
                // Capture enough head context in this proof to compare its bits independently.
                capture: Some(capture(
                    OVERLAP,
                    if self.end.is_some() { 107 } else { OVERLAP },
                    state,
                )),
            },
        );
        request.extensions.h3_mut().protection = self.protection.clone().map(Box::new);
        request
    }

    fn settings(&self) -> Value {
        let front = self.protection.as_ref().and_then(|p| p.front);
        let trailing = self.protection.as_ref().and_then(|p| p.trailing);
        let attention = self.protection.as_ref().and_then(|p| p.attention.as_ref());
        json!({
            "front_start_step": front.map(|a| a.start_step),
            "trailing_start_step": trailing.map(|a| a.start_step),
            "context_noise": self.protection.as_ref().map_or(0.0, |p| p.context_noise),
            "attention_balance": attention.map(|a| a.balance),
            "attention_blocks": attention.map_or(&[][..], |a| a.blocks.as_slice()),
        })
    }

    fn observed_protection(&self, execution: ExecutionIdentity) -> Value {
        let ExecutionIdentity::Resolved { identity } = execution else {
            panic!("{} must report an observed execution identity", self.name);
        };
        let ExecutionFact::Resolved { value } = identity.quality_policy else {
            panic!("{} must report observed quality policy", self.name);
        };
        let policy = value.as_array().expect("quality policy is an array");
        let observed = policy
            .iter()
            .find(|row| row["stage"] == "h3_scene_protection");
        let Some(config) = self.protection.as_ref() else {
            assert!(
                observed.is_none(),
                "carry-only runs use no protected model calls"
            );
            return Value::Null;
        };
        let observed = &observed.expect("protection reached the provider")["value"];
        let steps = STEPS as usize;
        let front: Vec<_> = config
            .front
            .into_iter()
            .flat_map(|anchor| anchor.start_step..steps)
            .collect();
        let trailing: Vec<_> = config
            .trailing
            .into_iter()
            .flat_map(|anchor| anchor.start_step..steps)
            .collect();
        let noised: Vec<_> = (0..steps).filter(|_| config.context_noise > 0.0).collect();
        let balanced: Vec<_> = (0..steps)
            .map(|step| {
                config
                    .attention
                    .as_ref()
                    .filter(|a| {
                        a.balance != 1.0 && (front.contains(&step) || trailing.contains(&step))
                    })
                    .map_or_else(Vec::new, |a| a.blocks.clone())
            })
            .collect();
        assert_eq!(observed["front_steps"], json!(front));
        assert_eq!(observed["trailing_steps"], json!(trailing));
        assert_eq!(observed["noised_steps"], json!(noised));
        assert_eq!(observed["balanced_layers_by_step"], json!(balanced));
        assert_eq!(observed["front_evaluations"], front.len());
        assert_eq!(observed["trailing_evaluations"], trailing.len());
        assert_eq!(observed["noised_evaluations"], noised.len());
        assert_eq!(
            observed["balanced_blocks"],
            balanced.iter().map(Vec::len).sum::<usize>()
        );
        observed.clone()
    }
}

fn assert_restored(req: &GenerationRequest, source: &H3CarryState, child: &H3CarryState) {
    let geometry = child.metadata().geometry;
    let plan = prepare(
        req,
        &geometry,
        H3Checkpoint::Reference,
        source.metadata().weights,
    )
    .expect("resolve the paired carry spans")
    .expect("continuation requested");
    let span = &plan.video_holds()[0];
    let stride = geometry.video_features * geometry.video_rows_per_latent;
    let values = |range: &std::ops::Range<usize>| (range.start * stride)..(range.end * stride);
    assert_eq!(span.target, 0..7);
    assert!(same_bits(
        &source.video_tail()[values(&span.source)],
        &child.video_head().expect("captured child head")[values(&span.target)],
    ));
    if plan
        .protection()
        .is_none_or(|protection| !protection.resets_scene())
    {
        assert!(same_bits(source.scene_origin(), child.scene_origin()));
    }
    let audio = plan.audio_hold().expect("audio hold");
    for channel in 0..2 {
        assert!(same_bits(
            packed_audio(
                source.audio_tail().unwrap(),
                source.audio_tail_latents(),
                channel,
                &audio.source
            ),
            packed_audio(
                child.audio_head().unwrap(),
                child.audio_head_latents(),
                channel,
                &audio.target
            ),
        ));
    }
}

fn render(
    generator: &dyn Generator,
    take: Take<'_>,
    origin: Option<&Image>,
    output: &Path,
) -> RenderedTake {
    render_with_metric_origin(generator, take, origin.into(), output, false)
}

fn render_with_metric_origin(
    generator: &dyn Generator,
    take: Take<'_>,
    origin: gen_core_testkit::long_chain::MetricOrigin<'_>,
    output: &Path,
    long_chain: bool,
) -> RenderedTake {
    let captured = Arc::new(Mutex::new(None));
    let mut req = take.request(&captured);
    if long_chain {
        // Keep each component resident within its stage to avoid reopening every Q8 block
        // on the network-mounted model store during each denoising step.
        req.memory = Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
    }
    let retries_before = long_chain.then(mlx_gen::coherence::retries);
    let started = Instant::now();
    let completed = generator
        .generate_with_execution_report(&req, &mut |progress| {
            let stage_event = matches!(
                progress,
                Progress::Loading(_)
                    | Progress::PromptEncodingComplete
                    | Progress::ConditioningComplete
                    | Progress::Step { .. }
                    | Progress::Decoding
            );
            if let Some(before) = retries_before.filter(|_| stage_event) {
                eprintln!(
                    "H3 long-chain {} {progress:?} elapsed={:.1}s coherence_retries={}",
                    take.name,
                    started.elapsed().as_secs_f64(),
                    mlx_gen::coherence::retries().saturating_sub(before),
                );
            }
        })
        .unwrap_or_else(|error| panic!("{} render failed: {error}", take.name));
    let elapsed = started.elapsed().as_secs_f64();
    if let Some(before) = retries_before {
        eprintln!(
            "H3 long-chain {} generation completed elapsed={elapsed:.1}s coherence_retries={}",
            take.name,
            mlx_gen::coherence::retries().saturating_sub(before),
        );
        for warning in &completed.generation.warnings {
            if warning.code == mlx_gen_minimax_h3::model::GPU_VISIBILITY_RECOVERED {
                eprintln!("H3 long-chain {}: {}", take.name, warning.message);
            }
        }
    }
    let observed = take.observed_protection(completed.execution);
    let GenerationOutput::Video { frames, fps, audio } =
        completed.generation.output.expect("video output")
    else {
        panic!("{} returned a different modality", take.name);
    };
    assert_eq!(fps, 24);
    assert_eq!(frames.len(), FRAMES as usize);
    assert!(frames
        .iter()
        .all(|frame| (frame.width, frame.height) == (WIDTH, HEIGHT)));
    let audio = audio.expect("joint H3 soundtrack");
    let state = captured
        .lock()
        .unwrap()
        .take()
        .expect("completed native carry");
    let start = take.from.map_or(0, |take| {
        take.state.metadata().start_frame + (FRAMES as usize - OVERLAP) as u64
    });
    assert_eq!(state.metadata().start_frame, start);
    assert_eq!(state.metadata().sampling.seed, take.seed);
    assert_eq!(state.metadata().sampling.steps, STEPS as usize);
    let expected_pcm = (clock_boundary(start + FRAMES as u64, 32_000).unwrap()
        - clock_boundary(start, 32_000).unwrap()) as usize;
    assert_eq!(audio.samples.len(), expected_pcm * 2);
    let outgoing = (FRAMES as usize) - REGENERATE - 1;
    let incoming = if take.from.is_some() {
        OVERLAP - REGENERATE
    } else {
        0
    };
    let prev = take
        .from
        .map(|previous| (&previous.last_retained, incoming));
    let origin = origin.frame(&frames);
    let metrics = summarize_take(&frames, Some(&audio), origin, prev).unwrap();
    assert!(
        metrics["moving_pairs"].as_u64().unwrap() > 0,
        "{} froze",
        take.name
    );
    if let Some(previous) = take.from {
        assert_eq!(state.metadata().parent, Some(previous.state.digest()));
        assert_restored(&req, &previous.state, &state);
    }
    if matches!(take.name, "control" | "protected") {
        write_float_wav(&output.join(format!("{}.wav", take.name)), &audio).unwrap();
    }
    let preview = [0, incoming, FRAMES as usize / 2, FRAMES as usize - 1]
        .map(|index| frames[index].clone())
        .to_vec();
    let receipt = json!({
        "name": take.name, "seed": take.seed, "prompt": take.prompt,
        "elapsed_seconds": elapsed, "start_frame": start,
        "state_digest": hex(state.digest()), "parent_digest": state.metadata().parent.map(hex),
        "settings": take.settings(), "observed_protection": observed, "metrics": metrics,
    });
    RenderedTake {
        state,
        audio,
        scene_first: take.from.is_none().then(|| frames[0].clone()),
        last_retained: frames[outgoing].clone(),
        preview,
        receipt,
        metric_origin_digest: gen_core_testkit::long_chain::metric_origin_digest(origin),
        parent_rgb_sha256: (long_chain && take.from.is_none())
            .then(|| gen_core_testkit::long_chain::hash_rgb_frames(&frames)),
    }
}

fn verify_protection_validation(
    generator: &dyn Generator,
    parent: &RenderedTake,
    protected: &RenderedTake,
) {
    let capture = Arc::new(Mutex::new(None));
    let case = Take {
        name: "validation",
        seed: 7533,
        prompt: CONTINUATION_PROMPT,
        from: Some(protected),
        end: None,
        protection: Some(protection(0.15, true)),
    };
    let mut sparse = case.request(&capture);
    sparse.extensions.h3_mut().veda = Some(VedaRequest {
        enabled: true,
        ..Default::default()
    });
    let refusal = generator
        .generate(&sparse, &mut |_| {
            panic!("incompatible selective attention reached model execution")
        })
        .unwrap_err();
    assert!(
        refusal.to_string().contains("requires exact attention"),
        "{refusal}"
    );

    let mut reset = case.request(&capture);
    reset.extensions.h3_mut().protection = Some(Box::new(H3Protection {
        scene: H3SceneSource::Reset,
        ..Default::default()
    }));
    reset.extensions.h3_mut().continuity.as_mut().unwrap().end = Some(H3EndAnchor {
        state: parent.state.clone(),
        frames: OVERLAP,
        audio_hold_frames: 0,
    });
    generator
        .validate(&reset)
        .expect("reset can replace the scene while keeping the motion and end holds");
    let source = protected.state.metadata();
    let reset_plan = prepare(
        &reset,
        &source.geometry,
        H3Checkpoint::Reference,
        source.weights,
    )
    .expect("resolve native reset")
    .expect("reset has a carry plan");
    let reset_capture = reset_plan.capture_layout().unwrap();
    assert_eq!(reset_capture.origin_frame, Some(7));
    assert_eq!(reset_capture.scene_tail_frame, Some(24));
    assert_eq!(reset_capture.video_tail, 25..37);

    let mut replace = case.request(&capture);
    let options = replace.extensions.h3_mut().protection.as_mut().unwrap();
    options.scene = H3SceneSource::Replace(parent.state.clone());
    generator
        .validate(&replace)
        .expect("select a scene independently from the motion take");
    assert!(
        capture.lock().unwrap().is_none(),
        "validation never publishes carry"
    );
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_protection_real() {
    let output = required_path("MODEL_PROOF_OUTPUT_DIR");
    fs::create_dir_all(&output).unwrap();
    let (spec, _) = proof_spec(&output);
    let generator = mlx_gen_minimax_h3::load(&spec).expect("load authenticated Q8 MiniMax-H3");
    assert!(matches!(
        mlx_rs::Stream::task_local_or_default()
            .get_device()
            .unwrap()
            .get_type()
            .unwrap(),
        mlx_rs::DeviceType::Gpu,
    ));
    crate::model_inference_device::record_model_inference_device();
    assert_explicit_attention();

    let parent = render(
        generator.as_ref(),
        Take {
            name: "parent",
            seed: 7532,
            prompt: PARENT_PROMPT,
            from: None,
            end: None,
            protection: None,
        },
        None,
        &output,
    );
    let origin = parent.scene_first.as_ref().expect("parent preview");
    let first_link = |name, protection| {
        render(
            generator.as_ref(),
            Take {
                name,
                seed: 7533,
                prompt: CONTINUATION_PROMPT,
                from: Some(&parent),
                end: None,
                protection,
            },
            Some(origin),
            &output,
        )
    };
    let control = first_link("control", None);
    let anchor = first_link("anchor", Some(protection(0.0, false)));
    let noise = first_link("noise", Some(protection(0.15, false)));
    let protected = first_link("protected", Some(protection(0.15, true)));
    for (previous, next) in [(&control, &anchor), (&anchor, &noise), (&noise, &protected)] {
        assert!(
            !same_bits(previous.state.video_tail(), next.state.video_tail()),
            "matched effect did not change generated video"
        );
    }
    assert!(same_bits(
        protected.state.scene_tail().expect("recorded scene tail"),
        parent.state.last_video_plane(),
    ));
    verify_protection_validation(generator.as_ref(), &parent, &protected);
    let second_link = |name, previous: &RenderedTake, protection| {
        render(
            generator.as_ref(),
            Take {
                name,
                seed: 7534,
                prompt: REPEAT_PROMPT,
                from: Some(previous),
                end: None,
                protection,
            },
            Some(origin),
            &output,
        )
    };
    let repeated = second_link("repeat", &protected, Some(protection(0.15, true)));
    assert!(same_bits(
        repeated.state.scene_tail().expect("inherited scene tail"),
        parent.state.last_video_plane(),
    ));
    let reset = render(
        generator.as_ref(),
        Take {
            name: "reset",
            seed: 7535,
            prompt: RESET_PROMPT,
            from: Some(&repeated),
            end: Some(&parent.state),
            protection: Some(H3Protection {
                scene: H3SceneSource::Reset,
                ..Default::default()
            }),
        },
        Some(origin),
        &output,
    );
    assert_eq!(reset.state.metadata().start_frame, 255);
    let stride = reset.state.scene_origin().len();
    let head = reset
        .state
        .video_head()
        .expect("capture reset's new planes");
    assert!(same_bits(
        reset.state.scene_origin(),
        &head[7 * stride..8 * stride]
    ));
    assert!(!same_bits(
        reset.state.scene_origin(),
        repeated.state.scene_origin()
    ));
    assert!(same_bits(
        reset.state.scene_tail().unwrap(),
        &head[24 * stride..25 * stride]
    ));
    assert!(same_bits(
        reset.state.video_tail(),
        parent.state.video_head().unwrap()
    ));
    assert_eq!(reset.state.metadata().scene.as_ref().unwrap().source, None);
    let mut reset_receipt = reset.receipt;
    reset_receipt["scene_reset_verified"] = json!(true);

    let front_only = H3Protection {
        scene: H3SceneSource::Inherit,
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: 2,
        }),
        ..Default::default()
    };
    let control_repeat = second_link("control_repeat", &control, None);
    let gentle = first_link("gentle", Some(front_only.clone()));
    let gentle_repeat = second_link("gentle_repeat", &gentle, Some(front_only));
    for (control, gentle) in [(&control, &gentle), (&control_repeat, &gentle_repeat)] {
        // Both tails are outside the restored prefix and these requests have no end hold.
        assert!(
            !same_bits(control.state.video_tail(), gentle.state.video_tail()),
            "front-only carry did not change the generated video tail for {}",
            gentle.receipt["name"],
        );
    }

    let mut takes = Vec::with_capacity(6);
    let mut samples = Vec::with_capacity(10);
    for take in [parent, control, anchor, noise, protected, repeated] {
        takes.push(take.receipt);
        samples.push(take.preview);
    }
    samples.push(reset.preview);
    let mut comparison = Vec::with_capacity(3);
    for take in [control_repeat, gentle, gentle_repeat] {
        comparison.push(take.receipt);
        samples.push(take.preview);
    }
    write_contact_sheet(&output.join("protection_contact_sheet.png"), &samples).unwrap();
    let receipt = json!({
        "schema_version": 1, "backend": "mlx",
        "width": WIDTH, "height": HEIGHT, "frames": FRAMES, "fps": 24, "steps": STEPS,
        "overlap_frames": OVERLAP, "regenerate_frames": REGENERATE, "takes": takes, "reset": reset_receipt,
        "comparison": comparison,
    });
    fs::write(
        output.join("protection_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    spec.source_inventory()
        .expect("pinned proof inputs")
        .verify_unchanged()
        .unwrap();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED protection_real::h3_native_protection_real");
}

/// The explicit probability oracle runs only on the proof's selected Metal stream.
fn assert_explicit_attention() {
    use gen_core_h3::h3_protection::{redistribute_probabilities, H3ProtectionAttentionLayout};
    use mlx_gen::attention::{
        AttentionBudget, AttentionChunkAxis, AttentionOp, AttentionPlan, AttnMask, AttnPolicy,
        BoundedAttention,
    };
    use mlx_gen_minimax_h3::dit::attend_scene_protection_for_proof;
    use mlx_rs::Array;

    // Two heads and a one-query score budget force both splitting boundaries.
    const HEAD_DIM: usize = 64;
    let data: Vec<f32> = (0..2 * 6 * HEAD_DIM)
        .map(|n| (n % 13) as f32 / 10.0 - 0.6)
        .collect();
    let values: Vec<f32> = (0..2 * 6 * HEAD_DIM)
        .map(|n| (n % 7) as f32 / 7.0)
        .collect();
    let q = Array::from_slice(&data, &[1, 2, 6, HEAD_DIM as i32]);
    let v = Array::from_slice(&values, &[1, 2, 6, HEAD_DIM as i32]);
    let budget = AttentionBudget::from_score_elements(6, true);
    let bounded = BoundedAttention::new(AttentionPlan::budgeted(budget), AttentionChunkAxis::Heads);
    let base = AttentionOp::attend_bhsd(
        &q,
        &q,
        &v,
        0.125,
        AttnMask::None,
        AttnPolicy::dense()
            .with_plan(bounded.plan)
            .with_chunk_axis(bounded.axis),
    )
    .unwrap();
    for balance in [0.0, 1.0, 10.0] {
        let layout = H3ProtectionAttentionLayout {
            queries: 3..5,
            front_keys: Some(0..1),
            motion_keys: 1..3,
            trailing_keys: Some(5..6),
            balance,
        };
        let out = attend_scene_protection_for_proof(&q, &q, &v, 0.125, &layout, bounded).unwrap();
        let actual = out.as_slice::<f32>();
        for head in 0..2 {
            for query in 0..6 {
                let offset = (head * 6 + query) * HEAD_DIM;
                let row = &actual[offset..offset + HEAD_DIM];
                if balance == 1.0 || !layout.queries.contains(&query) {
                    assert_eq!(row, &base.as_slice::<f32>()[offset..offset + HEAD_DIM]);
                    continue;
                }
                let mut weights = [0.0; 6];
                for (key, score) in weights.iter_mut().enumerate() {
                    let key_offset = (head * 6 + key) * HEAD_DIM;
                    *score = (0..HEAD_DIM)
                        .map(|d| data[offset + d] * data[key_offset + d])
                        .sum::<f32>()
                        * 0.125;
                }
                let max = weights.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let sum = weights
                    .iter_mut()
                    .map(|p| {
                        *p = (*p - max).exp();
                        *p
                    })
                    .sum::<f32>();
                weights.iter_mut().for_each(|p| *p /= sum);
                let untouched = [weights[3], weights[4]];
                redistribute_probabilities(&mut weights, &layout).unwrap();
                assert_eq!([weights[3], weights[4]], untouched);
                for (feature, &got) in row.iter().enumerate() {
                    let expected = weights
                        .iter()
                        .enumerate()
                        .map(|(key, p)| p * values[(head * 6 + key) * HEAD_DIM + feature])
                        .sum::<f32>();
                    assert!(
                        (expected - got).abs() <= 1.0e-6,
                        "head {head}, row {query}, feature {feature}: {got} vs {expected}"
                    );
                }
            }
        }
    }

    // Scene probability remains positive while every motion score underflows. In particular,
    // a zero balance cannot discard scene mass when there is no motion group to receive it.
    let mut keys = vec![0.0_f32; 6 * HEAD_DIM];
    let mut queries = vec![0.0_f32; 6 * HEAD_DIM];
    let mut basis = vec![0.0_f32; 6 * HEAD_DIM];
    for row in 0..6 {
        queries[row * HEAD_DIM] = 1.0;
        basis[row * HEAD_DIM + row] = 1.0;
    }
    keys[HEAD_DIM] = -1_000.0;
    keys[2 * HEAD_DIM] = -1_000.0;
    let q = Array::from_slice(&queries, &[1, 1, 6, HEAD_DIM as i32]);
    let k = Array::from_slice(&keys, &[1, 1, 6, HEAD_DIM as i32]);
    let v = Array::from_slice(&basis, &[1, 1, 6, HEAD_DIM as i32]);
    let mut zero_motion = H3ProtectionAttentionLayout {
        queries: 3..5,
        front_keys: Some(0..1),
        motion_keys: 1..3,
        trailing_keys: Some(5..6),
        balance: 1.0,
    };
    let base = attend_scene_protection_for_proof(&q, &k, &v, 1.0, &zero_motion, bounded).unwrap();
    zero_motion.balance = 0.0;
    let protected =
        attend_scene_protection_for_proof(&q, &k, &v, 1.0, &zero_motion, bounded).unwrap();
    let base = base.as_slice::<f32>();
    let protected = protected.as_slice::<f32>();
    for query in zero_motion.queries.clone() {
        let offset = query * HEAD_DIM;
        assert_eq!(&base[offset + 1..offset + 3], &[0.0, 0.0]);
        assert!(base[offset] > 0.0 && base[offset + 5] > 0.0);
        for feature in 0..HEAD_DIM {
            assert!((base[offset + feature] - protected[offset + feature]).abs() <= 1.0e-6);
        }
    }

    // A positive subnormal motion share is distinct from zero. With zero scene odds it
    // receives the whole scene+motion share, split equally between these tied keys.
    let dim = [1, 1, 6, HEAD_DIM as i32];
    keys[HEAD_DIM] = -100.0;
    keys[2 * HEAD_DIM] = -100.0;
    let tiny = (-100.0_f64).exp();
    assert!(((tiny / (4.0 + 2.0 * tiny)) as f32).is_subnormal());
    let k = Array::from_slice(&keys, &dim);
    let shifted =
        attend_scene_protection_for_proof(&q, &k, &v, 1.0, &zero_motion, bounded).unwrap();
    let shifted = shifted.as_slice::<f32>();
    for query in zero_motion.queries.clone() {
        let offset = query * HEAD_DIM;
        let expected = [0.0, 0.25, 0.25, 0.25, 0.25, 0.0];
        for (got, wanted) in shifted[offset..offset + 6].iter().zip(expected) {
            assert!(
                (*got - wanted).abs() <= 1.0e-6,
                "subnormal motion mass: {got} vs {wanted}"
            );
        }
    }

    // Amplifying a positive subnormal scene makes its odds observable without flooring.
    keys.fill(0.0);
    keys[0] = -100.0;
    keys[5 * HEAD_DIM] = -100.0;
    let k = Array::from_slice(&keys, &dim);
    zero_motion.balance = f32::MAX;
    let shifted =
        attend_scene_protection_for_proof(&q, &k, &v, 1.0, &zero_motion, bounded).unwrap();
    let shifted = shifted.as_slice::<f32>();
    let pooled = (2.0 + 2.0 * tiny) / (4.0 + 2.0 * tiny);
    let odds = tiny * f64::from(f32::MAX);
    let scene = (pooled * odds / (1.0 + odds) / 2.0) as f32;
    let motion = (pooled / (1.0 + odds) / 2.0) as f32;
    assert!(scene > 1.0e-6);
    for query in zero_motion.queries {
        let offset = query * HEAD_DIM;
        let expected = [scene, motion, motion, 0.25, 0.25, scene];
        for (got, wanted) in shifted[offset..offset + 6].iter().zip(expected) {
            assert!(
                (*got - wanted).abs() <= 1.0e-6,
                "subnormal scene mass: {got} vs {wanted}"
            );
        }
    }
}

impl gen_core_testkit::long_chain::Take for RenderedTake {
    fn record(&self) -> &Value {
        &self.receipt
    }

    fn previews<'a>(&'a self, predecessor: Option<&'a Self>) -> [&'a Image; 4] {
        [
            predecessor.map_or(&self.preview[0], |take| &take.last_retained),
            &self.preview[1],
            &self.preview[2],
            &self.preview[3],
        ]
    }

    fn audio(&self) -> &AudioTrack {
        &self.audio
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_long_chain_real() {
    const FQN: &str = "protection_real::h3_native_long_chain_real";
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok(FQN)
    );
    run_h3_native_long_chain(None);
    println!("\nMODEL_INFERENCE_BODY_COMPLETED protection_real::h3_native_long_chain_real");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_long_chain_control_real() {
    const FQN: &str = "protection_real::h3_native_long_chain_control_real";
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok(FQN)
    );
    run_h3_native_long_chain(Some(Arm::Control));
    println!("\nMODEL_INFERENCE_BODY_COMPLETED protection_real::h3_native_long_chain_control_real");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_long_chain_protected_real() {
    const FQN: &str = "protection_real::h3_native_long_chain_protected_real";
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok(FQN)
    );
    run_h3_native_long_chain(Some(Arm::Protected));
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED protection_real::h3_native_long_chain_protected_real"
    );
}

fn run_h3_native_long_chain(stage: Option<Arm>) {
    use gen_core_testkit::long_chain::{hash_rows, run, run_stage, Fixture, Link, MetricOrigin};
    use sha2::{Digest, Sha256};

    let output = required_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&output).unwrap();
    let configured_scratch =
        std::env::var_os("LONG_CHAIN_SCRATCH_DIR").expect("stage private carry scratch");
    let scratch =
        gen_core_testkit::long_chain::private_scratch(&output, Path::new(&configured_scratch));
    let fixture = Fixture {
        family: "h3",
        backend: "mlx-metal",
        width: WIDTH,
        height: HEIGHT,
        frames: FRAMES as usize,
        overlap: OVERLAP,
        regenerate: REGENERATE,
        audio_hold: AUDIO_HOLD,
        sample_rate: 32_000,
        steps: &[4],
        seed: 7545,
        parent_prompt: PARENT_PROMPT,
        subject: "A person in a red coat keeps speaking calmly while moving.",
        takes_env: "H3_LONG_CHAIN_TAKES",
        full_ablation: true,
    };
    let count = gen_core_testkit::long_chain::take_count(fixture);
    let started = Instant::now();
    eprintln!("H3 long-chain start: {count} takes per arm; authenticating Q8 inputs");
    let (spec, _) = proof_spec(&output);
    let spec = spec.with_load_shape(LoadShape::EagerMaterialization);
    let generator = mlx_gen_minimax_h3::load(&spec).expect("load authenticated Q8 MiniMax-H3");
    eprintln!(
        "H3 long-chain authenticated and loaded staged Q8 provider elapsed={:.1}s",
        started.elapsed().as_secs_f64()
    );
    assert!(matches!(
        mlx_rs::Stream::task_local_or_default()
            .get_device()
            .unwrap()
            .get_type()
            .unwrap(),
        mlx_rs::DeviceType::Gpu
    ));
    crate::model_inference_device::record_model_inference_device();
    let mut parent_carry_sha256 = None;
    let render = |link: &Link<'_>, previous: Option<&RenderedTake>, origin: MetricOrigin<'_>| {
        let started = Instant::now();
        eprintln!("H3 long-chain {} take started", link.id);
        let protection = if link.reset {
            Some(H3Protection {
                scene: H3SceneSource::Reset,
                ..Default::default()
            })
        } else {
            match link.arm {
                Arm::Protected => Some(H3Protection {
                    front: Some(H3SceneAnchor {
                        frame: H3SceneFrame::Origin,
                        start_step: 2,
                    }),
                    ..Default::default()
                }),
                Arm::FullAblation => Some(protection(0.15, true)),
                Arm::Parent | Arm::Control => None,
            }
        };
        let mut completed = render_with_metric_origin(
            generator.as_ref(),
            Take {
                name: &link.id,
                seed: link.seed,
                prompt: link.prompt,
                from: previous,
                end: None,
                protection,
            },
            origin,
            &output,
            true,
        );
        let mut saved = tempfile::NamedTempFile::new_in(scratch.path()).unwrap();
        completed.state.write_to(saved.as_file_mut()).unwrap();
        let reopened =
            H3CarryState::read_from(std::io::BufReader::new(saved.reopen().unwrap())).unwrap();
        assert_eq!(reopened.digest(), completed.state.digest());
        if stage.is_some() && link.arm == Arm::Parent {
            // Hash the complete checked private file, including its embedded checksum.
            let mut hash = Sha256::new();
            std::io::copy(&mut saved.reopen().unwrap(), &mut hash).unwrap();
            parent_carry_sha256 = Some(format!("{:x}", hash.finalize()));
        }
        completed.state = reopened;
        completed.receipt["metric_origin_digest"] = json!(completed.metric_origin_digest);
        completed.receipt["scene_digest"] = json!(hash_rows(completed.state.scene_origin()));
        completed.receipt["unheld_video_digest"] = json!(hash_rows(completed.state.video_tail()));
        completed.receipt["video_hold_exact"] = json!(previous.map(|_| true));
        completed.receipt["audio_hold_exact"] = json!(previous.map(|_| true));
        completed.receipt["h3_front_steps"] = completed.receipt["observed_protection"]
            ["front_steps"]
            .as_array()
            .map_or_else(|| json!([]), |steps| json!(steps));
        completed.receipt["ltx_scene_strength"] = json!(0.0);
        eprintln!(
            "H3 long-chain {} take finished elapsed={:.1}s",
            link.id,
            started.elapsed().as_secs_f64()
        );
        completed
    };
    let (parent, mut receipt) = match stage {
        Some(arm) => run_stage(&output, fixture, arm, render),
        None => run(&output, fixture, render),
    };
    if stage.is_some() {
        receipt["parent_rgb_sha256"] =
            json!(parent.parent_rgb_sha256.expect("hash decoded parent"));
        receipt["parent_carry_sha256"] =
            json!(parent_carry_sha256.expect("hash serialized parent"));
    }
    std::fs::write(
        output.join("long_chain_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    spec.source_inventory()
        .expect("pinned proof inputs")
        .verify_unchanged()
        .expect("Q8 fixture changed during the long-chain proof");
}
