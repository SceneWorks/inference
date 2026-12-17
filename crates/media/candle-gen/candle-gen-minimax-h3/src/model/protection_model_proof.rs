//! Matched real-weight CUDA renders for MiniMax-H3 scene protection.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use candle_gen::lock_recover;
use gen_core::generator::{ExecutionFact, ExecutionIdentity};
use gen_core::h3_continuity::{
    clock_boundary, H3CarryCapture, H3CarryInput, H3CarrySink, H3CarryState, H3Continuity,
    H3EndAnchor,
};
use gen_core::h3_protection::{
    H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame, H3SceneSource,
};
use gen_core::{
    AudioTrack, Conditioning, GenerationMemory, H3Checkpoint, LoadShape, TransformerComponent,
    VedaRequest,
};
use gen_core_h3::h3_protection_proof::{summarize_take, write_contact_sheet, write_float_wav};
use serde_json::{json, Value};

use super::*;

const WIDTH: u32 = 384;
const HEIGHT: u32 = 224;
const FRAMES: usize = 124;
const FPS: u32 = 24;
const STEPS: u32 = 4;
const OVERLAP: usize = 39;
const REGENERATE: usize = 17;
const HELD: usize = OVERLAP - REGENERATE;
const AUDIO_HOLD: usize = 13;
const ADVANCE: usize = FRAMES - OVERLAP;
const PARENT_PROMPT: &str =
    "A person in a red coat walks toward the right as the camera tracks them. Natural indoor light. They speak calmly.";
const CHILD_PROMPT: &str =
    "The person in the red coat walks to the right, turns to look over one shoulder, and keeps speaking. The camera follows.";
const REPEAT_PROMPT: &str =
    "The person in the red coat turns forward again and walks toward the doorway. The camera slowly pans closer as they speak.";

const RESET_PROMPT: &str =
    "The camera enters a cool, blue-lit room where a second person stands by the window and begins to speak.";

struct RenderedTake {
    state: H3CarryState,
    #[cfg(feature = "model-inference-proof")]
    audio: AudioTrack,
    guide: Vec<Image>,
    guide_audio: AudioTrack,
    last_retained: Image,
    preview: Vec<Image>,
    receipt: Value,
    #[cfg(feature = "model-inference-proof")]
    metric_origin_digest: String,
}

struct Take<'a> {
    name: &'a str,
    prompt: &'a str,
    seed: u64,
    source: Option<&'a RenderedTake>,
    protection: Option<H3Protection>,
}

impl Take<'_> {
    fn request(&self, saved: &Arc<Mutex<Option<H3CarryState>>>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: self.prompt.into(),
            width: WIDTH,
            height: HEIGHT,
            frames: Some(FRAMES as u32),
            steps: Some(STEPS),
            seed: Some(self.seed),
            memory: Some(GenerationMemory {
                stage_residency: true,
                stream_transformer_blocks: true,
                transformer_window_size: Some(1),
                transformer_window_component: Some(TransformerComponent::Both),
                ..Default::default()
            }),
            ..Default::default()
        };
        if let Some(source) = self.source {
            req.conditioning.push(Conditioning::GuideClip {
                frames: source.guide.clone(),
                audio: Some(source.guide_audio.clone()),
                frame_idx: 0,
                trim_overlap: false,
            });
        }
        let saved = Arc::clone(saved);
        let h3 = req.extensions.h3_mut();
        h3.checkpoint = Some(H3Checkpoint::Base);
        h3.protection = self.protection.clone().map(Box::new);
        h3.continuity = Some(H3Continuity {
            input: self.source.map(|previous| H3CarryInput {
                state: previous.state.clone(),
                overlap_frames: OVERLAP,
                regenerate_frames: REGENERATE,
                audio_hold_frames: AUDIO_HOLD,
            }),
            capture: Some(H3CarryCapture {
                tail_frames: OVERLAP,
                head_frames: Some(OVERLAP),
                sink: H3CarrySink::new(move |state| {
                    assert!(
                        lock_recover(&saved).replace(state).is_none(),
                        "duplicate scene continuity publication"
                    );
                }),
            }),
            ..Default::default()
        });
        req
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
        let observed = &value["operations"]["h3_scene_protection"];
        let Some(config) = self.protection.as_ref() else {
            assert!(
                observed.is_null(),
                "carry-only runs use no protected model calls"
            );
            return Value::Null;
        };
        assert_eq!(
            observed.as_array().expect("protection observations").len(),
            1
        );
        assert_eq!(observed[0]["repetitions"], 1);
        let observed = &observed[0]["value"];
        let steps = STEPS as usize;
        let anchor_steps = |anchor: Option<H3SceneAnchor>| -> Vec<usize> {
            anchor.map_or_else(Vec::new, |anchor| (anchor.start_step..steps).collect())
        };
        let front = anchor_steps(config.front);
        let trailing = anchor_steps(config.trailing);
        let noise: Vec<_> = if config.context_noise > 0.0 {
            (0..steps).collect()
        } else {
            Vec::new()
        };
        let blocks = config.attention.as_ref().map_or(&[][..], |a| &a.blocks);
        let balanced = vec![blocks; steps];
        assert_eq!(observed["front_steps"], json!(front));
        assert_eq!(observed["trailing_steps"], json!(trailing));
        assert_eq!(observed["noised_steps"], json!(noise));
        assert_eq!(observed["balanced_layers_by_step"], json!(balanced));
        assert_eq!(observed["front_evaluations"], front.len());
        assert_eq!(observed["trailing_evaluations"], trailing.len());
        assert_eq!(observed["noised_evaluations"], noise.len());
        assert_eq!(observed["balanced_blocks"], blocks.len() * steps);
        observed.clone()
    }
}

fn protection(context_noise: f32, attention: bool) -> H3Protection {
    H3Protection {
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
        ..Default::default()
    }
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|value| format!("{value:02x}")).collect()
}

fn assert_restored(
    plan: &gen_core_h3::h3_continuity::H3CarryPlan,
    source: &H3CarryState,
    child: &H3CarryState,
) {
    let geometry = child.metadata().geometry;
    let hold = &plan.video_holds()[0];
    assert_eq!(hold.target, 0..7);
    let plane = geometry.video_rows_per_latent * geometry.video_features;
    let video = |span: &std::ops::Range<usize>| span.start * plane..span.end * plane;
    assert!(same_bits(
        &source.video_tail()[video(&hold.source)],
        &child.video_head().expect("captured child head")[video(&hold.target)],
    ));
    let audio = plan.audio_hold().expect("independent audio hold");
    assert!(!audio.target.is_empty());
    let source_rows = source.audio_tail().expect("captured source soundtrack");
    let child_rows = child.audio_head().expect("captured child soundtrack");
    let features = geometry.audio_features;
    assert_eq!(geometry.audio_channels, 2);
    for channel in 0..geometry.audio_channels {
        let range = |len, span: &std::ops::Range<usize>| {
            (channel * len + span.start) * features..(channel * len + span.end) * features
        };
        assert!(same_bits(
            &source_rows[range(source.audio_tail_latents(), &audio.source)],
            &child_rows[range(child.audio_head_latents(), &audio.target)],
        ));
    }
}

fn render(
    generator: &MiniMaxH3,
    take: Take<'_>,
    origin: Option<&Image>,
    output: &Path,
) -> RenderedTake {
    render_with_metric_origin(generator, take, origin.into(), output)
}

fn render_with_metric_origin(
    generator: &MiniMaxH3,
    take: Take<'_>,
    origin: gen_core_testkit::long_chain::MetricOrigin<'_>,
    output: &Path,
) -> RenderedTake {
    let saved = Arc::new(Mutex::new(None));
    let req = take.request(&saved);
    let task = generator.resolve_task_with_resolution(&req).unwrap().2;
    assert_eq!(task.is_composed(), take.source.is_some());
    let carry = generator
        .validate_video_request(&req)
        .unwrap()
        .expect("continuity plan");
    let started = Instant::now();
    let mut steps = 0;
    let rendered = generator
        .generate_with_execution_report(&req, &mut |progress| {
            if let Progress::Step { current, total } = progress {
                assert_eq!(total, STEPS);
                steps += 1;
                assert_eq!(current, steps);
            }
        })
        .unwrap_or_else(|error| panic!("{} render failed: {error}", take.name));
    let elapsed = started.elapsed().as_secs_f64();
    assert_eq!(steps, STEPS);
    let observed = take.observed_protection(rendered.execution);
    let Some(GenerationOutput::Video {
        frames,
        fps,
        audio: Some(audio),
    }) = rendered.generation.output
    else {
        panic!(
            "{} must return the complete video and generated soundtrack",
            take.name
        );
    };
    assert_eq!(frames.len(), FRAMES);
    assert_eq!(fps, FPS);
    assert!(frames
        .iter()
        .all(|frame| (frame.width, frame.height) == (WIDTH, HEIGHT)));
    let state = lock_recover(&saved).take().expect("completed native carry");
    let start = take.source.map_or(0, |source| {
        source.state.metadata().start_frame + ADVANCE as u64
    });
    assert_eq!(state.metadata().start_frame, start);
    assert_eq!(state.metadata().sampling.seed, take.seed);
    assert_eq!(state.metadata().sampling.steps, STEPS as usize);
    let expected_pcm = (clock_boundary(start + FRAMES as u64, 32_000).unwrap()
        - clock_boundary(start, 32_000).unwrap()) as usize;
    assert_eq!((audio.sample_rate, audio.channels), (32_000, 2));
    assert_eq!(audio.samples.len(), expected_pcm * 2);
    assert!(audio.samples.iter().all(|sample| sample.is_finite()));
    let seam = take.source.map(|source| (&source.last_retained, HELD));
    let origin = origin.frame(&frames);
    let metrics = summarize_take(&frames, Some(&audio), origin, seam).unwrap();
    assert!(
        metrics["moving_pairs"].as_u64().unwrap() > 0,
        "{} froze",
        take.name
    );
    if let Some(source) = take.source {
        assert_eq!(state.metadata().parent, Some(source.state.digest()));
        assert_restored(&carry.plan, &source.state, &state);
        let reset = take
            .protection
            .as_ref()
            .is_some_and(|p| p.scene == H3SceneSource::Reset);
        if !reset {
            assert!(same_bits(source.state.scene_origin(), state.scene_origin()));
        }
    }
    if matches!(take.name, "control" | "protected") {
        write_float_wav(&output.join(format!("{}.wav", take.name)), &audio).unwrap();
    }
    let incoming = if take.source.is_some() { HELD } else { 0 };
    let preview = [0, incoming, FRAMES / 2, FRAMES - 1]
        .map(|index| frames[index].clone())
        .to_vec();
    let receipt = json!({
        "name": take.name, "seed": take.seed, "prompt": take.prompt,
        "elapsed_seconds": elapsed, "start_frame": start,
        "state_digest": hex(state.digest()), "parent_digest": state.metadata().parent.map(hex),
        "settings": take.settings(), "observed_protection": observed, "metrics": metrics,
        "composed_guide": task.is_composed(), "restored_video_planes": take.source.map_or(0, |_| 7),
        "restored_audio_channels": take.source.map_or(0, |_| 2),
    });
    let boundary = |offset: usize| {
        let absolute = clock_boundary(start + offset as u64, audio.sample_rate).unwrap();
        let origin = clock_boundary(start, audio.sample_rate).unwrap();
        (absolute - origin) as usize * usize::from(audio.channels)
    };
    let guide_audio = AudioTrack {
        samples: audio.samples[boundary(ADVANCE)..boundary(ADVANCE + HELD)].to_vec(),
        channels: audio.channels,
        sample_rate: audio.sample_rate,
        stems: Vec::new(),
    };
    RenderedTake {
        state,
        #[cfg(feature = "model-inference-proof")]
        audio,
        guide: frames[ADVANCE..ADVANCE + HELD].to_vec(),
        guide_audio,
        last_retained: frames[FRAMES - REGENERATE - 1].clone(),
        preview,
        receipt,
        #[cfg(feature = "model-inference-proof")]
        metric_origin_digest: gen_core_testkit::long_chain::metric_origin_digest(origin),
    }
}

fn verify_protection_validation(
    generator: &MiniMaxH3,
    parent: &RenderedTake,
    protected: &RenderedTake,
) {
    let saved = Arc::new(Mutex::new(None));
    let take = Take {
        name: "validation",
        seed: 7533,
        prompt: CHILD_PROMPT,
        source: Some(protected),
        protection: Some(protection(0.15, true)),
    };
    let mut sparse = take.request(&saved);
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

    let mut reset = take.request(&saved);
    let h3 = reset.extensions.h3_mut();
    h3.protection = Some(Box::new(H3Protection {
        scene: H3SceneSource::Reset,
        ..Default::default()
    }));
    h3.continuity.as_mut().unwrap().end = Some(H3EndAnchor {
        state: parent.state.clone(),
        frames: OVERLAP,
        audio_hold_frames: 0,
    });
    let reset = generator
        .validate_video_request(&reset)
        .unwrap()
        .expect("reset plan");
    let capture = reset.plan.capture_layout().expect("reset capture layout");
    assert_eq!(
        capture.origin_frame,
        Some(reset.plan.video_holds()[0].target.end)
    );
    assert_eq!(
        capture.scene_tail_frame,
        Some(reset.plan.end_video_hold().unwrap().target.start - 1)
    );

    let mut replace = take.request(&saved);
    replace
        .extensions
        .h3_mut()
        .protection
        .as_mut()
        .unwrap()
        .scene = H3SceneSource::Replace(parent.state.clone());
    let replacement = generator
        .validate_video_request(&replace)
        .unwrap()
        .expect("replacement plan");
    let replacement_scene = replacement.plan.protection().unwrap();
    assert!(same_bits(
        replacement_scene.front(2).unwrap(),
        parent.state.scene_origin()
    ));
    assert!(same_bits(
        replacement_scene.trailing(0).unwrap(),
        parent.state.last_video_plane()
    ));
    assert!(
        lock_recover(&saved).is_none(),
        "validation must not publish native carry"
    );
}

fn required_path(key: &str) -> PathBuf {
    std::env::var_os(key)
        .unwrap_or_else(|| panic!("{key} is required"))
        .into()
}

fn assert_transposed_f32_attention(device: &candle_gen::candle_core::Device) {
    use candle_gen::candle_core::Tensor;
    use candle_gen::candle_layers::attention::{AttentionBudget, AttentionOp, AttentionPlan};

    let upload = |offset: usize| {
        let values: Vec<_> = (0..24)
            .map(|index| ((index + offset) % 11) as f32 / 5.0 - 1.0)
            .collect();
        Tensor::from_slice(&values, (1, 4, 2, 3), device)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
    };
    let q = upload(0);
    let k = upload(3);
    let v = upload(7);
    assert!(!q.is_contiguous() && !k.is_contiguous() && !v.is_contiguous());
    let contiguous = (
        q.contiguous().unwrap(),
        k.contiguous().unwrap(),
        v.contiguous().unwrap(),
    );
    for cap in [8, 32] {
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(cap, false));
        let attend = |inputs| {
            AttentionOp::attend_partitioned_balance_bhsd(
                inputs,
                0.5,
                std::slice::from_ref(&(0..1)),
                1..3,
                2.0,
                plan,
            )
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
        };
        let reference = attend((&contiguous.0, &contiguous.1, &contiguous.2));
        let actual = attend((&q, &k, &v));
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(same_bits(&actual, &reference));
    }
}

fn assert_bf16_attention(device: &candle_gen::candle_core::Device) {
    use candle_gen::attention::AttentionBudget;
    use candle_gen::candle_core::{DType, Tensor};
    use gen_core_h3::h3_protection::{redistribute_probabilities, H3ProtectionAttentionLayout};

    const HEADS: usize = 2;
    const ROWS: usize = 6;
    const DIM: usize = 64;
    const SCALE: f32 = 0.125;
    let data: Vec<_> = (0..HEADS * ROWS * DIM)
        .map(|index| (index % 13) as f32 / 10.0 - 0.6)
        .collect();
    let values: Vec<_> = (0..HEADS * ROWS * DIM)
        .map(|index| (index % 7) as f32 / 7.0)
        .collect();
    let upload = |values: &[f32]| {
        Tensor::from_slice(values, (1, HEADS, ROWS, DIM), device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
    };
    let flat = |rows: &Tensor| {
        rows.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let q = upload(&data);
    let v = upload(&values);
    let q_values = flat(&q);
    let v_values = flat(&v);
    let attend = |queries: &Tensor| {
        crate::nn::sdpa_planned(queries, &q, &v, f64::from(SCALE), None).unwrap()
    };

    // One query fits per exact score chunk on these two heads.
    crate::nn::with_attention_budget(AttentionBudget::from_score_elements(12, true), || {
        let base = flat(&attend(&q));
        let prefix = flat(&attend(&q.narrow(2, 0, 3).unwrap()));
        let suffix = flat(&attend(&q.narrow(2, 5, 1).unwrap()));
        for balance in [0.0, 1.0, 10.0] {
            let layout = H3ProtectionAttentionLayout {
                queries: 3..5,
                front_keys: Some(0..1),
                motion_keys: 1..3,
                trailing_keys: Some(5..6),
                balance,
            };
            let actual = flat(
                &crate::protection::attention(&q, &q, &v, f64::from(SCALE), &layout, None).unwrap(),
            );
            if balance == 1.0 {
                assert!(same_bits(&base, &actual));
                continue;
            }
            for head in 0..HEADS {
                let offset = head * ROWS * DIM;
                assert!(same_bits(
                    &actual[offset..offset + 3 * DIM],
                    &prefix[head * 3 * DIM..(head + 1) * 3 * DIM],
                ));
                assert!(same_bits(
                    &actual[offset + 5 * DIM..offset + ROWS * DIM],
                    &suffix[head * DIM..(head + 1) * DIM],
                ));
                for query in layout.queries.clone() {
                    let start = offset + query * DIM;
                    let query_row = &q_values[start..start + DIM];
                    let mut probabilities = [0.0f32; ROWS];
                    for (key, logit) in probabilities.iter_mut().enumerate() {
                        let key_start = offset + key * DIM;
                        *logit = query_row
                            .iter()
                            .zip(&q_values[key_start..key_start + DIM])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * SCALE;
                    }
                    let max = probabilities
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    for probability in &mut probabilities {
                        *probability = (*probability - max).exp();
                    }
                    let total = probabilities.iter().sum::<f32>();
                    for probability in &mut probabilities {
                        *probability /= total;
                    }
                    redistribute_probabilities(&mut probabilities, &layout).unwrap();
                    for (feature, native) in actual[start..start + DIM].iter().enumerate() {
                        let reference = probabilities
                            .iter()
                            .enumerate()
                            .map(|(key, weight)| weight * v_values[offset + key * DIM + feature])
                            .sum::<f32>();
                        assert!((native - reference).abs() <= 0.02,
                            "head {head}, query {query}, feature {feature}, balance {balance}: {native} vs {reference}");
                    }
                }
            }
        }
    });
}

fn load_protection_model(_output: &Path) -> (MiniMaxH3, LoadSpec) {
    let mut spec = LoadSpec::new(WeightsSource::Dir(required_path("MINIMAX_H3_SNAPSHOT")))
        .with_component(
            crate::tier::DIT_COMPONENT,
            WeightsSource::Dir(required_path("MINIMAX_H3_REFMOD_DIT")),
        )
        .with_component(
            crate::tier::TEXT_ENCODER_COMPONENT,
            WeightsSource::Dir(required_path("MINIMAX_H3_REFMOD_TE")),
        )
        .with_quant(Quant::Q8);
    spec.precision = Precision::Bf16;
    spec.load_shape = LoadShape::DeferredMaterialization;
    #[cfg(feature = "model-inference-proof")]
    gen_core_h3::h3_proof_inputs::authenticate_q8(&mut spec, _output)
        .expect("authenticate the pinned Q8 fixture");
    let generator = MiniMaxH3::load(&spec).expect("load authenticated Q8 MiniMax-H3");
    assert!(matches!(
        generator.device().location(),
        candle_gen::candle_core::DeviceLocation::Cuda { gpu_id: 0 }
    ));

    (generator, spec)
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_candle_protection_real() {
    let output = required_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&output).expect("create proof artifact directory");
    let (generator, _spec) = load_protection_model(&output);

    #[cfg(feature = "model-inference-proof")]
    crate::protection::assert_probability_redistribution_for_proof(generator.device());
    assert_bf16_attention(generator.device());
    assert_transposed_f32_attention(generator.device());
    let parent = render(
        &generator,
        Take {
            name: "parent",
            seed: 7532,
            prompt: PARENT_PROMPT,
            source: None,
            protection: None,
        },
        None,
        &output,
    );
    let origin = &parent.preview[0];
    let first_link = |name, protection| {
        render(
            &generator,
            Take {
                name,
                seed: 7533,
                prompt: CHILD_PROMPT,
                source: Some(&parent),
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
    for (before, after) in [(&control, &anchor), (&anchor, &noise), (&noise, &protected)] {
        assert!(
            !same_bits(before.state.video_tail(), after.state.video_tail()),
            "matched control did not affect generated video"
        );
    }
    verify_protection_validation(&generator, &parent, &protected);
    let repeat_link = |name, source: &RenderedTake, protection| {
        render(
            &generator,
            Take {
                name,
                seed: 7534,
                prompt: REPEAT_PROMPT,
                source: Some(source),
                protection,
            },
            Some(origin),
            &output,
        )
    };
    let repeat = repeat_link("repeat", &protected, Some(protection(0.15, true)));
    for take in [&protected, &repeat] {
        assert!(same_bits(
            take.state.scene_tail().expect("captured scene tail"),
            parent.state.last_video_plane(),
        ));
    }
    let mut reset = render(
        &generator,
        Take {
            name: "reset",
            seed: 7535,
            prompt: RESET_PROMPT,
            source: Some(&repeat),
            protection: Some(H3Protection {
                scene: H3SceneSource::Reset,
                ..Default::default()
            }),
        },
        Some(origin),
        &output,
    );
    let state = &reset.state;
    let geometry = state.metadata().geometry;
    let plane = geometry.video_rows_per_latent * geometry.video_features;
    let first_unheld = gen_core::h3_continuity::video_latents_for_span(HELD, FRAMES).unwrap();
    assert_eq!(first_unheld, 7);
    assert!(same_bits(
        state.scene_origin(),
        &state.video_head().unwrap()[first_unheld * plane..(first_unheld + 1) * plane],
    ));
    assert!(!same_bits(
        state.scene_origin(),
        repeat.state.scene_origin()
    ));
    assert!(same_bits(
        state.scene_tail().unwrap(),
        state.last_video_plane()
    ));
    let lineage = state
        .metadata()
        .scene
        .as_ref()
        .expect("reset scene lineage");
    assert!(lineage.source.is_none() && lineage.has_tail);
    reset.receipt["scene_reset_verified"] = json!(true);

    let front_only = H3Protection {
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: 2,
        }),
        ..Default::default()
    };
    let control_repeat = repeat_link("control_repeat", &control, None);
    let gentle = first_link("gentle", Some(front_only.clone()));
    let gentle_repeat = repeat_link("gentle_repeat", &gentle, Some(front_only));
    for (baseline, candidate) in [(&control, &gentle), (&control_repeat, &gentle_repeat)] {
        assert_eq!(
            baseline.state.metadata().scene,
            candidate.state.metadata().scene
        );
        assert!(same_bits(
            parent.state.scene_origin(),
            candidate.state.scene_origin(),
        ));
        assert!(
            !same_bits(baseline.state.video_tail(), candidate.state.video_tail()),
            "front-only protection did not change unheld video for {}",
            candidate.receipt["name"],
        );
    }

    let mut samples = Vec::with_capacity(10);
    let mut takes = Vec::with_capacity(6);
    for take in [parent, control, anchor, noise, protected, repeat] {
        samples.push(take.preview);
        takes.push(take.receipt);
    }
    samples.push(reset.preview);
    let comparison = [control_repeat, gentle, gentle_repeat].map(|take| {
        samples.push(take.preview);
        take.receipt
    });
    write_contact_sheet(&output.join("protection_contact_sheet.png"), &samples).unwrap();
    let receipt = json!({
        "schema_version": 1, "backend": "candle-cuda",
        "width": WIDTH, "height": HEIGHT, "frames": FRAMES, "fps": FPS, "steps": STEPS,
        "overlap_frames": OVERLAP, "regenerate_frames": REGENERATE, "takes": takes,
        "reset": reset.receipt, "comparison": comparison,
    });
    std::fs::write(
        output.join("protection_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();

    #[cfg(feature = "model-inference-proof")]
    _spec
        .source_inventory()
        .expect("pinned proof inputs")
        .verify_unchanged()
        .expect("Q8 fixture must stay unchanged across all ten renders");

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED model::protection_model_proof::h3_candle_protection_real"
    );
}

#[cfg(feature = "model-inference-proof")]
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

#[cfg(all(test, feature = "model-inference-proof"))]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_long_chain_real() {
    use gen_core_testkit::long_chain::{hash_rows, run, write_preview_row, Arm, Fixture};

    const FQN: &str = "model::protection_model_proof::h3_native_long_chain_real";
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok(FQN)
    );
    let output = required_path("MODEL_PROOF_OUTPUT_DIR");
    std::fs::create_dir_all(&output).unwrap();
    let configured_scratch =
        std::env::var_os("LONG_CHAIN_SCRATCH_DIR").expect("stage private carry scratch");
    let scratch =
        gen_core_testkit::long_chain::private_scratch(&output, Path::new(&configured_scratch));
    let fixture = Fixture {
        family: "h3",
        backend: "candle-cuda",
        width: WIDTH,
        height: HEIGHT,
        frames: FRAMES,
        overlap: OVERLAP,
        regenerate: REGENERATE,
        audio_hold: AUDIO_HOLD,
        sample_rate: 32_000,
        steps: &[4],
        seed: 7545,
        parent_prompt: PARENT_PROMPT,
        subject: "A person in a red coat keeps speaking calmly while moving.",
        takes_env: "H3_LONG_CHAIN_TAKES",
        full_ablation: false,
    };
    gen_core_testkit::long_chain::take_count(fixture);
    let (generator, spec) = load_protection_model(&output);
    let (parent, mut receipt) = run(
        &output,
        fixture,
        |link, previous: Option<&RenderedTake>, origin| {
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
                &generator,
                Take {
                    name: &link.id,
                    seed: link.seed,
                    prompt: link.prompt,
                    source: previous,
                    protection,
                },
                origin,
                &output,
            );
            let mut saved = tempfile::NamedTempFile::new_in(scratch.path()).unwrap();
            completed.state.write_to(saved.as_file_mut()).unwrap();
            let reopened =
                H3CarryState::read_from(std::io::BufReader::new(saved.reopen().unwrap())).unwrap();
            assert_eq!(reopened.digest(), completed.state.digest());
            completed.state = reopened;
            completed.receipt["metric_origin_digest"] = json!(completed.metric_origin_digest);
            completed.receipt["scene_digest"] = json!(hash_rows(completed.state.scene_origin()));
            completed.receipt["unheld_video_digest"] =
                json!(hash_rows(completed.state.video_tail()));
            completed.receipt["video_hold_exact"] = json!(previous.map(|_| true));
            completed.receipt["audio_hold_exact"] = json!(previous.map(|_| true));
            completed.receipt["h3_front_steps"] = completed.receipt["observed_protection"]
                ["front_steps"]
                .as_array()
                .map_or_else(|| json!([]), |steps| json!(steps));
            completed.receipt["ltx_scene_strength"] = json!(0.0);
            completed
        },
    );
    let first = &receipt["control"][1];
    let seed = first["seed"].as_u64().unwrap();
    let prompt = first["prompt"].as_str().unwrap();
    let saved = Arc::new(Mutex::new(None));
    let mut decoded_request = Take {
        name: "decoded-guide",
        prompt,
        seed,
        source: Some(&parent),
        protection: None,
    }
    .request(&saved);
    decoded_request.extensions.h3_mut().continuity = None;
    assert!(generator
        .validate_video_request(&decoded_request)
        .unwrap()
        .is_none());
    let task = generator
        .resolve_task_with_resolution(&decoded_request)
        .unwrap()
        .2;
    assert!(task.is_composed());
    let started = Instant::now();
    let result = generator
        .generate_with_execution_report(&decoded_request, &mut |_| {})
        .unwrap();
    let elapsed = started.elapsed().as_secs_f64();
    let Some(GenerationOutput::Video {
        frames,
        fps,
        audio: Some(audio),
    }) = result.generation.output
    else {
        panic!("composed decoded guide must generate video and a soundtrack");
    };
    assert_eq!((frames.len(), fps), (FRAMES, FPS));
    assert!(lock_recover(&saved).is_none());
    let metrics = summarize_take(
        &frames,
        Some(&audio),
        &parent.preview[0],
        Some((&parent.last_retained, HELD)),
    )
    .unwrap();
    assert!(metrics["moving_pairs"].as_u64().unwrap() > 0);
    write_preview_row(
        &output.join("h3_decoded_guide.png"),
        [
            &parent.last_retained,
            &frames[HELD],
            &frames[FRAMES / 2],
            &frames[FRAMES - 1],
        ],
    );
    receipt["decoded_guide"] = json!({
        "index": 1, "seed": seed, "prompt": prompt, "parent_digest": parent.receipt["state_digest"],
        "decoded_video_frames": frames.len(), "native_carry_used": false, "composed_guide": true,
        "source_frame_start": ADVANCE, "source_frame_count": parent.guide.len(),
        "source_audio_sample_frames": parent.guide_audio.samples.len()/2,
        "metrics": metrics, "elapsed_seconds": elapsed,
    });
    std::fs::write(
        output.join("long_chain_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    spec.source_inventory()
        .expect("pinned proof inputs")
        .verify_unchanged()
        .expect("Q8 fixture changed during the long-chain proof");
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED model::protection_model_proof::h3_native_long_chain_real"
    );
}
