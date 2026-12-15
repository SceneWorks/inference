//! Normalized Attention Guidance (NAG) on a synthetic MiniMax-H3-Image DiT.
//!
//! The learned proof is gated from ordinary CI, registered in
//! `scripts/ci/model-inference-proofs.json`, and run only by the explicit model-proof workflow.

use super::pag_tests::{adapters, config, image_weights};
use super::*;
use crate::image_pipeline::ImageLayout;
use gen_core_h3::h3_schedule::SigmaSchedule;

fn wave(rows: usize, width: usize, step: f32) -> Tensor {
    let values: Vec<f32> = (0..rows * width)
        .map(|i| (i as f32 * step).sin() * 0.4)
        .collect();
    Tensor::from_vec(values, (1, rows, width), &Device::Cpu).unwrap()
}

fn values(x: &Tensor) -> Vec<f32> {
    x.flatten_all().unwrap().to_vec1().unwrap()
}

#[test]
fn a_shared_negative_caption_is_the_positive_prefix_and_then_its_own_rows() {
    let (positive, own) = (wave(5, 4, 0.3), wave(2, 4, 0.7));
    let tags = [1, 0, 0, 1, 1];
    let reuse = NegativeText::after_shared((&positive, &tags), 3, own.clone(), &[1, 1]).unwrap();
    assert_eq!(reuse.tags, [1, 0, 0, 1, 1]);
    assert_eq!(reuse.shared_rows, 3);
    let expected = [&values(&positive)[..3 * 4], &values(&own)].concat();
    assert_eq!(values(&reuse.context), expected);

    let alone = NegativeText::after_shared((&positive, &tags), 0, own.clone(), &[1, 1]).unwrap();
    assert_eq!((alone.tags, alone.shared_rows), (vec![1, 1], 0));
    assert_eq!(values(&alone.context), values(&own));
}

/// The oracle runs each branch as a separate ordinary request: one with the positive caption, one
/// with the negative caption in its place. With `alpha = 1`, a `tau` that never clips and the
/// feed-forward gate at zero, a guided block's residual is linear in the two branches' attention:
/// `positive + phi * (positive - negative)`. The proof also refuses the swapped combination, so a
/// request whose captions trade roles cannot pass.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn image_dit_nag_matches_a_two_branch_oracle_across_tiers_adapters_and_stream() {
    const STEP: usize = 2;
    let linear = NagConfig {
        negative_prompt: "blur".into(),
        phi: 2.0,
        tau: 20.0,
        alpha: 1.0,
    };
    let dir = tempfile::tempdir().unwrap();
    let adapters = adapters(dir.path());
    let device = Device::Cpu;
    let schedule = SigmaSchedule::h3_image_distilled().unwrap();
    let prepare = |bits: Option<usize>, streamed: bool| {
        let weights = image_weights(bits, &device);
        let mut dit = MiniMaxH3Dit::from_weights(&weights, &config(), &device, DType::F32).unwrap();
        crate::adapters::apply_minimax_h3_image_adapters(&mut dit, &adapters).unwrap();
        if streamed {
            dit.prepare_streamed(&device, 1).unwrap();
        }
        PreparedImageDit::prepare(dit, schedule.timesteps(), true).unwrap()
    };
    let patch = [1, 2, 2];
    let grids = [(2, 2), (4, 2)];
    let layout = |tags: &[u32]| {
        if tags.contains(&IMAGE) {
            ImageLayout::edit(tags, &grids, 4, 4, patch).unwrap()
        } else {
            ImageLayout::text_to_image(tags.len(), 4, 4, patch).unwrap()
        }
    };
    const TEXT: u32 = 1;
    const IMAGE: u32 = 0;
    let prefix = [TEXT, IMAGE, IMAGE, IMAGE];
    let edit_tags = |prompt: usize| [&prefix[..], &vec![TEXT; prompt]].concat();

    // (tags of the positive caption, tags of the negative one, rows they share). Text-to-image
    // captions differ in length. An edit's negative caption shares the positive vision rows, which
    // are those of a separate request only when both prompts have the same length.
    let cases = [
        (vec![TEXT; 5], vec![TEXT; 3], 0),
        (vec![TEXT; 3], vec![TEXT; 6], 0),
        (edit_tags(3), edit_tags(3), prefix.len()),
    ];
    for bits in [None, Some(8), Some(4)] {
        for (tags, negative_tags, shared_rows) in &cases {
            let case = format!("bits={bits:?} {tags:?} / {negative_tags:?} / {shared_rows}");
            let ordinary = layout(tags);
            let context = wave(tags.len(), 40, 0.19);
            let negative = NegativeText::after_shared(
                (&context, tags),
                *shared_rows,
                wave(negative_tags.len() - shared_rows, 40, 0.43),
                &negative_tags[*shared_rows..],
            )
            .unwrap();
            let rows = wave(ordinary.num_packed_image_rows(), 96, 0.31);

            let mut positive =
                ImageDit::from_prepared(prepare(bits, false), &ordinary, &context).unwrap();
            let alone = ImageDit::from_prepared(
                prepare(bits, false),
                &layout(negative_tags),
                &negative.context,
            )
            .unwrap();
            let before = positive
                .forward_traced(STEP, &rows, &mut ImageDitTrace::default())
                .unwrap();

            // A warm DiT that has already served an ordinary request.
            let mut guided =
                ImageDit::from_prepared(positive.into_prepared(), &ordinary, &context).unwrap();
            guided.bind_negative(&negative, &linear).unwrap();
            assert!(guided.bind_negative(&negative, &linear).is_err());
            let positive =
                ImageDit::from_prepared(prepare(bits, false), &ordinary, &context).unwrap();

            // The input of the stack: the ordinary one, then the rows of the negative caption.
            let input = |model: &ImageDit| {
                model
                    .dit
                    .image_stack_input(
                        &rows,
                        &model.text_rows,
                        &model.text_indices,
                        &model.image_indices,
                    )
                    .unwrap()
            };
            let (seq, text, own) = (
                ordinary.seq_len(),
                tags.len(),
                negative_tags.len() - shared_rows,
            );
            let packed = input(&guided);
            assert_eq!(packed.dim(1).unwrap(), seq + own, "{case}");
            assert_eq!(
                values(&packed.narrow(1, 0, seq).unwrap()),
                values(&input(&positive)),
                "{case}"
            );
            close(
                &packed.narrow(1, seq, own).unwrap(),
                &input(&alone).narrow(1, *shared_rows, own).unwrap(),
                &format!("{case}: refined negative rows"),
            );

            // One guided block against the two separate requests over the same hidden states.
            let mut trace = ImageDitTrace::new(&[0, 1]);
            let velocity =
                __model_proof_output!(guided.forward_traced(STEP, &rows, &mut trace)).unwrap();
            let mut hidden = packed;
            for layer in 0..2 {
                let mut modulation = guided.cache.modulation(layer).unwrap().clone();
                modulation.gate_mlp = modulation.gate_mlp.zeros_like().unwrap();
                let residual = |model: &ImageDit, hidden: &Tensor| {
                    let out = model
                        .block_forward(STEP, layer, hidden, Some(&modulation))
                        .unwrap();
                    (out - hidden).unwrap()
                };
                let part =
                    |x: &Tensor, start: usize, rows: usize| x.narrow(1, start, rows).unwrap();
                let media = seq - text;
                let own_hidden = Tensor::cat(
                    &[
                        &part(&hidden, 0, *shared_rows),
                        &part(&hidden, seq, own),
                        &part(&hidden, text, media),
                    ],
                    1,
                );
                let got = residual(&guided, &hidden);
                let pos = residual(&positive, &part(&hidden, 0, seq));
                let neg = residual(&alone, &own_hidden.unwrap());
                let target = ordinary.num_image_rows();
                let kept = seq - target;
                let case = format!("{case} layer {layer}");
                close(
                    &part(&got, 0, kept),
                    &part(&pos, 0, kept),
                    &format!("{case}: text and reference rows"),
                );
                close(
                    &part(&got, seq, own),
                    &part(&neg, *shared_rows, own),
                    &format!("{case}: negative rows"),
                );
                let end = neg.dim(1).unwrap() - target;
                let phi = f64::from(linear.phi);
                // `a + phi * (a - b)`.
                let guide = |a: &Tensor, b: &Tensor| {
                    ((a * (1.0 + phi)).unwrap() - (b * phi).unwrap()).unwrap()
                };
                let (pos_target, neg_target) = (part(&pos, kept, target), part(&neg, end, target));
                let expected = guide(&pos_target, &neg_target);
                let swapped = guide(&neg_target, &pos_target);
                let got_target = part(&got, kept, target);
                let (oriented, reversed) = (
                    max_diff(&got_target, &expected),
                    max_diff(&got_target, &swapped),
                );
                println!(
                    "{case}: target |NAG - (P + phi(P - N))| = {oriented:.3e}, \
                     |NAG - (N + phi(N - P))| = {reversed:.3e}, |P - N| = {:.3e}",
                    max_diff(&pos_target, &neg_target)
                );
                // `phi` scales the branches' f32 rounding as well.
                assert!(
                    oriented < 1e-5 * (1.0 + 2.0 * linear.phi),
                    "{case}: target rows: {oriented}"
                );
                assert!(
                    reversed > 1e-2,
                    "{case}: the target must not follow the swapped branches: {reversed}"
                );
                assert!(
                    max_diff(&expected, &pos_target) > 1e-3,
                    "{case}: the negative prompt must move the target"
                );

                // The whole forward runs these guided blocks.
                let next = guided.block_forward(STEP, layer, &hidden, None).unwrap();
                assert_eq!(values(&next), values(&trace.hidden[layer].1), "{case}");
                hidden = next;
            }
            assert_eq!(velocity.dims(), before.dims(), "{case}");
            assert_ne!(values(&velocity), values(&before), "{case}");
            assert!(matches!(
                guided.forward_perturbed(STEP, &rows, &[0]),
                Err(CandleError::Unsupported(_))
            ));

            // Streamed blocks (rung 4) give the resident result.
            {
                let request = crate::residency::tests::request();
                let _guard = crate::residency::RequestGuard::enter(
                    &request,
                    candle_gen::gen_core::LoadShape::DeferredMaterialization,
                    &device,
                )
                .unwrap();
                let mut streamed =
                    ImageDit::from_prepared(prepare(bits, true), &ordinary, &context).unwrap();
                streamed.bind_negative(&negative, &linear).unwrap();
                let got = streamed
                    .forward_traced(STEP, &rows, &mut ImageDitTrace::default())
                    .unwrap();
                close(&got, &velocity, &format!("{case}: streamed"));
            }

            // The NAG request leaves nothing on the warm DiT.
            let mut after =
                ImageDit::from_prepared(guided.into_prepared(), &ordinary, &context).unwrap();
            let after = after
                .forward_traced(STEP, &rows, &mut ImageDitTrace::default())
                .unwrap();
            assert_eq!(values(&after), values(&before), "{case}");
        }
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::nag_tests::image_dit_nag_matches_a_two_branch_oracle_across_tiers_adapters_and_stream");
}

/// `phi = 0` or `alpha = 0` is the NAG-off request (SW-7517 AC3, SW-F405 E2), whatever else the
/// config holds. The proof runs `generate_impl`'s own NAG step, `image_model::RequestNag`, on H3
/// Image's real descriptor: it decides which negative caption the conditioning phase encodes and
/// what is bound to the DiT. For an inactive config nothing is encoded or bound, there is no receipt,
/// admission prices the NAG-off shape, and the synthetic DiT's forward is the NAG-off one bit for bit
/// with the same attention calls. An active request on the same DiT is the control: its caption is
/// encoded, its rows are bound, every block attends twice and the output moves. A negative caption
/// bound with an inactive config is refused by the shared attention, never run as a second branch.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn inactive_nag_is_the_nag_off_request_bit_for_bit() {
    use crate::image_memory_strategy::admission::ImageRequestShape;
    use crate::image_model::RequestNag;
    use crate::nn::{attention_execution_report, reset_attention_execution_report};
    use candle_gen::gen_core::GenerationRequest;

    const STEP: usize = 2;
    const TEXT: u32 = 1;
    const IMAGE: u32 = 0;
    let nag_config = |negative_prompt: &str, phi: f32, tau: f32, alpha: f32| NagConfig {
        negative_prompt: negative_prompt.into(),
        phi,
        tau,
        alpha,
    };
    let request = |nag: Option<NagConfig>| {
        let mut req = GenerationRequest {
            prompt: "red".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        req.features.nag = nag;
        req
    };
    let capabilities = crate::image_model::image_descriptor().capabilities;
    let off = request(None);
    let inactive = [
        ("phi 0", nag_config("blur", 0.0, 20.0, 1.0)),
        ("alpha 0", nag_config("blur", 2.0, 20.0, 0.0)),
        ("phi 0 and alpha 0", nag_config("blur", 0.0, 20.0, 0.0)),
        // The bypass reads no other field, so ones an active config is refused for do not matter.
        ("phi 0, blank negative", nag_config(" ", 0.0, 20.0, 1.0)),
        (
            "alpha 0, tau out of range",
            nag_config("blur", 2.0, 25.0, 0.0),
        ),
    ];
    let active = request(Some(nag_config("blur", 2.0, 20.0, 1.0)));

    let device = Device::Cpu;
    let schedule = SigmaSchedule::h3_image_distilled().unwrap();
    let prepare = || {
        let weights = image_weights(None, &device);
        let dit = MiniMaxH3Dit::from_weights(&weights, &config(), &device, DType::F32).unwrap();
        PreparedImageDit::prepare(dit, schedule.timesteps(), true).unwrap()
    };
    let patch = [1, 2, 2];
    let prefix = [TEXT, IMAGE, IMAGE, IMAGE];
    let edit = [&prefix[..], &[TEXT; 3]].concat();
    for (tags, layout) in [
        (
            vec![TEXT; 5],
            ImageLayout::text_to_image(5, 4, 4, patch).unwrap(),
        ),
        (
            edit.clone(),
            ImageLayout::edit(&edit, &[(2, 2), (4, 2)], 4, 4, patch).unwrap(),
        ),
    ] {
        let context = wave(tags.len(), 40, 0.19);
        let shared_rows = if tags.contains(&IMAGE) {
            prefix.len()
        } else {
            0
        };
        let negative = NegativeText::after_shared(
            (&context, &tags),
            shared_rows,
            wave(3, 40, 0.43),
            &[TEXT; 3],
        )
        .unwrap();
        let rows = wave(layout.num_packed_image_rows(), 96, 0.31);
        // `generate_impl` from the request on: resolve NAG, encode the negative caption it asks for
        // (the conditioning phase returns a `NegativeText` exactly then), bind, and denoise one step.
        let render = |req: &GenerationRequest| {
            let nag = RequestNag::resolve(&capabilities, req).unwrap();
            let caption = nag.negative_prompt();
            let encoded = caption.map(|_| &negative);
            let mut model = ImageDit::from_prepared(prepare(), &layout, &context).unwrap();
            let velocity = nag
                .bind(&mut model, encoded)
                .and_then(|()| {
                    // Count the denoise forward's attention only, not the caption refiner's.
                    reset_attention_execution_report();
                    __model_proof_output!(model.forward_traced(
                        STEP,
                        &rows,
                        &mut ImageDitTrace::default()
                    ))
                })
                .map(|velocity| values(&velocity))
                .map_err(|error| error.to_string());
            let report = attention_execution_report();
            (
                velocity,
                report.flash_calls + report.materialized_calls,
                model.text_indices.len(),
                caption.map(String::from),
                model.nag.is_some(),
            )
        };
        let case = format!("{tags:?}");
        let (want, calls, text_rows, caption, bound) = render(&off);
        let want = want.unwrap();
        assert!(caption.is_none() && !bound && calls > 0, "{case}");
        for (what, nag) in &inactive {
            let req = request(Some(nag.clone()));
            assert_eq!(
                render(&req),
                (Ok(want.clone()), calls, text_rows, None, false),
                "{case} {what}: not the NAG-off request"
            );
        }

        // The control: active NAG encodes and binds the negative caption and doubles the block
        // attention.
        let (guided, guided_calls, guided_rows, caption, bound) = render(&active);
        assert_eq!((caption.as_deref(), bound), (Some("blur"), true), "{case}");
        assert_eq!(guided_rows, text_rows + 3, "{case}");
        assert_eq!(guided_calls, calls + config().num_layers as u64, "{case}");
        assert_ne!(guided.unwrap(), want, "{case}");

        // An inactive config that reached the DiT anyway is refused, not attended twice.
        for (what, nag) in &inactive {
            let mut model = ImageDit::from_prepared(prepare(), &layout, &context).unwrap();
            model.bind_negative(&negative, nag).unwrap();
            let refused = model.forward_traced(STEP, &rows, &mut ImageDitTrace::default());
            assert!(
                matches!(&refused, Err(e) if e.to_string().contains("inactive NAG")),
                "{case} {what}: {refused:?}"
            );
        }
    }

    // The same resolution gives no receipt, and admission prices the NAG-off shape.
    let steps = candle_gen::gen_core::h3_image::FIXED_STEPS;
    let off_nag = RequestNag::resolve(&capabilities, &off).unwrap();
    assert_eq!(off_nag, RequestNag::default());
    let active_nag = RequestNag::resolve(&capabilities, &active).unwrap();
    assert!(active_nag.execution_report(steps).is_some());
    for (what, nag) in &inactive {
        let req = request(Some(nag.clone()));
        let resolved = RequestNag::resolve(&capabilities, &req).unwrap();
        assert_eq!(resolved, RequestNag::default(), "{what}");
        assert_eq!(resolved.execution_report(steps), None, "{what}");
        assert!(req.active_nag().is_none(), "{what}");
        assert_eq!(
            ImageRequestShape::from_request(&req).unwrap(),
            ImageRequestShape::from_request(&off).unwrap(),
            "{what}: admission"
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::model::nag_tests::inactive_nag_is_the_nag_off_request_bit_for_bit");
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    let diff = (a - b).unwrap().abs().unwrap().max_all().unwrap();
    diff.to_scalar().unwrap()
}

fn close(got: &Tensor, expected: &Tensor, what: &str) {
    assert_eq!(got.dims(), expected.dims(), "{what}");
    let diff = max_diff(got, expected);
    assert!(diff < 1e-5, "{what}: {diff}");
}
