//! SW-7522 weight-free NAG denoise proofs on the committed tiny 2-block Wan fixtures: the dense /
//! TI2V loops and the A14B dual-expert switch.

use super::*;
use crate::transformer::nag_tests::{normal, oracle_config, tiny_cfg, tiny_wan};
use mlx_gen::gen_core::{FeatureParams, NagConfig};
use mlx_gen::testing::max_abs_diff_f32;
use mlx_rs::ops::indexing::IndexOp;

fn nag_request(config: NagConfig) -> GenerationRequest {
    GenerationRequest {
        prompt: "a cat walking across a sunny garden".into(),
        guidance: Some(1.0),
        steps: Some(3),
        features: FeatureParams {
            nag: Some(config),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The two requests that turn NAG off: phi 0 and alpha 0.
fn off_requests() -> [GenerationRequest; 2] {
    let mut phi = oracle_config();
    phi.phi = 0.0;
    let mut alpha = oracle_config();
    alpha.alpha = 0.0;
    [nag_request(phi), nag_request(alpha)]
}

fn frame(latents: &Array, index: i32) -> Array {
    latents.index((.., index..index + 1, .., ..))
}

/// SW-7522 TI2V-5B denoise with NAG, weight-free: the request resolves NAG through the route
/// capability, guided denoising moves the generated frame while the pinned first frame stays the
/// clean conditioning bit for bit, the production denoise leaves the pinned frame's rows unguided
/// (guiding them too moves the generated frame), the dense T2V loop is guided too, NAG alongside a
/// CFG uncond is refused, and a request with phi 0 or alpha 0 denoises bit-identically to one
/// without NAG.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn ti2v_nag_denoise_guides_generated_frames_and_off_is_bit_identical() {
    let cfg = tiny_cfg();
    let dit = tiny_wan("s5_low");
    let descriptor = crate::model::descriptor();
    let config = descriptor
        .capabilities
        .resolve_nag(&nag_request(oracle_config()))
        .unwrap()
        .cloned()
        .expect("NAG resolves with CFG off");
    let text = cfg.text_dim as i32;
    let ctx = dit.embed_text(&normal(&[3, text], 11)).unwrap();
    let raw_negative = normal(&[5, text], 12);

    // Two latent frames of 2x2 tokens; the TI2V pin conditions frame 0.
    let pins = [(0usize, 1.0f32)];
    let (mask, mask_tokens) = build_ti2v_mask(&pins, 16, 2, 4, 4, cfg.patch_size);
    let z_img = normal(&[16, 1, 4, 4], 13);
    let init = ti2v_blend_init(&z_img, &mask, &normal(&[16, 2, 4, 4], 14)).unwrap();
    let shared = crate::nag::pinned_grid_frames(&pins, cfg.patch_size.0);
    assert_eq!(shared, vec![0]);
    let nag = WanNagRequest {
        negative: &raw_negative,
        config: &config,
        shared_frames: &shared,
    };
    let cancel = CancelFlag::new();
    let ti2v = |nag: Option<WanNagRequest<'_>>| {
        denoise_ti2v_nag(
            &dit,
            SolverKind::Euler,
            1000,
            3,
            5.0,
            1.0,
            &ctx,
            None,
            &init,
            &z_img,
            &mask,
            &mask_tokens,
            &cancel,
            &mut |_| {},
            nag,
        )
        .unwrap()
    };
    let plain = denoise_ti2v(
        &dit,
        SolverKind::Euler,
        1000,
        3,
        5.0,
        1.0,
        &ctx,
        None,
        &init,
        &z_img,
        &mask,
        &mask_tokens,
        &cancel,
        &mut |_| {},
    )
    .unwrap();
    let guided = ti2v(Some(nag));
    assert!(
        max_abs_diff_f32(&frame(&guided, 1), &frame(&plain, 1)) > 0.0,
        "NAG guides the generated frame"
    );
    assert_eq!(
        max_abs_diff_f32(&frame(&guided, 0), &z_img),
        0.0,
        "the pinned frame stays the clean conditioning"
    );
    // The mask blend resets the pinned frame whatever the DiT predicts there, so its latent
    // proves nothing about the span. Through the second block's self-attention the pinned rows'
    // cross-attention output reaches frame 1, so guiding every row (no shared frame) must move
    // frame 1 away from the production run.
    let all_target = ti2v(Some(WanNagRequest {
        shared_frames: &[],
        ..nag
    }));
    assert!(
        max_abs_diff_f32(&frame(&all_target, 1), &frame(&guided, 1)) > 0.0,
        "the production denoise leaves the pinned frame's rows unguided"
    );
    assert_eq!(
        max_abs_diff_f32(&frame(&all_target, 0), &z_img),
        0.0,
        "the blend still pins frame 0 when it is guided"
    );
    for request in off_requests() {
        let resolved = descriptor.capabilities.resolve_nag(&request).unwrap();
        assert!(resolved.is_none(), "phi 0 or alpha 0 bypasses NAG");
        assert_eq!(
            max_abs_diff_f32(&ti2v(None), &plain),
            0.0,
            "NAG off is bit-identical"
        );
    }

    // The dense T2V loop.
    let noise = normal(&[16, 2, 4, 4], 15);
    let dense = |nag: Option<WanNagRequest<'_>>, uncond: Option<&Array>| {
        denoise_approx_nag(
            &dit,
            SolverKind::Euler,
            1000,
            3,
            5.0,
            1.0,
            &ctx,
            uncond,
            &noise,
            &cancel,
            &mut |_| {},
            None,
            None,
            nag,
        )
    };
    let t2v_plain = denoise(
        &dit,
        SolverKind::Euler,
        1000,
        3,
        5.0,
        1.0,
        &ctx,
        None,
        &noise,
        &cancel,
        &mut |_| {},
    )
    .unwrap();
    let t2v_nag = WanNagRequest {
        shared_frames: &[],
        ..nag
    };
    let t2v_guided = dense(Some(t2v_nag), None).unwrap();
    assert!(max_abs_diff_f32(&t2v_guided, &t2v_plain) > 0.0);
    assert_eq!(
        max_abs_diff_f32(&dense(None, None).unwrap(), &t2v_plain),
        0.0
    );
    assert!(
        dense(Some(t2v_nag), Some(&ctx)).is_err(),
        "NAG alongside a CFG uncond is refused"
    );

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::nag_tests::ti2v_nag_denoise_guides_generated_frames_and_off_is_bit_identical");
}

/// SW-7522 A14B dual-expert NAG, weight-free: two distinct tiny experts run the high-noise range
/// then the low-noise range of one schedule, the provider way (one slice per expert, solver history
/// carried across the switch). The request resolves NAG through the route capability; each expert
/// projects the negative prompt through its own text embedder and binds it for its own range.
/// Guiding only one expert differs from guiding both, so NAG stays on across the switch for both
/// experts; the production MoE entry is the same composition; phi 0 or alpha 0 is bit-identical to
/// no NAG.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn a14b_nag_follows_the_expert_switch_and_off_is_bit_identical() {
    let cfg = tiny_cfg();
    let high = tiny_wan("s5_high");
    let low = tiny_wan("s5_low");
    let descriptor = crate::model::descriptor_t2v_14b();
    let config = descriptor
        .capabilities
        .resolve_nag(&nag_request(oracle_config()))
        .unwrap()
        .cloned()
        .expect("NAG resolves with CFG off");
    let text = cfg.text_dim as i32;
    let raw_positive = normal(&[3, text], 21);
    let raw_negative = normal(&[5, text], 22);
    assert!(
        max_abs_diff_f32(
            &high.embed_text(&raw_negative).unwrap(),
            &low.embed_text(&raw_negative).unwrap()
        ) > 0.0,
        "each expert projects the negative prompt itself"
    );
    let expert = |dit| Expert {
        transformer: dit,
        ctx_cond: dit.embed_text(&raw_positive).unwrap(),
        ctx_uncond: None,
        guidance: 1.0,
    };
    let (high_expert, low_expert) = (expert(&high), expert(&low));
    let nag = WanNagRequest {
        negative: &raw_negative,
        config: &config,
        shared_frames: &[],
    };

    let (steps, shift, boundary) = (4, 5.0, 875.0);
    let timesteps = crate::scheduler::integer_timesteps(&compute_sigmas(steps, shift, 1000), 1000);
    let k = crossing_index(&timesteps, boundary);
    assert_eq!(k, 2, "both experts own steps");
    let latent0 = normal(&[16, 2, 4, 4], 23);
    let grid = low.patch_grid(&latent0);
    let cancel = CancelFlag::new();
    let run = |high_nag: Option<WanNagRequest<'_>>, low_nag: Option<WanNagRequest<'_>>| {
        let mut latents = latent0.clone();
        let mut driver_state = mlx_gen::driver::DriverRunState::new();
        for (e, nag, range, phase) in [
            (&high_expert, high_nag, 0..k, 0),
            (&low_expert, low_nag, k..steps, 1),
        ] {
            denoise_expert_slice(
                SolverKind::Euler,
                1000,
                steps,
                shift,
                e,
                grid,
                None,
                &mut latents,
                range,
                phase,
                &cancel,
                &mut driver_state,
                &mut |_| {},
                nag,
            )
            .unwrap();
        }
        latents
    };
    let plain = run(None, None);
    let both = run(Some(nag), Some(nag));
    let high_only = run(Some(nag), None);
    let low_only = run(None, Some(nag));
    assert!(
        max_abs_diff_f32(&both, &plain) > 0.0,
        "NAG guides the render"
    );
    assert!(
        max_abs_diff_f32(&high_only, &plain) > 0.0,
        "the high expert is guided"
    );
    assert!(
        max_abs_diff_f32(&low_only, &plain) > 0.0,
        "the low expert is guided"
    );
    assert!(
        max_abs_diff_f32(&both, &high_only) > 0.0,
        "NAG stays on after the switch to the low expert"
    );
    assert!(
        max_abs_diff_f32(&both, &low_only) > 0.0,
        "NAG is on before the switch"
    );

    let moe = |nag: Option<WanNagRequest<'_>>| {
        denoise_moe_nag(
            &low_expert,
            &high_expert,
            boundary,
            SolverKind::Euler,
            1000,
            steps,
            shift,
            &latent0,
            None,
            &cancel,
            &mut |_| {},
            nag,
        )
        .unwrap()
    };
    assert_eq!(
        max_abs_diff_f32(&moe(Some(nag)), &both),
        0.0,
        "the production MoE entry binds NAG per expert the same way"
    );
    let plain_moe = denoise_moe(
        &low_expert,
        &high_expert,
        boundary,
        SolverKind::Euler,
        1000,
        steps,
        shift,
        &latent0,
        None,
        &cancel,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(max_abs_diff_f32(&plain_moe, &plain), 0.0);
    for request in off_requests() {
        assert!(descriptor
            .capabilities
            .resolve_nag(&request)
            .unwrap()
            .is_none());
        assert_eq!(
            max_abs_diff_f32(&moe(None), &plain_moe),
            0.0,
            "NAG off is bit-identical across the switch"
        );
    }

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::nag_tests::a14b_nag_follows_the_expert_switch_and_off_is_bit_identical");
}
