//! Normalized Attention Guidance (NAG) on the SDXL UNet's text cross-attention.
//!
//! The learned proofs are gated from ordinary CI, registered in
//! `scripts/ci/model-inference-proofs.json`, and run only by the explicit model-proof workflow.

use super::*;
use candle_core::Device;
use candle_gen::gen_core::{self, GenerationRequest, NagConfig, PagConfig};

/// `alpha = 1` and a `tau` that never clips make guidance linear in the two branches' attention:
/// `(1 + phi) * positive - phi * negative`, which the oracle below reproduces with two ordinary
/// calls.
fn linear_nag() -> NagConfig {
    NagConfig {
        negative_prompt: "blur".into(),
        phi: 0.5,
        tau: 20.0,
        alpha: 1.0,
    }
}

fn wave(shape: (usize, usize, usize), step: f32) -> Tensor {
    let n = shape.0 * shape.1 * shape.2;
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin() * 0.5).collect();
    Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
}

/// Replace every variable's random initialization with a fixed wave, so the proof is reproducible.
fn fix_weights(varmap: &nn::VarMap) {
    let vars = candle_gen::lock_recover(varmap.data());
    let mut names: Vec<&String> = vars.keys().collect();
    names.sort();
    for (index, name) in names.into_iter().enumerate() {
        let var = &vars[name];
        let n = var.elem_count();
        let step = 0.07 + index as f32 * 0.013;
        let scale = if name.ends_with("weight") && var.rank() == 2 {
            1.0 / (var.dims()[1] as f32).sqrt()
        } else {
            0.1
        };
        let values: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * step).sin() + 0.25 * (i as f32 * 0.31).cos()) * scale)
            .collect();
        let fixed = Tensor::from_vec(values, var.shape(), var.device()).unwrap();
        var.set(&fixed).unwrap();
    }
}

fn values(x: &Tensor) -> Vec<f32> {
    x.flatten_all().unwrap().to_vec1().unwrap()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap()
}

fn close(got: &Tensor, expected: &Tensor, what: &str) {
    let diff = max_diff(got, expected);
    assert!(diff < 1e-4, "{what}: max |diff| {diff}");
}

#[test]
fn a_cross_layout_guides_the_latent_rows_against_both_captions() {
    let layout = cross_nag_layout(12, 77, 154).unwrap();
    assert_eq!(
        layout,
        candle_gen::gen_core::nag::NagLayout::cross(12, 77, 154).unwrap()
    );
    assert_eq!(layout.target_rows(), 12);
}

#[test]
fn one_negative_caption_serves_every_sample() {
    let negative = wave((1, 3, 4), 0.2);
    let nag = NagText::new("sdxl", negative.clone(), NagConfig::default());
    let rows = nag.negative_rows(2).unwrap();
    assert_eq!(rows.dims(), [2, 3, 4]);
    let expected = [values(&negative), values(&negative)].concat();
    assert_eq!(values(&rows), expected);
    assert_eq!(values(&nag.negative_rows(1).unwrap()), values(&negative));

    let two = NagText::new("sdxl", wave((2, 3, 4), 0.2), NagConfig::default());
    assert!(two.negative_rows(3).is_err());
}

/// Every SDXL-family route runs the shared UNet text cross-attention, so every one declares the one
/// SDXL NAG capability over the one workspace, at its own default guidance: the plain route, the
/// IP-Adapter route, and the composed edit, detail and ControlNet routes (MLX serves all of these
/// modes through its single SDXL route with NAG). NAG replaces CFG, refuses PAG, and an inactive
/// setting is exactly the ordinary path.
#[test]
fn every_sdxl_route_declares_the_shared_nag_capability() {
    let guided = |guidance: Option<f32>| GenerationRequest {
        prompt: "a lighthouse".into(),
        guidance,
        features: gen_core::FeatureParams {
            nag: Some(NagConfig {
                negative_prompt: "blurry".into(),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    let base = crate::descriptor();
    assert_eq!(base.capabilities.nag, Some(crate::sdxl_nag_capability()));
    // Only the providers that run the `lightning` sampler CFG-free declare its selected default.
    for (descriptor, default_guidance, lightning_cfg_free) in [
        (base, 7.0, true),
        (crate::route_wrappers::ip_adapter_descriptor(), 5.0, false),
        (crate::route_wrappers::edit_descriptor(), 5.0, false),
        (crate::route_wrappers::detail_descriptor(), 5.0, false),
        (crate::route_wrappers::control_route_descriptor(), 7.0, true),
        (crate::control_provider::control_descriptor(), 7.0, true),
    ] {
        let id = descriptor.id;
        let capabilities = &descriptor.capabilities;
        let nag = capabilities
            .nag
            .unwrap_or_else(|| panic!("{id} must declare NAG"));
        assert_eq!(
            nag,
            crate::sdxl_route_nag_capability(default_guidance),
            "{id}"
        );
        assert_eq!(nag.cfg_off_guidance, 1.0, "{id}");
        assert_eq!(nag.workspace, Some(crate::SDXL_NAG_WORKSPACE), "{id}");
        let request = guided(Some(1.0));
        let resolved = capabilities.resolve_nag(&request).unwrap();
        assert_eq!(resolved.unwrap().negative_prompt, "blurry", "{id}");
        // The route's default guidance is CFG on: NAG must turn it off explicitly.
        assert!(capabilities.resolve_nag(&guided(None)).is_err(), "{id}");
        assert!(
            capabilities.resolve_nag(&guided(Some(5.0))).is_err(),
            "{id}"
        );
        let mut pag = guided(Some(1.0));
        pag.features.pag = Some(PagConfig {
            scale: 1.5,
            ..Default::default()
        });
        assert!(capabilities.resolve_nag(&pag).is_err(), "{id}");
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let mut off = guided(Some(1.0));
            let nag = off.features.nag.as_mut().unwrap();
            (nag.phi, nag.alpha) = (phi, alpha);
            assert!(capabilities.resolve_nag(&off).unwrap().is_none(), "{id}");
        }
        // The `lightning` sampler runs CFG-free where the provider says so: NAG there needs no
        // `guidance`, and an explicit CFG scale is still refused.
        let lightning = |guidance: Option<f32>| GenerationRequest {
            sampler: Some("lightning".into()),
            ..guided(guidance)
        };
        assert_eq!(
            capabilities.nag_selected_default,
            lightning_cfg_free.then_some(crate::SDXL_NAG_SELECTED_DEFAULT),
            "{id}"
        );
        assert_eq!(
            capabilities.resolve_nag(&lightning(None)).is_ok(),
            lightning_cfg_free,
            "{id}"
        );
        assert!(
            capabilities.resolve_nag(&lightning(Some(7.0))).is_err(),
            "{id}"
        );
    }
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn nag_guides_only_the_text_cross_attention() {
    let device = Device::Cpu;
    let varmap = nn::VarMap::new();
    let vb = nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let (query_dim, context_dim, heads, dim_head) = (32, 24, 2, 8);
    let cross = CrossAttention::new(
        vb.pp("attn2"),
        query_dim,
        Some(context_dim),
        heads,
        dim_head,
        false,
        64,
    )
    .unwrap();
    let self_attention =
        CrossAttention::new(vb.pp("attn1"), query_dim, None, heads, dim_head, false, 64).unwrap();
    fix_weights(&varmap);
    let xs = wave((1, 12, query_dim), 0.37);
    let positive = wave((1, 5, context_dim), 0.11);
    let negative = wave((1, 7, context_dim), 0.53);
    let nag = NagText::new("sdxl", negative.clone(), linear_nag());

    // NAG off is the ordinary call, bit for bit.
    let plain = __model_proof_output!(cross.forward(&xs, Some(&positive))).unwrap();
    let off = cross.forward_nag(&xs, Some(&positive), None).unwrap();
    assert_eq!(values(&off), values(&plain));

    // A self-attention never reads the caption, so NAG leaves it alone.
    let own = self_attention.forward(&xs, None).unwrap();
    let own_guided = self_attention.forward_nag(&xs, None, Some(&nag)).unwrap();
    assert_eq!(values(&own_guided), values(&own));

    // NAG on: the guided cross-attention against a separate positive and negative call.
    let negative_only = cross.forward(&xs, Some(&negative)).unwrap();
    let guided =
        __model_proof_output!(cross.forward_nag(&xs, Some(&positive), Some(&nag))).unwrap();
    let oracle = ((&plain * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
    close(&guided, &oracle, "two-branch oracle");
    assert!(max_diff(&guided, &plain) > 1e-3, "NAG must move the output");

    // Every sample of a batch is guided against the one encoded negative caption.
    let batch = Tensor::cat(&[&xs, &xs.affine(0.5, 0.1).unwrap()], 0).unwrap();
    let batched = cross
        .forward_nag(
            &batch,
            Some(&Tensor::cat(&[&positive, &positive], 0).unwrap()),
            Some(&nag),
        )
        .unwrap();
    for sample in 0..2 {
        let one = batch.narrow(0, sample, 1).unwrap();
        let alone = cross
            .forward_nag(&one, Some(&positive), Some(&nag))
            .unwrap();
        close(
            &batched.narrow(0, sample, 1).unwrap(),
            &alone,
            "batched sample",
        );
    }

    // The IP-Adapter image term is a separate, unguided attention added after the guided text term:
    // it shifts the guided and the unguided output by the same amount.
    let mut with_ip = cross.clone();
    let key_ip = wave((heads, 4, dim_head), 0.29);
    let value_ip = wave((heads, 4, dim_head), 0.41);
    with_ip.apply_precomputed_ip(Some((key_ip, value_ip)), 0.7);
    let plain_ip = with_ip.forward(&xs, Some(&positive)).unwrap();
    let guided_ip = with_ip
        .forward_nag(&xs, Some(&positive), Some(&nag))
        .unwrap();
    assert!(
        max_diff(&plain_ip, &plain) > 1e-3,
        "the IP term must contribute"
    );
    close(
        &(&guided_ip - &guided).unwrap(),
        &(&plain_ip - &plain).unwrap(),
        "IP term outside the guidance",
    );
    assert_eq!(
        values(&with_ip.forward_nag(&xs, Some(&positive), None).unwrap()),
        values(&plain_ip)
    );

    // A whole spatial transformer: off is bit-identical; on moves it; and a negative caption equal to
    // the positive one reproduces the unguided output, so self-attention, feed-forward and the
    // projections see nothing of NAG beyond the guided text term.
    let transformer = SpatialTransformer::new(
        vb.pp("transformer"),
        32,
        heads,
        16,
        false,
        SpatialTransformerConfig {
            depth: 2,
            num_groups: 8,
            context_dim: Some(context_dim),
            use_linear_projection: true,
        },
    )
    .unwrap();
    fix_weights(&varmap);
    let latent = wave((1, 32, 12), 0.19).reshape((1, 32, 4, 3)).unwrap();
    let unguided = __model_proof_output!(transformer.forward(&latent, Some(&positive))).unwrap();
    let off = transformer
        .forward_nag(&latent, Some(&positive), None)
        .unwrap();
    assert_eq!(values(&off), values(&unguided));
    let on = transformer
        .forward_nag(&latent, Some(&positive), Some(&nag))
        .unwrap();
    assert!(
        max_diff(&on, &unguided) > 1e-4,
        "NAG must move the transformer"
    );
    let same = NagText::new(
        "sdxl",
        positive.clone(),
        NagConfig {
            negative_prompt: "the positive caption".into(),
            ..Default::default()
        },
    );
    let neutral = transformer
        .forward_nag(&latent, Some(&positive), Some(&same))
        .unwrap();
    close(&neutral, &unguided, "a negative equal to the positive");

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED unet::attention::nag_tests::nag_guides_only_the_text_cross_attention"
    );
}
