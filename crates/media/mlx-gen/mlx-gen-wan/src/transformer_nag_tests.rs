//! SW-7522 weight-free NAG proofs on the committed tiny 2-block Wan fixtures
//! (`tests/fixtures/s5_{low,high}.safetensors`) with seeded synthetic captions and latents.

use super::*;
use mlx_gen::gen_core::nag::NagBranch;
use mlx_gen::gen_core::NagConfig;
use mlx_gen::testing::max_abs_diff_f32;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::subtract;

/// The tiny Wan the `s5` fixtures were exported from.
pub(crate) fn tiny_cfg() -> WanModelConfig {
    let mut c = WanModelConfig::wan21_t2v_1_3b();
    c.dim = 128;
    c.num_heads = 1;
    c.num_layers = 2;
    c.ffn_dim = 256;
    c.freq_dim = 256;
    c.text_dim = 32;
    c.text_len = 8;
    c.in_dim = 16;
    c.out_dim = 16;
    c.vae_z_dim = 16;
    c
}

pub(crate) fn fixture(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(format!(
        "{}/tests/fixtures/{name}.safetensors",
        env!("CARGO_MANIFEST_DIR")
    ))
}

/// A resident tiny Wan from one committed fixture (`s5_low` / `s5_high`: two distinct experts).
pub(crate) fn tiny_wan(name: &str) -> WanTransformer {
    let weights = Weights::from_file(fixture(name)).unwrap();
    WanTransformer::from_weights(&weights, &tiny_cfg()).unwrap()
}

pub(crate) fn normal(shape: &[i32], seed: u64) -> Array {
    let key = mlx_rs::random::key(seed).unwrap();
    mlx_rs::random::normal::<f32>(shape, None, None, Some(&key)).unwrap()
}

/// Guided controls whose normalization never clips (`tau`) and that keep no positive share
/// (`alpha`), so one guided cross-attention is the oracle `1.5 * positive - 0.5 * negative`.
pub(crate) fn oracle_config() -> NagConfig {
    NagConfig {
        negative_prompt: "blurry, distorted".into(),
        phi: 0.5,
        tau: 20.0,
        alpha: 1.0,
    }
}

fn rows(x: &Array, start: i32, len: i32) -> Array {
    x.index((.., start..start + len, ..))
        .as_dtype(Dtype::Float32)
        .unwrap()
}

fn first(mut preds: Vec<Array>) -> Array {
    preds.remove(0)
}

/// SW-7522: NAG on the Wan text cross-attention. At one block it is the two-branch oracle on the
/// generated video rows, while the rows of a pinned conditioning frame keep the positive result.
/// Through the whole DiT an unbound forward is the ordinary forward bit for bit, a negative prompt
/// equal to the positive one reproduces the unguided forward (nothing but the text cross-attention
/// reads it), the per-token forward and the streamed (deferred, one-block window) stack bind NAG on
/// every block, and a CFG batch alongside NAG is refused.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn nag_guides_only_target_video_rows_of_the_text_cross_attention() {
    let cfg = tiny_cfg();
    let dit = tiny_wan("s5_low");
    let config = oracle_config();
    let positive = dit
        .embed_text(&normal(&[3, cfg.text_dim as i32], 1))
        .unwrap();
    let negative = dit
        .embed_text(&normal(&[5, cfg.text_dim as i32], 2))
        .unwrap();
    let positive_rows = positive.shape()[1] as usize;
    // Two latent frames of 2x2 tokens; frame 0 carries pinned conditioning.
    let queries = gen_core_family::wan_nag::video_query_spans(2, 4, |frame| frame == 0);
    let nag = WanCrossNag::new(&dit, &negative, positive_rows, &queries, config.clone()).unwrap();
    assert_eq!(nag.layout().query_ranges(NagBranch::Negative), vec![4..8]);

    // One text cross-attention.
    let attn = &dit.blocks[0].cross_attn;
    let hidden = normal(&[1, 8, cfg.dim as i32], 3);
    let positive_kv = attn.prepare_kv(&positive).unwrap();
    let negative_kv = attn.prepare_kv(&negative).unwrap();
    let positive_only = attn.forward(&hidden, &positive_kv).unwrap();
    let negative_only = attn.forward(&hidden, &negative_kv).unwrap();
    let guided = attn
        .forward_bound_nag(&hidden, &positive_kv, nag.block(0).unwrap())
        .unwrap();
    let oracle = subtract(
        multiply(positive_only.as_dtype(Dtype::Float32).unwrap(), scalar(1.5)).unwrap(),
        multiply(negative_only.as_dtype(Dtype::Float32).unwrap(), scalar(0.5)).unwrap(),
    )
    .unwrap();
    // The branch gap sets the scale of every bf16 tolerance below.
    let gap = max_abs_diff_f32(&rows(&positive_only, 4, 4), &rows(&negative_only, 4, 4));
    assert!(gap > 0.0, "the two captions differ");
    assert!(
        max_abs_diff_f32(&rows(&guided, 4, 4), &rows(&oracle, 4, 4)) < 0.1 * gap,
        "generated rows follow the two-branch oracle"
    );
    assert!(
        max_abs_diff_f32(&rows(&guided, 4, 4), &rows(&positive_only, 4, 4)) > 0.25 * gap,
        "NAG moves the generated rows"
    );
    assert!(
        max_abs_diff_f32(&rows(&guided, 0, 4), &rows(&positive_only, 0, 4)) < 0.05 * gap,
        "the pinned conditioning rows keep the positive result"
    );

    // The whole DiT.
    let latent = normal(&[16, 2, 4, 4], 4);
    let grid = dit.patch_grid(&latent);
    assert_eq!(grid, (2, 2, 2));
    let (cos, sin) = dit.prepare_rope(grid).unwrap();
    let cross_kv = dit.prepare_cross_kv(&positive).unwrap();
    let t = 833.0;
    let unguided = first(
        dit.forward_cached(&latent, t, &cross_kv, &cos, &sin, 1)
            .unwrap(),
    );
    let unbound = first(
        dit.forward_cached_nag(&latent, t, &cross_kv, &cos, &sin, 1, None)
            .unwrap(),
    );
    assert_eq!(
        max_abs_diff_f32(&unbound, &unguided),
        0.0,
        "an unbound forward is the ordinary forward"
    );
    let resident = first(
        dit.forward_cached_nag(&latent, t, &cross_kv, &cos, &sin, 1, Some(&nag))
            .unwrap(),
    );
    let effect = max_abs_diff_f32(&resident, &unguided);
    assert!(effect > 0.0, "NAG moves the DiT");
    let echo_nag =
        WanCrossNag::new(&dit, &positive, positive_rows, &queries, config.clone()).unwrap();
    let echo = first(
        dit.forward_cached_nag(&latent, t, &cross_kv, &cos, &sin, 1, Some(&echo_nag))
            .unwrap(),
    );
    assert!(
        max_abs_diff_f32(&echo, &unguided) < 0.05 * effect,
        "a negative equal to the positive caption is the unguided forward"
    );
    assert!(
        dit.forward_cached_nag(&latent, t, &cross_kv, &cos, &sin, 2, Some(&nag))
            .is_err(),
        "a CFG batch alongside NAG is refused"
    );

    // The per-token (TI2V mask-blend) forward.
    let t_tokens = multiply(Array::ones::<f32>(&[1, 8]).unwrap(), scalar(t)).unwrap();
    let token_unguided = first(
        dit.forward_tokens_cached(&latent, &t_tokens, &cross_kv, &cos, &sin, 1)
            .unwrap(),
    );
    let token_unbound = first(
        dit.forward_tokens_cached_nag(&latent, &t_tokens, &cross_kv, &cos, &sin, 1, None)
            .unwrap(),
    );
    assert_eq!(max_abs_diff_f32(&token_unbound, &token_unguided), 0.0);
    let token_guided = first(
        dit.forward_tokens_cached_nag(&latent, &t_tokens, &cross_kv, &cos, &sin, 1, Some(&nag))
            .unwrap(),
    );
    assert!(
        max_abs_diff_f32(&token_guided, &token_unguided) > 0.0,
        "NAG moves the per-token forward"
    );

    // The streamed stack, one block resident at a time.
    let weights = Weights::from_file(fixture("s5_low")).unwrap();
    let mut deferred = WanTransformer::from_weights_deferred(&weights, &cfg).unwrap();
    let stream = crate::residency::WanBlockStream::new(
        mlx_gen::WeightsSource::File(fixture("s5_low")),
        cfg.clone(),
        &[],
    )
    .unwrap();
    deferred
        .attach_block_stream(stream, 1, mlx_gen::CancelFlag::new())
        .unwrap();
    let streamed_kv = deferred.prepare_cross_kv(&positive).unwrap();
    let streamed_nag =
        WanCrossNag::new(&deferred, &negative, positive_rows, &queries, config).unwrap();
    let streamed = first(
        deferred
            .forward_cached_nag(&latent, t, &streamed_kv, &cos, &sin, 1, Some(&streamed_nag))
            .unwrap(),
    );
    assert!(
        max_abs_diff_f32(&streamed, &resident) < 0.05 * effect,
        "the streamed stack binds NAG on every block it loads"
    );

    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::nag_tests::nag_guides_only_target_video_rows_of_the_text_cross_attention");
}
