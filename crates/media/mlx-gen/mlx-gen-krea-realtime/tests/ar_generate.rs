//! Krea Realtime 14B **Self-Forcing few-step AR chunk loop** verification (sc-8437, S4) — torch-free,
//! tiny random-weight fixtures (no real 28.58 GB checkpoint, OOM-safe).
//!
//! The scheduler math (shifted-sigma table + timestep→sigma lookup, the Euler `x0` step, the renoise)
//! is pinned by hand-computed unit tests in `src/scheduler.rs`; the loop structure (forward count =
//! chunks × steps, `is_final` once per chunk, seed determinism, loop-level KV threading) by
//! weight-free unit tests in `src/generate.rs`. This file drives the loop through the **real** S3
//! causal transformer on a tiny geometry to pin the end-to-end integration:
//!
//!   * correct output latent shape `[out_dim, num_frames, H, W]` and chunk count `= ceil(frames / fpb)`;
//!   * **determinism** — same seed ⇒ identical latents, a different seed ⇒ different;
//!   * **KV threading** — the persistent cache grows by exactly one chunk per chunk to
//!     `num_frames · frame_seq_length` (a fresh-per-chunk cache would end at one chunk's tokens, and
//!     `forward_chunk`'s `start == stored_tokens` precondition would reject a mis-threaded chunk);
//!   * a geometry mismatch and an empty-schedule/steps misuse are rejected.
//!
//! Latent-sequence *coherence* against the real weights is validated downstream (S6 decode / S13
//! real-weight e2e); S4 asserts schedule-correctness + loop structure + determinism.

use std::collections::HashMap;

use mlx_gen::gen_core::NagConfig;
use mlx_gen::testing::max_abs_diff;
use mlx_gen::{CancelFlag, Progress};
use mlx_gen_krea_realtime::{
    generate_i2v_latents, generate_latents, generate_latents_conditioned_into,
    generate_latents_into, generate_v2v_latents, load_krea_realtime_transformer, ArGenParams,
    CausalKreaTransformer, CausalKvCache, KreaRealtimeConfig, KreaRealtimeNag, RefConditioning,
};
use mlx_rs::{Array, Dtype};

/// A never-cancelled flag for the deterministic / structure integration tests (per-step cancel is
/// exercised weight-free at the loop level in `src/generate.rs`; sc-8441 S8).
fn no_cancel() -> CancelFlag {
    CancelFlag::new()
}

/// A no-op progress sink for the integration tests that do not assert on progress.
fn sink() -> impl FnMut(Progress) {
    |_| {}
}

/// A tiny but structurally-complete Krea Realtime / Wan-2.1 geometry (dim 64, 2 heads → head_dim 32,
/// 2 layers), with a small AR block geometry: `num_frames_per_block = 2`, `frame_seq_length = 4`
/// (h·w = 2·2 for a 4×4 latent under patch 2×2) ⇒ block size 8 tokens; global attention.
fn tiny_cfg() -> KreaRealtimeConfig {
    let mut c = KreaRealtimeConfig::krea_realtime_14b();
    c.wan.dim = 64;
    c.wan.num_heads = 2; // head_dim 32
    c.wan.num_layers = 2;
    c.wan.ffn_dim = 128;
    c.wan.freq_dim = 32;
    c.wan.text_dim = 32;
    c.wan.text_len = 8;
    c.wan.in_dim = 16;
    c.wan.out_dim = 16;
    c.wan.patch_size = (1, 2, 2);
    c.ar.num_frames_per_block = 2;
    c.ar.frame_seq_length = 4; // h·w for a 4×4 latent
    c.ar.local_attn_size = -1; // global
    c.ar.sink_size = 0;
    c.ar.seq_length = 100_000; // global read window keeps the whole history
    c
}

/// Deterministic (seedless, reproducible) fill: `bias + scale · U(-0.5, 0.5)` via xorshift64. F16 to
/// match the native Krea checkpoint dtype (cast to bf16 on load).
fn det_fill(shape: &[i32], seed: u64, scale: f32, bias: f32) -> Array {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    let mut s = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x1234_5678);
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s >> 11) as f64 / (1u64 << 53) as f64;
        data.push(bias + scale * (u as f32 - 0.5));
    }
    Array::from_slice(&data, shape)
        .as_dtype(Dtype::Float16)
        .unwrap()
}

/// Build the full **native** (pre-sanitize) Wan-2.1 transformer inventory for the tiny geometry with
/// deterministic random weights (mirrors `causal_forward.rs`).
fn native_random_map(cfg: &KreaRealtimeConfig) -> HashMap<String, Array> {
    let w = &cfg.wan;
    let dim = w.dim as i32;
    let ffn = w.ffn_dim as i32;
    let text_dim = w.text_dim as i32;
    let freq = w.freq_dim as i32;
    let (pt, ph, pw) = w.patch_size;
    let (pt, ph, pw) = (pt as i32, ph as i32, pw as i32);
    let head_out = w.out_dim as i32 * pt * ph * pw;

    let mut map: HashMap<String, Array> = HashMap::new();
    let mut seed = 1u64;
    let mut put =
        |map: &mut HashMap<String, Array>, name: &str, shape: &[i32], scale: f32, bias: f32| {
            seed += 1;
            map.insert(name.to_string(), det_fill(shape, seed, scale, bias));
        };

    put(
        &mut map,
        "patch_embedding.weight",
        &[dim, w.in_dim as i32, pt, ph, pw],
        0.1,
        0.0,
    );
    put(&mut map, "patch_embedding.bias", &[dim], 0.05, 0.0);
    put(
        &mut map,
        "text_embedding.0.weight",
        &[dim, text_dim],
        0.1,
        0.0,
    );
    put(&mut map, "text_embedding.0.bias", &[dim], 0.05, 0.0);
    put(&mut map, "text_embedding.2.weight", &[dim, dim], 0.1, 0.0);
    put(&mut map, "text_embedding.2.bias", &[dim], 0.05, 0.0);
    put(&mut map, "time_embedding.0.weight", &[dim, freq], 0.1, 0.0);
    put(&mut map, "time_embedding.0.bias", &[dim], 0.05, 0.0);
    put(&mut map, "time_embedding.2.weight", &[dim, dim], 0.1, 0.0);
    put(&mut map, "time_embedding.2.bias", &[dim], 0.05, 0.0);
    put(
        &mut map,
        "time_projection.1.weight",
        &[6 * dim, dim],
        0.1,
        0.0,
    );
    put(&mut map, "time_projection.1.bias", &[6 * dim], 0.05, 0.0);
    put(&mut map, "head.head.weight", &[head_out, dim], 0.1, 0.0);
    put(&mut map, "head.head.bias", &[head_out], 0.05, 0.0);
    put(&mut map, "head.modulation", &[1, 2, dim], 0.05, 0.0);
    put(&mut map, "freqs", &[1024, 32], 0.0, 0.0); // dropped on sanitize

    for i in 0..w.num_layers {
        let p = format!("blocks.{i}");
        put(
            &mut map,
            &format!("{p}.modulation"),
            &[1, 6, dim],
            0.05,
            0.0,
        );
        for attn in ["self_attn", "cross_attn"] {
            for proj in ["q", "k", "v", "o"] {
                put(
                    &mut map,
                    &format!("{p}.{attn}.{proj}.weight"),
                    &[dim, dim],
                    0.12,
                    0.0,
                );
                put(
                    &mut map,
                    &format!("{p}.{attn}.{proj}.bias"),
                    &[dim],
                    0.03,
                    0.0,
                );
            }
            put(
                &mut map,
                &format!("{p}.{attn}.norm_q.weight"),
                &[dim],
                0.1,
                1.0,
            );
            put(
                &mut map,
                &format!("{p}.{attn}.norm_k.weight"),
                &[dim],
                0.1,
                1.0,
            );
        }
        put(&mut map, &format!("{p}.norm3.weight"), &[dim], 0.1, 1.0);
        put(&mut map, &format!("{p}.norm3.bias"), &[dim], 0.03, 0.0);
        put(
            &mut map,
            &format!("{p}.ffn.0.weight"),
            &[ffn, dim],
            0.1,
            0.0,
        );
        put(&mut map, &format!("{p}.ffn.0.bias"), &[ffn], 0.03, 0.0);
        put(
            &mut map,
            &format!("{p}.ffn.2.weight"),
            &[dim, ffn],
            0.1,
            0.0,
        );
        put(&mut map, &format!("{p}.ffn.2.bias"), &[dim], 0.03, 0.0);
    }
    map
}

/// Load the tiny DiT, wrap it causal, and build a `[text_len, text_dim]` (f32) UMT5-shaped context.
fn setup() -> (CausalKreaTransformer, KreaRealtimeConfig, Array) {
    let cfg = tiny_cfg();
    let dit = load_krea_realtime_transformer(native_random_map(&cfg), &cfg).expect("load tiny DiT");
    let causal = CausalKreaTransformer::new(dit, &cfg);
    let context = det_fill(
        &[cfg.wan.text_len as i32, cfg.wan.text_dim as i32],
        99,
        1.0,
        0.0,
    )
    .as_dtype(Dtype::Float32)
    .unwrap();
    (causal, cfg, context)
}

fn params(seed: u64, frames: usize, steps: Option<usize>) -> ArGenParams {
    ArGenParams {
        seed,
        steps,
        num_latent_frames: frames,
        latent_height: 4,
        latent_width: 4,
        fps: 16,
        memory: Default::default(),
        nag: None,
    }
}

/// Correct latent-sequence shape + seed determinism through the real causal forward.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn generate_latents_shape_and_determinism() {
    let (causal, cfg, ctx) = setup();

    // 4 latent frames, fpb 2 ⇒ 2 chunks.
    let a = generate_latents(
        &causal,
        &cfg,
        &ctx,
        &params(42, 4, None),
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(
        a.shape(),
        &[cfg.wan.out_dim as i32, 4, 4, 4],
        "latent sequence is [out_dim, num_frames, H, W]"
    );
    assert_eq!(a.dtype(), Dtype::Float32);

    // Same seed ⇒ bit-identical.
    let b = generate_latents(
        &causal,
        &cfg,
        &ctx,
        &params(42, 4, None),
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(max_abs_diff(&a, &b), 0.0, "same seed must be deterministic");

    // Different seed ⇒ different latents.
    let c = generate_latents(
        &causal,
        &cfg,
        &ctx,
        &params(43, 4, None),
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert!(
        max_abs_diff(&a, &c) > 0.0,
        "a different seed must change the latents"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED ar_generate::generate_latents_shape_and_determinism");
}

/// KV threading: the persistent cache grows by exactly one chunk per chunk, ending at
/// `num_frames · frame_seq_length` — both for a whole-block clip and a partial trailing block.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn generate_latents_threads_persistent_kv_cache() {
    let (causal, cfg, ctx) = setup();
    let fsl = cfg.ar.frame_seq_length;

    // 4 frames, fpb 2 ⇒ 2 full chunks.
    let mut cache = causal.new_cache();
    let out = generate_latents_into(
        &causal,
        &cfg,
        &ctx,
        &params(7, 4, None),
        &mut cache,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(out.shape(), &[cfg.wan.out_dim as i32, 4, 4, 4]);
    assert_eq!(
        cache.stored_tokens(),
        4 * fsl,
        "cache must accumulate every chunk's committed tokens (KV threading)"
    );
    assert_eq!(cache.num_layers(), cfg.wan.num_layers);

    // 3 frames, fpb 2 ⇒ chunks [2, 1] (partial trailing block).
    let mut cache3 = causal.new_cache();
    let out3 = generate_latents_into(
        &causal,
        &cfg,
        &ctx,
        &params(7, 3, None),
        &mut cache3,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(out3.shape(), &[cfg.wan.out_dim as i32, 3, 4, 4]);
    assert_eq!(cache3.stored_tokens(), 3 * fsl);

    // A non-empty cache is rejected (the driver owns the fresh-cache invariant).
    let err = generate_latents_into(
        &causal,
        &cfg,
        &ctx,
        &params(7, 4, None),
        &mut cache,
        &no_cancel(),
        &mut sink(),
    )
    .expect_err("a populated cache must be rejected");
    assert!(err.to_string().contains("empty"), "err: {err}");
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ar_generate::generate_latents_threads_persistent_kv_cache"
    );
}

/// A caller `steps` override changes the number of forwards and still produces the correct shape.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn generate_latents_honors_steps_override() {
    let (causal, cfg, ctx) = setup();
    let out = generate_latents(
        &causal,
        &cfg,
        &ctx,
        &params(11, 4, Some(3)),
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(out.shape(), &[cfg.wan.out_dim as i32, 4, 4, 4]);

    // A different step count generally yields a different trajectory than the 5-step default.
    let def = generate_latents(
        &causal,
        &cfg,
        &ctx,
        &params(11, 4, None),
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert!(
        max_abs_diff(&out, &def) > 0.0,
        "a 3-step override should differ from the 5-step default"
    );

    // steps = 0 is rejected.
    assert!(generate_latents(
        &causal,
        &cfg,
        &ctx,
        &params(11, 4, Some(0)),
        &no_cancel(),
        &mut sink()
    )
    .is_err());
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED ar_generate::generate_latents_honors_steps_override");
}

/// A latent geometry whose per-frame token count disagrees with `frame_seq_length` is rejected up
/// front (the S3 causal forward bakes `frame_seq_length` into its cache windowing / RoPE offset).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn generate_latents_rejects_geometry_mismatch() {
    let (causal, cfg, ctx) = setup();
    // 8×4 latent under patch 2×2 → (4·2) = 8 tokens/frame ≠ frame_seq_length 4.
    let bad = ArGenParams {
        seed: 1,
        steps: None,
        num_latent_frames: 2,
        latent_height: 8,
        latent_width: 4,
        fps: 16,
        memory: Default::default(),
        nag: None,
    };
    let err = generate_latents(&causal, &cfg, &ctx, &bad, &no_cancel(), &mut sink())
        .expect_err("mismatched per-frame token count must be rejected");
    assert!(err.to_string().contains("frame_seq_length"), "err: {err}");
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ar_generate::generate_latents_rejects_geometry_mismatch"
    );
}

/// S5 clean-context KV recompute (sc-8438), through the real tiny causal transformer. With recompute
/// **on** (the shipped default) the chunk's committed self-attention K/V is the clean-context rerun's
/// (on the clean `x0` at `context_noise`); with recompute **off** (the S4 baseline) it is the near-clean
/// final-denoise-step's. Both commit exactly once per chunk (identical committed token count), but the
/// committed K/V **differ** — proving the recompute genuinely commits the clean-context forward, not the
/// noisy final step. Same seed/model/context isolate the recompute as the only variable.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn recompute_commits_clean_context_kv_distinct_from_s4_baseline() {
    let (causal, cfg_on, ctx) = setup();
    assert!(
        cfg_on.ar.do_kv_recomp,
        "shipped reference default is recompute on"
    );
    let mut cfg_off = cfg_on.clone();
    cfg_off.ar.do_kv_recomp = false;

    let p = params(7, 2, None); // one chunk (num_frames == num_frames_per_block == 2)
    let fsl = cfg_on.ar.frame_seq_length;

    let mut cache_on = causal.new_cache();
    let _out_on = generate_latents_into(
        &causal,
        &cfg_on,
        &ctx,
        &p,
        &mut cache_on,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    let mut cache_off = causal.new_cache();
    let _out_off = generate_latents_into(
        &causal,
        &cfg_off,
        &ctx,
        &p,
        &mut cache_off,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();

    // Exactly one commit per chunk in both modes ⇒ identical committed token count.
    assert_eq!(cache_on.stored_tokens(), 2 * fsl);
    assert_eq!(
        cache_off.stored_tokens(),
        cache_on.stored_tokens(),
        "one commit per chunk regardless of recompute"
    );

    // The committed K differs: recompute-on stores the clean-context forward's K, recompute-off the
    // near-clean final-denoise-step's.
    let (k_on, _) = cache_on.layer_kv(0).unwrap().expect("on cache populated");
    let (k_off, _) = cache_off.layer_kv(0).unwrap().expect("off cache populated");
    assert_eq!(k_on.shape(), k_off.shape());
    assert!(
        max_abs_diff(&k_on, &k_off) > 0.0,
        "recompute must commit clean-context K/V distinct from the S4 near-clean-final-step K/V"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED ar_generate::recompute_commits_clean_context_kv_distinct_from_s4_baseline");
}

/// Bounded (streaming) window (sc-8438): a clip several windows long must (a) generate the correct
/// latents, (b) keep physical KV storage bounded to the window (eviction — not the full clip), and
/// (c) read only the last `max_attention_size` tokens each chunk without OOB. The window unit is the
/// reference's `local_attn_size × frame_seq_length` (frames), and the AR loop drives the windowed read.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn bounded_window_long_clip_stays_bounded_no_oob() {
    let mut cfg = tiny_cfg();
    cfg.ar.local_attn_size = 3; // 3 frames ⇒ max_attention_size = 3 × frame_seq_length
    let fsl = cfg.ar.frame_seq_length; // 4
    let window = cfg.ar.max_attention_size();
    assert_eq!(
        window,
        3 * fsl,
        "reference unit: local_attn_size frames × frame_seq_length"
    );

    let dit = load_krea_realtime_transformer(native_random_map(&cfg), &cfg).expect("load tiny DiT");
    let causal = CausalKreaTransformer::new(dit, &cfg);
    let ctx = det_fill(
        &[cfg.wan.text_len as i32, cfg.wan.text_dim as i32],
        99,
        1.0,
        0.0,
    )
    .as_dtype(Dtype::Float32)
    .unwrap();

    // 8 frames, fpb 2 ⇒ 4 chunks; committed 8·fsl = 32 ≫ window 12.
    let mut cache = causal.new_cache();
    let out = generate_latents_into(
        &causal,
        &cfg,
        &ctx,
        &params(5, 8, None),
        &mut cache,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();

    assert_eq!(
        out.shape(),
        &[cfg.wan.out_dim as i32, 8, 4, 4],
        "correct latents despite windowed eviction"
    );
    assert_eq!(
        cache.stored_tokens(),
        8 * fsl,
        "global committed count keeps growing"
    );
    assert!(
        cache.retained_tokens() < 8 * fsl,
        "eviction must actually happen for a clip longer than the window"
    );
    assert!(
        cache.retained_tokens() <= window + cfg.ar.num_frames_per_block * fsl,
        "physical KV storage stays bounded to the window (+ at most one chunk): {} (clip {})",
        cache.retained_tokens(),
        8 * fsl
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ar_generate::bounded_window_long_clip_stays_bounded_no_oob"
    );
}

// ── S7 i2v / v2v conditioning (sc-8440) ──────────────────────────────────────────────────────────

/// A clean (VAE-encoded) reference latent `[in_dim, frames, 4, 4]` (f32) — the stand-in for the still /
/// source clip the pipeline VAE-encodes before conditioning.
fn ref_latents(seed: u64, frames: i32) -> Array {
    det_fill(&[16, frames, 4, 4], seed, 1.0, 0.0)
        .as_dtype(Dtype::Float32)
        .unwrap()
}

fn frame_slice(latents: &Array, start: i32, count: i32) -> Array {
    let idx: Vec<i32> = (start..start + count).collect();
    latents
        .take_axis(Array::from_slice(&idx, &[count]), 1)
        .unwrap()
}

/// **i2v**: a VAE-encoded reference still **warms** the KV cache (its clean-context K/V is committed
/// before generation) and is prepended verbatim to the output, so the generated continuation differs
/// from a same-seed t2v run — the still actually influences generation (the first generated chunk
/// attends the warmed reference). Correct output shape; deterministic; a different still ⇒ a different
/// continuation.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn i2v_reference_warms_cache_and_conditions_generation() {
    let (causal, cfg, ctx) = setup();
    let reference = ref_latents(314, 1); // one still ⇒ F_ref = 1
    let reference_b = ref_latents(271, 1);
    let p = params(42, 2, None); // generate 2 frames

    let t2v = generate_latents(&causal, &cfg, &ctx, &p, &no_cancel(), &mut sink()).unwrap(); // [16, 2, 4, 4]
    let i2v = generate_i2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &reference,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();

    // (b) shape: the reference frame is prepended to the generated continuation.
    assert_eq!(
        i2v.shape(),
        &[16, 3, 4, 4],
        "F_ref (1) + num_latent_frames (2)"
    );
    // The reference frame is copied verbatim into output frame 0.
    assert_eq!(
        max_abs_diff(&frame_slice(&i2v, 0, 1), &reference),
        0.0,
        "the reference still is prepended verbatim"
    );

    // (a) DISCRIMINATING: the generated continuation differs from a same-seed t2v run — the ONLY
    // difference between the two runs is the warmed reference cache, so a difference proves the first
    // generated chunk attends the reference (the still influences generation).
    let gen = frame_slice(&i2v, 1, 2);
    assert!(
        max_abs_diff(&gen, &t2v) > 1e-4,
        "the warmed reference must change the generated frames vs t2v"
    );

    // (c) determinism: same seed ⇒ identical i2v latents.
    let i2v_again = generate_i2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &reference,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(
        max_abs_diff(&i2v, &i2v_again),
        0.0,
        "same seed ⇒ identical i2v latents"
    );

    // A different reference ⇒ a different continuation (the still actually conditions generation).
    let i2v_b = generate_i2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &reference_b,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert!(
        max_abs_diff(&gen, &frame_slice(&i2v_b, 1, 2)) > 1e-4,
        "a different reference still must change the generated continuation"
    );
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED ar_generate::i2v_reference_warms_cache_and_conditions_generation");
}

/// **Cache-warm correctness**: the reference frames' clean-context K/V populate the cache *before*
/// generation — after `generate_latents_conditioned_into` the committed count is `(F_ref +
/// num_latent_frames) · frame_seq_length`, i.e. one commit per reference block (the warm) plus one per
/// generated block. Mirrors the S5 clean-context commit applied to the reference.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn i2v_cache_warm_commits_reference_before_generation() {
    let (causal, cfg, ctx) = setup();
    let reference = ref_latents(314, 1);
    let p = params(42, 2, None);
    let cond = RefConditioning {
        context_latents: Some(reference.clone()),
        source: None,
    };
    let mut cache = causal.new_cache();
    let out = generate_latents_conditioned_into(
        &causal,
        &cfg,
        &ctx,
        &p,
        &cond,
        &mut cache,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();

    // Reference block(s) committed by the warm + one commit per generated block.
    assert_eq!(
        cache.stored_tokens(),
        (1 + 2) * cfg.ar.frame_seq_length,
        "cache holds the warmed reference frame + the generated frames"
    );
    assert_eq!(out.shape(), &[16, 3, 4, 4]);
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED ar_generate::i2v_cache_warm_commits_reference_before_generation");
}

/// **v2v**: a VAE-encoded source clip drives a strength-controlled init. The source and the strength
/// both influence the output (different source ⇒ different output at a partial strength; strength=0 vs
/// strength=1 differ), the shape is correct, generation is deterministic, and at `strength = 1` the
/// source is fully washed out (source-independent — a full regeneration).
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn v2v_source_and_strength_condition_generation() {
    let (causal, cfg, ctx) = setup();
    let source_a = ref_latents(11, 2); // one source frame per generated frame
    let source_b = ref_latents(22, 2);
    let p = params(5, 2, None);

    let v_a_half = generate_v2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &source_a,
        0.5,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(
        v_a_half.shape(),
        &[16, 2, 4, 4],
        "v2v output shape [C, num, H, W]"
    );

    // (a) a different source ⇒ a different output at a partial strength (the source conditions gen).
    let v_b_half = generate_v2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &source_b,
        0.5,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert!(
        max_abs_diff(&v_a_half, &v_b_half) > 1e-4,
        "a different source must change v2v output at strength 0.5"
    );

    // (b) the strength lever has an effect: strength 0 (keep source) vs strength 1 (regenerate) differ.
    let v_a_0 = generate_v2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &source_a,
        0.0,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    let v_a_1 = generate_v2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &source_a,
        1.0,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert!(
        max_abs_diff(&v_a_0, &v_a_1) > 1e-4,
        "strength 0 vs strength 1 must differ"
    );

    // (c) determinism: same seed + strength ⇒ identical.
    let v_a_half_2 = generate_v2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &source_a,
        0.5,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(
        max_abs_diff(&v_a_half, &v_a_half_2),
        0.0,
        "same seed + strength ⇒ identical v2v latents"
    );

    // (d) strength = 1 washes out the source: the init is pure noise (σ ≈ 1), so different sources
    // yield the same output — a full regeneration that no longer tracks the source.
    let v_b_1 = generate_v2v_latents(
        &causal,
        &cfg,
        &ctx,
        &p,
        &source_b,
        1.0,
        &no_cancel(),
        &mut sink(),
    )
    .unwrap();
    assert_eq!(
        max_abs_diff(&v_a_1, &v_b_1),
        0.0,
        "strength = 1 is source-independent (the source is fully regenerated)"
    );

    // A geometry mismatch (source frame count ≠ num_latent_frames) is rejected.
    let bad_source = ref_latents(33, 3);
    assert!(
        generate_v2v_latents(
            &causal,
            &cfg,
            &ctx,
            &p,
            &bad_source,
            0.5,
            &no_cancel(),
            &mut sink()
        )
        .is_err(),
        "a source with the wrong frame count is rejected"
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ar_generate::v2v_source_and_strength_condition_generation"
    );
}

/// SW-7440 (OPT-13 AC2): resident `CausalKreaTransformer` vs S+D+A+T optimized
/// (`WanTransformer::from_weights_deferred` + `WanBlockStream(window=1)` + chunked 3D causal
/// attention) must match across multi-chunk AR video generation.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn resident_and_sdat_deferred_chunked_video_forward_match() {
    let cfg = tiny_cfg();
    let raw = native_random_map(&cfg);
    let sanitized_map =
        mlx_gen_krea_realtime::convert::sanitize_krea_realtime_transformer(raw.clone()).unwrap();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dit.safetensors");
    Array::save_safetensors(sanitized_map, None, &path).expect("save sanitized dit");

    let resident =
        CausalKreaTransformer::new(load_krea_realtime_transformer(raw, &cfg).unwrap(), &cfg);

    let weights = mlx_gen::weights::Weights::from_file(&path).expect("open dit");
    let mut deferred_wan =
        mlx_gen_wan::WanTransformer::from_weights_deferred(&weights, &cfg.wan).expect("deferred");
    let stream = mlx_gen_wan::residency::WanBlockStream::new(
        mlx_gen::WeightsSource::File(path),
        cfg.wan.clone(),
        &[],
    )
    .expect("stream");
    deferred_wan
        .attach_block_stream(stream, 1, no_cancel())
        .expect("attach block stream");
    let mut optimized = CausalKreaTransformer::new(deferred_wan, &cfg);
    optimized.set_attention_budget(mlx_gen::attention::AttentionBudget::from_score_elements(
        16, true,
    ));

    let ctx = det_fill(
        &[cfg.wan.text_len as i32, cfg.wan.text_dim as i32],
        99,
        0.2,
        0.0,
    )
    .as_dtype(Dtype::Float32)
    .unwrap();
    let p = ArGenParams {
        seed: 7,
        steps: Some(2),
        num_latent_frames: 4,
        latent_height: 4,
        latent_width: 4,
        fps: 16,
        memory: Default::default(),
        nag: None,
    };
    let res_latents =
        generate_latents(&resident, &cfg, &ctx, &p, &no_cancel(), &mut sink()).unwrap();
    let opt_latents =
        generate_latents(&optimized, &cfg, &ctx, &p, &no_cancel(), &mut sink()).unwrap();
    let diff = max_abs_diff(&res_latents, &opt_latents);
    assert!(
        diff < 1e-4,
        "mlx-gen-krea-realtime resident vs deferred+chunked max_abs_diff={diff}"
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED ar_generate::resident_and_sdat_deferred_chunked_video_forward_match"
    );
}

// ── SW-7522 Normalized Attention Guidance ────────────────────────────────────────────────────────

/// A NAG request with `phi`/`alpha` over a negative UMT5-shaped context distinct from the positive.
fn nag(phi: f32, alpha: f32) -> KreaRealtimeNag {
    let cfg = tiny_cfg();
    KreaRealtimeNag {
        negative_context: det_fill(
            &[cfg.wan.text_len as i32, cfg.wan.text_dim as i32],
            404,
            1.0,
            0.0,
        )
        .as_dtype(Dtype::Float32)
        .unwrap(),
        config: NagConfig {
            negative_prompt: "blurry, distorted".into(),
            phi,
            tau: 2.5,
            alpha,
        },
    }
}

/// Exact bit pattern of an array (cast through f32, which every cached dtype widens into exactly).
fn bits(a: &Array) -> Vec<u32> {
    a.as_dtype(Dtype::Float32)
        .unwrap()
        .as_slice::<f32>()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// Every layer's committed `(k, v)` bit patterns.
fn cache_bits(cache: &CausalKvCache, layers: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..layers)
        .map(|layer| {
            let (k, v) = cache.layer_kv(layer).unwrap().expect("committed layer");
            (bits(&k), bits(&v))
        })
        .collect()
}

/// Rows `[start, start + len)` of every layer's committed `(k, v)` on the token axis.
fn cache_token_bits(
    cache: &CausalKvCache,
    layers: usize,
    start: i32,
    len: i32,
) -> Vec<(Vec<u32>, Vec<u32>)> {
    let idx = Array::from_slice(&(start..start + len).collect::<Vec<i32>>(), &[len]);
    (0..layers)
        .map(|layer| {
            let (k, v) = cache.layer_kv(layer).unwrap().expect("committed layer");
            (
                bits(&k.take_axis(&idx, 2).unwrap()),
                bits(&v.take_axis(&idx, 2).unwrap()),
            )
        })
        .collect()
}

/// SW-7522 (B): NAG off is an exact bypass on the cached AR path. `phi = 0` and `alpha = 0` leave
/// the latents AND every committed self-attention K/V bit-identical to a render without NAG (no
/// negative text pass, no packed cache, the unguided forward), while an active NAG changes both —
/// the guidance reaches the generated chunks and the KV cache the next chunk reads.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn nag_off_is_bit_identical_on_the_cached_ar_path() {
    let (causal, cfg, ctx) = setup();
    let layers = cfg.wan.num_layers;
    let run = |nag_request: Option<KreaRealtimeNag>| {
        let mut p = params(42, 4, Some(2)); // 2 chunks, 2 steps each
        p.nag = nag_request;
        let mut cache = causal.new_cache();
        let out = generate_latents_into(
            &causal,
            &cfg,
            &ctx,
            &p,
            &mut cache,
            &no_cancel(),
            &mut sink(),
        )
        .unwrap();
        assert_eq!(cache.stored_tokens(), 4 * cfg.ar.frame_seq_length);
        (out, cache)
    };

    let (plain, plain_cache) = run(None);
    let plain_bits = bits(&plain);
    let plain_cache_bits = cache_bits(&plain_cache, layers);
    for (label, request) in [("phi 0", nag(0.0, 0.25)), ("alpha 0", nag(4.0, 0.0))] {
        let (out, cache) = run(Some(request));
        assert_eq!(
            bits(&out),
            plain_bits,
            "{label}: latents must be bit-identical"
        );
        assert_eq!(
            cache_bits(&cache, layers),
            plain_cache_bits,
            "{label}: committed KV cache must be bit-identical"
        );
    }

    let (guided, guided_cache) = run(Some(nag(4.0, 0.25)));
    assert!(
        max_abs_diff(&guided, &plain) > 1e-4,
        "active NAG must change the generated latents"
    );
    assert_ne!(
        cache_bits(&guided_cache, layers),
        plain_cache_bits,
        "active NAG must reach the committed KV cache"
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED ar_generate::nag_off_is_bit_identical_on_the_cached_ar_path"
    );
}

/// SW-7522 (C): only the generated video tokens are guided. In i2v the reference/first-frame
/// latents warm the KV cache from clean context; under NAG that warm still reads the positive prompt
/// only, so the reference tokens' committed K/V are bit-identical with and without NAG and the
/// reference frame is prepended verbatim, while the generated chunks' K/V and latents change. Both
/// NAG branches therefore read the same reference context through the self-attention cache.
#[ignore = "model inference; explicit model-proof workflow"]
#[test]
fn nag_guides_generated_tokens_but_not_the_warmed_reference() {
    let (causal, cfg, ctx) = setup();
    let layers = cfg.wan.num_layers;
    let fsl = cfg.ar.frame_seq_length as i32;
    let reference = ref_latents(314, 1);
    let cond = RefConditioning {
        context_latents: Some(reference.clone()),
        source: None,
    };
    let run = |nag_request: Option<KreaRealtimeNag>| {
        let mut p = params(42, 2, Some(2));
        p.nag = nag_request;
        let mut cache = causal.new_cache();
        let out = generate_latents_conditioned_into(
            &causal,
            &cfg,
            &ctx,
            &p,
            &cond,
            &mut cache,
            &no_cancel(),
            &mut sink(),
        )
        .unwrap();
        assert_eq!(cache.stored_tokens(), 3 * cfg.ar.frame_seq_length);
        (out, cache)
    };
    let (plain, plain_cache) = run(None);
    let (guided, guided_cache) = run(Some(nag(4.0, 0.25)));

    // The reference frame's tokens [0, fsl): unguided, identical in both renders.
    assert_eq!(
        cache_token_bits(&guided_cache, layers, 0, fsl),
        cache_token_bits(&plain_cache, layers, 0, fsl),
        "the warmed reference K/V must not be guided"
    );
    assert_eq!(
        bits(&frame_slice(&guided, 0, 1)),
        bits(&reference),
        "the reference frame is prepended verbatim"
    );
    // The generated tokens [fsl, 3·fsl): guided.
    assert_ne!(
        cache_token_bits(&guided_cache, layers, fsl, 2 * fsl),
        cache_token_bits(&plain_cache, layers, fsl, 2 * fsl),
        "the generated chunks' K/V must be guided"
    );
    assert!(
        max_abs_diff(&frame_slice(&guided, 1, 2), &frame_slice(&plain, 1, 2)) > 1e-4,
        "the generated frames must be guided"
    );
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED ar_generate::nag_guides_generated_tokens_but_not_the_warmed_reference"
    );
}
