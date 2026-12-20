//! SW-4724: isolate the z16 full-resolution write-bound observation with the same latent
//! for each single-pass and tiled pair. The tiled path preserves global middle attention
//! and bounds the upsampling tail, so its reference has no over-cap full-resolution write.
use std::path::PathBuf;

use mlx_gen::array::contiguous;
use mlx_gen::tiling::{TemporalTiling, TilingConfig, VaeTiling};
use mlx_gen::weights::Weights;
use mlx_gen_wan::WanVae;
use mlx_rs::{memory, random, transforms::eval};

const WIDTH: i32 = 832;
const HEIGHT: i32 = 480;
const REVISION: &str = "991eb255c544bbb2e1f1e07da4355c2f0a5337b7";

struct RestoreCache(usize);
impl Drop for RestoreCache {
    fn drop(&mut self) {
        memory::set_cache_limit(self.0);
        memory::clear_cache();
    }
}

fn fixture() -> (RestoreCache, WanVae) {
    let root = std::env::var_os("MODEL_PROOF_HUB_ROOT").expect("provisioned model cache root");
    let path = PathBuf::from(root)
        .join("models--SceneWorks--wan2.2-t2v-a14b-mlx/snapshots")
        .join(REVISION)
        .join("bf16/vae.safetensors");
    assert!(
        path.is_file(),
        "exact BF16 VAE asset missing: {}",
        path.display()
    );
    // Bound inactive allocation reuse between the large decoder operations. This changes cache
    // residency, not the convolution shapes (the subject of this diagnostic) or arithmetic.
    let cache = RestoreCache(memory::set_cache_limit(1 << 30));
    let weights = Weights::from_file(&path).expect("read the pinned BF16 VAE");
    let vae = WanVae::from_weights(&weights).expect("construct the z16 VAE");
    (cache, vae)
}

#[test]
#[ignore = "SW-4724 fixed BF16 Wan z16 VAE write-bound diagnosis on MLX"]
fn wan_z16_write_bound_diagnostic() {
    let (_cache, vae) = fixture();
    let cap = VaeTiling::WAN.writable_frame_cap(HEIGHT, WIDTH);
    assert_eq!(cap, 56);
    let config = TilingConfig {
        spatial: None,
        temporal: Some(TemporalTiling {
            tile_frames: 16,
            overlap_frames: 8,
        }),
    };
    assert!(16 < cap);
    for frames in [36, 52, 56, 60, 84] {
        memory::clear_cache();
        let key = random::key(0).unwrap();
        let latent = random::normal::<f32>(
            &[1, 16, frames / 4, HEIGHT / 8, WIDTH / 8],
            None,
            None,
            Some(&key),
        )
        .unwrap();
        assert!(config.needs_tiling(VaeTiling::WAN, frames / 4, HEIGHT / 8, WIDTH / 8));
        eval([&latent]).expect("materialize identical latent before either path");
        memory::reset_peak_memory();
        println!("SW4724 frames={frames} cap={cap} starting bounded reference");
        let tiled = vae
            .decode_tiled(&latent, &config, None)
            .expect("bounded reference decode");
        let tiled = contiguous(&tiled).expect("contiguous tiled output");
        eval([&tiled]).expect("evaluate tiled reference");
        let shape = [1, 3, frames, HEIGHT, WIDTH];
        assert_eq!(tiled.shape(), shape);
        let reference = tiled.as_slice::<f32>().to_vec();
        assert!(reference.iter().all(|value| value.is_finite()));
        println!(
            "SW4724 frames={frames} tiled_peak_bytes={}",
            memory::get_peak_memory()
        );
        drop(tiled);
        memory::clear_cache();
        memory::reset_peak_memory();
        println!("SW4724 frames={frames} cap={cap} starting single pass");
        let single = match vae.decode(&latent) {
            Ok(single) => single,
            Err(error) => {
                println!("SW4724 frames={frames} cap={cap} single-pass error={error}");
                assert!(i64::from(frames) > cap, "within-bound decode failed");
                continue;
            }
        };
        if let Err(error) = eval([&single]) {
            println!("SW4724 frames={frames} cap={cap} single-pass evaluation error={error}");
            assert!(i64::from(frames) > cap, "within-bound decode failed");
            continue;
        }
        assert_eq!(single.shape(), shape);
        let actual = single.as_slice::<f32>();
        let pixels = (HEIGHT * WIDTH) as usize;
        let frame_count = frames as usize;
        let mut total_error = 0.0;
        let mut first_error = 0.0;
        let mut non_finite = 0;
        for (index, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
            if !a.is_finite() {
                non_finite += 1;
                continue;
            }
            let delta = f64::from((a - b).abs());
            total_error += delta;
            if (index / pixels).is_multiple_of(frame_count) {
                first_error += delta;
            }
        }
        let mean = total_error / actual.len() as f64;
        let first = first_error / (3 * pixels) as f64;
        println!(
            "SW4724 frames={frames} cap={cap} mean_absolute={mean:.6} first_frame_absolute={first:.6} non_finite={non_finite} single_peak_bytes={}",
            memory::get_peak_memory()
        );
        if i64::from(frames) <= cap {
            assert_eq!(
                non_finite, 0,
                "within-bound decode emitted nonfinite pixels"
            );
            assert!(
                mean < 0.1,
                "within-bound blend error {mean} exceeds prior tolerance"
            );
        }
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED vae16_boundary_diagnostic_real::wan_z16_write_bound_diagnostic");
}

/// Qualify two bounded temporal layouts at the historical single-pass boundary and above it.
/// This proof independently exercises the production tiling guarantee even on hosts that cannot
/// hold the full single-pass decoder activation set. It does not qualify the unbounded path.
#[test]
#[ignore = "SW-4724 pinned Wan z16 bounded decode at and above the writable cap"]
fn wan_z16_bounded_decode_at_and_above_write_cap() {
    let (_cache, vae) = fixture();
    let cap = VaeTiling::WAN.writable_frame_cap(HEIGHT, WIDTH);
    assert_eq!(cap, 56);
    let cfg = |tile_frames| TilingConfig {
        spatial: None,
        temporal: Some(TemporalTiling {
            tile_frames,
            overlap_frames: 8,
        }),
    };
    for frames in [56, 60, 84] {
        let latent = random::normal::<f32>(
            &[1, 16, frames / 4, HEIGHT / 8, WIDTH / 8],
            None,
            None,
            Some(&random::key(0).unwrap()),
        )
        .unwrap();
        eval([&latent]).unwrap();
        let shape = [1, 3, frames, HEIGHT, WIDTH];
        let decode = |tile_frames| {
            assert!(i64::from(tile_frames) < cap);
            let config = cfg(tile_frames);
            assert!(config.needs_tiling(VaeTiling::WAN, frames / 4, HEIGHT / 8, WIDTH / 8));
            memory::clear_cache();
            memory::reset_peak_memory();
            let output = contiguous(&vae.decode_tiled(&latent, &config, None).unwrap()).unwrap();
            eval([&output]).unwrap();
            assert_eq!(output.shape(), shape);
            let values = output.as_slice::<f32>().to_vec();
            assert!(values.iter().all(|value| value.is_finite()));
            println!(
                "SW4724 bounded frames={frames} tile_frames={tile_frames} peak_bytes={}",
                memory::get_peak_memory()
            );
            values
        };
        let reference = decode(16);
        let comparison = decode(24);
        let pixels = (HEIGHT * WIDTH) as usize;
        let mut total = 0.0f64;
        let mut first = 0.0f64;
        for (index, (&a, &b)) in reference.iter().zip(&comparison).enumerate() {
            let error = f64::from((a - b).abs());
            total += error;
            if (index / pixels).is_multiple_of(frames as usize) {
                first += error;
            }
        }
        let mean = total / reference.len() as f64;
        let first = first / (3 * pixels) as f64;
        println!("SW4724 bounded frames={frames} mean_absolute={mean:.6} first_frame_absolute={first:.6}");
        assert!(mean < 0.1, "bounded layout blend difference {mean}");
        assert!(first < 0.01, "bounded first-frame difference {first}");
    }
    crate::model_inference_device::record_model_inference_device();
    println!("MODEL_INFERENCE_BODY_COMPLETED vae16_boundary_diagnostic_real::wan_z16_bounded_decode_at_and_above_write_cap");
}
