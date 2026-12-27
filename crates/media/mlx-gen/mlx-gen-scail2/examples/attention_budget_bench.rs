//! Temporary: time real SCAIL-2 blocks at 832x480x77 under several attention budgets.
use mlx_gen::attention::AttentionBudget;
use mlx_gen::gen_core::{FfnChunk, GraphEvalCadence};
use mlx_gen::weights::Weights;
use mlx_gen_scail2::{Scail2Config, Scail2Dit, Scail2Inputs};
use mlx_gen_wan::DitMemoryConfig;
use mlx_rs::{memory, random, transforms::eval, Array, Dtype};
use std::{io::Write, path::PathBuf, time::Instant};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&a[1]);
    let layers: usize = a[2].parse().unwrap();
    let bf16 = a[3] == "bf16";
    memory::set_memory_limit(40 << 30);
    let mut cfg = Scail2Config::from_model_dir(&dir).unwrap();
    cfg.wan.num_layers = layers;
    let w = Weights::from_file(dir.join("dit.safetensors")).unwrap();
    let mut dit = Scail2Dit::from_weights(&w, &cfg).unwrap();
    if bf16 {
        dit.set_compute_dtype(Dtype::Bfloat16);
    }
    dit.set_memory_config(DitMemoryConfig {
        ffn_seq_chunk: Some(FfnChunk::from_nonzero(
            std::num::NonZeroU32::new(8192).unwrap(),
        )),
        attn_query_chunk: None,
        eval_cadence: Some(GraphEvalCadence::EVERY_BLOCK),
    });
    random::seed(7).unwrap();
    let r = |s: &[i32]| {
        let x = random::normal::<f32>(s, None, None, None).unwrap();
        eval([&x]).unwrap();
        x
    };
    let (t, h, wd) = (20, 60, 104);
    let (x, rl, rm) = (
        r(&[16, t, h, wd]),
        r(&[16, 1, h, wd]),
        r(&[28, 1 + t, h, wd]),
    );
    let (pl, dm) = (r(&[16, t, h / 2, wd / 2]), r(&[28, t, h / 2, wd / 2]));
    let (cf, cx) = (r(&[1, 257, 1280]), r(&[512, 4096]));
    let mut reference: Option<Array> = None;
    println!("budget_mi,rows,secs,peak_gb,active_gb,max_abs_diff,finite");
    for b in &a[4..] {
        let mi: u64 = b.parse().unwrap();
        let budget = if mi == 0 {
            AttentionBudget::UNBOUNDED
        } else {
            AttentionBudget::from_score_elements(mi << 20, true)
        };
        dit.set_attention_budget(budget);
        memory::clear_cache();
        memory::reset_peak_memory();
        let active = memory::get_active_memory();
        let s = Instant::now();
        let out = dit
            .forward(&Scail2Inputs {
                x: &x,
                ref_latent: &rl,
                ref_masks: &rm,
                pose_latent: &pl,
                driving_masks: &dm,
                history_mask: None,
                additional_ref_latent: None,
                additional_ref_masks: None,
                clip_fea: &cf,
                context: &cx,
                t: 500.0,
                replace_flag: false,
                nag: None,
            })
            .unwrap();
        eval([&out]).unwrap();
        let secs = s.elapsed().as_secs_f64();
        let peak = memory::get_peak_memory();
        let d = reference
            .as_ref()
            .map(|r| {
                r.subtract(&out)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max(None)
                    .unwrap()
                    .item::<f32>()
            })
            .unwrap_or(0.0);
        let fin = out
            .sum(None)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap()
            .item::<f32>()
            .is_finite();
        println!(
            "{mi},{},{secs:.2},{:.2},{:.2},{d:.2e},{fin}",
            budget.query_block(1, 40, 40560, 40560),
            peak as f64 / 1e9,
            active as f64 / 1e9
        );
        std::io::stdout().flush().unwrap();
        if reference.is_none() {
            reference = Some(out);
        }
    }
}
