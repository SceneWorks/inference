//! Temporary: time real Wan 2.2 T2V A14B blocks at 1280x720x77 under several attention budgets.
use mlx_gen::attention::AttentionBudget;
use mlx_gen::weights::Weights;
use mlx_gen_wan::{transformer::WanTransformer, WanModelConfig};
use mlx_rs::{memory, random, transforms::eval, Array};
use std::{io::Write, path::PathBuf, time::Instant};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&a[1]);
    memory::set_memory_limit(50 << 30);
    let mut cfg = WanModelConfig::from_model_dir(&dir).unwrap();
    cfg.num_layers = a[2].parse().unwrap();
    let w = Weights::from_file(dir.join("high_noise_model.safetensors")).unwrap();
    let mut dit = if a[3] == "stream" {
        let mut d = WanTransformer::from_weights_deferred(&w, &cfg).unwrap();
        let st = mlx_gen_wan::WanBlockStream::new(
            mlx_gen::WeightsSource::File(dir.join("high_noise_model.safetensors")),
            cfg.clone(),
            &[],
        )
        .unwrap();
        d.attach_block_stream(st, 1, Default::default()).unwrap();
        d
    } else {
        WanTransformer::from_weights(&w, &cfg).unwrap()
    };
    drop(w);
    random::seed(7).unwrap();
    let x = random::normal::<f32>(&[16, 20, 90, 160], None, None, None).unwrap();
    let t5 = random::normal::<f32>(&[512, 4096], None, None, None).unwrap();
    let ctx = dit.embed_text(&t5).unwrap();
    eval([&x, &ctx]).unwrap();
    println!(
        "ctx {:?}\nbudget_mi,rows,secs,peak_gb,active_gb,max_abs_diff",
        ctx.shape()
    );
    let mut reference: Option<Array> = None;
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
        let out = dit.forward(&x, 500.0, &ctx).unwrap();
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
        println!(
            "{mi},{},{secs:.2},{:.2},{:.2},{d:.2e}",
            budget.query_block(1, 40, 72000, 72000),
            peak as f64 / 1e9,
            active as f64 / 1e9
        );
        std::io::stdout().flush().unwrap();
        if reference.is_none() {
            reference = Some(out);
        }
    }
}
