//! MLX backend binding and weight loader for the shared [`gen_model_supra2::SupraDit`] graph
//! (`SGA Pilot A`, `SW-7023`).

use std::path::{Path, PathBuf};

use gen_core_checkpoint::supra2::Supra2Config;
use gen_model_supra2::{
    run_block_parts_with_sdpa_nag, SupraBlockParts, SupraDit as GenericSupraDit, SupraDitParts,
    SupraNagText,
};
use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::attention::{AttentionOp, AttnMask, AttnPolicy};
use mlx_gen::backend::MlxLayerBackend;
use mlx_gen::block_stack::{
    BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, MlxBlockStack,
    NoopBlockHooks,
};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};
use mlx_rs::Array;

thread_local! {
    static REQUEST_ATTN_BUDGET: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for MLX Supra2 DiT self- and cross-attention.
pub fn with_attention_budget<T>(budget: Option<u64>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<u64>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_BUDGET.set(self.0);
        }
    }
    let previous = REQUEST_ATTN_BUDGET.replace(budget);
    let _guard = Guard(previous);
    f()
}

/// The NAG negative text of a Supra2 render: the Flan-T5 context of the NAG negative prompt
/// `[1, M, ctx_dim]`, its additive key mask `[1, 1, 1, M]`, and the resolved controls. Bound on
/// every block's text cross-attention by [`SupraDit::forward_nag`].
#[derive(Clone, Debug)]
pub struct Supra2Nag {
    context: Array,
    mask: Array,
    config: mlx_gen::gen_core::NagConfig,
}

impl Supra2Nag {
    pub fn new(context: Array, mask: Array, config: mlx_gen::gen_core::NagConfig) -> Self {
        Self {
            context,
            mask,
            config,
        }
    }

    pub fn config(&self) -> &mlx_gen::gen_core::NagConfig {
        &self.config
    }

    /// The shared graph's view, with the request-scoped attention budget in the plan.
    fn text(&self) -> SupraNagText<'_, Array> {
        let plan = match REQUEST_ATTN_BUDGET.get() {
            Some(budget) => mlx_gen::AttentionPlan::budgeted(
                mlx_gen::gen_core::attention::AttentionBudget::from_score_elements(budget, true),
            ),
            None => mlx_gen::AttentionPlan::UNBOUNDED,
        };
        SupraNagText {
            context: &self.context,
            mask: &self.mask,
            config: &self.config,
            plan,
        }
    }
}

fn budgeted_or_default_sdpa(
    q: &Array,
    k: &Array,
    v: &Array,
    mask: Option<&Array>,
) -> Result<Array> {
    let d = q.shape()[3];
    let scale = 1.0 / (d as f32).sqrt();
    let policy = match REQUEST_ATTN_BUDGET.get() {
        Some(budget) => AttnPolicy::dense().with_plan(mlx_gen::AttentionPlan::budgeted(
            mlx_gen::gen_core::attention::AttentionBudget::from_score_elements(budget, true),
        )),
        None => AttnPolicy::dense(),
    };
    AttentionOp::attend_bhsd(
        q,
        k,
        v,
        scale,
        mask.map_or(AttnMask::None, AttnMask::Additive),
        policy,
    )
}

fn lin(w: &Weights, prefix: &str, shape: [usize; 2]) -> Result<AdaptableLinear> {
    let weight = w.require(&format!("{prefix}.weight"))?;
    let bias = w.require(&format!("{prefix}.bias"))?;
    let want = [shape[0] as i32, shape[1] as i32];
    if weight.shape() != want || bias.shape() != [want[0]] {
        return Err(Error::Msg(format!(
            "supra2: `{prefix}` has shape {:?}/{:?}, expected {want:?}",
            weight.shape(),
            bias.shape()
        )));
    }
    mlx_gen::quant::lin(w, prefix, true, mlx_gen::quant::DEFAULT_GROUP_SIZE)
}

fn load_block(
    w: &Weights,
    i: usize,
    config: &Supra2Config,
) -> Result<SupraBlockParts<AdaptableLinear>> {
    let d = config.d_model;
    let p = |s: &str| format!("blocks.{i}.{s}");
    Ok(SupraBlockParts {
        qkv: lin(w, &p("self_attn.qkv"), [3 * d, d])?,
        self_proj: lin(w, &p("self_attn.proj"), [d, d])?,
        q: lin(w, &p("cross_attn.q"), [d, d])?,
        kv: lin(w, &p("cross_attn.kv"), [2 * d, d])?,
        cross_proj: lin(w, &p("cross_attn.proj"), [d, d])?,
        mlp0: lin(w, &p("mlp.0"), [config.mlp_hidden, d])?,
        mlp2: lin(w, &p("mlp.2"), [d, config.mlp_hidden])?,
        adaln: lin(w, &p("adaln.1"), [6 * d, d])?,
    })
}

struct StreamedSupraBlocks {
    stack: MlxBlockStack,
    path: PathBuf,
    config: Supra2Config,
    window_size: usize,
}

/// The Supra2 denoiser backed by [`MlxLayerBackend`].
pub struct SupraDit {
    inner: GenericSupraDit<MlxLayerBackend>,
    streamed: Option<StreamedSupraBlocks>,
}

impl SupraDit {
    /// Build from upstream-keyed f32 weights; every key and shape of
    /// [`Supra2Config::expected_tensors`] is required and no other key may be present.
    pub fn from_weights(w: &Weights, config: &Supra2Config) -> Result<Self> {
        let expected = config.expected_tensors();
        let unexpected: Vec<&str> = w
            .keys()
            .filter(|k| !expected.iter().any(|(n, _)| n == k))
            .collect();
        if !unexpected.is_empty() {
            return Err(Error::Msg(format!(
                "supra2: unexpected denoiser tensors {unexpected:?}"
            )));
        }
        let pos_embed = w.require("pos_embed")?.clone();
        let inner = GenericSupraDit::from_linear_loader(
            MlxLayerBackend,
            *config,
            (),
            pos_embed,
            |prefix, shape| lin(w, prefix, shape),
        )?;
        Ok(Self {
            inner,
            streamed: None,
        })
    }

    /// Load the Supra2 denoiser with resident stem/head and `MlxBlockStack`-streamed DiT blocks
    /// (R4 bounded transformer residency).
    pub fn load_streamed(path: &Path, config: &Supra2Config, window_size: usize) -> Result<Self> {
        let w = Weights::from_file(path)?;
        let expected = config.expected_tensors();
        let unexpected: Vec<&str> = w
            .keys()
            .filter(|k| !expected.iter().any(|(n, _)| n == k))
            .collect();
        if !unexpected.is_empty() {
            return Err(Error::Msg(format!(
                "supra2: unexpected denoiser tensors {unexpected:?}"
            )));
        }
        let d = config.d_model;
        let pos_embed = w.require("pos_embed")?.clone();
        let parts = SupraDitParts {
            config: *config,
            device: (),
            x_embed: lin(&w, "x_embed", [d, config.patch_dim()])?,
            pos_embed,
            t_mlp0: lin(&w, "t_embed.mlp.0", [d, config.freq_dim])?,
            t_mlp2: lin(&w, "t_embed.mlp.2", [d, d])?,
            ctx_proj: lin(&w, "ctx_proj", [d, config.ctx_dim])?,
            blocks: Vec::new(),
            final_linear: lin(&w, "final.linear", [config.patch_dim(), d])?,
            final_adaln: lin(&w, "final.adaln.1", [2 * d, d])?,
        };
        w.materialize_accessed()?;
        let inner = GenericSupraDit::from_parts_streamed(MlxLayerBackend, parts)?;
        let layout = BlockStackLayout::single_group(
            "supra2_dit",
            BlockGroupLayout::new(
                "blocks",
                "blocks.",
                BlockGroupKind::SingleStream,
                config.depth,
            )
            .with_streamable(true),
        );
        let stack = MlxBlockStack::new(layout)?;
        Ok(Self {
            inner,
            streamed: Some(StreamedSupraBlocks {
                stack,
                path: path.to_path_buf(),
                config: *config,
                window_size: window_size.max(1),
            }),
        })
    }

    pub fn config(&self) -> &Supra2Config {
        self.inner.config()
    }

    /// Host sinusoidal features for a batch of timesteps → `[B, freq_dim]`.
    pub fn timestep_features(&self, t: &[f32]) -> Array {
        self.inner
            .timestep_features(t)
            .expect("supra2: valid host timestep feature slice")
    }

    /// Additive cross-attention mask `[B, 1, 1, M]` from a `0/1` text mask (`True` = attend).
    pub fn additive_mask(mask01: &[f32], batch: usize, len: usize) -> Result<Array> {
        GenericSupraDit::additive_mask(&MlxLayerBackend, mask01, batch, len, &())
    }

    /// Velocity `v(z, t | ctx)`: `z` NCHW `[B, C, S, S]` f32, `t_features` `[B, freq_dim]`,
    /// `ctx` `[B, M, ctx_dim]`, `mask` additive `[B, 1, 1, M]` → `[B, C, S, S]`.
    pub fn forward(
        &self,
        z: &Array,
        t_features: &Array,
        ctx: &Array,
        mask: &Array,
    ) -> Result<Array> {
        self.forward_nag(z, t_features, ctx, mask, None)
    }

    /// [`Self::forward`] with the NAG negative text bound on every block's text cross-attention.
    pub fn forward_nag(
        &self,
        z: &Array,
        t_features: &Array,
        ctx: &Array,
        mask: &Array,
        nag: Option<&Supra2Nag>,
    ) -> Result<Array> {
        let nag = nag.map(Supra2Nag::text);
        if let Some(streamed) = &self.streamed {
            self.inner.forward_with_blocks_nag(
                z,
                t_features,
                ctx,
                mask,
                nag,
                |x, cond, c, mask, nag| {
                    let cancel = CancelFlag::new();
                    let stack_cfg = BlockStackConfig::windowed(streamed.window_size);
                    let path = &streamed.path;
                    let s_cfg = streamed.config;
                    let (out, _diag) = mlx_gen::block_stack::run_weights_streamed(
                        &streamed.stack,
                        0,
                        &stack_cfg,
                        &cancel,
                        x,
                        &mut NoopBlockHooks,
                        || Weights::from_file(path),
                        |w, idx| {
                            let block = load_block(w, idx, &s_cfg)?;
                            w.remove_accessed();
                            Ok(block)
                        },
                        mlx_gen::exec_policy::materialize,
                        |block, cur_x, _kv, _ctx| {
                            run_block_parts_with_sdpa_nag(
                                &MlxLayerBackend,
                                block,
                                s_cfg.num_heads,
                                &cur_x,
                                cond,
                                c,
                                mask,
                                nag,
                                &mut budgeted_or_default_sdpa,
                            )
                        },
                    )?;
                    Ok(out)
                },
            )
        } else {
            self.inner.forward_with_sdpa_nag(
                z,
                t_features,
                ctx,
                mask,
                nag,
                budgeted_or_default_sdpa,
            )
        }
    }

    #[allow(dead_code)]
    pub(crate) fn inner(&self) -> &GenericSupraDit<MlxLayerBackend> {
        &self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_dit_and_chunked_attention_parity() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiny_dit_parity.safetensors");
        let all = Weights::from_file(&fixture).unwrap();
        let mut weights: Vec<(String, Array)> = Vec::new();
        for key in all.keys() {
            if let Some(name) = key.strip_prefix("w.") {
                weights.push((name.to_string(), all.require(key).unwrap().clone()));
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("supra2_tiny_dit.safetensors");
        let refs: Vec<(&str, &Array)> = weights.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(refs, None, &path).unwrap();

        let cfg = Supra2Config {
            latent_channels: 4,
            latent_size: 16,
            patch: 2,
            d_model: 32,
            depth: 2,
            num_heads: 2,
            mlp_hidden: 128,
            ctx_dim: 24,
            ctx_len: 8,
            freq_dim: 256,
        };
        let resident = SupraDit::from_weights(&Weights::from_file(&path).unwrap(), &cfg).unwrap();
        let streamed = SupraDit::load_streamed(&path, &cfg, 1).unwrap();

        let z = all.require("in.z").unwrap();
        let t = all.require("in.t").unwrap();
        let ctx = all.require("in.ctx").unwrap();
        let mask_arr = all.require("in.mask").unwrap();
        let mask01: Vec<f32> = mask_arr.as_slice::<f32>().to_vec();
        let mask = SupraDit::additive_mask(&mask01, 2, cfg.ctx_len).unwrap();
        let t_feat = resident.timestep_features(t.as_slice::<f32>());

        let want = resident.forward(z, &t_feat, ctx, &mask).unwrap();
        let streamed_unbudgeted = streamed.forward(z, &t_feat, ctx, &mask).unwrap();
        let streamed_diff = want
            .subtract(&streamed_unbudgeted)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            streamed_diff < 1e-5,
            "mlx supra2 resident vs streamed max_diff={streamed_diff}"
        );
        let got =
            with_attention_budget(Some(512), || streamed.forward(z, &t_feat, ctx, &mask)).unwrap();
        let diff = want
            .subtract(&got)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            diff < 1e-5,
            "mlx supra2 resident vs streamed+chunked max_diff={diff}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::tests::resident_vs_optimized_streamed_dit_and_chunked_attention_parity");
    }
}
