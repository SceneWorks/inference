//! `Flux3Dit` MLX facade — weight loader, LoRA adapters, and [`Flux3Backend`] implementation
//! over the single backend-generic [`gen_model_flux3::Flux3Dit`] graph (`SGA Pilot B`, `SW-7024`).

use gen_core_flux3::{rope_cos_sin, DitConfig, TIMESTEP_EMBED_DIM, TIMESTEP_MAX_PERIOD};
use gen_model_flux3::{
    check_ref_time_pair, BlockParts, Flux3Backend, Flux3DitParts, Flux3TrainBackend, MlpParts,
};
use mlx_gen::backend::{from_mlx_dtype, to_mlx_dtype, MlxLayerBackend};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::{Array, Dtype};

use crate::nn::{
    expect_shape, layernorm_modulation, packed_attention, packed_attention_pag, rmsnorm_rope,
    Linear, Loader,
};

/// One sample of a packed forward: text/image/reference tokens, positional ids, and timesteps.
pub type SampleTokens<'a> = gen_model_flux3::SampleTokens<'a, Array>;

/// MLX backend realization of [`Flux3Backend`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MlxFlux3Backend(pub MlxLayerBackend);

gen_backend::delegate_layer_backend!(MlxFlux3Backend => MlxLayerBackend);
gen_backend::delegate_autodiff_backend!(MlxFlux3Backend => MlxLayerBackend);

impl Flux3TrainBackend for MlxFlux3Backend {
    #[inline]
    fn sqr(&self, x: &Array) -> Result<Array> {
        Ok(x.square()?)
    }

    #[inline]
    fn mean_all(&self, x: &Array) -> Result<Array> {
        Ok(x.mean(None)?)
    }
}

fn with_i32_spans<R>(spans: &[(usize, usize)], f: impl FnOnce(&[(i32, i32)]) -> R) -> R {
    let mut stack = [(0i32, 0i32); 8];
    if spans.len() <= stack.len() {
        for (dst, &(a, b)) in stack.iter_mut().zip(spans) {
            *dst = (a as i32, b as i32);
        }
        f(&stack[..spans.len()])
    } else {
        let heap: Vec<(i32, i32)> = spans.iter().map(|&(a, b)| (a as i32, b as i32)).collect();
        f(&heap)
    }
}

impl Flux3Backend for MlxFlux3Backend {
    type Flux3Linear = Linear;
    type RopeTable = (Array, Array);
    type ProjectionPack = ();
    type State = ();

    #[inline]
    fn apply_flux3_linear(&self, layer: &Linear, x: &Array) -> Result<Array> {
        layer.forward(x)
    }

    fn timestep_embedding(
        &self,
        _state: &(),
        t: f32,
        compute: gen_backend::DType,
        _device: &(),
    ) -> Result<Array> {
        let compute = to_mlx_dtype(compute);
        let t = Array::from_f32(t).as_dtype(compute)?;
        let scaled = t
            .multiply(Array::from_f32(1000.0).as_dtype(compute)?)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[1])?;
        let spec = mlx_gen::timestep::SinusoidSpec::diffusers_cos_first()
            .with_max_period(TIMESTEP_MAX_PERIOD);
        let emb = mlx_gen::timestep::timestep_sincos_with_spec(&scaled, TIMESTEP_EMBED_DIM, &spec)?;
        Ok(emb.as_dtype(compute)?)
    }

    #[inline]
    fn layernorm_modulation(&self, x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
        layernorm_modulation(x, scale, shift)
    }

    fn build_rope_table(
        &self,
        _state: &(),
        ids: &[[f32; 4]],
        axes_dim: &[usize],
        theta: f64,
        _device: &(),
    ) -> Result<(Array, Array)> {
        let (cos, sin) = rope_cos_sin(ids, axes_dim, theta);
        let pairs = (axes_dim.iter().sum::<usize>() / 2) as i32;
        let n = ids.len() as i32;
        Ok((
            Array::from_slice(&cos, &[n, pairs]),
            Array::from_slice(&sin, &[n, pairs]),
        ))
    }

    #[inline]
    fn rmsnorm_rope(&self, x: &Array, scale: &Array, rope: &(Array, Array)) -> Result<Array> {
        rmsnorm_rope(x, scale, &rope.0, &rope.1)
    }

    fn packed_attention(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        bounds: &[(usize, usize)],
        compute: gen_backend::DType,
        pag_image_placements: Option<&[(usize, usize)]>,
    ) -> Result<Array> {
        let compute = to_mlx_dtype(compute);
        with_i32_spans(bounds, |b_i32| match pag_image_placements {
            Some(placements) => with_i32_spans(placements, |p_i32| {
                packed_attention_pag(q, k, v, b_i32, p_i32, compute)
            }),
            None => packed_attention(q, k, v, b_i32, compute),
        })
    }

    /// Match MLX's native compute-dtype subtraction/addition order (`rows[1] - rows[0]`,
    /// `rows[0] + scaled`).
    fn flux3_cfg_combine(
        &self,
        cond: &Array,
        uncond: &Array,
        guidance: f32,
        compute: gen_backend::DType,
    ) -> Result<Array> {
        let compute = to_mlx_dtype(compute);
        let difference = cond.subtract(uncond)?.as_dtype(compute)?;
        let scaled = difference
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(guidance))?
            .as_dtype(compute)?;
        Ok(uncond.add(&scaled)?.as_dtype(compute)?)
    }

    fn checkpoint_block<F>(
        &self,
        linears: [&Linear; 6],
        query_norm: &Array,
        key_norm: &Array,
        x: &Array,
        rope: &(Array, Array),
        shift: &Array,
        scale: &Array,
        gate: &Array,
        run: F,
    ) -> Result<Array>
    where
        F: Fn(
                &Self,
                [&Linear; 6],
                &Array,
                &Array,
                &Array,
                &(Array, Array),
                &Array,
                &Array,
                &Array,
            ) -> Result<Array>
            + 'static,
    {
        let mut inputs = vec![
            x.clone(),
            shift.clone(),
            scale.clone(),
            gate.clone(),
            rope.0.clone(),
            rope.1.clone(),
        ];
        for linear in linears {
            linear.push_training_lora_arrays(&mut inputs)?;
        }
        let backend = *self;
        let base_linears = [
            linears[0].clone(),
            linears[1].clone(),
            linears[2].clone(),
            linears[3].clone(),
            linears[4].clone(),
            linears[5].clone(),
        ];
        let query_norm = query_norm.clone();
        let key_norm = key_norm.clone();
        let mut segment = mlx_rs::transforms::checkpoint(move |arrays: &[Array]| {
            let mut rebound = base_linears.clone();
            let mut cursor = 6usize;
            for linear in &mut rebound {
                linear
                    .rebind_training_lora_arrays(arrays, &mut cursor)
                    .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
            }
            if cursor != arrays.len() {
                return Err(mlx_rs::error::Exception::custom(
                    "flux3 checkpoint: adapter factor arity mismatch",
                ));
            }
            let rope = (arrays[4].clone(), arrays[5].clone());
            let out = run(
                &backend,
                [
                    &rebound[0],
                    &rebound[1],
                    &rebound[2],
                    &rebound[3],
                    &rebound[4],
                    &rebound[5],
                ],
                &query_norm,
                &key_norm,
                &arrays[0],
                &rope,
                &arrays[1],
                &arrays[2],
                &arrays[3],
            )
            .map_err(|e| mlx_rs::error::Exception::custom(e.to_string()))?;
            Ok(vec![out])
        });
        let mut outputs = segment(&inputs)?;
        if outputs.len() != 1 {
            return Err(Error::Msg(
                "flux3 checkpoint: block produced wrong output count".into(),
            ));
        }
        Ok(outputs.remove(0))
    }
}

fn load_mlp(l: &Loader<'_>, prefix: &str) -> Result<MlpParts<Linear>> {
    Ok(MlpParts {
        in_layer: l.linear(&format!("{prefix}.in_layer"))?,
        out_layer: l.linear(&format!("{prefix}.out_layer"))?,
    })
}

fn load_block(l: &Loader<'_>, prefix: &str, cfg: &DitConfig) -> Result<BlockParts<Linear, Array>> {
    let hidden = cfg.hidden as i32;
    let head_dim = cfg.head_dim() as i32;
    let mlp_hidden = cfg.mlp_hidden() as i32;
    let block = BlockParts {
        q_proj: l.linear(&format!("{prefix}.q_proj"))?,
        k_proj: l.linear(&format!("{prefix}.k_proj"))?,
        v_proj: l.linear(&format!("{prefix}.v_proj"))?,
        mlp_in: l.linear(&format!("{prefix}.mlp_in"))?,
        attn_out: l.linear(&format!("{prefix}.attn_out"))?,
        mlp_out: l.linear(&format!("{prefix}.mlp_out"))?,
        query_norm: l.f32(&format!("{prefix}.norm.query_norm.scale"))?,
        key_norm: l.f32(&format!("{prefix}.norm.key_norm.scale"))?,
    };
    for (name, lin, want) in [
        ("q_proj", &block.q_proj, (hidden, hidden)),
        ("k_proj", &block.k_proj, (hidden, hidden)),
        ("v_proj", &block.v_proj, (hidden, hidden)),
        ("mlp_in", &block.mlp_in, (2 * mlp_hidden, hidden)),
        ("attn_out", &block.attn_out, (hidden, hidden)),
        ("mlp_out", &block.mlp_out, (hidden, mlp_hidden)),
    ] {
        let got = lin.out_in()?;
        if got != want {
            return Err(Error::Msg(format!(
                "flux3: {prefix}.{name}.weight is {got:?}, the config implies {want:?}"
            )));
        }
    }
    expect_shape(
        &format!("{prefix}.norm.query_norm.scale"),
        &block.query_norm,
        &[head_dim],
    )?;
    expect_shape(
        &format!("{prefix}.norm.key_norm.scale"),
        &block.key_norm,
        &[head_dim],
    )?;
    Ok(block)
}

/// The loaded MLX FLUX.3 DiT delegating forward execution to [`gen_model_flux3::Flux3Dit`].
pub struct Flux3Dit(gen_model_flux3::Flux3Dit<MlxFlux3Backend>);

impl Flux3Dit {
    /// Install one preflight-validated projection; unknown paths remain typed refusals.
    pub fn install_lora(&mut self, target: &str, down: Array, up: Array, scale: f64) -> Result<()> {
        self.0.projection_mut(target)?.push_lora(down, up, scale)
    }

    /// Functional training reinjection: replace rather than append, within the grad closure.
    pub fn replace_training_lora(
        &mut self,
        target: &str,
        down: Array,
        up: Array,
        scale: f64,
    ) -> Result<()> {
        self.0
            .projection_mut(target)?
            .replace_training_lora(down, up, scale)
    }

    /// Build from the package's `model.safetensors` (upstream key names) at `compute` dtype.
    pub fn from_weights(w: &Weights, cfg: &DitConfig, compute: Dtype) -> Result<Self> {
        Self::from_weights_affine(w, cfg, compute, None)
    }

    /// [`Self::from_weights`] over a converted MLX affine package: the `affine` targets load as
    /// packed `quantized_matmul` projections, every other tensor through the dense path.
    pub fn from_weights_affine(
        w: &Weights,
        cfg: &DitConfig,
        compute: Dtype,
        affine: Option<&crate::nn::AffineTargets>,
    ) -> Result<Self> {
        // The route authority comes first before any other weight is read.
        let has_ref = check_ref_time_pair(cfg, |key| w.get(key).is_some())?;
        let l = Loader {
            weights: w,
            compute,
            affine,
        };
        let hidden = cfg.hidden as i32;
        let emb_in_image = l.linear("emb_in.image")?;
        let emb_in_image_cond = l.linear("emb_in.image_cond")?;
        let txt_in = l.linear("txt_in")?;
        for (name, lin, want) in [
            (
                "emb_in.image",
                &emb_in_image,
                (hidden, cfg.image_in_channels as i32),
            ),
            (
                "emb_in.image_cond",
                &emb_in_image_cond,
                (hidden, cfg.image_cond_in_channels as i32),
            ),
            ("txt_in", &txt_in, (hidden, cfg.text_in_channels as i32)),
        ] {
            let got = lin.out_in()?;
            if got != want {
                return Err(Error::Msg(format!(
                    "flux3: {name}.weight is {got:?}, the config implies {want:?}"
                )));
            }
        }
        let mods = |prefix: &str| -> Result<[Linear; 3]> {
            Ok([
                l.linear(&format!("{prefix}.image.lin"))?,
                l.linear(&format!("{prefix}.image_cond.lin"))?,
                l.linear(&format!("{prefix}.txt.lin"))?,
            ])
        };
        let blocks = |prefix: &str, depth: usize| -> Result<Vec<BlockParts<Linear, Array>>> {
            (0..depth)
                .map(|i| load_block(&l, &format!("{prefix}.{i}"), cfg))
                .collect()
        };
        let final_linear = l.linear("final_layer.image.linear")?;
        let (out, _) = final_linear.out_in()?;
        if out != cfg.image_in_channels as i32 {
            return Err(Error::Msg(format!(
                "flux3: final_layer.image.linear emits {out} channels, the config implies {}",
                cfg.image_in_channels
            )));
        }
        let final_adaln = l.linear("final_layer.image.adaLN_modulation.1")?;
        let parts = Flux3DitParts {
            cfg: cfg.clone(),
            compute: from_mlx_dtype(compute)?,
            device: (),
            state: (),
            emb_in_image,
            emb_in_image_cond,
            txt_in,
            time_in: load_mlp(&l, "time_in")?,
            ref_time_in: if has_ref {
                Some(load_mlp(&l, "ref_time_in")?)
            } else {
                None
            },
            early_mod: mods("early_stream_modulations")?,
            single_mod: mods("single_stream_modulations")?,
            image_blocks: blocks("content_mode_blocks.image", cfg.depth)?,
            image_cond_blocks: blocks("content_mode_blocks.image_cond", cfg.depth)?,
            txt_blocks: blocks("txt_mode_blocks", cfg.depth)?,
            single_blocks: blocks("single_blocks", cfg.depth_single)?,
            final_linear,
            final_adaln,
        };
        gen_model_flux3::Flux3Dit::from_parts(MlxFlux3Backend(MlxLayerBackend), parts).map(Self)
    }

    pub(crate) fn inner(&self) -> &gen_model_flux3::Flux3Dit<MlxFlux3Backend> {
        &self.0
    }

    pub fn config(&self) -> &DitConfig {
        self.0.config()
    }

    pub fn compute_dtype(&self) -> Dtype {
        to_mlx_dtype(self.0.compute_dtype())
    }

    pub fn is_flow_map(&self) -> bool {
        self.0.is_flow_map()
    }

    /// Release all resident early and single-stream blocks once 1-block-window training streaming
    /// is armed (`SW-7433`).
    pub fn release_resident_blocks(&mut self) -> usize {
        let count = self.0.release_blocks();
        mlx_rs::memory::clear_cache();
        count
    }

    /// Load a single FLUX.3 block on demand from `source` (or clone from resident blocks if
    /// `source` is `None`, `SW-7433`).
    pub fn load_train_block(
        &self,
        source: Option<&mlx_gen::train::block_swap::LazyBlockWeights>,
        id: gen_model_flux3::Flux3BlockId,
    ) -> Result<BlockParts<Linear, Array>> {
        if let Some(src) = source {
            let mut view = src.open_view()?;
            let l = Loader {
                weights: &view,
                compute: self.compute_dtype(),
                affine: None,
            };
            let parts = load_block(&l, &id.prefix(), self.config())?;
            view.materialize_accessed()?;
            view.remove_accessed();
            return Ok(parts);
        }
        self.0.clone_block_parts(id)
    }

    /// Every parameter array, for an eager evaluation at load (never inside a forward).
    pub fn arrays(&self) -> Vec<&Array> {
        let mut out = Vec::new();
        for lin in self.0.linears() {
            out.extend(lin.arrays());
        }
        out.extend(self.0.qk_norms());
        out
    }

    /// `timestep_embedding(t, 256, 10000)` for one scalar time, in compute dtype.
    pub fn timestep_embedding(&self, t: f32) -> Result<Array> {
        self.0.timestep_embedding(t)
    }

    /// Velocity prediction for the image tokens of every sample, `[Σ Ni, image_in_channels]`.
    pub fn forward(&self, samples: &[SampleTokens<'_>]) -> Result<Array> {
        self.0.forward(samples)
    }

    /// Differentiable training forward pass under [`gen_backend::OpMode::Composable`]
    /// (`WGT-4`: single shared graph).
    pub fn forward_training(&self, samples: &[SampleTokens<'_>]) -> Result<Array> {
        self.0.forward_training(samples)
    }

    /// As [`Self::forward`] with optional Perturbed-Attention Guidance over `flux3_blocks`.
    pub fn forward_pag(
        &self,
        samples: &[SampleTokens<'_>],
        pag_layers: Option<&[u32]>,
    ) -> Result<Array> {
        self.0.forward_pag(samples, pag_layers)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::Path;

    use gen_model_flux3::REF_TIME_KEYS;

    use super::*;

    fn tiny_dit(flow_map: bool) -> DitConfig {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(if flow_map {
            "tests/fixtures/tiny-snapshot"
        } else {
            "tests/fixtures/tiny-base-snapshot"
        });
        let config = gen_core_flux3::resolve_checkpoint(&dir).unwrap();
        assert_eq!(config.dit.flow_map, flow_map, "{}", dir.display());
        config.dit
    }

    /// A map holding ONLY `ref_time_in` tensors: any refusal that names another key would prove
    /// the route check ran after the projections. No array is evaluated.
    fn map(keys: &[&str]) -> Weights {
        Weights::from_map(
            keys.iter()
                .map(|k| (k.to_string(), Array::zeros::<f32>(&[1, 1]).unwrap()))
                .collect::<HashMap<_, _>>(),
        )
    }

    fn refusal(w: &Weights, cfg: &DitConfig) -> String {
        match Flux3Dit::from_weights(w, cfg, Dtype::Float32) {
            Err(Error::Unsupported(message)) => message,
            Err(other) => panic!("expected a typed refusal, got {other}"),
            Ok(_) => panic!("expected a typed refusal, the DiT loaded"),
        }
    }

    #[test]
    fn ref_time_pair_and_route_are_checked_before_any_other_weight() {
        let distilled = tiny_dit(true);
        let base = tiny_dit(false);
        for half in REF_TIME_KEYS {
            for cfg in [&distilled, &base] {
                let message = refusal(&map(&[half]), cfg);
                assert!(message.contains("half a `ref_time_in` pair"), "{message}");
                assert!(!message.contains("emb_in"), "{message}");
            }
        }
        let message = refusal(&map(&REF_TIME_KEYS), &base);
        assert!(message.contains("flow_map = false"), "{message}");
        assert!(message.contains("carry"), "{message}");
        let message = refusal(&map(&[]), &distilled);
        assert!(message.contains("flow_map = true"), "{message}");
        assert!(message.contains("lack"), "{message}");
    }
}
