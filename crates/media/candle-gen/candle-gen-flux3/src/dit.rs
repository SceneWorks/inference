//! `Flux3Dit` Candle facade — header preflight, Packed/Publisher/Checkpoint/Dense weight loader,
//! CUDA/Metal/CPU [`Flux3Backend`] impl, and training cache hooks over [`gen_model_flux3::Flux3Dit`]
//! (`SGA Pilot B`, `SW-7024`).

use std::collections::HashMap;
use std::path::Path;

use candle_gen::backend::{from_candle_dtype, to_candle_dtype, CandleLayerBackend};
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::{CandleError as Error, Result};
use gen_backend::{OpMode, TensorBackend as _};
use gen_core_flux3::{timestep_freqs, DitConfig, TIMESTEP_EMBED_DIM, TIMESTEP_MAX_PERIOD};
use gen_model_flux3::{
    check_ref_time_pair as shared_check_ref_time_pair, BlockParts, Flux3Backend, Flux3DitParts,
    Flux3TrainBackend, MlpParts,
};

use crate::nn::{
    expect_shape, layernorm_modulation, packed_attention, packed_attention_nag,
    packed_attention_pag, rmsnorm_rope, to, Linear, Loader, PackedSource, PublisherSource, Rope,
};

/// One sample of a packed forward: text/image/reference tokens, positional ids, and timesteps.
pub type SampleTokens<'a> = gen_model_flux3::SampleTokens<'a, Tensor>;
/// The negative captions of active NAG for one [`Flux3Dit::forward_guided`] call.
pub type Flux3Nag<'a> = gen_model_flux3::Flux3Nag<'a, Tensor>;
/// One caption's raw tokens and ids.
pub type TextTokens<'a> = gen_model_flux3::TextTokens<'a, Tensor>;

/// The two `ref_time_in` projections whose presence is the checkpoint's flow-map evidence.
pub use gen_model_flux3::REF_TIME_KEYS;

/// Validate `ref_time_in` presence against resolved `cfg.flow_map` before any weight is read.
pub fn check_ref_time_pair(cfg: &DitConfig, contains: impl Fn(&str) -> bool) -> Result<bool> {
    Ok(shared_check_ref_time_pair(cfg, contains)?)
}

/// Full physical-inventory preflight of one selected DiT checkpoint for EVERY storage (dense
/// included): the `ref_time_in` pair against `cfg.flow_map` first, then the exact names/dtypes/
/// shapes `storage` implies. Header-only.
pub fn validate_checkpoint_headers(
    cfg: &DitConfig,
    storage: gen_core_flux3::artifacts::NativeDitStorage,
    headers: &[candle_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
) -> Result<()> {
    check_ref_time_pair(cfg, |key| headers.iter().any(|h| h.name == key))?;
    storage
        .validate_headers(cfg, headers)
        .map_err(|e| Error::Unsupported(e.to_string()))
}

pub(crate) fn validate_source_checkpoint(
    cfg: &DitConfig,
    storage: gen_core_flux3::artifacts::NativeDitStorage,
    path: &Path,
    headers: &[candle_gen::gen_core::weightsmeta::SafetensorsTensorHeader],
) -> Result<bool> {
    check_ref_time_pair(cfg, |key| headers.iter().any(|h| h.name == key))?;
    storage
        .validate_source_headers(cfg, path, headers)
        .map_err(|e| Error::Unsupported(e.to_string()))
}

/// Candle backend-owned state: precomputed `[1, 128]` F32 timestep frequencies, optional streamed
/// block-stack residency, and training caches.
pub(crate) struct StreamedFlux3Blocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    path: std::path::PathBuf,
    cfg: DitConfig,
    compute: DType,
    device: Device,
    expected: std::collections::BTreeMap<String, gen_core_flux3::quantization::TensorSpec>,
    packed: Option<PackedSource>,
    publisher: Option<PublisherSource>,
    window_size: usize,
}

pub(crate) struct CandleFlux3State {
    freqs: Tensor,
    training_rope: HashMap<Vec<[u32; 4]>, Rope>,
    training_text_prepared: bool,
    streamed: Option<StreamedFlux3Blocks>,
}

/// Candle backend realization of [`Flux3Backend`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CandleFlux3Backend(pub CandleLayerBackend);

gen_backend::delegate_layer_backend!(CandleFlux3Backend => CandleLayerBackend);
gen_backend::delegate_autodiff_backend!(CandleFlux3Backend => CandleLayerBackend);

impl Flux3TrainBackend for CandleFlux3Backend {
    #[inline]
    fn sqr(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.sqr()?)
    }

    #[inline]
    fn mean_all(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.mean_all()?)
    }
}

impl Flux3Backend for CandleFlux3Backend {
    type Flux3Linear = Linear;
    type RopeTable = Rope;
    type ProjectionPack = candle_gen::train::projection::FrozenProjectionPack;
    type State = CandleFlux3State;

    #[inline]
    fn apply_flux3_linear(&self, layer: &Linear, x: &Tensor) -> Result<Tensor> {
        layer.forward(x)
    }

    fn apply_qkv_projections(
        &self,
        pack: Option<&Self::ProjectionPack>,
        q_proj: &Linear,
        k_proj: &Linear,
        v_proj: &Linear,
        x: &Tensor,
    ) -> Result<[Tensor; 3]> {
        if let Some(pack) = pack {
            candle_gen::train::profile::cohort_reuse("flux3:frozen-projection-pack");
            let mut ys =
                Linear::forward_frozen_group(pack, x, &[q_proj, k_proj, v_proj])?.into_iter();
            Ok([ys.next().unwrap(), ys.next().unwrap(), ys.next().unwrap()])
        } else {
            Ok([q_proj.forward(x)?, k_proj.forward(x)?, v_proj.forward(x)?])
        }
    }

    fn expected_text_in_channels(&self, state: &CandleFlux3State, cfg: &DitConfig) -> usize {
        if self.current_op_mode() == OpMode::Composable && state.training_text_prepared {
            cfg.hidden
        } else {
            cfg.text_in_channels
        }
    }

    fn project_text_tokens(
        &self,
        state: &CandleFlux3State,
        txt_in: &Linear,
        x: &Tensor,
        device: &Device,
    ) -> Result<Tensor> {
        let mode = self.current_op_mode();
        if mode == OpMode::Composable && state.training_text_prepared {
            candle_gen::train::profile::cohort_reuse("flux3:frozen-caption-projection-consumed");
            Ok(x.to_device(device)?)
        } else if mode == OpMode::Composable {
            // Retain input-width CPU conditioning, placing it for the frozen txt_in projection.
            let x = to(x, txt_in.dtype())?.to_device(device)?;
            txt_in.forward(&x)
        } else {
            txt_in.forward(x)
        }
    }

    #[inline]
    fn ensure_on_device(&self, t: &Tensor, device: &Device) -> Result<Tensor> {
        Ok(t.to_device(device)?)
    }

    fn timestep_embedding(
        &self,
        state: &CandleFlux3State,
        t: f32,
        compute: gen_backend::DType,
        device: &Device,
    ) -> Result<Tensor> {
        let compute = to_candle_dtype(compute)?;
        let t = to(&Tensor::new(&[[t]], device)?, compute)?;
        let thousand = to(&Tensor::new(&[[1000.0f32]], device)?, compute)?;
        let scaled = to(&t.mul(&thousand)?, DType::F32)?;
        let args = scaled.broadcast_mul(&state.freqs)?;
        to(&Tensor::cat(&[args.cos()?, args.sin()?], 1)?, compute)
    }

    #[inline]
    fn layernorm_modulation(&self, x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
        layernorm_modulation(x, scale, shift)
    }

    fn build_rope_table(
        &self,
        state: &CandleFlux3State,
        ids: &[[f32; 4]],
        axes_dim: &[usize],
        theta: f64,
        device: &Device,
    ) -> Result<Rope> {
        if let Some(rope) = state.training_rope.get(
            &ids.iter()
                .map(|id| id.map(f32::to_bits))
                .collect::<Vec<_>>(),
        ) {
            candle_gen::train::profile::cohort_reuse("flux3:geometry-storage-hit");
            return Ok(Rope {
                cos: rope.cos.clone(),
                sin: rope.sin.clone(),
            });
        }
        Rope::new(ids, axes_dim, theta, device)
    }

    #[inline]
    fn rmsnorm_rope(&self, x: &Tensor, scale: &Tensor, rope: &Rope) -> Result<Tensor> {
        rmsnorm_rope(x, scale, rope)
    }

    fn packed_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bounds: &[(usize, usize)],
        compute: gen_backend::DType,
        pag_image_placements: Option<&[(usize, usize)]>,
        nag: Option<(
            &[candle_gen::gen_core::nag::NagLayout],
            &candle_gen::gen_core::NagConfig,
        )>,
    ) -> Result<Tensor> {
        let compute = to_candle_dtype(compute)?;
        match (pag_image_placements, nag) {
            (Some(_), Some(_)) => Err(candle_gen::CandleError::Unsupported(
                "flux3: NAG cannot be combined with active PAG".into(),
            )),
            (Some(placements), None) => packed_attention_pag(q, k, v, bounds, placements, compute),
            (None, Some((layouts, config))) => {
                packed_attention_nag(q, k, v, bounds, layouts, config, compute)
            }
            (None, None) => packed_attention(q, k, v, bounds, compute),
        }
    }

    #[inline]
    fn expand_modulation_row(&self, row: &Tensor, len: usize, hidden: usize) -> Result<Tensor> {
        Ok(row.broadcast_as((len, hidden))?.contiguous()?)
    }

    fn run_streamed_early_blocks(
        &self,
        state: &CandleFlux3State,
        mode: usize,
        x: Tensor,
        mut run_block: impl FnMut(usize, &BlockParts<Linear, Tensor>, Tensor) -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        let Some(streamed) = &state.streamed else {
            return Ok(None);
        };
        let (group_idx, prefix) = match mode {
            0 => (0, "content_mode_blocks.image"),
            1 => (1, "content_mode_blocks.image_cond"),
            2 => (2, "txt_mode_blocks"),
            _ => return Err(Error::Msg(format!("flux3: invalid streamed mode {mode}"))),
        };
        let cancel = candle_gen::gen_core::CancelFlag::new();
        let config = candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
        let (out, _diag) = candle_gen::block_stack::run_streamed(
            &streamed.stack,
            &streamed.device,
            group_idx,
            &config,
            &cancel,
            x,
            &mut candle_gen::block_stack::NoopBlockHooks,
            || {
                candle_gen::mmap_var_builder(
                    std::slice::from_ref(&streamed.path),
                    streamed.compute,
                    &streamed.device,
                )
            },
            |vb, idx| {
                let l = Loader {
                    expected: &streamed.expected,
                    vb,
                    compute: streamed.compute,
                    device: &streamed.device,
                    packed: streamed.packed.as_ref(),
                    publisher: streamed.publisher.as_ref(),
                };
                load_block(&l, &format!("{prefix}.{idx}"), &streamed.cfg)
            },
            |block, cur_x, _kv, ctx| run_block(ctx.local_index, block, cur_x),
        )?;
        Ok(Some(out))
    }

    fn run_streamed_single_blocks(
        &self,
        state: &CandleFlux3State,
        x: Tensor,
        mut run_block: impl FnMut(usize, &BlockParts<Linear, Tensor>, Tensor) -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        let Some(streamed) = &state.streamed else {
            return Ok(None);
        };
        let cancel = candle_gen::gen_core::CancelFlag::new();
        let config = candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
        let (out, _diag) = candle_gen::block_stack::run_streamed(
            &streamed.stack,
            &streamed.device,
            3,
            &config,
            &cancel,
            x,
            &mut candle_gen::block_stack::NoopBlockHooks,
            || {
                candle_gen::mmap_var_builder(
                    std::slice::from_ref(&streamed.path),
                    streamed.compute,
                    &streamed.device,
                )
            },
            |vb, idx| {
                let l = Loader {
                    expected: &streamed.expected,
                    vb,
                    compute: streamed.compute,
                    device: &streamed.device,
                    packed: streamed.packed.as_ref(),
                    publisher: streamed.publisher.as_ref(),
                };
                load_block(&l, &format!("single_blocks.{idx}"), &streamed.cfg)
            },
            |block, cur_x, _kv, ctx| run_block(ctx.local_index, block, cur_x),
        )?;
        Ok(Some(out))
    }
}

fn load_mlp(l: &Loader<'_>, prefix: &str) -> Result<MlpParts<Linear>> {
    Ok(MlpParts {
        in_layer: l.linear(&format!("{prefix}.in_layer"))?,
        out_layer: l.linear(&format!("{prefix}.out_layer"))?,
    })
}

fn load_block(l: &Loader<'_>, prefix: &str, cfg: &DitConfig) -> Result<BlockParts<Linear, Tensor>> {
    let hidden = cfg.hidden;
    let head_dim = cfg.head_dim();
    let mlp_hidden = cfg.mlp_hidden();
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

/// The loaded Candle FLUX.3 DiT delegating forward execution to [`gen_model_flux3::Flux3Dit`].
pub struct Flux3Dit(gen_model_flux3::Flux3Dit<CandleFlux3Backend>);

impl Flux3Dit {
    /// Install one preflight-validated projection; unknown paths remain typed refusals.
    pub fn install_lora(
        &mut self,
        target: &str,
        down: Tensor,
        up: Tensor,
        scale: f64,
    ) -> Result<()> {
        self.0.projection_mut(target)?.push_lora(down, up, scale)
    }

    /// Add storage-sharing Var leaves, without inference's prepared-factor cache.
    pub fn install_trainable_lora(
        &mut self,
        target: &str,
        down: Tensor,
        up: Tensor,
        scale: f64,
    ) -> Result<()> {
        self.install_trainable_lora_with_qlora(target, down, up, scale, false)
    }

    /// Add storage-sharing Var leaves with optional QLoRA opt-in (`SW-7436`).
    pub fn install_trainable_lora_with_qlora(
        &mut self,
        target: &str,
        down: Tensor,
        up: Tensor,
        scale: f64,
        allow_quantized_base: bool,
    ) -> Result<()> {
        self.0
            .projection_mut(target)?
            .push_trainable_lora_with_qlora(down, up, scale, allow_quantized_base)
    }

    /// Load from the package's `model.safetensors` onto `device`.
    pub fn load(path: &Path, cfg: &DitConfig, compute: DType, device: &Device) -> Result<Self> {
        Self::load_with_storage(
            path,
            cfg,
            compute,
            device,
            gen_core_flux3::artifacts::NativeDitStorage::Publisher(
                gen_core_flux3::quantization::DitFormat::Dense,
            ),
        )
    }

    /// [`Self::load`] for an explicit native storage.
    pub fn load_with_storage(
        path: &Path,
        cfg: &DitConfig,
        compute: DType,
        device: &Device,
        storage: gen_core_flux3::artifacts::NativeDitStorage,
    ) -> Result<Self> {
        use gen_core_flux3::artifacts::NativeDitStorage;
        use gen_core_flux3::quantization::DitFormat;
        if !path.is_file() {
            return Err(Error::Msg(format!(
                "flux3: the DiT weights file {} does not exist",
                path.display()
            )));
        }
        let headers = candle_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(path)
            .map_err(|e| Error::Msg(format!("flux3: {}: {e}", path.display())))?;
        validate_source_checkpoint(cfg, storage, path, &headers)?;
        let targets = || {
            storage
                .packed_targets(cfg)
                .map_err(|e| Error::Unsupported(e.to_string()))
        };
        let (packed, publisher) = match storage {
            NativeDitStorage::Publisher(DitFormat::Dense) => (None, None),
            NativeDitStorage::GgmlQ4_1 | NativeDitStorage::GgmlQ8_0 => {
                (Some(PackedSource::new(path, storage, targets()?)?), None)
            }
            NativeDitStorage::Publisher(DitFormat::Fp8Rowwise | DitFormat::Nvfp4) => (
                None,
                Some(PublisherSource::new(path, storage, targets()?, device)?),
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "flux3: {} DiT storage has no Candle loader; install the native GGML tier \
                     for Candle or the dense package",
                    other.key().map_err(|e| Error::Unsupported(e.to_string()))?
                )))
            }
        };
        let vb = if packed.is_some() {
            // `validate_source_checkpoint` above already verified the complete GGML Q4_1/Q8_0
            // packed-row and dense-sibling header inventory; `PackedSource` owns the flat-U8
            // GGML payloads while `mmap_var_builder` serves the remaining dense tensors.
            candle_gen::mmap_var_builder(&[path.to_path_buf()], compute, device)
                .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", path.display())))?
        } else {
            let dit_source = candle_gen::gen_core::WeightsSource::File(path.to_path_buf());
            let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &crate::weight_plan::dit_load_plan(),
                "transformer",
                &dit_source,
                None,
                None,
                &candle_gen::gen_core::CancelFlag::new(),
                &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
                |_compiled| {
                    candle_gen::mmap_var_builder(&[path.to_path_buf()], compute, device)
                        .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", path.display())))
                },
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |v, receipt| Ok((receipt, v)),
            )?;
            vb
        };
        Self::from_var_builder_packed(
            &vb,
            cfg,
            compute,
            device,
            packed.as_ref(),
            publisher.as_ref(),
        )
    }

    /// Streamed counterpart of [`Self::load_with_storage`]: loads only the stem, modulations, and
    /// final head resident on `device`, deferring all `content_mode_blocks.*`, `txt_mode_blocks`,
    /// and `single_blocks` to [`candle_gen::block_stack::CandleBlockStack`] with `window_size`.
    pub fn load_with_storage_streamed(
        path: &Path,
        cfg: &DitConfig,
        compute: DType,
        device: &Device,
        storage: gen_core_flux3::artifacts::NativeDitStorage,
        window_size: usize,
    ) -> Result<Self> {
        use gen_core_flux3::artifacts::NativeDitStorage;
        use gen_core_flux3::quantization::DitFormat;
        if !path.is_file() {
            return Err(Error::Msg(format!(
                "flux3: the DiT weights file {} does not exist",
                path.display()
            )));
        }
        let headers = candle_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(path)
            .map_err(|e| Error::Msg(format!("flux3: {}: {e}", path.display())))?;
        validate_source_checkpoint(cfg, storage, path, &headers)?;
        let targets = || {
            storage
                .packed_targets(cfg)
                .map_err(|e| Error::Unsupported(e.to_string()))
        };
        let (packed, publisher) = match storage {
            NativeDitStorage::Publisher(DitFormat::Dense) => (None, None),
            NativeDitStorage::GgmlQ4_1 | NativeDitStorage::GgmlQ8_0 => {
                (Some(PackedSource::new(path, storage, targets()?)?), None)
            }
            NativeDitStorage::Publisher(DitFormat::Fp8Rowwise | DitFormat::Nvfp4) => (
                None,
                Some(PublisherSource::new(path, storage, targets()?, device)?),
            ),
            other => {
                return Err(Error::Unsupported(format!(
                    "flux3: {} DiT storage has no Candle loader; install the native GGML tier \
                     for Candle or the dense package",
                    other.key().map_err(|e| Error::Unsupported(e.to_string()))?
                )))
            }
        };
        let vb = if packed.is_some() {
            // `validate_source_checkpoint` above already verified the complete GGML Q4_1/Q8_0
            // packed-row and dense-sibling header inventory; `PackedSource` owns the flat-U8
            // GGML payloads while `mmap_var_builder` serves the remaining dense tensors.
            candle_gen::mmap_var_builder(&[path.to_path_buf()], compute, device)
                .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", path.display())))?
        } else {
            let dit_source = candle_gen::gen_core::WeightsSource::File(path.to_path_buf());
            let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
                &crate::weight_plan::dit_load_plan(),
                "transformer",
                &dit_source,
                None,
                None,
                &candle_gen::gen_core::CancelFlag::new(),
                &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
                |_compiled| {
                    candle_gen::mmap_var_builder(&[path.to_path_buf()], compute, device)
                        .map_err(|e| Error::Msg(format!("flux3: loading {}: {e}", path.display())))
                },
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |_compiled, v| Ok(v),
                |v, receipt| Ok((receipt, v)),
            )?;
            vb
        };
        let expected = gen_core_flux3::quantization::expected_tensors(
            cfg,
            gen_core_flux3::quantization::DitFormat::Dense,
        )
        .map_err(|e| Error::Unsupported(e.to_string()))?;
        let l = Loader {
            expected: &expected,
            vb: &vb,
            compute,
            device,
            packed: packed.as_ref(),
            publisher: publisher.as_ref(),
        };
        let has_ref = check_ref_time_pair(cfg, |key| l.contains(key))?;
        let hidden = cfg.hidden;
        let emb_in_image = l.linear("emb_in.image")?;
        let emb_in_image_cond = l.linear("emb_in.image_cond")?;
        let txt_in = l.linear("txt_in")?;
        for (name, lin, want) in [
            (
                "emb_in.image",
                &emb_in_image,
                (hidden, cfg.image_in_channels),
            ),
            (
                "emb_in.image_cond",
                &emb_in_image_cond,
                (hidden, cfg.image_cond_in_channels),
            ),
            ("txt_in", &txt_in, (hidden, cfg.text_in_channels)),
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
        let final_linear = l.linear("final_layer.image.linear")?;
        let (out, _) = final_linear.out_in()?;
        if out != cfg.image_in_channels {
            return Err(Error::Msg(format!(
                "flux3: final_layer.image.linear emits {out} channels, the config implies {}",
                cfg.image_in_channels
            )));
        }
        let final_adaln = l.linear("final_layer.image.adaLN_modulation.1")?;
        let time_in = load_mlp(&l, "time_in")?;
        let ref_time_in = if has_ref {
            Some(load_mlp(&l, "ref_time_in")?)
        } else {
            None
        };
        let early_mod = mods("early_stream_modulations")?;
        let single_mod = mods("single_stream_modulations")?;
        let layout = candle_gen::block_stack::BlockStackLayout::new(
            "flux3_dit",
            vec![
                candle_gen::block_stack::BlockGroupLayout::new(
                    "image_blocks",
                    "content_mode_blocks.image.",
                    candle_gen::block_stack::BlockGroupKind::SingleStream,
                    cfg.depth,
                )
                .with_streamable(true),
                candle_gen::block_stack::BlockGroupLayout::new(
                    "image_cond_blocks",
                    "content_mode_blocks.image_cond.",
                    candle_gen::block_stack::BlockGroupKind::SingleStream,
                    cfg.depth,
                )
                .with_streamable(true),
                candle_gen::block_stack::BlockGroupLayout::new(
                    "txt_blocks",
                    "txt_mode_blocks.",
                    candle_gen::block_stack::BlockGroupKind::SingleStream,
                    cfg.depth,
                )
                .with_streamable(true),
                candle_gen::block_stack::BlockGroupLayout::new(
                    "single_blocks",
                    "single_blocks.",
                    candle_gen::block_stack::BlockGroupKind::SingleStream,
                    cfg.depth_single,
                )
                .with_streamable(true),
            ],
        );
        let stack = candle_gen::block_stack::CandleBlockStack::new(layout)?;
        let freqs = timestep_freqs(TIMESTEP_EMBED_DIM, TIMESTEP_MAX_PERIOD);
        let half = freqs.len();
        let state = CandleFlux3State {
            freqs: Tensor::from_vec(freqs, (1, half), device)?,
            training_rope: HashMap::new(),
            training_text_prepared: false,
            streamed: Some(StreamedFlux3Blocks {
                stack,
                path: path.to_path_buf(),
                cfg: cfg.clone(),
                compute,
                device: device.clone(),
                expected,
                packed,
                publisher,
                window_size: window_size.max(1),
            }),
        };
        let parts = Flux3DitParts {
            cfg: cfg.clone(),
            compute: from_candle_dtype(compute)?,
            device: device.clone(),
            state,
            emb_in_image,
            emb_in_image_cond,
            txt_in,
            time_in,
            ref_time_in,
            early_mod,
            single_mod,
            image_blocks: Vec::new(),
            image_cond_blocks: Vec::new(),
            txt_blocks: Vec::new(),
            single_blocks: Vec::new(),
            final_linear,
            final_adaln,
        };
        gen_model_flux3::Flux3Dit::from_parts_streamed(
            CandleFlux3Backend(CandleLayerBackend),
            parts,
        )
        .map(Self)
    }

    /// Build from an already-mapped checkpoint at `compute` dtype.
    pub fn from_var_builder(
        vb: &VarBuilder<'static>,
        cfg: &DitConfig,
        compute: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::from_var_builder_packed(vb, cfg, compute, device, None, None)
    }

    fn from_var_builder_packed(
        vb: &VarBuilder<'static>,
        cfg: &DitConfig,
        compute: DType,
        device: &Device,
        packed: Option<&PackedSource>,
        publisher: Option<&PublisherSource>,
    ) -> Result<Self> {
        let expected = gen_core_flux3::quantization::expected_tensors(
            cfg,
            gen_core_flux3::quantization::DitFormat::Dense,
        )
        .map_err(|e| Error::Unsupported(e.to_string()))?;
        let l = Loader {
            expected: &expected,
            vb,
            compute,
            device,
            packed,
            publisher,
        };
        // Flow-map evidence against resolved cfg.flow_map FIRST before reading weights.
        let has_ref = check_ref_time_pair(cfg, |key| l.contains(key))?;
        let hidden = cfg.hidden;
        let emb_in_image = l.linear("emb_in.image")?;
        let emb_in_image_cond = l.linear("emb_in.image_cond")?;
        let txt_in = l.linear("txt_in")?;
        for (name, lin, want) in [
            (
                "emb_in.image",
                &emb_in_image,
                (hidden, cfg.image_in_channels),
            ),
            (
                "emb_in.image_cond",
                &emb_in_image_cond,
                (hidden, cfg.image_cond_in_channels),
            ),
            ("txt_in", &txt_in, (hidden, cfg.text_in_channels)),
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
        let blocks = |prefix: &str, depth: usize| -> Result<Vec<BlockParts<Linear, Tensor>>> {
            (0..depth)
                .map(|i| load_block(&l, &format!("{prefix}.{i}"), cfg))
                .collect()
        };
        let final_linear = l.linear("final_layer.image.linear")?;
        let (out, _) = final_linear.out_in()?;
        if out != cfg.image_in_channels {
            return Err(Error::Msg(format!(
                "flux3: final_layer.image.linear emits {out} channels, the config implies {}",
                cfg.image_in_channels
            )));
        }
        let final_adaln = l.linear("final_layer.image.adaLN_modulation.1")?;
        let freqs = timestep_freqs(TIMESTEP_EMBED_DIM, TIMESTEP_MAX_PERIOD);
        let half = freqs.len();
        let state = CandleFlux3State {
            freqs: Tensor::from_vec(freqs, (1, half), device)?,
            training_rope: HashMap::new(),
            training_text_prepared: false,
            streamed: None,
        };
        let parts = Flux3DitParts {
            cfg: cfg.clone(),
            compute: from_candle_dtype(compute)?,
            device: device.clone(),
            state,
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
        gen_model_flux3::Flux3Dit::from_parts(CandleFlux3Backend(CandleLayerBackend), parts)
            .map(Self)
    }

    pub(crate) fn inner(&self) -> &gen_model_flux3::Flux3Dit<CandleFlux3Backend> {
        &self.0
    }

    pub(crate) fn inner_mut(&mut self) -> &mut gen_model_flux3::Flux3Dit<CandleFlux3Backend> {
        &mut self.0
    }

    pub(crate) fn prepare_training_projections(&mut self) -> Result<()> {
        self.0
            .prepare_block_packs(|q, k, v| Linear::prepare_frozen_group(&mut [q, k, v]))
    }

    /// Project frozen caption tokens onto device then return to original host device.
    pub(crate) fn prepare_training_text(&self, text: &Tensor) -> Result<Tensor> {
        self.0
            .txt_in()
            .forward(&text.to_device(self.device())?)?
            .to_device(text.device())
            .map_err(Into::into)
    }

    pub(crate) fn prepare_training_geometry(&mut self, ids: &[Vec<[f32; 4]>]) -> Result<()> {
        let axes_dim = self.0.config().axes_dim.clone();
        let theta = self.0.config().theta;
        let device = self.0.device().clone();
        let state = self.0.backend_state_mut();
        state.training_rope.clear();
        for ids in ids {
            let key = ids
                .iter()
                .map(|id| id.map(f32::to_bits))
                .collect::<Vec<_>>();
            if let std::collections::hash_map::Entry::Vacant(entry) = state.training_rope.entry(key)
            {
                entry.insert(Rope::new(ids, &axes_dim, theta, &device)?);
            }
        }
        state.training_text_prepared = true;
        Ok(())
    }

    pub fn config(&self) -> &DitConfig {
        self.0.config()
    }

    pub fn compute_dtype(&self) -> DType {
        to_candle_dtype(self.0.compute_dtype()).expect("validated compute dtype")
    }

    pub fn device(&self) -> &Device {
        self.0.device()
    }

    pub fn is_flow_map(&self) -> bool {
        self.0.is_flow_map()
    }

    /// Every frozen dense base weight and QK-norm tensor (excludes trainable LoRA residuals).
    pub fn frozen_tensors(&self) -> Vec<&Tensor> {
        let mut out = Vec::new();
        for lin in self.0.linears() {
            if let Ok(w) = lin.weight() {
                out.push(w);
            }
        }
        out.extend(self.0.qk_norms());
        out
    }

    /// `timestep_embedding(t, 256, 10000)` for one scalar time, in compute dtype.
    pub fn timestep_embedding(&self, t: f32) -> Result<Tensor> {
        self.0.timestep_embedding(t)
    }

    /// Velocity prediction for the image tokens of every sample, `[Σ Ni, image_in_channels]`.
    pub fn forward(&self, samples: &[SampleTokens<'_>]) -> Result<Tensor> {
        __model_proof_output!(self.0.forward(samples))
    }

    /// As [`Self::forward`] with optional Perturbed-Attention Guidance over `flux3_blocks`.
    pub fn forward_pag(
        &self,
        samples: &[SampleTokens<'_>],
        pag_layers: Option<&[u32]>,
    ) -> Result<Tensor> {
        __model_proof_output!(self.0.forward_pag(samples, pag_layers))
    }

    /// As [`Self::forward_pag`] with optional Normalized Attention Guidance (one negative caption
    /// per sample; only the image rows are guided).
    pub fn forward_guided(
        &self,
        samples: &[SampleTokens<'_>],
        pag_layers: Option<&[u32]>,
        nag: Option<Flux3Nag<'_>>,
    ) -> Result<Tensor> {
        __model_proof_output!(self.0.forward_guided(samples, pag_layers, nag))
    }

    /// Training-only autograd path under [`OpMode::Composable`] (`WGT-4`: single shared graph).
    pub fn forward_training(&self, samples: &[SampleTokens<'_>]) -> Result<Tensor> {
        __model_proof_output!(self.0.forward_training(samples))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_dit_config() -> DitConfig {
        gen_core_flux3::resolve_checkpoint(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot"),
        )
        .unwrap()
        .dit
    }

    #[test]
    fn in_memory_flow_map_evidence_is_checked_before_any_other_weight() {
        let device = Device::Cpu;
        let flow = tiny_dit_config();
        assert!(flow.flow_map);
        let mut cfg_map = flow.clone();
        cfg_map.flow_map = false;
        let weight = || Tensor::zeros((2, 2), DType::F32, &device).unwrap();
        for (cfg, present, needle) in [
            (&flow, vec![REF_TIME_KEYS[0]], "half"),
            (&flow, vec![REF_TIME_KEYS[1]], "half"),
            (&cfg_map, vec![REF_TIME_KEYS[0]], "half"),
            (&flow, vec![], "lacks"),
            (&cfg_map, REF_TIME_KEYS.to_vec(), "carries"),
        ] {
            let tensors: HashMap<String, Tensor> =
                present.iter().map(|k| (k.to_string(), weight())).collect();
            let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
            match Flux3Dit::from_var_builder(&vb, cfg, DType::F32, &device) {
                Err(Error::Unsupported(m)) => {
                    assert!(
                        m.contains(needle) && m.contains("ref_time_in"),
                        "{present:?}: {m}"
                    )
                }
                Err(other) => panic!("{present:?}: expected a typed refusal, got {other:?}"),
                Ok(_) => panic!("{present:?}: must be refused"),
            }
        }
    }

    #[test]
    fn dense_header_preflight_checks_the_pair_then_the_inventory() {
        use gen_core_flux3::artifacts::NativeDitStorage;
        use gen_core_flux3::quantization::DitFormat;
        let cfg = tiny_dit_config();
        let dense = NativeDitStorage::Publisher(DitFormat::Dense);
        let headers = candle_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot/model.safetensors"),
        )
        .unwrap();
        validate_checkpoint_headers(&cfg, dense, &headers).unwrap();
        let half: Vec<_> = headers
            .iter()
            .filter(|h| h.name != REF_TIME_KEYS[1])
            .cloned()
            .collect();
        match validate_checkpoint_headers(&cfg, dense, &half) {
            Err(Error::Unsupported(m)) => assert!(m.contains("half"), "{m}"),
            other => panic!("expected a typed pair refusal, got {other:?}"),
        }
        let missing: Vec<_> = headers
            .iter()
            .filter(|h| h.name != "txt_in.weight")
            .cloned()
            .collect();
        match validate_checkpoint_headers(&cfg, dense, &missing) {
            Err(Error::Unsupported(m)) => assert!(m.contains("txt_in.weight"), "{m}"),
            other => panic!("expected a typed inventory refusal, got {other:?}"),
        }
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_dit_chunked_attn_and_tiled_ae_parity() {
        let dev = Device::Cpu;
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot");
        let cfg = gen_core_flux3::resolve_checkpoint(&root).unwrap();
        let dit_path = root.join(gen_core_flux3::DIT_WEIGHTS_FILE);
        let dense = gen_core_flux3::artifacts::NativeDitStorage::Publisher(
            gen_core_flux3::quantization::DitFormat::Dense,
        );
        let resident = Flux3Dit::load(&dit_path, &cfg.dit, DType::F32, &dev).unwrap();
        let streamed =
            Flux3Dit::load_with_storage_streamed(&dit_path, &cfg.dit, DType::F32, &dev, dense, 1)
                .unwrap();

        let text = Tensor::randn(0f32, 0.5f32, (4, cfg.dit.text_in_channels), &dev).unwrap();
        let text_ids: Vec<[f32; 4]> = (0..4).map(|i| [0.0, 0.0, 0.0, i as f32]).collect();
        let image = Tensor::randn(0f32, 0.5f32, (4, cfg.dit.image_in_channels), &dev).unwrap();
        let image_ids: Vec<[f32; 4]> = (0..2)
            .flat_map(|r| (0..2).map(move |c| [0.0, r as f32 * 0.5, c as f32 * 0.5, 0.0]))
            .collect();
        let sample = SampleTokens {
            text: &text,
            text_ids: &text_ids,
            image: &image,
            image_ids: &image_ids,
            image_cond: None,
            timestep: 0.5,
            target_timestep: cfg.dit.flow_map.then_some(0.25),
        };
        let want = resident.forward(std::slice::from_ref(&sample)).unwrap();
        let got = crate::nn::with_attention_budget(Some(16), || {
            streamed.forward(std::slice::from_ref(&sample))
        })
        .unwrap();
        let dit_diff = (&want - &got)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            dit_diff < 1e-5,
            "flux3 DiT resident vs streamed+chunked max_diff={dit_diff}"
        );

        let ae_path = root.join(&cfg.vae.path);
        let ae = crate::autoencoder::Flux3AutoEncoder::load(&ae_path, &dev).unwrap();
        let tokens = Tensor::randn(0f32, 0.25f32, (16, ae.latent_channels()), &dev).unwrap();
        let img_full = ae.decode(&tokens, 4, 4).unwrap();
        let tiling = candle_gen::gen_core::tiling::TilingConfig::spatial_only(32, 0);
        let img_tiled = ae
            .decode_with_tiling(&tokens, 4, 4, Some(&tiling), None)
            .unwrap();
        let ae_diff = (&img_full - &img_tiled)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            ae_diff < 1e-4,
            "flux3 AE full vs tiled decode max_diff={ae_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::tests::resident_vs_optimized_streamed_dit_chunked_attn_and_tiled_ae_parity");
    }
}
