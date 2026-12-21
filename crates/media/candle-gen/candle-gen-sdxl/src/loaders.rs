//! SDXL UNet, VAE, and ControlNet loaders. Plain SDXL and InstantID share the
//! vendored UNet with its pooled-text and time-ID conditioning head.
//!
//! The IP-Adapter K/V install is NOT done here — the caller (the `candle-gen-instantid` glue) loads the
//! converted `ip-adapter.safetensors` (`image_proj.*` Resampler + `ip_adapter.*` pairs) and calls
//! [`UNet2DConditionModel::install_ip_adapter`] on the returned UNet, mirroring `InstantId::load`.

use std::path::{Path, PathBuf};

use crate::SdxlVaeDecoder;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

use candle_gen::gen_core::{AdapterSpec, WeightsSource};
use candle_gen::{CandleError, Result};

use crate::pipeline::{resolve_vae_file, snapshot_file, VAE_SCALE};
use crate::unet::{
    sdxl_unet_config, ControlNet, ControlNetConfig, UNet2DConditionModel, VaeMomentsEncoder,
};

const ADDITION_TIME_EMBED_DIM: usize = 256;
const PROJECTION_INPUT_DIM: usize = 2816;

/// Build the shared SDXL UNet body and its pooled-text + six time-ID conditioning head.
pub(crate) fn new_sdxl_unet(vb: VarBuilder<'_>) -> Result<UNet2DConditionModel> {
    // diffusers unet/config.json: projection input = pooled 1280 + 6 time IDs × 256.
    new_conditioned_unet(vb, ADDITION_TIME_EMBED_DIM, PROJECTION_INPUT_DIM)
}

fn new_conditioned_unet(
    vb: VarBuilder<'_>,
    addition_time_embed_dim: usize,
    projection_input_dim: usize,
) -> Result<UNet2DConditionModel> {
    Ok(
        UNet2DConditionModel::new(vb.clone(), 4, 4, false, sdxl_unet_config())?
            .with_add_embedding(vb, addition_time_embed_dim, projection_input_dim)?,
    )
}

pub(crate) fn load_clip(
    config: &crate::clip::Config,
    file: PathBuf,
    device: &Device,
    dtype: DType,
) -> Result<crate::clip::ClipTextTransformer> {
    let plan = crate::weight_plan::clip_l_load_plan();
    let source = WeightsSource::File(file.clone());
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (clip, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        "text_encoder",
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::mmap_var_builder(&[file], dtype, device),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(crate::clip::ClipTextTransformer::new(vb, config)?),
        |_compiled, clip| Ok(clip),
        |clip, receipt| Ok((clip, receipt)),
    )?;
    Ok(clip)
}

/// Load the **vendored** SDXL UNet with the `add_embedding` head loaded (so
/// [`UNet2DConditionModel::forward_instantid`] runs). Math attention (`use_flash_attn = false`) — the
/// vendored flash path is a stub; perf tuning is later. The caller installs the IP-Adapter K/V pairs.
///
/// sc-10813: packed-detect the tier the SAME way the base txt2img load does. When `root` is a packed
/// MLX q4/q8 tier (`crate::pipeline::detect_packed_unet` — a `quantization` block in
/// `unet/config.json` at group 64), feed the packed `unet/diffusion_pytorch_model.safetensors`; the
/// vendored UNet body + `add_embedding` head packed-detect per-Linear off the `.scales` siblings (their
/// `linear_detect_gs` seams take the packed path automatically), so the edit / inpaint / IP-Adapter
/// lanes fit a low-VRAM budget instead of forcing the dense bf16 tier. A dense diffusers snapshot has no
/// such block, so it loads the `.fp16` weights through the identical dense path (byte-unchanged).
pub fn load_instantid_unet(
    root: &Path,
    device: &Device,
    dtype: DType,
) -> Result<UNet2DConditionModel> {
    let unet_file = instantid_unet_file(root)?;
    let plan = crate::weight_plan::unet_load_plan();
    let source = WeightsSource::File(unet_file.clone());
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (unet, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        "unet",
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::mmap_var_builder(&[unet_file], dtype, device),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vs| new_sdxl_unet(vs),
        |_compiled, unet| Ok(unet),
        |unet, receipt| Ok((unet, receipt)),
    )?;
    Ok(unet)
}

/// As [`load_instantid_unet`], but defers every `SpatialTransformer` block to `CandleBlockStack`
/// streaming at `window_size`.
pub fn load_instantid_unet_streamed(
    root: &Path,
    device: &Device,
    dtype: DType,
    window_size: usize,
) -> Result<UNet2DConditionModel> {
    let (unet_file, group_size) = match crate::pipeline::detect_packed_unet(root)? {
        Some((packed_file, gs)) => (packed_file, gs),
        None => (
            snapshot_file(root, "unet/diffusion_pytorch_model.fp16.safetensors")?,
            candle_gen::quant::MLX_GROUP_SIZE,
        ),
    };
    let source = std::sync::Arc::new(crate::unet::attention::SpatialTransformerStreamSource {
        files: vec![unet_file.clone()],
        dtype,
        device: device.clone(),
        group_size,
        window_size: window_size.max(1),
    });
    let plan = crate::weight_plan::unet_load_plan();
    let weights_source = WeightsSource::File(unet_file.clone());
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (unet, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        "unet",
        &weights_source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::mmap_var_builder(&[unet_file], dtype, device),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vs| {
            crate::unet::attention::with_spatial_transformer_stream_source(Some(source), || {
                new_sdxl_unet(vs)
            })
        },
        |_compiled, unet| Ok(unet),
        |unet, receipt| Ok((unet, receipt)),
    )?;
    Ok(unet)
}

/// The `unet/` weight file the vendored InstantID/edit/IP-Adapter UNet loads from (sc-10813): the packed
/// `diffusion_pytorch_model.safetensors` on a packed MLX q4/q8 tier (via
/// [`crate::pipeline::detect_packed_unet`], group 64 validated there), else the dense `.fp16` file. Split
/// out so the packed-vs-dense fork is unit-testable without weights or a GPU.
fn instantid_unet_file(root: &Path) -> Result<PathBuf> {
    Ok(match crate::pipeline::detect_packed_unet(root)? {
        Some((packed_file, _group_size)) => packed_file,
        None => snapshot_file(root, "unet/diffusion_pytorch_model.fp16.safetensors")?,
    })
}

/// As [`load_instantid_unet`], but apply user LoRA/LoKr `adapters` to the UNet at load (sc-6038).
/// InstantID runs on a stock SDXL (RealVisXL) UNet, so SDXL-family LoRAs apply on top of the IdentityNet
/// and face IP-Adapter. Mirrors the SDXL generator's adapter path (`crate::pipeline`'s
/// `load_dense_vendored_unet_with_adapters` / `load_packed_unet_with_adapters`).
///
/// sc-11176 (F-084): fork on the packed tier the SAME way the non-adapter [`load_instantid_unet`]
/// (sc-10813) and the txt2img adapter lane do — the pre-fix loader hard-coded the dense `.fp16` file, so
/// an InstantID/edit/IP-Adapter LoRA job against a packed MLX q4/q8 tier hard-failed with a misleading
/// "snapshot is missing …fp16.safetensors" even though the packed tier was present.
///
/// - **Packed tier** (`crate::pipeline::detect_packed_unet` ⇒ `Some`, sc-11103): the distill LoRA rides
///   the packed Linears **additively** (`y = base(x) + Σ scale·((x·A)·B)`,
///   `crate::adapters::install_additive`) — the u32 codes are never dequantized, so the q4/q8 footprint
///   survives — and any conv LoRA **folds** into the dense convs
///   (`crate::adapters::fold_conv_adapters`) before the UNet body + `add_embedding` head are built. The
///   additive residual equals the dense fold to f32 tolerance.
/// - **Dense snapshot** (`None`, sc-11682): keep the `.fp16` base a **pristine mmap** (evictable —
///   epic 10765) and apply the adapter **additively** on both the Linear
///   (`crate::adapters::install_additive`) and conv (`crate::adapters::install_additive_conv`)
///   surfaces, instead of folding into a host `from_tensors` map. Additive equals the old fold to f32
///   tolerance (~1-ULP golden shift).
///
/// An empty `adapters` slice applies nothing; a non-empty slice that matches no target errors (it never
/// renders an unadapted image silently). The caller installs the IP-Adapter K/V pairs on the returned
/// UNet. `VarBuilder::from_tensors` is Arc-backed, so the body/head clone is cheap.
pub fn load_instantid_unet_with_adapters(
    root: &Path,
    device: &Device,
    dtype: DType,
    adapters: &[AdapterSpec],
) -> Result<UNet2DConditionModel> {
    load_vendored_unet_with_adapters(
        root,
        device,
        dtype,
        adapters,
        ADDITION_TIME_EMBED_DIM,
        PROJECTION_INPUT_DIM,
    )
}

/// Load the vendored SDXL-family UNet with an arbitrary add-embedding shape and apply the selected
/// adapter stack. Kolors shares the SDXL UNet body but uses a 5632-wide add embedding, so its plain,
/// IP-Adapter, and strict-control providers use this seam rather than duplicating the packed/dense
/// adapter rules (including the zero-match and declared-kind guards).
pub fn load_vendored_unet_with_adapters(
    root: &Path,
    device: &Device,
    dtype: DType,
    adapters: &[AdapterSpec],
    addition_time_embed_dim: usize,
    projection_input_dim: usize,
) -> Result<UNet2DConditionModel> {
    load_vendored_unet_with_adapters_with_builder(
        root,
        device,
        dtype,
        adapters,
        |vs| new_conditioned_unet(vs, addition_time_embed_dim, projection_input_dim),
        |unet, specs, table, dev| crate::adapters::install_additive(unet, specs, table, dev),
        crate::adapters::install_additive_conv,
    )
}

fn load_vendored_unet_with_adapters_with_builder<T>(
    root: &Path,
    device: &Device,
    dtype: DType,
    adapters: &[AdapterSpec],
    build_unet: impl FnOnce(VarBuilder<'_>) -> Result<T>,
    install_linear: impl FnOnce(
        &mut T,
        &[AdapterSpec],
        &std::collections::BTreeMap<String, String>,
        &Device,
    ) -> Result<crate::adapters::AdditiveReport>,
    install_conv: impl FnOnce(
        &mut T,
        &[AdapterSpec],
        &std::collections::BTreeMap<String, String>,
        &Device,
    ) -> Result<crate::adapters::AdditiveReport>,
) -> Result<T> {
    let requires_strict_order = if !adapters.is_empty() {
        let surface = crate::route_sdxl().structure.adapters;
        let plan = candle_gen::train::merge::enforce_adapter_install_policy(
            &surface, "sdxl", adapters, false,
        )?;
        plan.ordered_fold.requires_strict_order
    } else {
        false
    };
    match crate::pipeline::detect_packed_unet(root)? {
        Some((packed_file, group_size)) => {
            if requires_strict_order {
                return Err(CandleError::Msg(
                    "sdxl: packed/quantized UNet cannot execute ordered dense adapter fold \
                     (DoRA/BoRA); use a dense checkpoint or additive LoRA/LoKr"
                        .into(),
                ));
            }
            // The vendored UNet threads only the default MLX group 64 through its blocks; a non-64 tier
            // would pack/read at mismatched grids. Refuse it loudly rather than mis-apply.
            crate::adapters::assert_group_size_supported(group_size)?;
            let mut raw = candle_core::safetensors::load(&packed_file, &Device::Cpu)?;
            let table = crate::adapters::build_sdxl_kohya_table(&raw);
            // Conv LoRA folds into the dense convs; the packed Linears stay packed for the additive push.
            let conv = crate::adapters::fold_conv_adapters(&mut raw, adapters, &table)?;
            let vs = VarBuilder::from_tensors(raw, dtype, device);
            let mut unet = build_unet(vs)?;
            let add = install_linear(&mut unet, adapters, &table, device)?;
            crate::adapters::guard_each_adapter_matched(
                adapters,
                &[&conv.applied_by_spec, &add.applied_by_spec],
            )?;
            Ok(unet)
        }
        None => {
            let dense = root.join("unet/diffusion_pytorch_model.safetensors");
            let unet_file = if dense.is_file() {
                dense
            } else {
                snapshot_file(root, "unet/diffusion_pytorch_model.fp16.safetensors")?
            };
            if requires_strict_order {
                // Non-commutative DoRA/BoRA stacks fold into the dense base weights in exact
                // declared order through the shared ordered merger (preserving magnitude-only DoRA
                // updates and per-slot match enforcement).
                let mut raw = candle_core::safetensors::load(&unet_file, &Device::Cpu)?;
                crate::adapters::merge_adapters(&mut raw, adapters)?;
                let vs = VarBuilder::from_tensors(raw, dtype, device);
                return build_unet(vs);
            }
            // sc-11682: keep the bf16 base a pristine mmap (evictable — epic 10765) and apply the
            // adapter additively (Linear + conv residuals) instead of folding into a host `from_tensors`
            // map. The `add_embedding` head shares the same mmap VarBuilder.
            let table = crate::adapters::build_sdxl_kohya_table_from_file(&unet_file)?;
            let vs = candle_gen::mmap_var_builder(&[unet_file], dtype, device)?;
            let mut unet = build_unet(vs)?;
            let lin = install_linear(&mut unet, adapters, &table, device)?;
            let conv = install_conv(&mut unet, adapters, &table, device)?;
            crate::adapters::guard_each_adapter_matched(
                adapters,
                &[&lin.applied_by_spec, &conv.applied_by_spec],
            )?;
            Ok(unet)
        }
    }
}

/// Load the f16-stable SDXL VAE (`madebyollin/sdxl-vae-fp16-fix`) from the caller-staged `vae_fp16_fix`
/// component (epic 13657, sc-13663 — passed in, never self-fetched) at `dtype`. Resolution-agnostic —
/// only the autoencoder sub-config is read.
///
/// Builds [`SdxlVaeDecoder`] rather than the stock `AutoEncoderKL` (sc-19753): the layer-wise
/// bounded decode has to reach inside the decoder, which the upstream type does not allow. Only the
/// decode half is loaded — `AutoEncoderKL::encode` was never called from this crate — so this also
/// drops the encoder tower and `quant_conv` from residency.
/// `tests/vae_decoder_parity.rs` pins that its decode matches `StableDiffusionConfig::sdxl`'s own
/// `build_vae`, config included.
pub fn load_sdxl_vae(
    vae_fp16_fix: &WeightsSource,
    device: &Device,
    dtype: DType,
) -> Result<SdxlVaeDecoder> {
    SdxlVaeDecoder::from_file_with_scale(
        &resolve_vae_file(vae_fp16_fix),
        device,
        dtype,
        &crate::pipeline::sdxl_vae_config(),
        VAE_SCALE,
    )
}

/// Load the **deterministic VAE moments-encoder** for the SDXL edit path (sc-6037) — the encode
/// counterpart of [`load_sdxl_vae`], built from the SAME f16-stable VAE checkpoint
/// (`madebyollin/sdxl-vae-fp16-fix`). candle's stock `AutoEncoderKL` exposed only `decode` plus a
/// device-RNG `sample` (non-portable; the very thing sc-3673 banned), so `VaeMomentsEncoder`
/// (vendored for the trainer, sc-5165) is reused to take the clean latent **mean** × `VAE_SCALE`
/// (0.13025) — the launch-portable img2img/inpaint init latent (no sampling, no device RNG).
pub fn load_sdxl_vae_encoder(
    vae_fp16_fix: &WeightsSource,
    device: &Device,
    dtype: DType,
) -> Result<VaeMomentsEncoder> {
    let vae_file = resolve_vae_file(vae_fp16_fix);
    let plan = crate::weight_plan::vae_load_plan();
    let source = WeightsSource::File(vae_file.clone());
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (enc, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        "vae",
        &source,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::mmap_var_builder(&[vae_file], dtype, device),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vs| VaeMomentsEncoder::new(vs, VAE_SCALE),
        |_compiled, enc| Ok(enc),
        |enc, receipt| Ok((enc, receipt)),
    )?;
    Ok(enc)
}

pub(crate) fn controlnet_weight_file(source: &WeightsSource) -> Result<PathBuf> {
    Ok(match source {
        WeightsSource::File(f) => f.clone(),
        WeightsSource::Dir(d) => {
            let primary = d.join("diffusion_pytorch_model.safetensors");
            if primary.is_file() {
                primary
            } else {
                let fp16 = d.join("diffusion_pytorch_model.fp16.safetensors");
                if fp16.is_file() {
                    fp16
                } else {
                    return Err(CandleError::Msg(format!(
                        "sdxl controlnet: no diffusion_pytorch_model(.fp16).safetensors in {}",
                        d.display()
                    )));
                }
            }
        }
    })
}

/// Load a stock diffusers SDXL `ControlNetModel` (the InstantID IdentityNet, or the OpenPose CN for
/// pose mode) from a `WeightsSource`. A `Dir` resolves `diffusion_pytorch_model.safetensors` (then the
/// `.fp16` variant); a `File` is used directly. No conversion — the diffusers key layout is what
/// [`ControlNet::new`] reads.
pub fn load_sdxl_controlnet(
    source: &WeightsSource,
    device: &Device,
    dtype: DType,
) -> Result<ControlNet> {
    let file = controlnet_weight_file(source)?;
    let plan = crate::weight_plan::controlnet_load_plan();
    let file_src = WeightsSource::File(file.clone());
    let cancel = candle_gen::gen_core::CancelFlag::default();
    let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
    let (cn, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
        &plan,
        "controlnet",
        &file_src,
        None,
        None,
        &cancel,
        &mut hooks,
        |_compiled| candle_gen::mmap_var_builder(&[file], dtype, device),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vb| Ok(vb),
        |_compiled, vs| ControlNet::new(vs, &ControlNetConfig::sdxl()),
        |_compiled, cn| Ok(cn),
        |cn, receipt| Ok((cn, receipt)),
    )?;
    Ok(cn)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// sc-10813: the InstantID/edit/IP-Adapter UNet loader picks the packed
    /// `diffusion_pytorch_model.safetensors` on a packed MLX q4/q8 tier (a `quantization` block in
    /// `unet/config.json`) and the dense `.fp16` file on a plain diffusers snapshot — the same fork the
    /// base txt2img load takes, so the edit / inpaint / IP-Adapter lanes serve a low-VRAM tier instead of
    /// forcing dense bf16. GPU-free: asserts file selection only (no mmap / weights).
    #[test]
    fn instantid_unet_file_forks_packed_vs_dense() {
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().to_path_buf();
        let unet_dir = tmp.join("unet");
        std::fs::create_dir_all(&unet_dir).unwrap();

        // Packed tier: a group-64 `quantization` block + the packed weight file at the non-`.fp16` name.
        std::fs::write(
            unet_dir.join("config.json"),
            br#"{"quantization": {"bits": 4, "group_size": 64}, "cross_attention_dim": 2048}"#,
        )
        .unwrap();
        std::fs::write(
            unet_dir.join("diffusion_pytorch_model.safetensors"),
            b"stub",
        )
        .unwrap();
        assert_eq!(
            instantid_unet_file(&tmp).unwrap(),
            unet_dir.join("diffusion_pytorch_model.safetensors"),
            "a packed tier ⇒ the packed weight file (not the dense .fp16)"
        );

        // Dense snapshot: no quantization block ⇒ the `.fp16` file.
        std::fs::write(
            unet_dir.join("config.json"),
            br#"{"cross_attention_dim": 2048, "sample_size": 128}"#,
        )
        .unwrap();
        std::fs::write(
            unet_dir.join("diffusion_pytorch_model.fp16.safetensors"),
            b"stub",
        )
        .unwrap();
        assert_eq!(
            instantid_unet_file(&tmp).unwrap(),
            unet_dir.join("diffusion_pytorch_model.fp16.safetensors"),
            "a dense snapshot ⇒ the .fp16 weight file (unchanged pre-sc-10813 behavior)"
        );
    }

    /// sc-11176 (F-084): the InstantID/edit/IP-Adapter **adapter** loader forks on the packed tier the
    /// same way the non-adapter load does — a packed q4/q8 tier routes through the packed weight file
    /// (loaded on CPU for the sc-11103 conv-fold + additive install), NOT the dense `.fp16` snapshot.
    /// Pre-fix it hard-coded `.fp16`, so a packed-tier LoRA job hard-failed with a misleading
    /// "snapshot is missing …fp16.safetensors" even though the packed tier was present. GPU-free: drives
    /// the branch on stub weights and asserts the packed arm never surfaces the dense `.fp16` diagnosis
    /// (and the dense arm still does), proving the fork is taken.
    #[test]
    fn instantid_adapter_load_forks_packed_vs_dense() {
        let tmp_guard = tempfile::tempdir().unwrap();
        let tmp = tmp_guard.path().to_path_buf();
        let unet_dir = tmp.join("unet");
        std::fs::create_dir_all(&unet_dir).unwrap();
        let dev = Device::Cpu;

        // Packed tier: a group-64 `quantization` block + the packed weight file at the non-`.fp16`
        // name. The adapter load must take the packed fork — it fails parsing the stub safetensors, NOT
        // with a missing-`.fp16` diagnosis (the pre-fix bug). Empty adapters is fine: the fork is chosen
        // before any delta math, and the packed arm loads the packed file (which the stub bytes fail).
        std::fs::write(
            unet_dir.join("config.json"),
            br#"{"quantization": {"bits": 4, "group_size": 64}, "cross_attention_dim": 2048}"#,
        )
        .unwrap();
        std::fs::write(
            unet_dir.join("diffusion_pytorch_model.safetensors"),
            b"not-a-real-safetensor",
        )
        .unwrap();
        let err = load_instantid_unet_with_adapters(&tmp, &dev, DType::F32, &[])
            .unwrap_err()
            .to_string();
        assert!(
            !err.contains("fp16"),
            "a packed tier must take the packed fork, not resolve the dense .fp16 file (got: {err})"
        );

        // Dense snapshot: no `quantization` block AND no weight file present ⇒ the dense fork resolves
        // the `.fp16` name and surfaces the missing-snapshot diagnosis naming it — proving the other arm.
        std::fs::write(
            unet_dir.join("config.json"),
            br#"{"cross_attention_dim": 2048, "sample_size": 128}"#,
        )
        .unwrap();
        std::fs::remove_file(unet_dir.join("diffusion_pytorch_model.safetensors")).ok();
        let err = load_instantid_unet_with_adapters(&tmp, &dev, DType::F32, &[])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("fp16"),
            "a dense snapshot with no weights ⇒ the missing-.fp16 diagnosis (got: {err})"
        );
    }

    #[test]
    fn vendored_unet_loader_executes_magnitude_only_dora_and_rejects_packed_dora() {
        use candle_core::Tensor;
        use candle_gen::gen_core::AdapterKind;
        use std::collections::HashMap;

        let tmp = tempfile::tempdir().unwrap();
        let unet_dir = tmp.path().join("unet");
        std::fs::create_dir_all(&unet_dir).unwrap();
        let dev = Device::Cpu;
        let q_key = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight";

        // Dense UNet snapshot with a single projection tensor (all ones).
        std::fs::write(
            unet_dir.join("config.json"),
            br#"{"cross_attention_dim": 2048, "sample_size": 128}"#,
        )
        .unwrap();
        let mut unet_tensors = HashMap::new();
        unet_tensors.insert(
            q_key.to_string(),
            Tensor::ones((2, 2), DType::F32, &dev).unwrap(),
        );
        candle_core::safetensors::save(
            &unet_tensors,
            unet_dir.join("diffusion_pytorch_model.safetensors"),
        )
        .unwrap();

        // Magnitude-only DoRA (`down=0`, `up=0`, `mag=[2.0, 2.0]`): an additive LoRA path would
        // silently ignore the magnitude vector and leave the weight at 1.0.
        let dora_path = tmp.path().join("mag_only_dora.safetensors");
        let mut dora_tensors = HashMap::new();
        dora_tensors.insert(
            "base_model.model.unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_down.weight"
                .to_string(),
            Tensor::zeros((1, 2), DType::F32, &dev).unwrap(),
        );
        dora_tensors.insert(
            "base_model.model.unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_up.weight"
                .to_string(),
            Tensor::zeros((2, 1), DType::F32, &dev).unwrap(),
        );
        dora_tensors.insert(
            "base_model.model.unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_magnitude_vector"
                .to_string(),
            Tensor::from_slice(&[2.0f32, 2.0], 2, &dev).unwrap(),
        );
        candle_core::safetensors::save(&dora_tensors, &dora_path).unwrap();
        let specs = [AdapterSpec::new(dora_path, 1.0, AdapterKind::Lora)];

        // Dense vendored loader must execute the ordered fold plan and never fall back to additive.
        let loaded = load_vendored_unet_with_adapters_with_builder(
            tmp.path(),
            &dev,
            DType::F32,
            &specs,
            |vs| Ok(vs.get((2, 2), q_key)?),
            |_, _, _, _| panic!("ordered DoRA must fold on dense UNet, not call install_additive"),
            |_, _, _, _| {
                panic!("ordered DoRA must fold on dense UNet, not call install_additive_conv")
            },
        )
        .expect("dense vendored UNet loader must execute magnitude-only DoRA");
        let vals = loaded.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let expected = 2.0f32 / (2.0f32.sqrt() + 1e-6_f32);
        for v in vals {
            assert!(
                (v - expected).abs() < 1e-5,
                "magnitude-only DoRA weight must equal {expected}, got {v}"
            );
        }

        // Packed UNet snapshot must explicitly reject ordered DoRA folds rather than silently
        // dropping the magnitude vector via `install_additive`.
        std::fs::write(
            unet_dir.join("config.json"),
            br#"{"quantization": {"bits": 4, "group_size": 64}, "cross_attention_dim": 2048}"#,
        )
        .unwrap();
        let packed_err = load_instantid_unet_with_adapters(tmp.path(), &dev, DType::F32, &specs)
            .unwrap_err()
            .to_string();
        assert!(
            packed_err.contains("packed/quantized UNet cannot execute ordered dense adapter fold"),
            "packed UNet must explicitly refuse DoRA/BoRA ordered folds, got: {packed_err}"
        );
    }
}
