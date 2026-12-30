//! Launch the two physical codecs on the weight device and its owning stream.
use crate::primitives::{launch_elems, launch_grid_x, launch_u32};
use candle_core::{
    cuda_backend::{
        cudarc::driver::{CudaFunction, CudaView, DeviceRepr, LaunchConfig, PushKernelArg},
        CudaDType, WrapErr,
    },
    op::BackpropOp,
    CudaStorage, Device, Error, Layout, Result, Storage, Tensor,
};
use core_llm::nemochonk::{
    ACTIVE_EXPERTS, BLOCK_SIZE, EXPERTS, EXPERT_HIDDEN, EXPERT_LATENT, INDEX_HEAD_DIM,
};
use half::bf16;

fn kernel(device: &Device, name: &str) -> Result<CudaFunction> {
    super::SOURCE
        .compiled(device.as_cuda_device()?)
        .and_then(|module| module.function(name))
        .map_err(|e| Error::Msg(format!("NemoChonk CUDA {name}: {e}")))
}

fn view<'a, T: DeviceRepr + CudaDType>(
    storage: &'a Storage,
    layout: &Layout,
) -> Result<CudaView<'a, T>> {
    let Storage::Cuda(storage) = storage else {
        candle_core::bail!("NemoChonk packed operation needs CUDA storage")
    };
    let Some((start, end)) = layout.contiguous_offsets() else {
        candle_core::bail!("NemoChonk packed operation needs contiguous rows")
    };
    Ok(storage.as_cuda_slice::<T>()?.slice(start..end))
}

// Four complete warps per block. All three kernels calculate linear thread
// offsets in unsigned 32-bit arithmetic before their final bounds check.
fn launch(jobs: usize, warp_per_job: bool) -> Result<LaunchConfig> {
    if jobs == 0 {
        candle_core::bail!("NemoChonk CUDA requires a non-empty tensor")
    }
    let workers = launch_elems(jobs, if warp_per_job { 32 } else { 1 }, "NemoChonk workers")?;
    launch_u32(workers - 1, "NemoChonk last thread")?;
    Ok(LaunchConfig {
        grid_dim: (
            launch_grid_x(workers.div_ceil(128), "NemoChonk blocks")?,
            1,
            1,
        ),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    })
}

pub(super) fn rounded(x: &Tensor, group: usize, scales: Option<&Tensor>) -> Result<Tensor> {
    if !matches!(group, BLOCK_SIZE | INDEX_HEAD_DIM)
        || !x.dim(candle_core::D::Minus1)?.is_multiple_of(group)
    {
        candle_core::bail!("NemoChonk invalid FP8 group {group} for {:?}", x.dims())
    }
    let x = x.contiguous()?;
    let device = x.device();
    let dev = device.as_cuda_device()?;
    let count = launch_u32(x.elem_count(), "NemoChonk FP8 elements")?;
    let (src, layout) = x.storage_and_layout();
    let input = view::<bf16>(&src, layout)?;
    let stream = dev.cuda_stream();
    // SAFETY: both launch paths write one output for every input element.
    let mut output = unsafe { dev.alloc::<bf16>(x.elem_count()) }?;
    if let Some(scales) = scales {
        let (rows, cols) = x.dims2()?;
        if group != BLOCK_SIZE
            || scales.dims2()? != (rows, cols / BLOCK_SIZE)
            || !device.same_device(scales.device())
        {
            candle_core::bail!("invalid NemoChonk projection scales")
        }
        let (storage, layout) = scales.storage_and_layout();
        let grid = view::<f32>(&storage, layout)?;
        let function = kernel(device, "nano_static_fp8")?;
        let mut args = stream.launch_builder(&function);
        args.arg(&input).arg(&grid).arg(&mut output).arg(&count);
        let cfg = launch(x.elem_count(), false)?;
        // SAFETY: typed BF16 input/output have count elements, grid has count/32
        // FP32 factors. The kernel guards the final partial block.
        unsafe { args.launch(cfg) }.w()?;
    } else {
        let groups = count / group as u32;
        let size = group as u32;
        let function = kernel(device, "nano_dynamic_fp8")?;
        let mut args = stream.launch_builder(&function);
        args.arg(&input).arg(&mut output).arg(&groups).arg(&size);
        let cfg = launch(groups as usize, true)?;
        // SAFETY: each warp covers an entire group of 32 or 128 BF16 values,
        // and the kernel rejects extra warps before reading input.
        unsafe { args.launch(cfg) }.w()?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
        x.shape().clone(),
        BackpropOp::none(),
        false,
    ))
}

pub(super) fn project_packed(
    x: &Tensor,
    ids: &Tensor,
    packed: &Tensor,
    exponents: &Tensor,
) -> Result<Tensor> {
    let (tokens, slots) = ids.dims2()?;
    let tasks = launch_elems(tokens, slots, "NemoChonk expert assignments")?;
    let (input_rows, cols) = x.dims2()?;
    let first = cols == EXPERT_LATENT;
    let rows = if first { EXPERT_HIDDEN } else { EXPERT_LATENT };
    let device = x.device();
    if slots != ACTIVE_EXPERTS
        || !matches!(cols, EXPERT_LATENT | EXPERT_HIDDEN)
        || input_rows != if first { tokens } else { tasks }
        || packed.dims3()? != (EXPERTS, rows, cols / 2)
        || exponents.dims3()? != (EXPERTS, rows, cols / BLOCK_SIZE)
        || [ids, packed, exponents]
            .iter()
            .any(|t| !device.same_device(t.device()))
    {
        candle_core::bail!("invalid NemoChonk MXFP4 projection")
    }
    let cells = launch_elems(tasks, rows, "NemoChonk expert outputs")?;
    let cfg = launch(cells, true)?;
    let count = launch_u32(cells, "NemoChonk expert outputs")?;
    launch_u32(x.elem_count(), "NemoChonk expert inputs")?;
    launch_u32(packed.elem_count(), "NemoChonk expert bank")?;
    let ids = ids.contiguous()?;
    let (a, la) = x.storage_and_layout();
    let (b, lb) = ids.storage_and_layout();
    let (c, lc) = packed.storage_and_layout();
    let (d, ld) = exponents.storage_and_layout();
    let activations = view::<bf16>(&a, la)?;
    let routes = view::<u32>(&b, lb)?;
    let codes = view::<u8>(&c, lc)?;
    let scales = view::<u8>(&d, ld)?;
    let dev = device.as_cuda_device()?;
    let function = kernel(device, "nano_mxfp4")?;
    let stream = dev.cuda_stream();
    // SAFETY: each of the cells warps fully initializes one output.
    let mut output = unsafe { dev.alloc::<bf16>(cells) }?;
    let n = launch_u32(rows, "NemoChonk expert rows")?;
    let k = launch_u32(cols, "NemoChonk expert width")?;
    let slots = launch_u32(slots, "NemoChonk expert top-k")?;
    let experts = launch_u32(EXPERTS, "NemoChonk experts")?;
    let first = u32::from(first);
    let mut args = stream.launch_builder(&function);
    args.arg(&activations)
        .arg(&routes)
        .arg(&codes)
        .arg(&scales)
        .arg(&mut output)
        .arg(&count)
        .arg(&n)
        .arg(&k)
        .arg(&slots)
        .arg(&experts)
        .arg(&first);
    // SAFETY: nano_mxfp4 has this pointer and u32 argument order, reads one
    // checked id per task and indexes the two contiguous banks with the checked
    // row widths. Every grid and input offset above fits the kernel's u32.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
        (tasks, rows),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn publisher_packed_projection_vectors() -> Result<()> {
    use candle_core::DType;

    // Match the physical board admitted by scripts/ci/nemochonk_proof.py.
    assert_eq!(std::env::consts::OS, "windows");
    assert_eq!(
        std::env::var("GITHUB_EVENT_NAME").as_deref(),
        Ok("workflow_dispatch")
    );
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
        Ok("GPU-e4b79931-7be6-f216-460a-f5405cfafffe")
    );
    let device = crate::device::new_cuda_for_test().map_err(Error::wrap)?;
    let mut values = vec![0f32; INDEX_HEAD_DIM];
    values[..6].copy_from_slice(&[448., 1.0625, 1.1875, -1.1875, 1. / 512., 1. / 1024.]);
    values[BLOCK_SIZE] = 896.;
    let x = Tensor::from_vec(values, (1, INDEX_HEAD_DIM), &device)?.to_dtype(DType::BF16)?;
    let read = |y: Tensor| y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
    let dynamic = read(rounded(&x, BLOCK_SIZE, None)?)?;
    assert_eq!(&dynamic[..6], &[448., 1., 1.25, -1.25, 1. / 512., 0.]);
    assert_eq!(dynamic[BLOCK_SIZE], 896.);
    assert!(dynamic[2 * BLOCK_SIZE..].iter().all(|v| *v == 0.));
    let wide = read(rounded(&x, INDEX_HEAD_DIM, None)?)?;
    assert_eq!(wide[4], 0.);
    assert_eq!(wide[BLOCK_SIZE], 896.);
    let scales = Tensor::new(&[[1f32, 1., 0., 0.]], &device)?;
    let fixed = read(rounded(&x, BLOCK_SIZE, Some(&scales))?)?;
    assert_eq!(fixed[BLOCK_SIZE], 448.);

    // Only expert 511 has nonzero codes, only on output row 0. Exercise the
    // last bank slot twice, at different positions and on different tokens.
    let mut ids = vec![0u32; 2 * ACTIVE_EXPERTS];
    ids[1] = 511;
    ids[ACTIVE_EXPERTS] = 511;
    let ids = Tensor::from_vec(ids, (2, ACTIVE_EXPERTS), &device)?;
    let bank = |rows: usize, stride: usize, byte: u8| {
        let data = Tensor::zeros((EXPERTS, rows, stride), DType::U8, &device)?;
        let start = (EXPERTS - 1) * rows * stride;
        data.flatten_all()?
            .slice_set(&Tensor::new(&[byte], &device)?, 0, start)?;
        Ok::<_, Error>(data)
    };
    let up = {
        let mut inputs = vec![bf16::ZERO; 2 * EXPERT_LATENT];
        inputs[0] = bf16::from_f32(2.);
        inputs[1] = bf16::ONE;
        inputs[EXPERT_LATENT] = bf16::ONE;
        let x = Tensor::from_vec(inputs, (2, EXPERT_LATENT), &device)?;
        // 0xb5 gives +3, -1.5, exponent 128 doubles both.
        let w = bank(EXPERT_HIDDEN, EXPERT_LATENT / 2, 0xb5)?;
        let scales = bank(EXPERT_HIDDEN, EXPERT_LATENT / BLOCK_SIZE, 128)?;
        read(project_packed(&x, &ids, &w, &scales)?)?
    };
    let expected = |z: f32| {
        let y = bf16::from_f32(16. * (z / 16.).tanh()).to_f32();
        bf16::from_f32(y * y).to_f32()
    };
    assert_eq!(up[0], 0.);
    assert_eq!(up[EXPERT_HIDDEN], expected(9.));
    assert_eq!(up[ACTIVE_EXPERTS * EXPERT_HIDDEN], expected(6.));
    let x = Tensor::ones((2 * ACTIVE_EXPERTS, EXPERT_HIDDEN), DType::BF16, &device)?;
    // 0xf1 gives +0.5, -6, exponent 126 halves both.
    let w = bank(EXPERT_LATENT, EXPERT_HIDDEN / 2, 0xf1)?;
    let scales = bank(EXPERT_LATENT, EXPERT_HIDDEN / BLOCK_SIZE, 126)?;
    let down = __model_proof_output!(project_packed(&x, &ids, &w, &scales))?;
    let down = read(down)?;
    assert_eq!(down[0], 0.);
    assert_eq!(down[EXPERT_LATENT], -2.75);
    assert_eq!(down[ACTIVE_EXPERTS * EXPERT_LATENT], -2.75);
    assert_eq!(down[EXPERT_LATENT + 1], 0.);

    #[cfg(all(test, feature = "cuda", feature = "model-inference-proof"))]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::nemochonk::weights::cuda::publisher_packed_projection_vectors");
    Ok(())
}
