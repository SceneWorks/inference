//! Module to load `safetensor` files into CPU/GPU memory.
//!
//! There are multiple ways to load tensors from safetensor files:
//! - `load` function for loading directly into memory and returning a HashMap of tensors
//! - `MmapedSafetensors` for memory mapping files and avoiding full allocation
//! - `SliceSafetensors` for working with in-memory buffers
//! - `BufferedSafetensors` for owning a buffer of data
//!
//! Tensors can also be serialized to safetensor format using the `save` function or
//! `Tensor::save_safetensors` method.
//!
use crate::op::BackpropOp;
use crate::storage::Storage;
use crate::tensor::from_storage;
use crate::{DType, Device, Error, Result, Tensor, WithDType};
use safetensors::tensor as st;
use safetensors::tensor::SafeTensors;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

impl From<DType> for st::Dtype {
    fn from(value: DType) -> Self {
        match value {
            DType::U8 => st::Dtype::U8,
            DType::U32 => st::Dtype::U32,
            DType::I16 => st::Dtype::I16,
            DType::I32 => st::Dtype::I32,
            DType::I64 => st::Dtype::I64,
            DType::BF16 => st::Dtype::BF16,
            DType::F16 => st::Dtype::F16,
            DType::F32 => st::Dtype::F32,
            DType::F64 => st::Dtype::F64,
            DType::F8E4M3 => st::Dtype::F8_E4M3,
            DType::F6E2M3 => st::Dtype::F6_E2M3,
            DType::F6E3M2 => st::Dtype::F6_E3M2,
            DType::F4 => st::Dtype::F4,
            DType::F8E8M0 => st::Dtype::F8_E8M0,
        }
    }
}

impl TryFrom<st::Dtype> for DType {
    type Error = Error;
    fn try_from(value: st::Dtype) -> Result<Self> {
        match value {
            st::Dtype::U8 => Ok(DType::U8),
            st::Dtype::U32 => Ok(DType::U32),
            st::Dtype::I16 => Ok(DType::I16),
            st::Dtype::I32 => Ok(DType::I32),
            st::Dtype::I64 => Ok(DType::I64),
            st::Dtype::BF16 => Ok(DType::BF16),
            st::Dtype::F16 => Ok(DType::F16),
            st::Dtype::F32 => Ok(DType::F32),
            st::Dtype::F64 => Ok(DType::F64),
            st::Dtype::F8_E4M3 => Ok(DType::F8E4M3),
            st::Dtype::F6_E2M3 => Ok(DType::F6E2M3),
            st::Dtype::F6_E3M2 => Ok(DType::F6E3M2),
            st::Dtype::F4 => Ok(DType::F4),
            st::Dtype::F8_E8M0 => Ok(DType::F8E8M0),
            dtype => Err(Error::UnsupportedSafeTensorDtype(dtype)),
        }
    }
}

impl st::View for Tensor {
    fn dtype(&self) -> st::Dtype {
        self.dtype().into()
    }
    fn shape(&self) -> &[usize] {
        self.shape().dims()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        // This copies data from GPU to CPU.
        // TODO: Avoid the unwrap here.
        Cow::Owned(convert_back(self).unwrap())
    }

    fn data_len(&self) -> usize {
        let n: usize = self.shape().elem_count();
        let bytes_per_element = self.dtype().size_in_bytes();
        n * bytes_per_element
    }
}

impl st::View for &Tensor {
    fn dtype(&self) -> st::Dtype {
        (*self).dtype().into()
    }
    fn shape(&self) -> &[usize] {
        self.dims()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        // This copies data from GPU to CPU.
        // TODO: Avoid the unwrap here.
        Cow::Owned(convert_back(self).unwrap())
    }

    fn data_len(&self) -> usize {
        let n: usize = self.dims().iter().product();
        let bytes_per_element = (*self).dtype().size_in_bytes();
        n * bytes_per_element
    }
}

impl Tensor {
    pub fn save_safetensors<P: AsRef<Path>>(&self, name: &str, filename: P) -> Result<()> {
        let data = [(name, self.clone())];
        Ok(st::serialize_to_file(data, None, filename.as_ref())?)
    }
}

fn convert_slice<T: WithDType>(data: &[u8], shape: &[usize], device: &Device) -> Result<Tensor> {
    let size_in_bytes = T::DTYPE.size_in_bytes();
    let elem_count = data.len() / size_in_bytes;
    if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        let data: &[T] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
        Tensor::from_slice(data, shape, device)
    } else {
        // XXX: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        let mut c: Vec<T> = Vec::with_capacity(elem_count);
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_mut_ptr() as *mut u8, data.len());
            c.set_len(elem_count)
        }
        Tensor::from_slice(&c, shape, device)
    }
}

fn convert_slice_with_cast<T: Sized + Copy, U: WithDType, F: Fn(T) -> Result<U>>(
    data: &[u8],
    shape: &[usize],
    device: &Device,
    conv: F,
) -> Result<Tensor> {
    let size_in_bytes = std::mem::size_of::<T>();
    let elem_count = data.len() / size_in_bytes;
    if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        let data: &[T] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
        let data = data.iter().map(|t| conv(*t)).collect::<Result<Vec<_>>>()?;
        Tensor::from_vec(data, shape, device)
    } else {
        // XXX: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        let mut c: Vec<T> = Vec::with_capacity(elem_count);
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_mut_ptr() as *mut u8, data.len());
            c.set_len(elem_count)
        }
        let c = c.into_iter().map(conv).collect::<Result<Vec<_>>>()?;
        Tensor::from_vec(c, shape, device)
    }
}

fn convert_with_cast_<T: Sized + Copy, U: WithDType, F: Fn(T) -> Result<U>>(
    view: &st::TensorView<'_>,
    device: &Device,
    conv: F,
) -> Result<Tensor> {
    convert_slice_with_cast::<T, U, F>(view.data(), view.shape(), device, conv)
}

fn convert_<T: WithDType>(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    convert_slice::<T>(view.data(), view.shape(), device)
}

fn convert_back_<T: WithDType>(mut vs: Vec<T>) -> Vec<u8> {
    let size_in_bytes = T::DTYPE.size_in_bytes();
    let length = vs.len() * size_in_bytes;
    let capacity = vs.capacity() * size_in_bytes;
    let ptr = vs.as_mut_ptr() as *mut u8;
    // Don't run the destructor for Vec<T>
    std::mem::forget(vs);
    // SAFETY:
    //
    // Every T is larger than u8, so there is no issue regarding alignment.
    // This re-interpret the Vec<T> as a Vec<u8>.
    unsafe { Vec::from_raw_parts(ptr, length, capacity) }
}

pub trait Load {
    fn load(&self, device: &Device) -> Result<Tensor>;
}

impl Load for st::TensorView<'_> {
    fn load(&self, device: &Device) -> Result<Tensor> {
        convert(self, device).map(|tensor| with_mapped_source(tensor, self.data()))
    }
}

fn with_mapped_source(tensor: Tensor, data: &[u8]) -> Tensor {
    match crate::safetensors_progress::source_range(data) {
        Some(source) => tensor.with_checkpoint_source_cache(
            &source.path,
            &format!("mapped-range:{}:{}", source.offset, data.len()),
            source.cache,
        ),
        None => tensor,
    }
}

impl Tensor {
    pub fn from_raw_buffer(
        data: &[u8],
        dtype: DType,
        shape: &[usize],
        device: &Device,
    ) -> Result<Self> {
        let consumption = crate::safetensors_progress::consuming(data);
        let result = match dtype {
            DType::U8 => convert_slice::<u8>(data, shape, device),
            DType::U32 => convert_slice::<u32>(data, shape, device),
            DType::I16 => convert_slice::<i16>(data, shape, device),
            DType::I32 => convert_slice::<i32>(data, shape, device),
            DType::I64 => convert_slice::<i64>(data, shape, device),
            DType::BF16 => convert_slice::<half::bf16>(data, shape, device),
            DType::F16 => convert_slice::<half::f16>(data, shape, device),
            DType::F32 => convert_slice::<f32>(data, shape, device),
            DType::F64 => convert_slice::<f64>(data, shape, device),
            DType::F8E4M3 => convert_slice::<float8::F8E4M3>(data, shape, device),
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                // For dummy types, create storage with raw bytes
                let storage = match device {
                    Device::Cpu => {
                        let cpu_storage = match dtype {
                            DType::F6E2M3 => crate::cpu_backend::CpuStorage::F6E2M3(data.to_vec()),
                            DType::F6E3M2 => crate::cpu_backend::CpuStorage::F6E3M2(data.to_vec()),
                            DType::F4 => crate::cpu_backend::CpuStorage::F4(data.to_vec()),
                            DType::F8E8M0 => crate::cpu_backend::CpuStorage::F8E8M0(data.to_vec()),
                            _ => unreachable!(),
                        };
                        Storage::Cpu(cpu_storage)
                    }
                    #[cfg(feature = "cuda")]
                    Device::Cuda(device) => {
                        let mut slice = unsafe { device.alloc::<u8>(data.len())? };
                        device.memcpy_htod(data, &mut slice)?;

                        let slice = match dtype {
                            DType::F6E2M3 => crate::cuda_backend::CudaStorageSlice::F6E2M3(slice),
                            DType::F6E3M2 => crate::cuda_backend::CudaStorageSlice::F6E3M2(slice),
                            DType::F4 => crate::cuda_backend::CudaStorageSlice::F4(slice),
                            DType::F8E8M0 => crate::cuda_backend::CudaStorageSlice::F8E8M0(slice),
                            _ => unreachable!(),
                        };
                        let storage = crate::cuda_backend::CudaStorage {
                            slice,
                            device: device.clone(),
                        };
                        Storage::Cuda(storage)
                    }
                    #[cfg(not(feature = "cuda"))]
                    Device::Cuda(_) => {
                        return Err(Error::Msg("CUDA support not compiled".to_string()));
                    }
                    #[cfg(feature = "metal")]
                    Device::Metal(device) => {
                        let buffer = device.new_buffer_with_data(data)?;

                        let storage = crate::metal_backend::MetalStorage::new(
                            buffer,
                            device.clone(),
                            data.len(),
                            dtype,
                        );
                        Storage::Metal(storage)
                    }
                    #[cfg(not(feature = "metal"))]
                    Device::Metal(_) => {
                        return Err(Error::Msg("Metal support not compiled".to_string()));
                    }
                };

                let op = BackpropOp::none();
                Ok(from_storage(storage, shape, op, false))
            }
        };
        if result.is_ok() {
            if let Some(read) = consumption {
                read.complete();
            }
        }
        result.map(|tensor| with_mapped_source(tensor, data))
    }
}

fn convert(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    let consumption = crate::safetensors_progress::consuming(view.data());
    let result = match view.dtype() {
        st::Dtype::U8 => convert_::<u8>(view, device),
        st::Dtype::U16 => {
            let conv = |x| Ok(u32::from(x));
            convert_with_cast_::<u16, u32, _>(view, device, conv)
        }
        st::Dtype::U32 => convert_::<u32>(view, device),
        st::Dtype::I16 => convert_::<i16>(view, device),
        st::Dtype::I32 => convert_::<i32>(view, device),
        st::Dtype::I64 => convert_::<i64>(view, device),
        st::Dtype::BF16 => convert_::<half::bf16>(view, device),
        st::Dtype::F16 => convert_::<half::f16>(view, device),
        st::Dtype::F32 => convert_::<f32>(view, device),
        st::Dtype::F64 => convert_::<f64>(view, device),
        st::Dtype::F8_E4M3 => convert_::<float8::F8E4M3>(view, device),
        st::Dtype::F6_E2M3 | st::Dtype::F6_E3M2 | st::Dtype::F4 | st::Dtype::F8_E8M0 => {
            // For dummy types, we need to handle loading by creating a dummy tensor
            // Since these types don't have actual data representation, we'll create
            // a tensor that indicates it's a dummy type
            convert_dummy(view, device)
        }
        dtype => Err(Error::UnsupportedSafeTensorDtype(dtype)),
    };
    if result.is_ok() {
        if let Some(read) = consumption {
            read.complete();
        }
    }
    result
}

fn convert_dummy(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    // For dummy types, we'll create the appropriate storage variant that preserves
    // both the raw data and the correct dtype
    let (dtype, _dtype_name) = match view.dtype() {
        st::Dtype::F6_E2M3 => (DType::F6E2M3, "F6_E2M3 (MX6)"),
        st::Dtype::F6_E3M2 => (DType::F6E3M2, "F6_E3M2 (MX6)"),
        st::Dtype::F4 => (DType::F4, "F4 (MX4)"),
        st::Dtype::F8_E8M0 => (DType::F8E8M0, "F8_E8M0"),
        _ => unreachable!("convert_dummy called with non-dummy dtype"),
    };

    // Load the raw bytes
    let data = view.data();
    let shape = view.shape();

    // Create storage with the appropriate dummy type variant
    let storage = match device {
        Device::Cpu => {
            let cpu_storage = match dtype {
                DType::F6E2M3 => crate::cpu_backend::CpuStorage::F6E2M3(data.to_vec()),
                DType::F6E3M2 => crate::cpu_backend::CpuStorage::F6E3M2(data.to_vec()),
                DType::F4 => crate::cpu_backend::CpuStorage::F4(data.to_vec()),
                DType::F8E8M0 => crate::cpu_backend::CpuStorage::F8E8M0(data.to_vec()),
                _ => unreachable!(),
            };
            Storage::Cpu(cpu_storage)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            let mut slice = unsafe { device.alloc::<u8>(data.len())? };
            device.memcpy_htod(data, &mut slice)?;

            let slice = match dtype {
                DType::F6E2M3 => crate::cuda_backend::CudaStorageSlice::F6E2M3(slice),
                DType::F6E3M2 => crate::cuda_backend::CudaStorageSlice::F6E3M2(slice),
                DType::F4 => crate::cuda_backend::CudaStorageSlice::F4(slice),
                DType::F8E8M0 => crate::cuda_backend::CudaStorageSlice::F8E8M0(slice),
                _ => unreachable!(),
            };
            let storage = crate::cuda_backend::CudaStorage {
                slice,
                device: device.clone(),
            };
            Storage::Cuda(storage)
        }
        #[cfg(not(feature = "cuda"))]
        Device::Cuda(_) => {
            return Err(Error::Msg("CUDA support not compiled".to_string()));
        }
        #[cfg(feature = "metal")]
        Device::Metal(device) => {
            let buffer = device.new_buffer_with_data(data)?;

            let storage =
                crate::metal_backend::MetalStorage::new(buffer, device.clone(), data.len(), dtype);
            Storage::Metal(storage)
        }
        #[cfg(not(feature = "metal"))]
        Device::Metal(_) => {
            return Err(Error::Msg("Metal support not compiled".to_string()));
        }
    };

    // Create tensor with correct dtype
    let op = BackpropOp::none();
    Ok(from_storage(storage, shape, op, false))
}

fn convert_back(tensor: &Tensor) -> Result<Vec<u8>> {
    // TODO: This makes an unnecessary copy when the tensor is on the cpu.
    let tensor = tensor.flatten_all()?;
    match tensor.dtype() {
        DType::U8 => Ok(convert_back_::<u8>(tensor.to_vec1()?)),
        DType::U32 => Ok(convert_back_::<u32>(tensor.to_vec1()?)),
        DType::I16 => Ok(convert_back_::<i16>(tensor.to_vec1()?)),
        DType::I32 => Ok(convert_back_::<i32>(tensor.to_vec1()?)),
        DType::I64 => Ok(convert_back_::<i64>(tensor.to_vec1()?)),
        DType::F16 => Ok(convert_back_::<half::f16>(tensor.to_vec1()?)),
        DType::BF16 => Ok(convert_back_::<half::bf16>(tensor.to_vec1()?)),
        DType::F32 => Ok(convert_back_::<f32>(tensor.to_vec1()?)),
        DType::F64 => Ok(convert_back_::<f64>(tensor.to_vec1()?)),
        DType::F8E4M3 => Ok(convert_back_::<float8::F8E4M3>(tensor.to_vec1()?)),
        DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
            Err(Error::Msg("Internal error: dtype mismatch in storage".to_string()).bt())
        }
    }
}

pub fn load<P: AsRef<Path>>(filename: P, device: &Device) -> Result<HashMap<String, Tensor>> {
    #[cfg(feature = "model-inference-proof")]
    let __input_path = filename.as_ref();
    let data = crate::safetensors_progress::read_file(__model_input_select!(
        filename.as_ref(),
        __input_path
    ))?;
    let tensors = __model_input_inspect!(load_buffer(&data[..], device), |_| {
        if std::env::var_os("MODEL_INFERENCE_CASE_FQN").is_some() {
            use sha2::Digest;
            let digest = sha2::Sha256::digest(&data);
            crate::model_input_proof::record_inputs(
                "candle-core::safetensors::load",
                crate::model_input_proof::InputRole::TensorInput,
                &[crate::model_input_proof::InputIdentity::same_read_buffer(
                    Some(__input_path),
                    digest.into(),
                )],
            );
        }
    })?;
    Ok(tensors
        .into_iter()
        .map(|(name, tensor)| {
            let tensor = tensor.with_checkpoint_source(filename.as_ref(), &name);
            (name, tensor)
        })
        .collect())
}

/// Observe a shared consumer of a mapped source byte range (for example checksum hashing).
/// The closure must consume the supplied bytes synchronously. Unmapped buffers carry no file
/// identity and produce no file activity. Merely obtaining a TensorView never calls this helper.
pub fn with_source_bytes<T>(
    data: &[u8],
    phase: load_progress::LoadActivityPhase,
    consume: impl FnOnce() -> T,
) -> T {
    let read = crate::safetensors_progress::consuming_phase(data, phase);
    let result = consume();
    if let Some(read) = read {
        read.complete();
    }
    result
}

/// Read a model source into an owned buffer while reporting its actual chunked file reads.
/// Callers retain their own source validation and cancellation contracts around this operation.
pub fn read_file_bytes(path: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
    crate::safetensors_progress::read_file(path.as_ref())
}

/// Consume mapped tensor bytes without introducing an eager copy or provider-owned progress.
pub fn read_tensor_bytes<T>(view: &st::TensorView<'_>, consume: impl FnOnce(&[u8]) -> T) -> T {
    read_source_bytes(view.data(), consume)
}

/// Consume a borrowed source range; owned buffers have already been observed at file read time.
pub fn read_source_bytes<T>(data: &[u8], consume: impl FnOnce(&[u8]) -> T) -> T {
    with_source_bytes(data, load_progress::LoadActivityPhase::Loading, || {
        consume(data)
    })
}

/// Consume several source ranges together (for example packed codes and companion scales).
pub fn read_source_byte_sets<T>(data: &[&[u8]], consume: impl FnOnce() -> T) -> T {
    let reads = data
        .iter()
        .filter_map(|bytes| crate::safetensors_progress::consuming(bytes))
        .collect::<Vec<_>>();
    let result = consume();
    for read in reads {
        read.complete();
    }
    result
}

/// Hash an actual mapped source range. Unmapped in-memory metadata produces no file event.
pub fn verify_source_bytes<T>(data: &[u8], consume: impl FnOnce(&[u8]) -> T) -> T {
    with_source_bytes(data, load_progress::LoadActivityPhase::Verifying, || {
        consume(data)
    })
}

pub fn load_buffer(data: &[u8], device: &Device) -> Result<HashMap<String, Tensor>> {
    let st = safetensors::SafeTensors::deserialize(data)?;
    st.tensors()
        .into_iter()
        .map(|(name, view)| Ok((name, view.load(device)?)))
        .collect()
}

pub fn save<K: AsRef<str> + Ord + std::fmt::Display, P: AsRef<Path>>(
    tensors: &HashMap<K, Tensor>,
    filename: P,
) -> Result<()> {
    Ok(st::serialize_to_file(tensors, None, filename.as_ref())?)
}

#[derive(yoke::Yokeable)]
struct SafeTensors_<'a>(SafeTensors<'a>);

pub struct MmapedSafetensors {
    safetensors: Vec<yoke::Yoke<SafeTensors_<'static>, memmap2::Mmap>>,
    owned: Vec<BufferedSafetensors>,
    routing: Option<HashMap<String, usize>>,
    _reads: Vec<std::sync::Arc<crate::safetensors_progress::MappedRead>>,
    buffer_paths: Vec<std::path::PathBuf>,
    buffer_cache:
        Option<std::sync::Arc<dyn crate::quantized::runtime_cache::RuntimeQuantizationCache>>,
}

impl MmapedSafetensors {
    /// Creates a wrapper around a memory mapped file and deserialize the safetensors header.
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn new<P: AsRef<Path>>(p: P) -> Result<Self> {
        let p = p.as_ref();
        let file = std::fs::File::open(p).map_err(|e| Error::from(e).with_path(p))?;
        let file = memmap2::MmapOptions::new()
            .map(&file)
            .map_err(|e| Error::from(e).with_path(p))?;
        let read = crate::safetensors_progress::MappedRead::new(p, &file);
        let header = read.header(&file);
        let safetensors = yoke::Yoke::<SafeTensors_<'static>, memmap2::Mmap>::try_attach_to_cart(
            file,
            |data: &[u8]| {
                let st = safetensors::SafeTensors::deserialize(data)
                    .map_err(|e| Error::from(e).with_path(p))?;
                Ok::<_, Error>(SafeTensors_(st))
            },
        )?;
        header.complete();
        drop(header);
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "candle-core::safetensors::MmapedSafetensors::new",
            crate::model_input_proof::InputRole::TensorInput,
            &[p],
        );
        Ok(Self {
            safetensors: vec![safetensors],
            owned: Vec::new(),
            routing: None,
            _reads: vec![read],
            buffer_paths: Vec::new(),
            buffer_cache: crate::quantized::runtime_cache::capture(),
        })
    }

    /// Creates a wrapper around multiple memory mapped file and deserialize the safetensors headers.
    ///
    /// If a tensor name appears in multiple files, the last entry is returned.
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn multi<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        #[cfg(feature = "model-inference-proof")]
        let mut __input_paths = Vec::with_capacity(paths.len());
        let context = load_progress::LoadActivityContext::capture();
        context.register_files(paths.iter().filter_map(|p| {
            std::fs::metadata(p.as_ref())
                .ok()
                .map(|m| (p.as_ref().to_path_buf(), m.len()))
        }));
        let mut reads = vec![];
        let mut routing = HashMap::new();
        let mut safetensors = vec![];
        for (index, p) in paths.iter().enumerate() {
            let p = p.as_ref();
            #[cfg(feature = "model-inference-proof")]
            __input_paths.push(p);
            let file = std::fs::File::open(p).map_err(|e| Error::from(e).with_path(p))?;
            let file = memmap2::MmapOptions::new()
                .map(&file)
                .map_err(|e| Error::from(e).with_path(p))?;
            let read = crate::safetensors_progress::MappedRead::new(p, &file);
            let header = read.header(&file);
            let data = yoke::Yoke::<SafeTensors_<'static>, memmap2::Mmap>::try_attach_to_cart(
                file,
                |data: &[u8]| {
                    let st = safetensors::SafeTensors::deserialize(data)
                        .map_err(|e| Error::from(e).with_path(p))?;
                    Ok::<_, Error>(SafeTensors_(st))
                },
            )?;
            header.complete();
            drop(header);
            reads.push(read);
            for k in data.get().0.names() {
                routing.insert(k.to_string(), index);
            }
            safetensors.push(data)
        }
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "candle-core::safetensors::MmapedSafetensors::multi",
            crate::model_input_proof::InputRole::TensorInput,
            &__input_paths,
        );
        Ok(Self {
            safetensors,
            owned: Vec::new(),
            routing: Some(routing),
            _reads: reads,
            buffer_paths: Vec::new(),
            buffer_cache: crate::quantized::runtime_cache::capture(),
        })
    }

    /// Index the exact immutable buffers authenticated by a provider. The owned representation
    /// moves each Vec without copying its data or reopening its path.
    pub fn from_buffers(buffers: impl IntoIterator<Item = Result<Vec<u8>>>) -> Result<Self> {
        Self::from_shared_buffers(
            buffers
                .into_iter()
                .map(|buffer| buffer.map(std::sync::Arc::new)),
        )
    }

    /// Index shared immutable RAM buffers without copying their payload or reopening files.
    pub fn from_shared_buffers(
        buffers: impl IntoIterator<Item = Result<std::sync::Arc<Vec<u8>>>>,
    ) -> Result<Self> {
        let mut owned = Vec::new();
        let mut routing = HashMap::new();
        for buffer in buffers {
            let shard = BufferedSafetensors::from_shared(buffer?)?;
            for (key, _) in shard.tensors() {
                if routing.insert(key.clone(), owned.len()).is_some() {
                    crate::bail!("duplicate tensor across owned shards: {key}")
                }
            }
            owned.push(shard);
        }
        Ok(Self {
            safetensors: Vec::new(),
            owned,
            routing: Some(routing),
            _reads: Vec::new(),
            buffer_paths: Vec::new(),
            buffer_cache: crate::quantized::runtime_cache::capture(),
        })
    }

    /// Read classifier tables from the same bytes as the tensor views, including owned snapshots.
    pub fn quantization_tables(&self) -> Result<Vec<String>> {
        self.safetensors
            .iter()
            .map(|s| s.backing_cart().as_ref())
            .chain(
                self.owned
                    .iter()
                    .map(|s| s.safetensors.backing_cart().as_slice()),
            )
            .try_fold(Vec::new(), |mut tables, bytes| {
                let (_, meta) = SafeTensors::read_metadata(bytes)?;
                if let Some(table) = meta
                    .metadata()
                    .as_ref()
                    .and_then(|m| m.get("_quantization_metadata"))
                {
                    tables.push(table.clone());
                }
                Ok(tables)
            })
    }

    /// Name exact provider-authenticated buffers with their already-selected source files.
    /// No path is opened or source data validated here.
    pub fn bind_source_paths(&mut self, paths: &[std::path::PathBuf]) {
        if self.owned.len() == paths.len() && !self.owned.is_empty() {
            self.buffer_paths = paths.to_vec();
        }
    }

    /// Observe logical reads from shared RAM sources using the current load observer. Paths are
    /// provenance only; no file is reopened. Keeps transfer progress visible on warm requests.
    pub fn track_buffer_reads(&mut self) {
        if self.owned.len() == self.buffer_paths.len() && !self.owned.is_empty() {
            self._reads = self
                .owned
                .iter()
                .zip(&self.buffer_paths)
                .map(|(buffer, path)| {
                    let bytes = buffer.safetensors.backing_cart().as_slice();
                    crate::safetensors_progress::MappedRead::new(path, bytes)
                })
                .collect();
        }
    }

    /// Original backing paths, without probing or reading their contents.
    pub fn source_paths(&self) -> Vec<std::path::PathBuf> {
        if !self.buffer_paths.is_empty() {
            return self.buffer_paths.clone();
        }
        self._reads
            .iter()
            .map(|read| read.path().to_owned())
            .collect()
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        let tensor = self.get(name)?.load(dev)?;
        let index = self
            .routing
            .as_ref()
            .and_then(|routing| routing.get(name))
            .copied()
            .unwrap_or(0);
        if !self.owned.is_empty() {
            return Ok(match self.buffer_paths.get(index) {
                Some(path) => {
                    tensor.with_checkpoint_source_cache(path, name, self.buffer_cache.clone())
                }
                None => tensor,
            });
        }
        Ok(tensor.with_checkpoint_source(self._reads[index].path(), name))
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        let mut tensors = vec![];
        for safetensors in self.safetensors.iter() {
            tensors.push(safetensors.get().0.tensors())
        }
        tensors.extend(self.owned.iter().map(BufferedSafetensors::tensors));
        tensors.into_iter().flatten().collect()
    }

    /// [`Self::tensors`] shard by shard, those of a shard in the order of its file. The index of a
    /// file is a hash map, so [`Self::tensors`] returns them in another order every time.
    pub fn tensors_in_file_order(&self) -> Vec<(String, st::TensorView<'_>)> {
        let mapped = self.safetensors.iter().map(|s| s.get().0.tensors());
        let owned = self.owned.iter().map(BufferedSafetensors::tensors);
        mapped
            .chain(owned)
            .flat_map(|mut shard| {
                // An empty tensor starts where the next one does.
                shard.sort_by(|(a, x), (b, y)| {
                    let start = |v: &st::TensorView<'_>| (v.data().as_ptr() as usize, v.data().len());
                    start(x).cmp(&start(y)).then_with(|| a.cmp(b))
                });
                shard
            })
            .collect()
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        let index = match &self.routing {
            None => 0,
            Some(routing) => {
                let index = routing.get(name).ok_or_else(|| {
                    Error::CannotFindTensor {
                        path: name.to_string(),
                    }
                    .bt()
                })?;
                *index
            }
        };
        if let Some(shard) = self.owned.get(index) {
            return shard.get(name);
        }
        Ok(self.safetensors[index].get().0.tensor(name)?)
    }
}

pub struct SliceSafetensors<'a> {
    safetensors: SafeTensors<'a>,
}

impl<'a> SliceSafetensors<'a> {
    /// Creates a wrapper around a binary buffer and deserialize the safetensors header.
    pub fn new(buffer: &'a [u8]) -> Result<Self> {
        let safetensors = safetensors::SafeTensors::deserialize(buffer)?;
        Ok(Self { safetensors })
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        self.safetensors.tensor(name)?.load(dev)
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        self.safetensors.tensors()
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        Ok(self.safetensors.tensor(name)?)
    }
}

pub struct BufferedSafetensors {
    safetensors: yoke::Yoke<SafeTensors_<'static>, std::sync::Arc<Vec<u8>>>,
}

impl BufferedSafetensors {
    /// Creates a wrapper around a binary buffer and deserialize the safetensors header.
    pub fn new(buffer: Vec<u8>) -> Result<Self> {
        Self::from_shared(std::sync::Arc::new(buffer))
    }

    fn from_shared(buffer: std::sync::Arc<Vec<u8>>) -> Result<Self> {
        #[cfg(feature = "model-inference-proof")]
        let __input_digest: Option<[u8; 32]> =
            std::env::var_os("MODEL_INFERENCE_CASE_FQN").map(|_| {
                use sha2::Digest;
                sha2::Sha256::digest(buffer.as_slice()).into()
            });
        let safetensors =
            yoke::Yoke::<SafeTensors_<'static>, std::sync::Arc<Vec<u8>>>::try_attach_to_cart(
                buffer,
                |data: &Vec<u8>| {
                    let st = safetensors::SafeTensors::deserialize(data)?;
                    Ok::<_, Error>(SafeTensors_(st))
                },
            )?;
        #[cfg(feature = "model-inference-proof")]
        if let Some(digest) = __input_digest {
            crate::model_input_proof::record_inputs(
                "candle-core::safetensors::BufferedSafetensors::new",
                crate::model_input_proof::InputRole::TensorInput,
                &[crate::model_input_proof::InputIdentity::same_read_buffer(
                    None, digest,
                )],
            );
        }
        Ok(Self { safetensors })
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        self.get(name)?.load(dev)
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        self.safetensors.get().0.tensors()
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        Ok(self.safetensors.get().0.tensor(name)?)
    }
}

pub struct MmapedFile {
    path: std::path::PathBuf,
    inner: memmap2::Mmap,
    read: std::sync::Arc<crate::safetensors_progress::MappedRead>,
}

impl MmapedFile {
    /// Creates a wrapper around a memory mapped file from which you can retrieve
    /// tensors using [`MmapedFile::deserialize`]
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn new<P: AsRef<Path>>(p: P) -> Result<Self> {
        let p = p.as_ref();
        let file = std::fs::File::open(p).map_err(|e| Error::from(e).with_path(p))?;
        let inner = memmap2::MmapOptions::new()
            .map(&file)
            .map_err(|e| Error::from(e).with_path(p))?;
        let read = crate::safetensors_progress::MappedRead::new(p, &inner);
        Ok(Self {
            read,
            inner,
            path: p.to_path_buf(),
        })
    }

    pub fn deserialize(&self) -> Result<SafeTensors<'_>> {
        let header = self.read.header(&self.inner);
        let st = safetensors::SafeTensors::deserialize(&self.inner)
            .map_err(|e| Error::from(e).with_path(&self.path))?;
        header.complete();
        Ok(st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn save_single_tensor() {
        let t = Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
        t.save_safetensors("t", "t.safetensors").unwrap();
        let bytes = std::fs::read("t.safetensors").unwrap();
        assert_eq!(bytes, b"@\0\0\0\0\0\0\0{\"t\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}       \0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        std::fs::remove_file("t.safetensors").unwrap();
    }

    #[test]
    fn save_load_multiple_tensors() {
        let t = Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
        let u = Tensor::zeros((1, 2), DType::F32, &Device::Cpu).unwrap();
        let map: HashMap<_, _> = [("t", t), ("u", u)].into_iter().collect();
        save(&map, "multi.safetensors").unwrap();

        let weights = load("multi.safetensors", &Device::Cpu).unwrap();
        assert_eq!(weights.get("t").unwrap().dims(), &[2, 2]);
        assert_eq!(weights.get("u").unwrap().dims(), &[1, 2]);
        let bytes = std::fs::read("multi.safetensors").unwrap();
        assert_eq!(bytes, b"x\0\0\0\0\0\0\0{\"t\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},\"u\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[16,24]}}      \0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        std::fs::remove_file("multi.safetensors").unwrap();
    }

    #[test]
    fn load_u8() {
        let bytes = b"8\0\0\0\0\0\0\0{\"x\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]}}   \x01\x03";
        std::fs::write("test_u8.safetensors", bytes).unwrap();
        let weights = load("test_u8.safetensors", &Device::Cpu).unwrap();
        let tensor = weights.get("x").unwrap();
        assert_eq!(tensor.dims(), &[2]);
        assert_eq!(tensor.dtype(), DType::U8);
        let data: Vec<u8> = tensor.to_vec1().unwrap();
        assert_eq!(data, vec![1, 3]);
        std::fs::remove_file("test_u8.safetensors").unwrap();
    }
}
