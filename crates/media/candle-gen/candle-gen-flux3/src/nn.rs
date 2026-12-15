//! The leaf modules of the FLUX 3 DiT graph and the precision policy they share — the Candle twin
//! of `mlx-gen-flux3`'s `nn` module, op for op.
//!
//! **Precision policy** (mirrors upstream's CUDA path, `torch.autocast(bfloat16)` over bf16
//! parameters, and degenerates to the oracle's FP32 CPU path when the compute dtype is f32):
//!
//! * every [`Linear`] casts its input to the compute dtype and returns the compute dtype
//!   (autocast's matmul rule) — its weight is stored in the compute dtype;
//! * `F.layer_norm` is on autocast's f32 list: [`layer_norm_f32`] normalizes in f32 and returns
//!   f32, so the modulated input of a block is f32 until the next Linear casts it back;
//! * the q/k RMSNorm + RoPE ([`rmsnorm_rope`]) runs in f32 and returns the dtype it was given;
//! * attention takes compute-dtype q/k/v and returns the compute dtype
//!   (`scaled_dot_product_attention` is on autocast's low-precision list), with its logits,
//!   softmax and `p·v` in f32 as the fused kernels keep them — see [`packed_attention`]; the
//!   residual streams and the modulation vectors are outputs of Linears, so they stay in the
//!   compute dtype;
//! * every other elementwise op follows ordinary **type promotion** — candle has none, so the
//!   binary helpers here ([`add`], [`mul`], [`cat`]) promote to f32 whenever their operands
//!   disagree, exactly as torch (and MLX) do.
//!
//! The Candle CPU backend has no half-precision GEMM, so there a bf16 compute dtype runs each GEMM
//! and each attention kernel in f32 over bf16-rounded operands and rounds the result back to bf16 —
//! what a bf16 GEMM computes (f32 accumulation, one rounding of the result) — the same rule the
//! sibling `candle-gen-iris` applies ([`gemm_dtype`]).

use candle_gen::attention::{
    attend_nag, attention_budget_from_usize, AttentionPlan, AttnInputs, AttnPolicy,
};
use candle_gen::candle_core::quantized::QMatMul;
use candle_gen::candle_core::Module as _;
use candle_gen::candle_core::{DType, Device, Tensor, D};
use candle_gen::candle_layers::attention::{AttentionOp, AttnPerturbation, PagSpan};
use candle_gen::candle_nn::ops::softmax_last_dim;
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::nag::{AttnNag, NagLayout};
use candle_gen::gen_core::NagConfig;
use candle_gen::rope::{RopeLayout, RopeSpec};
use candle_gen::{CandleError as Error, Result};

/// LayerNorm eps of every `layernorm_modulation` (`F.layer_norm(..., eps=1e-6)`).
pub const LN_EPS: f64 = 1e-6;
/// RMSNorm eps of the q/k norms (`rmsnorm_rope(..., eps=1e-6)`).
pub const RMS_EPS: f32 = 1e-6;

/// The dtype two operands meet at: themselves when they agree, f32 otherwise (the only two dtypes
/// this graph carries are f32 and the compute dtype).
fn common(a: DType, b: DType) -> DType {
    if a == b {
        a
    } else {
        DType::F32
    }
}

/// `x` at `dtype` (a no-op clone when it already is).
pub fn to(x: &Tensor, dtype: DType) -> Result<Tensor> {
    Ok(if x.dtype() == dtype {
        x.clone()
    } else {
        x.to_dtype(dtype)?
    })
}

/// Promoting broadcast `a + b`.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dt = common(a.dtype(), b.dtype());
    Ok(to(a, dt)?.broadcast_add(&to(b, dt)?)?)
}

/// Promoting broadcast `a · b`.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dt = common(a.dtype(), b.dtype());
    Ok(to(a, dt)?.broadcast_mul(&to(b, dt)?)?)
}

/// Concatenate along `axis`, promoting every part to the common dtype first.
pub fn cat(parts: &[&Tensor], axis: usize) -> Result<Tensor> {
    let dt = parts
        .iter()
        .skip(1)
        .fold(parts[0].dtype(), |acc, p| common(acc, p.dtype()));
    let parts = parts
        .iter()
        .map(|p| to(p, dt))
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::cat(&parts, axis)?)
}

/// Split the last axis into `n` equal chunks (`tensor.chunk(n, dim=-1)`).
pub fn chunk_last(x: &Tensor, n: usize) -> Result<Vec<Tensor>> {
    Ok(x.chunk(n, D::Minus1)?)
}

/// `F.silu` in the input dtype.
pub fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_gen::candle_nn::ops::silu(x)?)
}

/// The dtype a GEMM over `t`'s dtype runs in on `t`'s device: itself, except a half-precision
/// operand on the Candle CPU backend (which has no bf16/f16 matmul kernel) accumulates in f32 and
/// is rounded back by the caller.
pub fn gemm_dtype(t: &Tensor) -> DType {
    kernel_dtype(t.device(), t.dtype())
}

/// See [`gemm_dtype`].
pub fn kernel_dtype(device: &Device, dtype: DType) -> DType {
    if device.is_cpu() && matches!(dtype, DType::BF16 | DType::F16) {
        DType::F32
    } else {
        dtype
    }
}

/// Builds modules from the package's `model.safetensors` (an mmap, tensors read one at a time at
/// the compute dtype) on one device.
pub struct Loader<'a> {
    pub expected: &'a std::collections::BTreeMap<String, gen_core_flux3::quantization::TensorSpec>,
    pub vb: &'a VarBuilder<'static>,
    pub compute: DType,
    pub device: &'a Device,
    /// Native GGML targets of a converted package; `None` for the dense package.
    pub packed: Option<&'a PackedSource>,
    /// Publisher FP8R/NVFP4 targets of a frozen BFL quantized package (CUDA only).
    pub publisher: Option<&'a PublisherSource>,
}

/// The raw GGML rows of a converted package's packed targets, read straight into a `QTensor`
/// (never through the compute-dtype `VarBuilder`, which would cast the code bytes as numbers).
pub struct PackedSource {
    pub(crate) path: std::path::PathBuf,
    pub(crate) targets: std::collections::BTreeSet<String>,
    pub(crate) ggml: candle_gen::candle_core::quantized::GgmlDType,
    pub(crate) storage: gen_core_flux3::artifacts::NativeDitStorage,
}

impl PackedSource {
    /// The GGML `storage` rows of `path`; `targets` is the storage's exact packed partition.
    pub fn new(
        path: &std::path::Path,
        storage: gen_core_flux3::artifacts::NativeDitStorage,
        targets: std::collections::BTreeSet<String>,
    ) -> Result<Self> {
        Ok(Self {
            path: path.to_path_buf(),
            targets,
            ggml: crate::convert::ggml_dtype(storage)?,
            storage,
        })
    }

    /// The raw U8 block rows of one packed target, through the audited loader seam.
    fn rows(&self, key: &str) -> Result<(Vec<u8>, usize, usize)> {
        let t = candle_gen::load_one_tensor(&self.path, key, DType::U8, &Device::Cpu, "flux3")?;
        let (n, bytes_per_row) = t.dims2()?;
        let block = self.ggml.type_size();
        if bytes_per_row % block != 0 {
            return Err(Error::Msg(format!(
                "flux3: {key} rows are {bytes_per_row} B, not whole {block}-byte GGML blocks"
            )));
        }
        let k = bytes_per_row / block * self.ggml.block_size();
        Ok((t.flatten_all()?.to_vec1::<u8>()?, n, k))
    }
}

/// The publisher FP8R / NVFP4 targets of a frozen BFL quantized package, staged AS SHIPPED onto
/// the frozen-recipe CUDA kernels (`candle_quant_kernels::flux3_quant`). There is no CPU or Metal
/// path: on those builds construction is a typed refusal, never a dequantized substitute.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct PublisherSource {
    pub(crate) reader: gen_core_flux3::safetensors_stream::SafetensorsSource,
    pub(crate) targets: std::collections::BTreeSet<String>,
    pub(crate) storage: gen_core_flux3::artifacts::NativeDitStorage,
    pub(crate) device: Device,
    #[cfg(feature = "cuda")]
    pub(crate) lt: std::sync::Arc<candle_quant_kernels::cublaslt::CublasLt>,
}

impl PublisherSource {
    /// Validate the device for `storage` (CUDA with the format's compute floor) and open `path`.
    pub fn new(
        path: &std::path::Path,
        storage: gen_core_flux3::artifacts::NativeDitStorage,
        targets: std::collections::BTreeSet<String>,
        device: &Device,
    ) -> Result<Self> {
        let reader = gen_core_flux3::safetensors_stream::SafetensorsSource::open(path)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        #[cfg(feature = "cuda")]
        {
            use gen_core_flux3::quantization::DitFormat;
            if !device.is_cuda() {
                return Err(Error::Unsupported(
                    "flux3: publisher FP8R/NVFP4 kernels run on CUDA only".into(),
                ));
            }
            let lt = std::sync::Arc::new(candle_quant_kernels::cublaslt::CublasLt::new(device)?);
            let meets = match storage {
                gen_core_flux3::artifacts::NativeDitStorage::Publisher(DitFormat::Fp8Rowwise) => {
                    lt.meets_fp8_floor()?
                }
                gen_core_flux3::artifacts::NativeDitStorage::Publisher(DitFormat::Nvfp4) => {
                    lt.meets_nvfp4_floor()?
                }
                _ => false,
            };
            if !meets {
                return Err(Error::Unsupported(format!(
                    "flux3: this CUDA device {:?} is below the {} compute floor; install a tier \
                     this device runs (no dequantized substitute)",
                    lt.compute_cap()?,
                    storage
                        .key()
                        .map_err(|e| Error::Unsupported(e.to_string()))?
                )));
            }
            Ok(Self {
                reader,
                targets,
                storage,
                device: device.clone(),
                lt,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (reader, targets, device);
            Err(Error::Unsupported(format!(
                "flux3: {} publisher kernels need the CUDA build; install the dense or native \
                 q4/q8 tier on this backend",
                storage
                    .key()
                    .map_err(|e| Error::Unsupported(e.to_string()))?
            )))
        }
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn raw(&self, name: &str) -> Result<Vec<u8>> {
        self.reader
            .read(name)
            .map_err(|e| Error::Unsupported(e.to_string()))
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn scalar(&self, name: &str) -> Result<f32> {
        let bytes = self.raw(name)?;
        let bytes: [u8; 4] = bytes
            .as_slice()
            .try_into()
            .map_err(|_| Error::Unsupported(format!("flux3: {name} is not one f32")))?;
        Ok(f32::from_le_bytes(bytes))
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn linear(&self, key: &str, vb: &VarBuilder<'_>) -> Result<Linear> {
        let stem = key
            .strip_suffix(".weight")
            .ok_or_else(|| Error::Unsupported(format!("flux3: {key} is not a weight")))?;
        let shape = self
            .reader
            .get(key)
            .map_err(|e| Error::Unsupported(e.to_string()))?
            .shape
            .clone();
        let (out, input) = match (self.storage, shape.as_slice()) {
            (
                gen_core_flux3::artifacts::NativeDitStorage::Publisher(
                    gen_core_flux3::quantization::DitFormat::Nvfp4,
                ),
                [n, half],
            ) => (*n, half * 2),
            (_, [n, k]) => (*n, *k),
            _ => return Err(Error::Unsupported(format!("flux3: {key} is not a matrix"))),
        };
        #[cfg(feature = "cuda")]
        {
            use gen_core_flux3::artifacts::NativeDitStorage;
            use gen_core_flux3::quantization::DitFormat;
            let kernel = match self.storage {
                NativeDitStorage::Publisher(DitFormat::Fp8Rowwise) => {
                    let source = vb
                        .native_linear_weight_with_shape(key, Some((out, input)))?
                        .ok_or_else(|| {
                            Error::Unsupported(format!(
                                "flux3: {key} needs the native FP8R projection"
                            ))
                        })?;
                    if source.format_id() != candle_gen::gen_core::FP8_E4M3_ROWWISE_CODEC.codec_id {
                        return Err(Error::Unsupported(format!(
                            "flux3: {key} resolved to {} instead of FP8R",
                            source.format_id()
                        )));
                    }
                    PublisherKernel::Fp8(candle_gen::candle_nn::Linear::from_native(source, None))
                }
                NativeDitStorage::Publisher(DitFormat::Nvfp4) => PublisherKernel::Nvfp4 {
                    weight: self.lt.flux3_stage_nvfp4_weight(
                        &self.raw(key)?,
                        &self.raw(&format!("{stem}.weight_scale"))?,
                        out,
                        input,
                        self.scalar(&format!("{stem}.weight_scale_2"))?,
                    )?,
                    input_scale: self.scalar(&format!("{stem}.input_scale"))?,
                    lt: self.lt.clone(),
                },
                _ => return Err(Error::Unsupported("flux3: not a publisher storage".into())),
            };
            Ok(Linear {
                base: Base::Publisher(PublisherBase {
                    kernel,
                    storage: self.storage,
                    out,
                    input,
                    device: self.device.clone(),
                }),
                adapted: None,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (stem, out, input);
            Err(Error::Unsupported(
                "flux3: publisher kernels need the CUDA build".into(),
            ))
        }
    }
}

/// A publisher-format projection on its frozen-recipe CUDA kernel. BF16 in, BF16 out.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct PublisherBase {
    kernel: PublisherKernel,
    storage: gen_core_flux3::artifacts::NativeDitStorage,
    out: usize,
    input: usize,
    device: Device,
}

#[cfg(feature = "cuda")]
enum PublisherKernel {
    Fp8(candle_gen::candle_nn::Linear),
    Nvfp4 {
        lt: std::sync::Arc<candle_quant_kernels::cublaslt::CublasLt>,
        weight: candle_quant_kernels::cublaslt::DevNvfp4,
        input_scale: f32,
    },
}

/// Uninhabited off CUDA: no publisher projection can exist there.
#[cfg(not(feature = "cuda"))]
enum PublisherKernel {}

impl PublisherBase {
    fn forward_chunk(&self, chunk: &Tensor) -> Result<Tensor> {
        match &self.kernel {
            #[cfg(feature = "cuda")]
            PublisherKernel::Fp8(layer) => Ok(layer.forward(chunk)?),
            #[cfg(feature = "cuda")]
            PublisherKernel::Nvfp4 {
                lt,
                weight,
                input_scale,
            } => Ok(lt.flux3_nvfp4_static_linear(chunk, weight, *input_scale)?),
            #[cfg(not(feature = "cuda"))]
            _ => {
                let _ = chunk;
                unreachable!("PublisherKernel is uninhabited off CUDA")
            }
        }
    }
}

impl Loader<'_> {
    /// Whether the checkpoint carries `key`.
    pub fn contains(&self, key: &str) -> bool {
        self.vb.contains_tensor(key)
    }

    fn take(&self, key: &str) -> Result<Tensor> {
        if !self.vb.contains_tensor(key) {
            return Err(Error::Msg(format!(
                "flux3: the DiT checkpoint is missing `{key}` (config.json and model.safetensors \
                 disagree)"
            )));
        }
        Ok(self.vb.get_unchecked(key)?)
    }

    /// A tensor kept in f32 (the q/k RMSNorm scales).
    pub fn f32(&self, key: &str) -> Result<Tensor> {
        Ok(self.vb.get_unchecked_dtype(key, DType::F32)?)
    }

    /// A bias-less `nn.Linear` (`{prefix}.weight`, `[out, in]`). Dense packages store it in the
    /// compute dtype; a converted package's packed target is held as its GGML `QTensor`.
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        let key = format!("{prefix}.weight");
        if let Some(packed) = self.packed.filter(|p| p.targets.contains(&key)) {
            return Linear::from_ggml_rows(packed, &key, self.compute, self.device);
        }
        if let Some(publisher) = self.publisher.filter(|p| p.targets.contains(&key)) {
            return publisher.linear(&key, self.vb);
        }
        let expected = self
            .expected
            .get(&key)
            .and_then(|spec| match spec.shape.as_slice() {
                [n, k] => Some((*n, *k)),
                _ => None,
            });
        if let Some(native) = self.vb.native_linear_weight_with_shape(&key, expected)? {
            return Ok(Linear {
                base: Base::Checkpoint(
                    candle_gen::candle_nn::Linear::from_native(native, None),
                    self.compute,
                ),
                adapted: None,
            });
        }
        let weight = match expected {
            Some(shape) => self.vb.get(shape, &key)?,
            None => self.take(&key)?,
        };
        let weight = to(&weight, self.compute)?;
        if weight.rank() != 2 {
            return Err(Error::Msg(format!(
                "flux3: {prefix}.weight is rank {}, a Linear needs [out, in]",
                weight.rank()
            )));
        }
        Ok(Linear {
            base: Base::Dense(weight),
            adapted: None,
        })
    }
}

enum Base {
    Dense(Tensor),
    Checkpoint(candle_gen::candle_nn::Linear, DType),
    /// A native GGML projection. The `QMatMul` is constructed DIRECTLY as its `QTensor` arm:
    /// `QMatMul::from_arc` would honour `CANDLE_DEQUANTIZE_ALL[_F16]` and silently swap in a
    /// dense weight. Activations stay row-independent, so row chunking is exact.
    Ggml {
        matmul: QMatMul,
        storage: gen_core_flux3::artifacts::NativeDitStorage,
        out: usize,
        input: usize,
        compute: DType,
        device: Device,
    },
    /// A publisher FP8R/NVFP4 projection on its frozen-recipe CUDA kernel (BF16 compute).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Publisher(PublisherBase),
}

/// `nn.Linear(bias=False)`: `x · Wᵀ` in the compute dtype.
pub struct Linear {
    base: Base,
    adapted: Option<candle_gen::quant::AdaptLinear>,
}

impl Linear {
    /// A linear layer from an already-shaped `[out, in]` weight, stored as given.
    pub fn from_weight(weight: Tensor) -> Self {
        Self {
            base: Base::Dense(weight),
            adapted: None,
        }
    }

    fn from_ggml_rows(
        packed: &PackedSource,
        key: &str,
        compute: DType,
        device: &Device,
    ) -> Result<Self> {
        let (bytes, out, input) = packed.rows(key)?;
        packed
            .storage
            .check_contraction_width(key, input)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        let qtensor = candle_gen::candle_core::quantized::ggml_file::qtensor_from_ggml(
            packed.ggml,
            &bytes,
            vec![out, input],
            device,
        )?;
        Ok(Self {
            base: Base::Ggml {
                matmul: QMatMul::QTensor(std::sync::Arc::new(qtensor)),
                storage: packed.storage,
                out,
                input,
                compute,
                device: device.clone(),
            },
            adapted: None,
        })
    }

    /// A packed projection over an in-memory `QTensor` (tests and converters).
    pub fn from_packed_qtensor(
        qtensor: candle_gen::candle_core::quantized::QTensor,
        storage: gen_core_flux3::artifacts::NativeDitStorage,
        compute: DType,
    ) -> Result<Self> {
        let (out, input) = qtensor.shape().dims2()?;
        storage
            .check_contraction_width("packed projection", input)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        let device = qtensor.device();
        Ok(Self {
            base: Base::Ggml {
                matmul: QMatMul::QTensor(std::sync::Arc::new(qtensor)),
                storage,
                out,
                input,
                compute,
                device,
            },
            adapted: None,
        })
    }

    /// `x` of any leading shape `[.., in]` → `[.., out]` in the compute dtype.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = self.dtype();
        let x = to(x, dtype)?;
        let dims = x.dims().to_vec();
        let (last, lead) = dims
            .split_last()
            .ok_or_else(|| Error::Msg("flux3: a Linear input needs at least one axis".into()))?;
        let rows: usize = lead.iter().product();
        let (out_dim, _) = self.out_in()?;
        let flat = x.reshape((rows, *last))?;
        let gemm = kernel_dtype(flat.device(), dtype);
        let y = match &self.base {
            Base::Checkpoint(layer, _) => layer.forward(&flat)?,
            Base::Dense(weight) => {
                let y = to(&flat, gemm)?.matmul(&to(weight, gemm)?.t()?)?;
                to(&y, dtype)?
            }
            Base::Ggml {
                matmul,
                storage,
                out,
                input,
                compute,
                ..
            } => {
                if *last != *input {
                    return Err(Error::Msg(format!(
                        "flux3: packed Linear expects [.., {input}], got [.., {last}]"
                    )));
                }
                if flat.track_op() {
                    // QLoRA training backward path (`SW-7436`): `QMatMul::forward` has no Candle
                    // autograd edge w.r.t. `x`, so when gradient tracking is active we dequantize
                    // the frozen packed GGML weight on-the-fly for differentiable matmul while
                    // keeping the inference path (`!flat.track_op()`) on `packed_forward`.
                    let QMatMul::QTensor(q) = matmul else {
                        return Err(Error::Unsupported(
                            "flux3 QLoRA training requires a GGML QTensor base".into(),
                        ));
                    };
                    let weight = to(
                        &candle_gen::candle_core::quantized::QTensor::dequantize(q, flat.device())?,
                        gemm,
                    )?;
                    let y = to(&flat, gemm)?.matmul(&weight.t()?)?;
                    to(&y, *compute)?
                } else {
                    packed_forward(
                        matmul,
                        *storage,
                        &flat,
                        *out,
                        *compute,
                        gen_core_flux3::packed_gemm::PACKED_GEMM_TRANSIENT_BUDGET,
                    )?
                }
            }
            Base::Publisher(publisher) => {
                if *last != publisher.input {
                    return Err(Error::Msg(format!(
                        "flux3: packed Linear expects [.., {}], got [.., {last}]",
                        publisher.input
                    )));
                }
                publisher_forward(publisher, &flat)?
            }
        };
        let y = if let Some(adapted) = &self.adapted {
            adapted.apply_residuals(&to(&flat, gemm)?, y)?
        } else {
            y
        };
        let mut shape = lead.to_vec();
        shape.push(out_dim);
        __model_proof_output!(Ok(y.reshape(shape)?))
    }

    /// Frozen base weight bytes held by this projection (`SW-7433` / `SW-7436`).
    pub(crate) fn base_weight_bytes(&self) -> u64 {
        match &self.base {
            Base::Dense(weight) => candle_gen::train::block_swap::tensor_bytes(weight),
            Base::Ggml {
                matmul: QMatMul::QTensor(q),
                ..
            } => q.storage_size_in_bytes() as u64,
            _ => 0,
        }
    }

    /// Offload the frozen base weight (dense or packed GGML Q4/Q8) to host CPU while keeping
    /// trainable adapter `Var`s resident on the training device (`SW-7433` / `SW-7436`).
    pub(crate) fn offload_frozen_base_to_host(&mut self) -> Result<()> {
        match &mut self.base {
            Base::Dense(weight) => {
                let cpu_weight = weight.to_device(&Device::Cpu)?;
                *weight = cpu_weight.clone();
                if let Some(adapted) = &mut self.adapted {
                    *adapted = adapted.copy_with_dense_weight(cpu_weight, &Device::Cpu)?;
                }
                return Ok(());
            }
            Base::Ggml { matmul, device, .. } => {
                if let QMatMul::QTensor(q) = matmul {
                    if !q.device().is_cpu() {
                        let cpu_q = candle_gen::candle_core::quantized::QTensor::new(
                            candle_gen::candle_core::quantized::QStorage::from_data(
                                q.data()?,
                                &Device::Cpu,
                                q.dtype(),
                            )?,
                            q.shape().clone(),
                        )?;
                        *matmul = QMatMul::QTensor(std::sync::Arc::new(cpu_q));
                    }
                    *device = Device::Cpu;
                }
                // `self.adapted` for `Base::Ggml` is `AdaptLinear::for_external_base` holding only
                // device-resident trainable LoRA `Var`s; do NOT call `offload_frozen_base_to_host()`
                // on it (cross-device `migrate_frozen_base` is refused on `Base::External`).
                return Ok(());
            }
            _ => {}
        }
        if let Some(adapted) = &mut self.adapted {
            adapted.offload_frozen_base_to_host()?;
        }
        Ok(())
    }

    /// Stage the frozen base weight (dense or packed GGML Q4/Q8) onto `device` while sharing any
    /// device-resident trainable adapter `Var`s (`SW-7433` / `SW-7436`).
    pub(crate) fn copy_base_to_device(&self, device: &Device) -> Result<Self> {
        match &self.base {
            Base::Dense(weight) => {
                let weight_dev = weight.to_device(device)?;
                let adapted = match &self.adapted {
                    Some(a) => Some(a.copy_with_dense_weight(weight_dev.clone(), device)?),
                    None => None,
                };
                Ok(Self {
                    base: Base::Dense(weight_dev),
                    adapted,
                })
            }
            Base::Ggml {
                matmul: QMatMul::QTensor(q),
                storage,
                out,
                input,
                compute,
                ..
            } => {
                let q_dev = if q.device().same_device(device) {
                    q.clone()
                } else {
                    std::sync::Arc::new(candle_gen::candle_core::quantized::QTensor::new(
                        candle_gen::candle_core::quantized::QStorage::from_data(
                            q.data()?,
                            device,
                            q.dtype(),
                        )?,
                        q.shape().clone(),
                    )?)
                };
                // Clone the external-base adapter directly so trainable LoRA `Var` storage stays
                // shared on `device` with identical `Var::id()` without calling
                // `AdaptLinear::migrate_frozen_base`.
                let adapted = self.adapted.clone();
                Ok(Self {
                    base: Base::Ggml {
                        matmul: QMatMul::QTensor(q_dev),
                        storage: *storage,
                        out: *out,
                        input: *input,
                        compute: *compute,
                        device: device.clone(),
                    },
                    adapted,
                })
            }
            _ => Err(Error::Unsupported(
                "flux3 training block swap requires dense or packed GGML Q4/Q8 base projections"
                    .into(),
            )),
        }
    }

    pub(crate) fn prepare_frozen_group(
        layers: &mut [&mut Self],
    ) -> Result<Option<candle_gen::train::projection::FrozenProjectionPack>> {
        // Preserve the CPU half-precision oracle and every packed/native base.
        if layers.iter().any(|l| !matches!(&l.base, Base::Dense(w) if !(w.track_op() || w.device().is_cpu() && w.dtype() != DType::F32))) {
            return Ok(None);
        }
        for layer in layers.iter_mut() {
            layer.adapted_mut()?;
        }
        let mut adapted = layers
            .iter_mut()
            .map(|l| l.adapted.as_mut().unwrap())
            .collect::<Vec<_>>();
        let pack =
            candle_gen::train::projection::FrozenProjectionPack::prepare_adapt(&mut adapted)?;
        if pack.is_some() {
            for layer in layers {
                layer.base = Base::Dense(
                    layer
                        .adapted
                        .as_ref()
                        .unwrap()
                        .dense_base()
                        .unwrap()
                        .weight()
                        .clone(),
                );
            }
        }
        Ok(pack)
    }

    pub(crate) fn forward_frozen_group(
        pack: &candle_gen::train::projection::FrozenProjectionPack,
        x: &Tensor,
        layers: &[&Self],
    ) -> Result<Vec<Tensor>> {
        let adapted = layers
            .iter()
            .map(|l| l.adapted.as_ref().expect("prepared dense facade"))
            .collect::<Vec<_>>();
        Ok(pack.forward_adapt(&to(x, layers[0].dtype())?, &adapted)?)
    }

    fn adapted_mut(&mut self) -> Result<&mut candle_gen::quant::AdaptLinear> {
        if self.adapted.is_none() {
            let (output, input) = self.out_in()?;
            self.adapted = Some(match &self.base {
                Base::Checkpoint(layer, compute) => {
                    candle_gen::quant::AdaptLinear::for_external_base(
                        input,
                        output,
                        *compute,
                        layer.device(),
                    )?
                }
                Base::Dense(weight) => candle_gen::quant::AdaptLinear::from_dense(
                    candle_gen::candle_nn::Linear::new(weight.clone(), None),
                    input,
                    output,
                ),
                // Residual storage only: the packed base is never dequantized or folded.
                Base::Ggml {
                    compute, device, ..
                } => candle_gen::quant::AdaptLinear::for_external_base(
                    input, output, *compute, device,
                )?,
                Base::Publisher(publisher) => candle_gen::quant::AdaptLinear::for_external_base(
                    input,
                    output,
                    DType::BF16,
                    &publisher.device,
                )?,
            });
        }
        Ok(self.adapted.as_mut().expect("initialized"))
    }

    /// Attach a validated bottleneck residual without mutating the base weight. On a packed
    /// base it rides as an additive residual over the strict packed GEMM output.
    pub fn push_lora(&mut self, down: Tensor, up: Tensor, scale: f64) -> Result<()> {
        self.adapted_mut()?
            .push_lora_checked(down.t()?.contiguous()?, up.t()?.contiguous()?, scale)
    }

    /// Training-only storage-sharing factors. Unlike inference's prepared-factor cache,
    /// `TrainableLora` reads the Var leaves on EVERY forward and transposes inside that graph.
    pub fn push_trainable_lora(&mut self, down: Tensor, up: Tensor, scale: f64) -> Result<()> {
        self.push_trainable_lora_with_qlora(down, up, scale, false)
    }

    /// Training-only storage-sharing factors with explicit QLoRA opt-in (`SW-7436`).
    /// When `allow_quantized_base` is `true`, packed GGML Q4/Q8 (`Base::Ggml`) bases are admitted
    /// as frozen QLoRA hosts; publisher FP8/NVFP4 and dense-only defaults remain refused.
    pub fn push_trainable_lora_with_qlora(
        &mut self,
        down: Tensor,
        up: Tensor,
        scale: f64,
        allow_quantized_base: bool,
    ) -> Result<()> {
        let allowed_quant = allow_quantized_base && matches!(self.base, Base::Ggml { .. });
        if self.is_quantized() && !allowed_quant {
            return Err(Error::Unsupported(
                "flux3 training: a packed GGML base projection has no differentiable dense weight; \
                 train on the original dense package or opt into qlora_quantized_base for GGML Q4/Q8"
                    .into(),
            ));
        }
        let (output, input) = self.out_in()?;
        let rank = down.dim(0)?;
        if down.dims() != [rank, input]
            || up.dims() != [output, rank]
            || rank == 0
            || !scale.is_finite()
        {
            return Err(Error::Unsupported(
                "flux3 training: invalid trainable LoRA shape/gain".into(),
            ));
        }
        self.adapted_mut()?.push_trainable_lora(down, up, scale);
        Ok(())
    }

    /// `[out, in]` of the projection.
    pub fn out_in(&self) -> Result<(usize, usize)> {
        match &self.base {
            Base::Dense(weight) => Ok(weight.dims2()?),
            Base::Checkpoint(layer, _) => Ok(layer.weight_dims()?),
            Base::Ggml { out, input, .. } => Ok((*out, *input)),
            Base::Publisher(publisher) => Ok((publisher.out, publisher.input)),
        }
    }

    /// The dense weight. A packed base has none; it is never dequantized to answer this.
    pub fn weight(&self) -> Result<&Tensor> {
        match &self.base {
            Base::Dense(weight) => Ok(weight),
            Base::Checkpoint(_, _) => Err(Error::Unsupported(
                "flux3: native projection has no dense coefficient plane".into(),
            )),
            Base::Ggml { storage, .. } | Base::Publisher(PublisherBase { storage, .. }) => {
                Err(Error::Unsupported(format!(
                    "flux3: {} projection has no dense weight; dequantizing it is refused",
                    storage
                        .key()
                        .map_err(|e| Error::Unsupported(e.to_string()))?
                )))
            }
        }
    }

    /// Whether the base is held in a packed native format.
    pub fn is_quantized(&self) -> bool {
        matches!(
            self.base,
            Base::Checkpoint(_, _) | Base::Ggml { .. } | Base::Publisher(_)
        )
    }

    /// The compute (input and output) dtype.
    pub fn dtype(&self) -> DType {
        match &self.base {
            Base::Dense(weight) => weight.dtype(),
            Base::Checkpoint(_, compute) => *compute,
            Base::Ggml { compute, .. } => *compute,
            Base::Publisher(_) => DType::BF16,
        }
    }
}

/// A publisher-format projection over BF16 rows, in the same exact row-chunk plan as the GGML path
/// (each row's activation quantization is independent, so chunking changes no output bit).
fn publisher_forward(publisher: &PublisherBase, flat: &Tensor) -> Result<Tensor> {
    use gen_core_flux3::packed_gemm;
    let (rows, input) = flat.dims2()?;
    let per_row = packed_gemm::transient_bytes_per_row(publisher.storage, input, publisher.out, 2)
        .map_err(|e| Error::Unsupported(e.to_string()))?;
    // The fixed per-launch padding (NVFP4) comes out of the budget first, so the WHOLE launch fits.
    let overhead = packed_gemm::launch_overhead_bytes(publisher.storage, input, publisher.out, 2)
        .map_err(|e| Error::Unsupported(e.to_string()))?;
    let plan = packed_gemm::plan_row_chunks(
        rows,
        input,
        publisher.out,
        per_row,
        packed_gemm::PACKED_GEMM_TRANSIENT_BUDGET.saturating_sub(overhead),
    )
    .map_err(|e| Error::Unsupported(e.to_string()))?;
    let flat = to(flat, DType::BF16)?;
    let mut parts = Vec::with_capacity(plan.len());
    for (start, len) in plan {
        let chunk = if len == rows {
            flat.contiguous()?
        } else {
            flat.narrow(0, start, len)?.contiguous()?
        };
        parts.push(publisher.forward_chunk(&chunk)?);
    }
    match parts.len() {
        0 => Ok(Tensor::zeros(
            (0, publisher.out),
            DType::BF16,
            flat.device(),
        )?),
        1 => Ok(parts.pop().expect("one chunk")),
        _ => Ok(Tensor::cat(&parts, 0)?),
    }
}

/// ONE planned launch's rows, widened to f32 AFTER narrowing: the f32 copy is a per-chunk
/// transient of exactly `len · k` elements (what `transient_bytes_per_row` prices), never a
/// whole-input copy held across every launch.
fn widened_chunk(flat: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    let rows = flat.dim(0)?;
    let chunk = if start == 0 && len == rows {
        flat.contiguous()?
    } else {
        flat.narrow(0, start, len)?.contiguous()?
    };
    to(&chunk, DType::F32)
}

/// The strict packed GEMM: the compute-dtype rows widened exactly to f32 (the quantized kernels'
/// input dtype), run in planned row chunks, and rounded ONCE to the compute dtype.
fn packed_forward(
    matmul: &QMatMul,
    storage: gen_core_flux3::artifacts::NativeDitStorage,
    flat: &Tensor,
    out: usize,
    compute: DType,
    budget: u64,
) -> Result<Tensor> {
    use candle_gen::candle_core::Module;
    use gen_core_flux3::packed_gemm;
    let (rows, input) = flat.dims2()?;
    let per_row =
        packed_gemm::transient_bytes_per_row(storage, input, out, compute.size_in_bytes() as u64)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
    let plan = packed_gemm::plan_row_chunks(rows, input, out, per_row, budget)
        .map_err(|e| Error::Unsupported(e.to_string()))?;
    let mut parts = Vec::with_capacity(plan.len());
    for (start, len) in plan {
        let chunk = widened_chunk(flat, start, len)?;
        parts.push(to(&matmul.forward(&chunk)?, compute)?);
    }
    match parts.len() {
        0 => Ok(Tensor::zeros((0, out), compute, flat.device())?),
        1 => Ok(parts.pop().expect("one chunk")),
        _ => Ok(Tensor::cat(&parts, 0)?),
    }
}

/// `F.layer_norm(x, (dim,), eps)` without affine parameters, computed and returned in **f32**
/// (autocast's policy for `layer_norm`): biased variance over the last axis, as torch.
pub fn layer_norm_f32(x: &Tensor) -> Result<Tensor> {
    let x = to(x, DType::F32)?.contiguous()?;
    let dim = x.dim(D::Minus1)? as f64;
    let mean = (x.sum_keepdim(D::Minus1)? / dim)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = (centered.sqr()?.sum_keepdim(D::Minus1)? / dim)?;
    Ok(centered.broadcast_div(&(var + LN_EPS)?.sqrt()?)?)
}

/// `layernorm_modulation(x, scale, shift) = (1 + scale) · layer_norm(x) + shift`. The `1` is
/// created in `scale`'s dtype (torch's weak Python scalar): `1 + scale` rounds in the compute
/// dtype, and the product with the f32 norm promotes to f32, exactly as upstream. `scale` and
/// `shift` are `[N, hidden]` or `[1, hidden]`.
///
/// SW-6129: the shared fused AdaLN. [`layer_norm_f32`] is `AdaLnChain::layer(LN_EPS)` modulated in
/// f32 op for op (its `sum_keepdim / dim` is `mean_keepdim`'s affine); the torch-rounded `1 + scale`
/// and the shift are promoted to f32 first and enter as a direct scale, which is exactly
/// `add(mul(norm, one_plus), shift)`. One launch on CUDA for the `[N, hidden]` token rows; the
/// chain itself elsewhere (and for a gradient-tracked operand). Other ranks keep the chain below.
pub fn layernorm_modulation(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let one_plus = (scale + 1.0)?;
    if x.rank() == 2
        && one_plus.rank() == 2
        && shift.rank() == 2
        && matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16)
    {
        let spec = candle_gen::modulate::AdaLnChain::layer(LN_EPS)
            .modulate_in(DType::F32)
            .direct_scale();
        let scale = to(&one_plus, DType::F32)?.unsqueeze(0)?;
        let shift = to(shift, DType::F32)?.unsqueeze(0)?;
        let out = candle_gen::modulate::adaln_chain(&x.unsqueeze(0)?, &spec, &scale, &shift)?;
        return Ok(out.squeeze(0)?);
    }
    let norm = layer_norm_f32(x)?;
    add(&mul(&norm, &one_plus)?, shift)
}

/// Rotation tables `(cos, sin)`, `[n, pairs]` f32, for [`rmsnorm_rope`] — the
/// [`gen_core_flux3::rope_cos_sin`] tables of the tokens, in token order.
///
/// [`gen_core_flux3::rope_cos_sin`]: gen_core_flux3::rope_cos_sin
pub struct Rope {
    pub cos: Tensor,
    pub sin: Tensor,
}

impl Rope {
    /// The tables of `ids` under the DiT's `axes_dim` / `theta`, on `device`.
    pub fn new(ids: &[[f32; 4]], axes_dim: &[usize], theta: f64, device: &Device) -> Result<Self> {
        let (cos, sin) = gen_core_flux3::rope_cos_sin(ids, axes_dim, theta);
        let pairs: usize = axes_dim.iter().map(|d| d / 2).sum();
        let n = ids.len();
        Ok(Self {
            cos: Tensor::from_vec(cos, (n, pairs), device)?,
            sin: Tensor::from_vec(sin, (n, pairs), device)?,
        })
    }
}

/// `rmsnorm_rope(x, scale, freqs)`: per-head RMSNorm in f32 with an f32 gain, then the
/// adjacent-pair complex rotation in f32, returned in `x`'s dtype. `x` is `[B, H, L, D]`;
/// `rope` holds `[L, D/2]` tables.
///
/// Automatically routes through differentiable composable ops under
/// [`gen_backend::OpMode::Composable`] or when `x` / `scale` are tracked on Candle's autograd
/// tape (`any_composable`).
pub fn rmsnorm_rope(x: &Tensor, scale: &Tensor, rope: &Rope) -> Result<Tensor> {
    x.dims4()?;
    let xf = to(x, DType::F32)?.contiguous()?;
    let composable = candle_gen::candle_layers::op_mode::any_composable(&[x, scale]);
    let normed = if composable && candle_gen::train::policy::legacy_e1() {
        candle_gen::train::profile::cohort_reuse("flux3:comparison-legacy-rms");
        // The pre-epic training chain (da5c4c791e^), with its real backward.
        candle_gen::candle_nn::ops::rms_norm_slow(&xf, scale, RMS_EPS)?
    } else if composable {
        if candle_gen::train::comparison::active_stage().is_some() {
            candle_gen::train::profile::cohort_reuse("flux3:comparison-shared-rms");
        }
        candle_gen::train::norm::rms_norm_diff(&xf, scale, RMS_EPS as f64)?
    } else {
        candle_gen::candle_nn::ops::rms_norm(&xf, scale, RMS_EPS)?
    };
    // freqs = [[cos, −sin], [sin, cos]]: out0 = cos·x0 − sin·x1, out1 = sin·x0 + cos·x1, on the
    // f32 normed q/k (the norm's f32 result is NOT rounded to `x`'s dtype before the rotation, so
    // this is the shared apply_rope, not the shared rms_norm_rope whose chain rounds in between).
    // SW-6129: the fused strided kernel on CUDA, and everywhere else — and for the tracked training
    // operand — the shared reference chain, bit-identical to the narrow / mul / stack chain this
    // used to carry.
    let out = candle_gen::rope::apply_rope(&normed, &rope.cos, &rope.sin, &FLUX3_ROPE)?;
    to(&out, x.dtype())
}

/// FLUX.3's q/k RoPE convention: adjacent pairs on `[B, H, L, D]`, rotated in f32.
const FLUX3_ROPE: RopeSpec = RopeSpec::interleaved(RopeLayout::Bhsd);

thread_local! {
    static REQUEST_ATTN_SCORES_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for FLUX 3 packed attention.
pub fn with_attention_budget<T>(budget: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_SCORES_BUDGET.set(self.0);
        }
    }
    let clamped = budget.map(|b| b.min(candle_gen::ATTN_SCORES_BUDGET));
    let previous = REQUEST_ATTN_SCORES_BUDGET.replace(clamped);
    let _guard = Guard(previous);
    f()
}

fn active_attention_budget() -> usize {
    REQUEST_ATTN_SCORES_BUDGET
        .get()
        .unwrap_or(candle_gen::ATTN_SCORES_BUDGET)
}

/// `packed_attention(q, k, v, bounds)`: per-sample SDPA over `[1, H, L, D]` (samples never attend
/// each other); returns `[L, H·D]` in token order and the compute dtype. An empty bound
/// contributes nothing (upstream skips it and leaves zeros, which the single stream never reads).
/// Every launch goes through the shared i32-overflow-safe query-row chunking.
///
/// The operands are rounded to the compute dtype and the attention math — the `q·kᵀ` scores, the
/// softmax and the `p·v` product — runs in **f32**, rounding once at the output. That is what the
/// fused attention kernels upstream's production path runs (cuDNN under autocast: bf16 operands,
/// f32 logits and softmax, one output rounding) and what the MLX twin's Metal SDPA computes; a
/// composed bf16 path that rounded the logits to bf16 before the softmax (a 0.125 ulp at a
/// 16-magnitude logit, 13 % on its probability) measures outside upstream's own bf16 distance on
/// the real DiT (sc-26235, 7.2 % vs 2.5 % of peak at 64²).
///
/// Uses materialized differentiable attention under [`gen_backend::OpMode::Composable`] or when
/// any operand is tracked on Candle's autograd tape (`any_composable`).
pub fn packed_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bounds: &[(usize, usize)],
    compute: DType,
) -> Result<Tensor> {
    let (_, h, l, d) = q.dims4()?;
    let kernel = DType::F32;
    let prep = |a: &Tensor| -> Result<Tensor> { Ok(to(&to(a, compute)?, kernel)?.contiguous()?) };
    let composable = candle_gen::candle_layers::op_mode::any_composable(&[q, k, v]);
    let (q, k, v) = (prep(q)?, prep(k)?, prep(v)?);
    let scale = 1.0 / (d as f64).sqrt();
    let one = |start: usize, end: usize| -> Result<Tensor> {
        let (q, k, v) = if start == 0 && end == l {
            (q.clone(), k.clone(), v.clone())
        } else {
            (
                q.narrow(2, start, end - start)?.contiguous()?,
                k.narrow(2, start, end - start)?.contiguous()?,
                v.narrow(2, start, end - start)?.contiguous()?,
            )
        };
        let budget = active_attention_budget();
        let o = if composable {
            // Pinned to the materialized path (SW-6130; the fused kernel has no backward).
            candle_gen::fused_attention::with_materialized_attention(|| {
                candle_gen::fused_attention::training_sdpa_budgeted_bhsd(
                    &q,
                    &k,
                    &v,
                    scale,
                    None,
                    |scores| candle_gen::candle_nn::ops::softmax(scores, D::Minus1),
                    budget,
                )
            })?
        } else {
            candle_gen::sdpa_budgeted_bhsd(&q, &k, &v, scale, None, softmax_last_dim, budget)?
        };
        Ok(to(&o, compute)?
            .transpose(1, 2)?
            .reshape((end - start, h * d))?)
    };
    let mut chunks = Vec::with_capacity(bounds.len());
    for &(start, end) in bounds {
        if end > start {
            chunks.push(one(start, end)?);
        }
    }
    match chunks.len() {
        0 => Err(Error::Msg(
            "flux3: packed attention over no tokens (every sample bound is empty)".into(),
        )),
        1 => Ok(chunks.pop().expect("one chunk")),
        _ => Ok(Tensor::cat(&chunks, 0)?),
    }
}

/// Perturbed-attention guidance over FLUX 3 packed `[1, H, L, D]` tokens:
/// for each sample `s` with `bounds[s] = (start, end)` and `image_placements[s] = (start, img_end)`,
/// `Q_image` (`start..img_end`) receives `V_image` directly, while any `[image_cond, text]` suffix
/// (`img_end..end`) runs normal SDPA over the full sample `(K[start..end], V[start..end])`.
///
/// The perturbed image rows lead each sample, so each sample is one shared call with the leading
/// [`AttnPerturbation::PagSpan`] ([`PagSpan::leading`]) over its own rows.
pub fn packed_attention_pag(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bounds: &[(usize, usize)],
    image_placements: &[(usize, usize)],
    compute: DType,
) -> Result<Tensor> {
    let (_, h, l, d) = q.dims4()?;
    let kernel = DType::F32;
    let prep = |a: &Tensor| -> Result<Tensor> { Ok(to(&to(a, compute)?, kernel)?.contiguous()?) };
    let (q, k, v) = (prep(q)?, prep(k)?, prep(v)?);
    let slice = |a: &Tensor, a_start: usize, a_end: usize| -> Result<Tensor> {
        if a_start == 0 && a_end == l {
            Ok(a.clone())
        } else {
            Ok(a.narrow(2, a_start, a_end - a_start)?.contiguous()?)
        }
    };
    let plan = AttentionPlan::budgeted(attention_budget_from_usize(active_attention_budget()));
    let mut chunks = Vec::with_capacity(bounds.len());
    for (&(start, end), &(img_start, img_end)) in bounds.iter().zip(image_placements) {
        if end <= start {
            continue;
        }
        debug_assert_eq!(img_start, start);
        let out = AttentionOp::attend(
            AttnInputs::new(
                &slice(&q, start, end)?,
                &slice(&k, start, end)?,
                &slice(&v, start, end)?,
            ),
            AttnPolicy::dense()
                .with_plan(plan)
                .with_perturbation(AttnPerturbation::PagSpan(PagSpan::leading(img_end - start))),
        )?;
        chunks.push(
            to(&out, compute)?
                .transpose(1, 2)?
                .reshape((end - start, h * d))?,
        );
    }
    match chunks.len() {
        0 => Err(Error::Msg(
            "flux3: packed attention over no tokens (every sample bound is empty)".into(),
        )),
        1 => Ok(chunks.pop().expect("one chunk")),
        _ => Ok(Tensor::cat(&chunks, 0)?),
    }
}

/// Normalized attention guidance over FLUX 3 packed `[1, H, L, D]` tokens: one shared NAG call per
/// sample bound with that sample's declared `layouts[s]` (`[image, image_cond, text, negative
/// text]`, see [`gen_model_flux3::single_stream_nag_layout`]). Operands and math follow
/// [`packed_attention`]: compute-dtype operands, f32 attention, one rounding at the output.
pub fn packed_attention_nag(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bounds: &[(usize, usize)],
    layouts: &[NagLayout],
    config: &NagConfig,
    compute: DType,
) -> Result<Tensor> {
    if layouts.len() != bounds.len() {
        return Err(Error::Msg(format!(
            "flux3: NAG needs one layout per sample bound ({} for {})",
            layouts.len(),
            bounds.len()
        )));
    }
    let (_, h, _, d) = q.dims4()?;
    let kernel = DType::F32;
    let prep = |a: &Tensor| -> Result<Tensor> { Ok(to(&to(a, compute)?, kernel)?.contiguous()?) };
    let (q, k, v) = (prep(q)?, prep(k)?, prep(v)?);
    let plan = AttentionPlan::budgeted(attention_budget_from_usize(active_attention_budget()));
    let mut chunks = Vec::with_capacity(bounds.len());
    for (&(start, end), layout) in bounds.iter().zip(layouts) {
        if end <= start {
            continue;
        }
        let narrow =
            |a: &Tensor| -> Result<Tensor> { Ok(a.narrow(2, start, end - start)?.contiguous()?) };
        let out = attend_nag(
            "flux3",
            AttnInputs::new(&narrow(&q)?, &narrow(&k)?, &narrow(&v)?)
                .with_nag(AttnNag { layout, config }),
            AttnPolicy::dense().with_plan(plan),
        )?;
        chunks.push(
            to(&out, compute)?
                .transpose(1, 2)?
                .reshape((end - start, h * d))?,
        );
    }
    match chunks.len() {
        0 => Err(Error::Msg(
            "flux3: packed attention over no tokens (every sample bound is empty)".into(),
        )),
        1 => Ok(chunks.pop().expect("one chunk")),
        _ => Ok(Tensor::cat(&chunks, 0)?),
    }
}

/// Shape check with a named error (checkpoint/config disagreement surfaces at load, by key).
pub fn expect_shape(name: &str, a: &Tensor, want: &[usize]) -> Result<()> {
    if a.dims() != want {
        return Err(Error::Msg(format!(
            "flux3: {name} has shape {:?}, the config implies {want:?}",
            a.dims()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::quantized::{GgmlDType, QTensor};
    use candle_gen::testkit::tensor_peak_rel;
    use gen_core_flux3::artifacts::NativeDitStorage;

    fn seeded(n: usize, k: usize, salt: f32) -> Tensor {
        let data: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 * 0.37 + salt).sin() * 0.8 + (i as f32 * 0.011).cos() * 0.2)
            .collect();
        Tensor::from_vec(data, (n, k), &Device::Cpu).unwrap()
    }

    fn packed(w: &Tensor, storage: NativeDitStorage, compute: DType) -> (Linear, Tensor) {
        let ggml = crate::convert::ggml_dtype(storage).unwrap();
        let q = QTensor::quantize(w, ggml).unwrap();
        let dequant = QTensor::dequantize(&q, &Device::Cpu).unwrap();
        (
            Linear::from_packed_qtensor(q, storage, compute).unwrap(),
            dequant,
        )
    }

    /// The packed GEMM is the dense GEMM over the dequantized weight up to the dynamic Q8
    /// activation quantization the GGML kernels apply — and returns the compute dtype.
    ///
    /// *Mutations that red this:* skipping the f32 widening (CPU qmatmul rejects bf16), dropping
    /// the final rounding to the compute dtype, or transposing the packed weight.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn packed_forward_matches_the_dense_dequantized_reference() {
        let (n, k) = (48, 128);
        let w = seeded(n, k, 0.3);
        let x = seeded(7, k, 1.7).reshape((1, 7, k)).unwrap();
        for storage in [NativeDitStorage::GgmlQ4_1, NativeDitStorage::GgmlQ8_0] {
            for compute in [DType::F32, DType::BF16] {
                let (linear, dequant) = packed(&w, storage, compute);
                let y = linear.forward(&x).unwrap();
                assert_eq!(y.dims(), &[1, 7, n]);
                assert_eq!(y.dtype(), compute);
                let xr = to(&x, compute).unwrap().to_dtype(DType::F32).unwrap();
                let reference = xr
                    .reshape((7, k))
                    .unwrap()
                    .matmul(&dequant.t().unwrap())
                    .unwrap()
                    .reshape((1, 7, n))
                    .unwrap();
                let err = tensor_peak_rel(&y, &reference, None);
                assert!(err < 0.02, "{storage:?}/{compute:?}: {err}");
                assert!(linear.is_quantized());
                assert!(linear.weight().is_err(), "no dequantized dense weight");
                assert_eq!(linear.out_in().unwrap(), (n, k));
            }
        }
        // Q4_1 at an odd block count is refused, never run through the paired CPU kernel.
        let odd = QTensor::quantize(&seeded(8, 96, 0.1), GgmlDType::Q4_1).unwrap();
        assert!(Linear::from_packed_qtensor(odd, NativeDitStorage::GgmlQ4_1, DType::F32).is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED nn::tests::packed_forward_matches_the_dense_dequantized_reference");
    }

    /// CUDA: the GGML Q4_1/Q8_0 packed path stays packed ON DEVICE (a `QMatMul::QTensor` with CUDA
    /// storage, never a dequantized dense weight) and matches the dense dequantized reference up to
    /// the Q8_1 activation quantization the CUDA kernels apply (same bound as the CPU test).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_packed_ggml_path_stays_packed_and_matches_the_dequantized_reference() {
        let dev = Device::new_cuda(0).expect("CUDA device 0 (CUDA_VISIBLE_DEVICES selects GPU1)");
        let (n, k) = (48, 128);
        let w = seeded(n, k, 0.3);
        let x = seeded(7, k, 1.7);
        for storage in [NativeDitStorage::GgmlQ4_1, NativeDitStorage::GgmlQ8_0] {
            let ggml = crate::convert::ggml_dtype(storage).unwrap();
            let q_cpu = QTensor::quantize(&w, ggml).unwrap();
            let dequant = QTensor::dequantize(&q_cpu, &Device::Cpu).unwrap();
            let bytes = q_cpu.data().unwrap().into_owned();
            let q_gpu = candle_gen::candle_core::quantized::ggml_file::qtensor_from_ggml(
                ggml,
                &bytes,
                vec![n, k],
                &dev,
            )
            .unwrap();
            for compute in [DType::F32, DType::BF16] {
                let linear = Linear::from_packed_qtensor(
                    candle_gen::candle_core::quantized::ggml_file::qtensor_from_ggml(
                        ggml,
                        &bytes,
                        vec![n, k],
                        &dev,
                    )
                    .unwrap(),
                    storage,
                    compute,
                )
                .unwrap();
                let Base::Ggml { matmul, device, .. } = &linear.base else {
                    panic!("packed base")
                };
                assert!(device.is_cuda());
                match matmul {
                    QMatMul::QTensor(t) => assert!(t.device().is_cuda(), "packed codes on device"),
                    _ => panic!("{storage:?}: the packed path must not hold a dense weight"),
                }
                let y = linear
                    .forward(&x.to_device(&dev).unwrap())
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .unwrap();
                assert_eq!(y.dtype(), compute);
                let xr = to(&x, compute).unwrap().to_dtype(DType::F32).unwrap();
                let reference = xr.matmul(&dequant.t().unwrap()).unwrap();
                let err = tensor_peak_rel(&y, &reference, None);
                eprintln!("cuda {storage:?}/{compute:?}: peak-relative error {err:e}");
                assert!(err < 0.02, "{storage:?}/{compute:?}: {err}");
            }
            drop(q_gpu);
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED nn::tests::cuda_packed_ggml_path_stays_packed_and_matches_the_dequantized_reference");
    }

    /// The f32 widening is per planned launch: each chunk's f32 storage holds exactly its own
    /// `len · k` elements, so the priced per-row transient is the real one.
    ///
    /// *Mutation that reds this:* widening the whole `[rows, k]` input before narrowing (each
    /// chunk would then be a view over full-size f32 storage).
    #[test]
    fn packed_chunks_widen_only_their_own_rows() {
        let k = 64;
        let x = seeded(10, k, 2.1).to_dtype(DType::BF16).unwrap();
        for (start, len) in [(0, 3), (3, 3), (9, 1), (0, 10)] {
            let chunk = widened_chunk(&x, start, len).unwrap();
            assert_eq!(chunk.dims(), &[len, k]);
            assert_eq!(chunk.dtype(), DType::F32);
            let (storage, _) = chunk.storage_and_layout();
            let elements = match &*storage {
                candle_gen::candle_core::Storage::Cpu(cpu) => cpu.as_slice::<f32>().unwrap().len(),
                _ => unreachable!("CPU test"),
            };
            assert_eq!(
                elements,
                len * k,
                "chunk {start}+{len}: f32 copy is per chunk"
            );
        }
    }

    /// Row chunking changes no bit: every row's activation quantization is independent.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn row_chunked_packed_forward_is_bit_identical() {
        let w = seeded(32, 64, 0.9);
        let x = seeded(10, 64, 2.1);
        for storage in [NativeDitStorage::GgmlQ4_1, NativeDitStorage::GgmlQ8_0] {
            let (linear, _) = packed(&w, storage, DType::F32);
            let Base::Ggml { matmul, .. } = &linear.base else {
                panic!("packed base")
            };
            let per_row =
                gen_core_flux3::packed_gemm::transient_bytes_per_row(storage, 64, 32, 4).unwrap();
            let whole = packed_forward(matmul, storage, &x, 32, DType::F32, u64::MAX).unwrap();
            let chunked = packed_forward(matmul, storage, &x, 32, DType::F32, per_row * 3).unwrap();
            let a = whole.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let b = chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(a, b);
            assert!(packed_forward(matmul, storage, &x, 32, DType::F32, per_row - 1).is_err());
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED nn::tests::row_chunked_packed_forward_is_bit_identical");
    }

    /// LoRA on a packed base is an additive residual over the strict packed output; the base is
    /// never folded, dequantized or trained.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn lora_on_a_packed_base_is_an_exact_additive_residual() {
        let (n, k, r) = (32, 64, 4);
        let w = seeded(n, k, 0.5);
        let x = seeded(3, k, 0.2);
        let down = seeded(r, k, 3.3);
        let up = seeded(n, r, 4.4);
        let (mut linear, _) = packed(&w, NativeDitStorage::GgmlQ8_0, DType::F32);
        let base = linear.forward(&x).unwrap();
        linear.push_lora(down.clone(), up.clone(), 0.75).unwrap();
        let adapted = linear.forward(&x).unwrap();
        let residual = (x
            .matmul(&down.t().unwrap())
            .unwrap()
            .matmul(&up.t().unwrap())
            .unwrap()
            * 0.75)
            .unwrap();
        let want = (&base + &residual).unwrap();
        assert!(tensor_peak_rel(&adapted, &want, None) < 1e-5);
        assert!(linear.is_quantized(), "the base stays packed");
        assert!(matches!(
            linear.push_trainable_lora(down, up, 1.0),
            Err(Error::Unsupported(_))
        ));
        assert!(linear
            .push_lora(seeded(r, k + 32, 0.0), seeded(n, r, 0.0), 1.0)
            .is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED nn::tests::lora_on_a_packed_base_is_an_exact_additive_residual");
    }

    /// Source guard (sc-26241): nothing in this workspace may flip candle's global DMMV switch
    /// (`FORCE_DMMV` dequantizes whole weights on CUDA) or route a FLUX3 packed weight through a
    /// constructor that honours `CANDLE_DEQUANTIZE_ALL`. The pieces are joined at run time so this
    /// test's own source never matches.
    #[test]
    fn no_dmmv_switch_or_dequantizing_qmatmul_constructor_is_reachable() {
        let force = ["set_force", "_dmmv("].concat();
        let env = ["CANDLE_DEQUANTIZE", "_ALL"].concat();
        let banned_here = [
            ["QMatMul::from", "_arc("].concat(),
            ["QMatMul::from", "_qtensor("].concat(),
            [".dequantize", "("].concat(),
            [".dequantize_f16", "("].concat(),
            [".forward_via", "_f16("].concat(),
        ];
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let mut stack = vec![crates.clone()];
        let mut scanned = 0;
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                let name = path.file_name().unwrap().to_string_lossy().to_string();
                if path.is_dir() {
                    if name != "vendor" && name != "target" && !name.starts_with('.') {
                        stack.push(path);
                    }
                } else if name.ends_with(".rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    scanned += 1;
                    assert!(
                        !text.contains(&force),
                        "{} flips FORCE_DMMV",
                        path.display()
                    );
                    assert!(
                        !text.contains(&format!("set_var(\"{env}")),
                        "{} sets {env}",
                        path.display()
                    );
                }
            }
        }
        assert!(scanned > 100, "the scan must cover the workspace crates");
        let own = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for entry in std::fs::read_dir(&own).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                for banned in &banned_here {
                    assert!(
                        !text.contains(banned.as_str()),
                        "{} uses {banned}",
                        path.display()
                    );
                }
            }
        }
    }

    #[test]
    fn promotion_follows_torch() {
        let dev = Device::Cpu;
        let a = Tensor::new(&[1f32, 2.0], &dev).unwrap();
        let b = a.to_dtype(DType::BF16).unwrap();
        assert_eq!(add(&a, &b).unwrap().dtype(), DType::F32);
        assert_eq!(add(&b, &b).unwrap().dtype(), DType::BF16);
        assert_eq!(cat(&[&b, &a], 0).unwrap().dtype(), DType::F32);
        assert_eq!(mul(&b, &b).unwrap().dtype(), DType::BF16);
    }

    /// `layer_norm_f32` is torch's `F.layer_norm` (biased variance, eps inside the sqrt) and
    /// returns f32 whatever it was given.
    #[test]
    fn layer_norm_is_torch_layer_norm_in_f32() {
        let dev = Device::Cpu;
        let x = Tensor::new(&[[1f32, 2.0, 4.0, 7.0]], &dev).unwrap();
        let y = layer_norm_f32(&x.to_dtype(DType::BF16).unwrap()).unwrap();
        assert_eq!(y.dtype(), DType::F32);
        let got = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // mean 3.5, biased var 5.25
        let want: Vec<f32> = [1f32, 2.0, 4.0, 7.0]
            .iter()
            .map(|v| (v - 3.5) / (5.25f32 + 1e-6).sqrt())
            .collect();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "{got:?} vs {want:?}");
        }
    }

    /// `(1 + scale)` is formed in the modulation's dtype: under bf16 it rounds there, which is
    /// visible against the f32 form for a scale below bf16's resolution at 1.
    #[test]
    fn one_plus_scale_rounds_in_the_modulation_dtype() {
        let dev = Device::Cpu;
        let x = Tensor::new(&[[1f32, -1.0]], &dev).unwrap();
        let shift = Tensor::zeros((1, 2), DType::BF16, &dev).unwrap();
        let scale = Tensor::new(&[[0.001f32, 0.001]], &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let out = layernorm_modulation(&x, &scale, &shift).unwrap();
        assert_eq!(out.dtype(), DType::F32);
        let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // bf16(1 + 0.001) == 1.0 exactly (bf16 has 8 significand bits), so the norm is unscaled.
        let norm = layer_norm_f32(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got, norm);
    }

    #[test]
    fn rope_at_position_zero_is_identity_and_rotates_elsewhere() {
        let dev = Device::Cpu;
        let ids = [[0.0f32, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let rope = Rope::new(&ids, &[2, 2, 2, 2], 10_000.0, &dev).unwrap();
        let scale = Tensor::ones(8, DType::F32, &dev).unwrap();
        let x = Tensor::new(&[1f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], &dev)
            .unwrap()
            .reshape((1, 1, 1, 8))
            .unwrap();
        let x2 = Tensor::cat(&[&x, &x], 2).unwrap();
        let y = rmsnorm_rope(&x2, &scale, &rope).unwrap();
        let rows = y.reshape((2, 8)).unwrap().to_vec2::<f32>().unwrap();
        // RMS of [1,0,1,0,1,0,1,0] is sqrt(0.5): every odd slot is 0 at position 0.
        let r = (0.5f32).sqrt().recip();
        for (i, v) in rows[0].iter().enumerate() {
            let want = if i % 2 == 0 { r } else { 0.0 };
            assert!((v - want).abs() < 1e-5, "{:?}", rows[0]);
        }
        // Position 1 on the last axis rotates the last axis's pair (slots 6, 7) by 1 rad.
        assert!((rows[1][6] - r * 1f32.cos()).abs() < 1e-5);
        assert!((rows[1][7] - r * 1f32.sin()).abs() < 1e-5);
        assert!((rows[1][0] - r).abs() < 1e-5, "other axes stay at 0");
    }

    /// Per-sample bounds: a token never attends across its bound.
    ///
    /// *Mutation that reds this:* attending over the whole packed stream.
    #[test]
    fn packed_attention_is_per_sample() {
        let dev = Device::Cpu;
        let n = 4;
        let data: Vec<f32> = (0..n * 2).map(|i| (i as f32 * 0.7).sin()).collect();
        let q = Tensor::from_vec(data.clone(), (1, 1, n, 2), &dev).unwrap();
        let k =
            Tensor::from_vec(data.iter().map(|v| v * 1.3).collect(), (1, 1, n, 2), &dev).unwrap();
        let v = Tensor::from_vec(
            data.iter().map(|v| v * 0.5 + 1.0).collect(),
            (1, 1, n, 2),
            &dev,
        )
        .unwrap();
        let split = packed_attention(&q, &k, &v, &[(0, 2), (2, 4)], DType::F32).unwrap();
        let whole = packed_attention(&q, &k, &v, &[(0, 4)], DType::F32).unwrap();
        assert_eq!(split.dims(), &[4, 2]);
        let first_alone = packed_attention(
            &q.narrow(2, 0, 2).unwrap(),
            &k.narrow(2, 0, 2).unwrap(),
            &v.narrow(2, 0, 2).unwrap(),
            &[(0, 2)],
            DType::F32,
        )
        .unwrap();
        let d = (split.narrow(0, 0, 2).unwrap() - &first_alone)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(d < 1e-6, "sample 0 is the standalone attention ({d})");
        let diff = (&split - &whole)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff > 1e-3, "the bounds must change the result ({diff})");
        assert!(matches!(
            packed_attention(&q, &k, &v, &[(1, 1)], DType::F32),
            Err(Error::Msg(_))
        ));
    }

    /// The private FLUX 3 PAG split this crate carried before SW-7518, kept verbatim as the oracle
    /// of the shared [`AttnPerturbation::PagPrefix`] composition that replaced it.
    fn retired_pag_split(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bounds: &[(usize, usize)],
        image_placements: &[(usize, usize)],
        compute: DType,
    ) -> Result<Tensor> {
        let (_, h, l, d) = q.dims4()?;
        let kernel = DType::F32;
        let prep =
            |a: &Tensor| -> Result<Tensor> { Ok(to(&to(a, compute)?, kernel)?.contiguous()?) };
        let (q, k, v_f32) = (prep(q)?, prep(k)?, prep(v)?);
        let v_compute = to(v, compute)?;
        let scale = 1.0 / (d as f64).sqrt();
        let slice = |a: &Tensor, a_start: usize, a_end: usize| -> Result<Tensor> {
            if a_start == 0 && a_end == l {
                Ok(a.clone())
            } else {
                Ok(a.narrow(2, a_start, a_end - a_start)?.contiguous()?)
            }
        };
        let mut chunks = Vec::with_capacity(bounds.len());
        for (&(start, end), &(_, img_end)) in bounds.iter().zip(image_placements) {
            if end <= start {
                continue;
            }
            let img_len = img_end - start;
            let out_img = slice(&v_compute, start, img_end)?
                .transpose(1, 2)?
                .reshape((img_len, h * d))?;
            if end > img_end {
                let out_suffix = candle_gen::sdpa_budgeted_bhsd(
                    &slice(&q, img_end, end)?,
                    &slice(&k, start, end)?,
                    &slice(&v_f32, start, end)?,
                    scale,
                    None,
                    softmax_last_dim,
                    active_attention_budget(),
                )?;
                let out_suffix = to(&out_suffix, compute)?
                    .transpose(1, 2)?
                    .reshape((end - img_end, h * d))?;
                chunks.push(Tensor::cat(&[&out_img, &out_suffix], 0)?);
            } else {
                chunks.push(out_img);
            }
        }
        Ok(Tensor::cat(&chunks, 0)?)
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    #[test]
    fn shared_pag_prefix_is_bit_identical_to_the_retired_private_split() {
        let (h, l, d) = (2usize, 12usize, 16usize);
        let q = seeded(h * l, d, 0.2).reshape((1, h, l, d)).unwrap();
        let k = seeded(h * l, d, 0.8).reshape((1, h, l, d)).unwrap();
        let v = seeded(h * l, d, 1.5).reshape((1, h, l, d)).unwrap();
        // Single stream (image then [image_cond, text]), an empty sample, and the early image
        // blocks (the whole sample perturbed).
        type Bounds<'a> = &'a [(usize, usize)];
        let cases: [(Bounds, Bounds); 3] = [
            (&[(0, 7), (7, 12)], &[(0, 3), (7, 9)]),
            (&[(0, 5), (5, 5), (5, 12)], &[(0, 2), (5, 5), (5, 12)]),
            (&[(0, 6), (6, 12)], &[(0, 6), (6, 12)]),
        ];
        for compute in [DType::F32, DType::BF16] {
            for budget in [None, Some(7)] {
                for (bounds, placements) in cases {
                    let (retired, shared) = with_attention_budget(budget, || {
                        (
                            retired_pag_split(&q, &k, &v, bounds, placements, compute).unwrap(),
                            packed_attention_pag(&q, &k, &v, bounds, placements, compute).unwrap(),
                        )
                    });
                    assert_eq!(retired.dims(), shared.dims());
                    assert_eq!(retired.dtype(), shared.dtype());
                    assert_eq!(
                        bits(&retired),
                        bits(&shared),
                        "{compute:?} {budget:?} {bounds:?}"
                    );
                }
            }
        }
    }

    /// The SW-7518 composition this crate carried until SW-F405 (the image rows through
    /// [`AttnPerturbation::PagPrefix`] with an empty prefix, the `[image_cond, text]` rows through
    /// a family SDPA call), kept verbatim as the oracle of the single shared leading-span call.
    fn retired_pag_prefix_composition(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bounds: &[(usize, usize)],
        image_placements: &[(usize, usize)],
        compute: DType,
    ) -> Result<Tensor> {
        let (_, h, l, d) = q.dims4()?;
        let kernel = DType::F32;
        let prep =
            |a: &Tensor| -> Result<Tensor> { Ok(to(&to(a, compute)?, kernel)?.contiguous()?) };
        let (q, k, v) = (prep(q)?, prep(k)?, prep(v)?);
        let scale = 1.0 / (d as f64).sqrt();
        let slice = |a: &Tensor, a_start: usize, a_end: usize| -> Result<Tensor> {
            if a_start == 0 && a_end == l {
                Ok(a.clone())
            } else {
                Ok(a.narrow(2, a_start, a_end - a_start)?.contiguous()?)
            }
        };
        let mut chunks = Vec::with_capacity(bounds.len());
        for (&(start, end), &(img_start, img_end)) in bounds.iter().zip(image_placements) {
            if end <= start {
                continue;
            }
            debug_assert_eq!(img_start, start);
            let img_len = img_end - start;
            let out_img = AttentionOp::attend(
                AttnInputs::new(
                    &slice(&q, start, img_end)?,
                    &slice(&k, start, img_end)?,
                    &slice(&v, start, img_end)?,
                ),
                AttnPolicy::dense()
                    .with_perturbation(AttnPerturbation::PagPrefix { prefix_len: 0 }),
            )?;
            let out_img = to(&out_img, compute)?
                .transpose(1, 2)?
                .reshape((img_len, h * d))?;
            if end > img_end {
                let q_suffix = slice(&q, img_end, end)?;
                let k_sample = slice(&k, start, end)?;
                let v_sample = slice(&v, start, end)?;
                let out_suffix = candle_gen::sdpa_budgeted_bhsd(
                    &q_suffix,
                    &k_sample,
                    &v_sample,
                    scale,
                    None,
                    softmax_last_dim,
                    active_attention_budget(),
                )?;
                let out_suffix = to(&out_suffix, compute)?
                    .transpose(1, 2)?
                    .reshape((end - img_end, h * d))?;
                chunks.push(Tensor::cat(&[&out_img, &out_suffix], 0)?);
            } else {
                chunks.push(out_img);
            }
        }
        match chunks.len() {
            0 => Err(Error::Msg(
                "flux3: packed attention over no tokens (every sample bound is empty)".into(),
            )),
            1 => Ok(chunks.pop().expect("one chunk")),
            _ => Ok(Tensor::cat(&chunks, 0)?),
        }
    }

    /// One shared [`PagSpan::leading`] call per sample is bit-identical to the retired two-call
    /// composition: single stream, an empty sample, a sample with no image rows, and the early
    /// image blocks (the whole sample perturbed), in F32 and BF16 compute, unbounded and
    /// query-chunked.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition() {
        let (h, l, d) = (2usize, 12usize, 16usize);
        let q = seeded(h * l, d, 0.3).reshape((1, h, l, d)).unwrap();
        let k = seeded(h * l, d, 0.7).reshape((1, h, l, d)).unwrap();
        let v = seeded(h * l, d, 1.1).reshape((1, h, l, d)).unwrap();
        type Bounds<'a> = &'a [(usize, usize)];
        let cases: [(Bounds, Bounds); 4] = [
            (&[(0, 7), (7, 12)], &[(0, 3), (7, 9)]),
            (&[(0, 5), (5, 5), (5, 12)], &[(0, 2), (5, 5), (5, 12)]),
            (&[(0, 4), (4, 12)], &[(0, 0), (4, 10)]),
            (&[(0, 6), (6, 12)], &[(0, 6), (6, 12)]),
        ];
        for compute in [DType::F32, DType::BF16] {
            for budget in [None, Some(7)] {
                for (bounds, placements) in cases {
                    let (retired, shared) = with_attention_budget(budget, || {
                        (
                            retired_pag_prefix_composition(&q, &k, &v, bounds, placements, compute)
                                .unwrap(),
                            __model_proof_output!(packed_attention_pag(
                                &q, &k, &v, bounds, placements, compute
                            ))
                            .unwrap(),
                        )
                    });
                    let case = format!("{compute:?} {budget:?} {bounds:?} {placements:?}");
                    assert_eq!(retired.dims(), shared.dims(), "{case}");
                    assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                    assert_eq!(bits(&retired), bits(&shared), "{case}");
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED nn::tests::shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition"
        );
    }

    #[test]
    fn packed_attention_nag_guides_only_image_rows_and_references_reach_both_branches() {
        use candle_gen::gen_core::nag::NagSpan;
        // Two samples: [image 3, image_cond 2, text 2, negative 2] and [image 2, text 2, negative 1].
        let (h, l, d) = (2usize, 14usize, 8usize);
        let q = seeded(h * l, d, 0.3).reshape((1, h, l, d)).unwrap();
        let k = seeded(h * l, d, 0.9).reshape((1, h, l, d)).unwrap();
        let v = seeded(h * l, d, 1.7).reshape((1, h, l, d)).unwrap();
        let bounds = [(0, 9), (9, 14)];
        let layouts = [
            NagLayout::joint([
                NagSpan::target(3),
                NagSpan::shared(2),
                NagSpan::positive(2),
                NagSpan::negative(2),
            ])
            .unwrap(),
            NagLayout::joint([
                NagSpan::target(2),
                NagSpan::positive(2),
                NagSpan::negative(1),
            ])
            .unwrap(),
        ];
        let config = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let guided =
            packed_attention_nag(&q, &k, &v, &bounds, &layouts, &config, DType::F32).unwrap();
        assert_eq!(guided.dims(), &[l, h * d]);
        // Each branch alone: a sample's rows without the other prompt.
        let rows = |t: &Tensor, idx: &[usize]| {
            let idx = Tensor::new(
                idx.iter().map(|&i| i as u32).collect::<Vec<_>>(),
                &Device::Cpu,
            )
            .unwrap();
            t.index_select(&idx, 2).unwrap()
        };
        let branch = |idx: &[usize]| {
            packed_attention(
                &rows(&q, idx),
                &rows(&k, idx),
                &rows(&v, idx),
                &[(0, idx.len())],
                DType::F32,
            )
            .unwrap()
        };
        let max_diff = |a: &Tensor, b: &Tensor| {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        // Sample 0: positive branch [image, image_cond, text], negative branch [image, image_cond,
        // negative] (the reference rows are keys of both).
        let positive = branch(&[0, 1, 2, 3, 4, 5, 6]);
        let negative = branch(&[0, 1, 2, 3, 4, 7, 8]);
        // Reference and positive-text rows are the positive branch's; negative rows the negative's.
        assert!(
            max_diff(
                &guided.narrow(0, 3, 4).unwrap(),
                &positive.narrow(0, 3, 4).unwrap()
            ) < 1e-5
        );
        assert!(
            max_diff(
                &guided.narrow(0, 7, 2).unwrap(),
                &negative.narrow(0, 5, 2).unwrap()
            ) < 1e-5
        );
        // Only the image rows are guided.
        assert!(
            max_diff(
                &guided.narrow(0, 0, 3).unwrap(),
                &positive.narrow(0, 0, 3).unwrap()
            ) > 1e-4
        );
        // Sample 1 never sees sample 0.
        let positive1 = branch(&[9, 10, 11, 12]);
        assert!(
            max_diff(
                &guided.narrow(0, 11, 2).unwrap(),
                &positive1.narrow(0, 2, 2).unwrap()
            ) < 1e-5
        );
        // One layout per bound.
        assert!(
            packed_attention_nag(&q, &k, &v, &bounds, &layouts[..1], &config, DType::F32).is_err()
        );
    }

    #[test]
    fn packed_attention_pag_perturbs_only_leading_image_tokens_per_sample() {
        let (h, l, d) = (2usize, 9usize, 4usize);
        let q = seeded(h * l, d, 0.2).reshape((1, h, l, d)).unwrap();
        let k = seeded(h * l, d, 0.8).reshape((1, h, l, d)).unwrap();
        let v = seeded(h * l, d, 1.5).reshape((1, h, l, d)).unwrap();
        let bounds = [(0, 5), (5, 9)];
        let placements = [(0, 2), (5, 7)];

        let full = packed_attention(&q, &k, &v, &bounds, DType::F32).unwrap();
        let pag = packed_attention_pag(&q, &k, &v, &bounds, &placements, DType::F32).unwrap();
        let v_lhd = v.transpose(1, 2).unwrap().reshape((l, h * d)).unwrap();

        for (start, len) in [(0usize, 2usize), (5, 2)] {
            assert_eq!(
                pag.narrow(0, start, len)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                v_lhd
                    .narrow(0, start, len)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            );
        }
        for (start, len) in [(2usize, 3usize), (7, 2)] {
            let diff = (&pag.narrow(0, start, len).unwrap() - &full.narrow(0, start, len).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                diff < 1e-6,
                "suffix SDPA mismatch at {start}..{}: {diff}",
                start + len
            );
        }

        let early = packed_attention_pag(&q, &k, &v, &bounds, &bounds, DType::F32).unwrap();
        assert_eq!(
            early.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            v_lhd.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
}

/// SW-6129: the rotation of `rmsnorm_rope` is the shared `candle_gen::rope::apply_rope`.
#[cfg(test)]
mod sw6129_rope_route_tests {
    use super::*;

    /// Deterministic xorshift values in [-2, 2) (no device RNG).
    fn values(dims: &[usize], seed: u64, device: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0) as f32
            })
            .collect();
        Tensor::from_vec(v, dims, device).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The former private inference `rmsnorm_rope`, verbatim.
    fn former_rmsnorm_rope(x: &Tensor, scale: &Tensor, rope: &Rope) -> Tensor {
        let (b, h, l, d) = x.dims4().unwrap();
        let pairs = d / 2;
        let xf = to(x, DType::F32).unwrap().contiguous().unwrap();
        let normed = candle_gen::candle_nn::ops::rms_norm(&xf, scale, RMS_EPS).unwrap();
        let xr = normed.reshape((b, h, l, pairs, 2)).unwrap();
        let re = xr.narrow(4, 0, 1).unwrap().squeeze(4).unwrap();
        let im = xr.narrow(4, 1, 1).unwrap().squeeze(4).unwrap();
        let cos = rope.cos.reshape((1, 1, l, pairs)).unwrap();
        let sin = rope.sin.reshape((1, 1, l, pairs)).unwrap();
        let out_re = re
            .broadcast_mul(&cos)
            .unwrap()
            .sub(&im.broadcast_mul(&sin).unwrap())
            .unwrap();
        let out_im = re
            .broadcast_mul(&sin)
            .unwrap()
            .add(&im.broadcast_mul(&cos).unwrap())
            .unwrap();
        let out = Tensor::stack(&[out_re, out_im], 4)
            .unwrap()
            .reshape((b, h, l, d))
            .unwrap();
        to(&out, x.dtype()).unwrap()
    }

    fn ids(n: usize) -> Vec<[f32; 4]> {
        (0..n)
            .map(|i| [0.0, (i / 5) as f32, (i % 5) as f32, 0.0])
            .collect()
    }

    /// The shared route equals the former inference chain bit for bit on CPU in f32 / bf16 / f16.
    #[test]
    fn shared_rope_route_matches_the_former_private_chain() {
        let dev = Device::Cpu;
        let rope = Rope::new(&ids(15), &[32, 32, 32, 32], 2000.0, &dev).unwrap();
        let scale = (values(&[128], 9, &dev) * 0.1).unwrap();
        let x32 = values(&[2, 3, 15, 128], 7, &dev);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dtype).unwrap();
            let got = rmsnorm_rope(&x, &scale, &rope).unwrap();
            assert_eq!(got.dtype(), dtype);
            assert_eq!(
                bits(&got),
                bits(&former_rmsnorm_rope(&x, &scale, &rope)),
                "{dtype:?}"
            );
        }
    }

    /// SW-6129 CUDA smoke: flux3 rmsnorm_rope (bf16, [1,24,4608,128]) on CUDA device 0 takes the fused strided RoPE (every call counted
    /// `fused`) and is bit-identical to the same call with the kernel switch off (the shared
    /// reference chain) — the bf16 / production-dtype run the CPU goldens cannot see.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ROPE_PATH.guard(Some(true));
        // 512 text + 64x64 image tokens, 24 heads x 128, bf16 q/k, f32 gain.
        let rope = Rope::new(&ids(512 + 4096), &[32, 32, 32, 32], 2000.0, &dev).unwrap();
        let scale = (values(&[128], 9, &dev) * 0.1).unwrap();
        let q = values(&[1, 24, 512 + 4096, 128], 3, &dev)
            .to_dtype(DType::BF16)
            .unwrap();
        let k = values(&[1, 24, 512 + 4096, 128], 4, &dev)
            .to_dtype(DType::BF16)
            .unwrap();
        let run = || {
            Tensor::cat(
                &[
                    rmsnorm_rope(&q, &scale, &rope).unwrap(),
                    rmsnorm_rope(&k, &scale, &rope).unwrap(),
                ],
                0,
            )
            .unwrap()
        };
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let fused = run();
        let on = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (2, 0), "{on}");
        ROPE_PATH.set_enabled(Some(false));
        let start = ROPE_PATH.thread_counts();
        let reference = run();
        let off = ROPE_PATH.thread_counts().since(&start);
        assert_eq!(off.reference_for("disabled"), 2, "{off}");
        ROPE_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!("flux3 rmsnorm_rope (bf16, [1,24,4608,128]): {mismatches} of {} elements differ; on {on}, off {off}", f.len());
        assert_eq!(mismatches, 0);
    }
}

/// SW-6129: `layernorm_modulation` is the shared fused composable-chain AdaLN.
#[cfg(test)]
mod sw6129_adaln_route_tests {
    use super::*;

    /// Deterministic xorshift values in `[-amp, amp) + bias` (no device RNG).
    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, device: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp + bias
            })
            .collect();
        Tensor::from_vec(v, dims, device).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// Runs `run` with the fused AdaLN switch on, then off; asserts `calls` fused calls on, the
    /// same number of `disabled` references off, and bitwise-identical outputs; prints `what`.
    #[cfg(feature = "cuda")]
    fn assert_fused_and_bit_identical(what: &str, calls: u64, run: &dyn Fn() -> Tensor) {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let fused = run();
        let on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (calls, 0), "{what}: {on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let reference = run();
        let off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(off.reference_for("disabled"), calls, "{what}: {off}");
        ADALN_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "{what}: {mismatches} of {} elements differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0, "{what}");
    }

    /// The former `layernorm_modulation`, verbatim.
    fn former(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Tensor {
        let one_plus = (scale + 1.0).unwrap();
        let norm = layer_norm_f32(x).unwrap();
        add(&mul(&norm, &one_plus).unwrap(), shift).unwrap()
    }

    /// CPU: bit-identical to the former chain (torch weak-scalar `1 + scale` in the modulation
    /// dtype, f32 norm, promoting multiply / add) for f32 / bf16 / f16 tokens and modulation,
    /// per-token `[N, D]` and shared `[1, D]` rows, FLUX.3's hidden 3072.
    #[test]
    fn fused_layernorm_modulation_matches_the_former_chain() {
        let dev = Device::Cpu;
        let d = 3072;
        let x32 = values(&[40, d], 3, 3.0, 0.4, &dev);
        for xd in [DType::F32, DType::BF16, DType::F16] {
            for md in [DType::F32, DType::BF16, DType::F16] {
                for rows in [1usize, 40] {
                    let x = x32.to_dtype(xd).unwrap();
                    let scale = values(&[rows, d], 5, 0.5, 0.0, &dev).to_dtype(md).unwrap();
                    let shift = values(&[rows, d], 7, 0.5, 0.0, &dev).to_dtype(md).unwrap();
                    let got = layernorm_modulation(&x, &scale, &shift).unwrap();
                    let want = former(&x, &scale, &shift);
                    assert_eq!(got.dtype(), want.dtype());
                    assert_eq!(bits(&got), bits(&want), "x {xd:?} mod {md:?} rows {rows}");
                }
            }
        }
    }

    /// SW-6129 CUDA smoke: FLUX.3 `layernorm_modulation` on bf16 1024^2 tokens `[4608, 3072]`
    /// with bf16 per-token and shared modulation rows is fused (2 calls) and bit-identical to the
    /// switch-off chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        let dev = Device::new_cuda(0).unwrap();
        let d = 3072;
        let bf = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
        let x = bf(values(&[4608, d], 11, 3.0, 0.3, &dev));
        let per_token = (
            bf(values(&[4608, d], 12, 0.5, 0.0, &dev)),
            bf(values(&[4608, d], 13, 0.5, 0.0, &dev)),
        );
        let shared = (
            bf(values(&[1, d], 14, 0.5, 0.0, &dev)),
            bf(values(&[1, d], 15, 0.5, 0.0, &dev)),
        );
        assert_fused_and_bit_identical(
            "flux3 layernorm_modulation (bf16 [4608,3072], per-token + shared rows)",
            2,
            &|| {
                let a = layernorm_modulation(&x, &per_token.0, &per_token.1).unwrap();
                let b = layernorm_modulation(&x, &shared.0, &shared.1).unwrap();
                Tensor::cat(&[&a, &b], 0).unwrap()
            },
        );
    }
}

/// SW-7436: QLoRA 1-block-window host offload / device restage on `Base::Ggml` +
/// `AdaptLinear::for_external_base` must preserve `Var::id()` and never call
/// `AdaptLinear::migrate_frozen_base` on the external adapter.
#[cfg(test)]
mod sw7436_qlora_ggml_swap_tests {
    use super::*;
    use candle_gen::candle_core::quantized::{GgmlDType, QTensor};
    use candle_gen::candle_core::Var;
    use gen_core_flux3::artifacts::NativeDitStorage;

    #[test]
    fn ggml_external_adapter_swap_preserves_var_ids_without_external_migration() {
        let dev = Device::Cpu;
        let dense = Tensor::zeros((4, 32), DType::F32, &dev).unwrap();
        let qt = QTensor::quantize(&dense, GgmlDType::Q8_0).unwrap();
        let mut linear =
            Linear::from_packed_qtensor(qt, NativeDitStorage::GgmlQ8_0, DType::F32).unwrap();

        let down = Var::zeros((2, 32), DType::F32, &dev).unwrap();
        let up = Var::zeros((4, 2), DType::F32, &dev).unwrap();
        let expected_ids = vec![(down.as_tensor().id(), up.as_tensor().id())];
        linear
            .push_trainable_lora_with_qlora(
                down.as_tensor().clone(),
                up.as_tensor().clone(),
                1.0,
                true,
            )
            .unwrap();
        assert_eq!(
            linear
                .adapted
                .as_ref()
                .and_then(|a| a.external_base_compute_dtype()),
            Some(DType::F32)
        );
        let bytes_before = linear.base_weight_bytes();
        assert!(bytes_before > 0);

        linear.offload_frozen_base_to_host().unwrap();
        assert_eq!(
            linear.adapted.as_ref().unwrap().trainable_lora_ids(),
            expected_ids
        );
        let staged = linear.copy_base_to_device(&dev).unwrap();
        assert_eq!(staged.base_weight_bytes(), bytes_before);
        assert_eq!(
            staged.adapted.as_ref().unwrap().trainable_lora_ids(),
            expected_ids
        );
    }

    #[cfg(any(feature = "metal", feature = "cuda"))]
    #[test]
    fn ggml_external_adapter_skips_migrate_frozen_base_across_devices() {
        let accel = {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).ok()
            }
            #[cfg(all(not(feature = "cuda"), feature = "metal"))]
            {
                Device::new_metal(0).ok()
            }
        };
        let Some(accel) = accel else {
            return;
        };
        let dense = Tensor::zeros((4, 32), DType::F32, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&dense, GgmlDType::Q8_0).unwrap();
        let mut linear =
            Linear::from_packed_qtensor(qt, NativeDitStorage::GgmlQ8_0, DType::F32).unwrap();

        let down = Var::zeros((2, 32), DType::F32, &accel).unwrap();
        let up = Var::zeros((4, 2), DType::F32, &accel).unwrap();
        let expected_ids = vec![(down.as_tensor().id(), up.as_tensor().id())];
        let mut ext =
            candle_gen::quant::AdaptLinear::for_external_base(32, 4, DType::F32, &accel).unwrap();
        ext.push_trainable_lora(down.as_tensor().clone(), up.as_tensor().clone(), 1.0);
        // Sanity check: calling migrate_frozen_base directly on `Base::External { device: accel }`
        // toward CPU MUST refuse.
        assert!(ext.offload_frozen_base_to_host().is_err());
        assert!(ext.copy_base_to_device(&Device::Cpu).is_err());
        linear.adapted = Some(ext);

        // `Linear::offload_frozen_base_to_host` and `Linear::copy_base_to_device` must NOT call
        // `migrate_frozen_base` on the external adapter and must preserve `Var::id()`.
        linear.offload_frozen_base_to_host().unwrap();
        assert_eq!(
            linear.adapted.as_ref().unwrap().trainable_lora_ids(),
            expected_ids
        );
        let staged_cpu = linear.copy_base_to_device(&Device::Cpu).unwrap();
        assert_eq!(
            staged_cpu.adapted.as_ref().unwrap().trainable_lora_ids(),
            expected_ids
        );
    }
}
