//! Prepared inference-only PEFT factors. The owner computes each base projection in its
//! native representation, then adds the residual before consuming the projection's output.
use crate::candle_layers::adapt::{effective_lora_dtype, scaled_lora};
use crate::error::{Error, Result};
use crate::primitives::projection::{Products, WeightCensus};
use candle_core::{DType, Tensor};
use candle_quant_kernels::{IndexedExperts, MoeRows};

pub(crate) struct LinearFactors {
    a: Tensor,
    b: Tensor,
    scale: f64,
}

impl LinearFactors {
    pub fn new(a: &Tensor, b: &Tensor, compute: DType, scale: f64) -> Result<Self> {
        let dtype = effective_lora_dtype(compute, a.dtype(), b.dtype());
        Ok(Self {
            a: a.t()?.to_dtype(dtype)?.contiguous()?,
            b: b.t()?.to_dtype(dtype)?.contiguous()?,
            scale,
        })
    }

    fn add(&self, x: &Tensor, base: Tensor) -> Result<Tensor> {
        let residual = scaled_lora(x, &self.a, &self.b, self.scale)?;
        Ok((&base + residual.to_dtype(base.dtype())?)?)
    }

    fn record(&self, census: &mut WeightCensus) {
        census.record_tensor(&self.a);
        census.record_tensor(&self.b);
    }
}

/// Hand the base product, `A x`, the residual and the output of `run` to the NVFP4 LoRA layer check.
#[cfg(all(test, feature = "model-inference-proof"))]
fn observed_peft(
    target: (usize, core_llm::adapter::glimmer::Projection),
    products: Products,
    base: &Tensor,
    run: impl FnOnce() -> candle_core::Result<(Tensor, Tensor)>,
) -> candle_core::Result<(Tensor, Tensor)> {
    use crate::models::llama::glimmer_components::steps;
    if !steps::wants_adapter() {
        return run();
    }
    let (outcome, h) = candle_quant_kernels::block_gemv::lora_proof::capture(run);
    let (result, residual) = outcome?;
    let products = match products {
        Products::Ordinary => "ordinary",
        Products::FixedOrder => "fixed-order",
    };
    let h = h.expect("the adapter's own rank-sized product");
    steps::adapted(target, products, [base, &h, &residual, &result]);
    Ok((result, residual))
}

#[derive(Default)]
pub(crate) struct LinearAdapters<const N: usize>(Option<Box<[Option<LinearFactors>; N]>>);

impl<const N: usize> LinearAdapters<N> {
    pub fn active(&self) -> bool {
        self.0.is_some()
    }

    pub fn insert(&mut self, index: usize, factors: LinearFactors) {
        self.0
            .get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)))[index] = Some(factors);
    }

    pub fn workspace_per_row(&self) -> u64 {
        self.0
            .as_ref()
            .and_then(|slots| {
                slots
                    .iter()
                    .flatten()
                    .map(|f| {
                        let (input, rank) = f.a.dims2().expect("validated LoRA A");
                        let output = f.b.dims()[1];
                        ((input + rank + 4 * output) * f.a.dtype().size_in_bytes()) as u64
                    })
                    .max()
            })
            .unwrap_or(0)
    }

    pub fn record(&self, census: &mut WeightCensus) {
        if let Some(slots) = &self.0 {
            for adapter in slots.iter().flatten() {
                adapter.record(census);
            }
        }
    }

    pub fn add(&self, index: usize, x: &Tensor, y: Tensor) -> Result<Tensor> {
        match self.0.as_ref().and_then(|slots| slots[index].as_ref()) {
            Some(adapter) => adapter.add(x, y),
            None => Ok(y),
        }
    }

    /// PEFT combines FP32 residuals with the base in FP32. Keep this distinct
    /// from the existing Qwen path, which casts the residual before adding.
    /// Fixed-order products give each row of a block its one-row bits.
    pub fn add_peft(
        &self,
        index: usize,
        x: &Tensor,
        y: Tensor,
        products: Products,
        #[cfg(test)] target: (usize, core_llm::adapter::glimmer::Projection),
    ) -> Result<Tensor> {
        match self.0.as_ref().and_then(|slots| slots[index].as_ref()) {
            Some(f) => {
                let run = || match products {
                    Products::Ordinary => crate::candle_layers::adapt::add_peft_lora_with_residual(
                        x, &y, &f.a, &f.b, f.scale,
                    ),
                    Products::FixedOrder => candle_quant_kernels::block_gemv::peft_lora(
                        x,
                        &y,
                        &f.a,
                        &f.b,
                        f.scale as f32,
                    ),
                };
                #[cfg(all(test, feature = "model-inference-proof"))]
                let (result, _residual) = observed_peft(target, products, &y, run)?;
                #[cfg(not(all(test, feature = "model-inference-proof")))]
                let (result, _residual) = run()?;
                #[cfg(test)]
                crate::glimmer_witness::adapter(target, x, &y, &_residual, &result);
                #[cfg(all(test, feature = "model-inference-proof"))]
                let result = crate::glimmer_witness::w8_adapter::observe(
                    target,
                    x,
                    &y,
                    (&f.a, &f.b, f.scale),
                    result,
                    &_residual,
                );
                Ok(result)
            }
            None => Ok(y),
        }
    }

    pub fn add_parts<const P: usize>(&self, x: &Tensor, parts: [Tensor; P]) -> Result<[Tensor; P]> {
        if self.0.is_none() {
            return Ok(parts);
        }
        let mut out = parts;
        for (index, y) in out.iter_mut().enumerate() {
            *y = self.add(index, x, y.clone())?;
        }
        Ok(out)
    }
}

/// PEFT ParamWrapper stores A in expert-major order but interleaves B's expert axis
/// inside the rank. Keep one canonical contiguous copy per factor for every dispatch.
pub(crate) struct ExpertFactors {
    a: Tensor,
    b: Tensor,
    indexed: Option<[IndexedExperts; 2]>,
    scale: f64,
}

pub(crate) enum RoutedRows<'a> {
    Expert(usize),
    Indexed(&'a Tensor, MoeRows),
    Gathered(&'a Tensor),
}

impl ExpertFactors {
    pub fn new(
        a: &Tensor,
        b: &Tensor,
        experts: usize,
        rank: usize,
        compute: DType,
        scale: f64,
    ) -> Result<Self> {
        let dtype = effective_lora_dtype(compute, a.dtype(), b.dtype());
        let a = a
            .reshape((experts, rank, a.dim(1)?))?
            .to_dtype(dtype)?
            .contiguous()?;
        let b = b
            .reshape((b.dim(0)?, rank, experts))?
            .permute((2, 0, 1))?
            .to_dtype(dtype)?
            .contiguous()?;
        let indexed = if a.device().is_cuda() {
            let bank = |w: &Tensor| IndexedExperts::dense(w).map_err(|e| Error::Candle(e.into()));
            Some([bank(&a)?, bank(&b)?])
        } else {
            None
        };
        Ok(Self {
            a,
            b,
            indexed,
            scale,
        })
    }

    pub fn residual(&self, x: &Tensor, rows: RoutedRows<'_>) -> Result<Tensor> {
        let x = x.to_dtype(self.a.dtype())?;
        let y = match rows {
            RoutedRows::Expert(e) => x
                .matmul(&self.a.get(e)?.t()?)?
                .matmul(&self.b.get(e)?.t()?)?,
            RoutedRows::Indexed(ids, mode) => {
                let [a, b] = self.indexed.as_ref().ok_or_else(|| {
                    Error::Config("indexed adapter requires CUDA factor tables".into())
                })?;
                let step = |bank: &IndexedExperts, x: &Tensor, mode| {
                    bank.forward(x, ids, mode)
                        .map_err(|e| Error::Candle(e.into()))
                };
                step(b, &step(a, &x, mode)?, MoeRows::PerSlot)?
            }
            RoutedRows::Gathered(ids) => {
                let a = self.a.index_select(ids, 0)?.transpose(1, 2)?;
                let b = self.b.index_select(ids, 0)?.transpose(1, 2)?;
                x.matmul(&a)?.matmul(&b)?
            }
        };
        Ok((y * self.scale)?)
    }

    pub fn record(&self, census: &mut WeightCensus) {
        census.record_tensor(&self.a);
        census.record_tensor(&self.b);
    }

    pub fn table_bytes(&self) -> usize {
        self.indexed.as_ref().map_or(0, |banks| {
            banks.iter().map(IndexedExperts::table_bytes).sum()
        })
    }

    /// Gathered fallback holds one copy of both factors per selected slot.
    pub fn gathered_factor_bytes(&self) -> u64 {
        ((self.a.elem_count() + self.b.elem_count()) / self.a.dims()[0]
            * self.a.dtype().size_in_bytes()) as u64
    }

    pub fn workspace_per_slot(&self) -> u64 {
        let (_, rank, input) = self.a.dims3().expect("validated expert A");
        let output = self.b.dims()[1];
        // Input cast, rank intermediate, scaled residual, and converted plus added output.
        ((input + rank + 4 * output) * self.a.dtype().size_in_bytes()) as u64
    }
}
