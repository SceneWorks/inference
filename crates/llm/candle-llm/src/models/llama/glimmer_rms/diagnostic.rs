//! Test-only, thread-local comparison on the actual numerical proof's RMS rows.
//! The two arms share a CUDA forward. Only the derivative of rsqrt changes.
use candle_core::{
    backend::BackendStorage, CpuStorage, CudaStorage, CustomOp2, DType, Layout, Result, Shape,
    Tensor,
};
use std::cell::RefCell;

#[derive(Default)]
struct Counts {
    rows: usize,
    scales_changed: usize,
    outputs_changed: usize,
    backward_rows: usize,
    cotangents_changed: usize,
}

impl Counts {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "rows": self.rows, "scales_changed": self.scales_changed,
            "outputs_changed": self.outputs_changed,
            "backward_rows": self.backward_rows, "cotangents_changed": self.cotangents_changed,
        })
    }
}

#[derive(Default)]
struct Audit {
    saved: bool,
    hidden: Counts,
    head: Counts,
}

thread_local! {
    static AUDIT: RefCell<Option<Audit>> = const { RefCell::new(None) };
}

pub(crate) fn measure(saved: bool, run: impl FnOnce()) -> (serde_json::Value, bool) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            AUDIT.with(|slot| {
                slot.take();
            });
        }
    }
    AUDIT.with(|slot| {
        assert!(slot
            .replace(Some(Audit {
                saved,
                ..Audit::default()
            }))
            .is_none())
    });
    let _reset = Reset;
    run();
    let a = AUDIT.with(|slot| slot.take().unwrap());
    let changed = a.hidden.cotangents_changed + a.head.cotangents_changed > 0;
    (
        serde_json::json!({"saved":saved,"hidden":a.hidden.json(),"head":a.head.json()}),
        changed,
    )
}

fn counts(audit: &mut Audit, width: usize) -> &mut Counts {
    match width {
        core_llm::glimmer::HIDDEN_SIZE => &mut audit.hidden,
        core_llm::glimmer::HEAD_DIM => &mut audit.head,
        _ => panic!("unexpected Glimmer RMS geometry"),
    }
}

fn changed(left: &Tensor, right: &Tensor) -> Result<usize> {
    Ok(left
        .ne(right)?
        .to_dtype(DType::U32)?
        .sum_all()?
        .to_scalar::<u32>()? as usize)
}

pub(super) fn apply(
    x: &Tensor,
    weight: &Tensor,
    xf: &Tensor,
    denom: &Tensor,
    eps: f64,
) -> Result<Option<Tensor>> {
    super::super::glimmer_training::forward::rms(x, weight, xf, denom, eps);
    AUDIT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(audit) = slot.as_mut() else {
            return Ok(None);
        };
        let width = xf.dim(candle_core::D::Minus1)?;
        let saved = audit.saved;
        let c = counts(audit, width);
        let exact = candle_quant_kernels::glimmer_rms::diagnostic_scales(&xf.detach(), eps)?;
        let ordinary = denom.detach().powf(-0.5)?;
        c.scales_changed += changed(&ordinary, &exact)?;
        let scale = denom.apply_op2(&exact, Scale { saved, width })?;
        let weight = weight.to_dtype(DType::F32)?;
        let out = xf
            .broadcast_mul(&scale)?
            .broadcast_mul(&weight)?
            .to_dtype(x.dtype())?;
        let baseline = xf
            .detach()
            .broadcast_mul(&ordinary)?
            .broadcast_mul(&weight.detach())?
            .to_dtype(x.dtype())?;
        c.outputs_changed += changed(&baseline, &out.detach())?;
        if c.rows == 0 {
            // Check the detached scale against the existing serving kernel on
            // the first real activation of each width before using this path.
            let served = candle_quant_kernels::glimmer_rms::normalize(&x.detach(), &weight, eps)?;
            assert_eq!(changed(&out.detach(), &served)?, 0);
        }
        c.rows += exact.elem_count();
        Ok(Some(out))
    })
}

struct Scale {
    saved: bool,
    width: usize,
}

impl CustomOp2 for Scale {
    fn name(&self) -> &'static str {
        "glimmer-rms-diagnostic"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CUDA RMS control requires the registered device")
    }

    fn cuda_fwd(
        &self,
        _: &CudaStorage,
        src: &Layout,
        scale: &CudaStorage,
        layout: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        assert_eq!(src.shape(), layout.shape());
        assert!(layout.is_contiguous() && layout.start_offset() == 0);
        Ok((scale.try_clone(layout)?, layout.shape().clone()))
    }

    fn bwd(
        &self,
        denom: &Tensor,
        scale: &Tensor,
        _: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        // Same actual cotangent, both evaluations. A preserves Candle Powf's
        // derivative and its original mean, B uses the saved FP32 rsqrt.
        let old = (grad.mul(&denom.powf(-1.5)?)? * -0.5)?;
        let saved = (grad * -0.5)?.mul(&scale.sqr()?.mul(scale)?)?;
        let differences = changed(&old, &saved)?;
        AUDIT.with(|slot| {
            let mut slot = slot.borrow_mut();
            let c = counts(slot.as_mut().unwrap(), self.width);
            c.backward_rows += grad.elem_count();
            c.cotangents_changed += differences;
        });
        Ok((Some(if self.saved { saved } else { old }), None))
    }
}
