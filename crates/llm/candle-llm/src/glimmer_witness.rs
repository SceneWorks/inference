//! Test-only taps at the ordinary Candle kernels and request boundaries.
//! Disabled until an ignored native proof explicitly starts a capture.
#[cfg(feature = "model-inference-proof")]
pub(crate) mod w8_adapter;

use candle_core::Tensor;
use std::{cell::RefCell, collections::BTreeMap};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DraftArithmetic {
    #[default]
    Stock,
    Dense,
    Packed,
    Attention,
}

impl DraftArithmetic {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Dense => "dense",
            Self::Packed => "packed",
            Self::Attention => "attention",
        }
    }

    pub(crate) const fn count(self) -> usize {
        match self {
            Self::Stock => 0,
            Self::Dense => 10,
            Self::Packed => 46,
            Self::Attention => 5,
        }
    }
}

#[cfg(feature = "model-inference-proof")]
pub(crate) fn draft_arithmetic(arm: DraftArithmetic) -> bool {
    ACTIVE.with_borrow(|slot| slot.as_ref().is_some_and(|c| c.draft_arithmetic == arm))
}

#[cfg(feature = "model-inference-proof")]
pub(crate) fn count_draft_arithmetic() {
    ACTIVE.with_borrow_mut(|slot| {
        let c = slot.as_mut().expect("active draft arithmetic proof");
        assert!(c.draft && c.draft_arithmetic != DraftArithmetic::Stock);
        c.draft_arithmetic_count += 1;
    });
}

#[derive(Default)]
pub(crate) struct Capture {
    pub rows: BTreeMap<String, Tensor>,
    pub tokens: Vec<i32>,
    /// Ordered (expanded prompt, generated IDs) for the embedded Glimmer wave.
    pub batch: Vec<(Vec<i32>, Vec<i32>)>,
    pub prompt: Vec<i32>,
    pub prefix_key: Vec<i32>,
    pub adapter_key: Option<String>,
    pub draft_forwards: u64,
    pub projected_tiles: usize,
    pub restored: (i32, i32, usize),
    pub settled: Option<(i32, i32, usize)>,
    pub draft_before: i32,
    pub last_draft: (i32, usize),
    pub rejected_step: Option<serde_json::Value>,
    pub cached_ids: Vec<i32>,
    pub sampled: bool,
    pub decisions: Vec<f32>,
    pub decision_rows: Vec<serde_json::Value>,
    layer: Option<(usize, bool)>,
    pub draft: bool,
    pub draft_same_input: bool,
    /// Every operand of all five layers and the full context window (SW-7679).
    pub draft_sensitivity: bool,
    pub(crate) draft_arithmetic: DraftArithmetic,
    pub(crate) draft_arithmetic_count: usize,
    draft_phase: Option<&'static str>,
    pub peft: bool,
}

thread_local! {
    static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn capture<T>(run: impl FnOnce() -> T) -> (T, Capture) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    let _reset = Reset;
    assert!(ACTIVE.replace(Some(Capture::default())).is_none());
    (run(), ACTIVE.take().unwrap())
}

pub(crate) fn update(f: impl FnOnce(&mut Capture)) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(c) = a.as_mut() {
            f(c)
        }
    });
}

pub(crate) fn layer(i: usize, context: bool) {
    update(|c| c.layer = Some((i, context)));
}

pub(crate) fn draft_phase(phase: &'static str) {
    update(|capture| capture.draft_phase = Some(phase));
}

pub(crate) fn draft_same_input_active() -> bool {
    ACTIVE.with_borrow(|slot| {
        slot.as_ref().is_some_and(|capture| {
            (capture.draft_same_input && matches!(capture.layer, Some((0 | 1, false))))
                // The attention hook reads a fixed short ring. This capture takes the full
                // context rows as they are appended, so it splits only the MLP.
                || (capture.draft_sensitivity
                    && matches!(capture.layer, Some((_, false)))
                    && capture.draft_phase == Some("mlp"))
        })
    })
}

/// The guarded same-input diagnostic captures only the two short synthetic
/// block layers. The tensors are widened to f32le by the existing proof writer
/// in job-local scratch; no learned weights or arbitrary prompts are emitted.
pub(crate) fn draft_operand(key: &str, tensor: &Tensor) {
    update(|capture| {
        if capture.draft_sensitivity {
            let (layer, context) = capture.layer.expect("draft diagnostic layer");
            let phase = if context {
                "context"
            } else {
                capture.draft_phase.expect("draft diagnostic sublayer")
            };
            assert_eq!(tensor.dtype(), candle_core::DType::BF16);
            let rows = tensor.dim(1).unwrap();
            let name = format!("same_layer{layer}_{phase}_{key}");
            let tensor = tensor.reshape((rows, ())).unwrap();
            assert!(capture.rows.insert(name, tensor).is_none());
            return;
        }
        let Some((layer, false)) = capture.layer else {
            return;
        };
        if !capture.draft_same_input || layer > 1 {
            return;
        }
        let phase = capture.draft_phase.expect("draft diagnostic sublayer");
        assert_eq!(tensor.dtype(), candle_core::DType::BF16);
        let rows = tensor.dim(1).unwrap();
        assert_eq!(rows, if key.starts_with("context_") { 11 } else { 16 });
        let name = format!("same_layer{layer}_{phase}_{key}");
        let tensor = tensor.reshape((rows, ())).unwrap();
        assert!(capture.rows.insert(name, tensor).is_none());
    });
}

pub(crate) fn record(key: &str, t: &Tensor) {
    update(|c| {
        if !c.draft {
            return;
        }
        let (name, context) = match c.layer {
            Some((i, true)) => (format!("layer{i}_context_{key}"), true),
            Some((i, false)) => (format!("layer{i}_{key}"), false),
            None => (key.to_owned(), key.starts_with("context_")),
        };
        if !context && key == "v" {
            return;
        }
        let n = t.dim(1).unwrap();
        let t = t.reshape((n, ())).unwrap();
        if c.draft_sensitivity && c.layer.is_none() {
            assert!(c.rows.insert(format!("same_{name}"), t.clone()).is_none());
        }
        let sample = if context {
            let ids = Tensor::new(&[0u32, (n as u32 - 1) / 2, n as u32 - 1], t.device()).unwrap();
            t.index_select(&ids, 0).unwrap()
        } else {
            t
        };
        assert!(c.rows.insert(name, sample).is_none());
    });
}

pub(crate) fn adapter(
    (layer, target): (usize, core_llm::adapter::glimmer::Projection),
    x: &Tensor,
    base: &Tensor,
    residual: &Tensor,
    adapted: &Tensor,
) {
    update(|c| {
        if !c.peft {
            return;
        }
        for (name, t) in [
            ("input", x),
            ("base", base),
            ("residual", residual),
            ("adapted", adapted),
        ] {
            let key = format!(
                "witness.model.language_model.layers.{layer}.{}.{name}.f32le",
                target.peft_suffix()
            );
            c.rows.entry(key).or_insert_with(|| {
                let width = *t.dims().last().unwrap();
                t.reshape(((), width))
                    .unwrap()
                    .narrow(0, 0, 1)
                    .unwrap()
                    .force_contiguous()
                    .unwrap()
            });
        }
    });
}

/// Score the chosen ID on the actual history at this predictor row.
pub(crate) fn decision(
    logits: &[f32],
    token: i32,
    history: &[i32],
    prompt_len: usize,
    sampling: &core_llm::Sampling,
    source: &str,
) -> serde_json::Value {
    let lp = core_llm::training::processed_token_logprob_f64(
        logits,
        token.try_into().unwrap(),
        history,
        sampling,
        prompt_len,
        None,
    )
    .unwrap();
    serde_json::json!({"token_id":token,"history":&history[prompt_len..],"position":history.len()-1,
        "processed_logprob":lp,"source":source})
}

/// The actual target decisions before emission. The chosen row predicts
/// an accepted candidate or the replacement/bonus token.
pub(crate) fn decisions(
    logits: &Tensor,
    committed: &[i32],
    history: &[i32],
    position: i32,
    sampling: &crate::primitives::SamplingParams,
    source: &str,
) {
    update(|c| {
        if !c.sampled {
            return;
        }
        let width = core_llm::glimmer::VOCAB_SIZE;
        let rows = logits
            .reshape(((), width))
            .unwrap()
            .narrow(0, 0, committed.len())
            .unwrap();
        assert!(rows.device().is_cuda());
        let values = rows
            .flatten_all()
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut history = history.to_vec();
        assert!(history.starts_with(&c.prompt));
        assert_eq!(position as usize, history.len() - 1);
        for (row, &token) in values.chunks_exact(width).zip(committed) {
            c.decision_rows.push(decision(
                row,
                token,
                &history,
                c.prompt.len(),
                &sampling.to_core(),
                source,
            ));
            history.push(token);
        }
        c.decisions.extend(values);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn draft_sensitivity_capture_keeps_full_context_rows_and_every_layer() {
        let rows = |n: usize| {
            Tensor::arange(0f32, (n * 4) as f32, &Device::Cpu)
                .unwrap()
                .reshape((1, n, 4))
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let ((), observed) = capture(|| {
            update(|c| {
                c.draft = true;
                c.draft_sensitivity = true;
            });
            record("context_norm", &rows(20));
            layer(4, true);
            draft_operand("k_proj", &rows(20));
            layer(4, false);
            draft_phase("attn");
            assert!(!draft_same_input_active());
            draft_operand("k_proj", &rows(5));
            draft_phase("mlp");
            assert!(draft_same_input_active());
            draft_operand("gate_proj", &rows(5));
        });
        let shapes = observed
            .rows
            .iter()
            .map(|(name, t)| (name.as_str(), t.dims().to_vec()))
            .collect::<Vec<_>>();
        assert_eq!(
            shapes,
            [
                ("context_norm", vec![3, 4]),
                ("same_context_norm", vec![20, 4]),
                ("same_layer4_attn_k_proj", vec![5, 4]),
                ("same_layer4_context_k_proj", vec![20, 4]),
                ("same_layer4_mlp_gate_proj", vec![5, 4]),
            ]
        );
    }
}
