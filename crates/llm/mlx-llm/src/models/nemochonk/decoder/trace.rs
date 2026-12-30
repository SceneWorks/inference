//! Probe only the local rows requested by a qualification run. No device
//! transfers or inclusion of application data in ordinary runtime telemetry.

use super::ff::Routing;
#[cfg(all(test, feature = "model-inference-proof"))]
use super::join;
use crate::Result;
use mlx_rs::Array;

#[derive(Default)]
pub(super) struct Recorder {
    #[cfg(all(test, feature = "model-inference-proof"))]
    taps: Option<Taps>,
}

#[cfg(all(test, feature = "model-inference-proof"))]
#[derive(Default)]
struct Taps {
    samples: Vec<usize>,
    start: usize,
    rows: Option<Array>,
    first: usize,
    last: usize,
    sparse: usize,
    gdp_first: Vec<Array>,
    gdp_last: Vec<Array>,
    sparse_out: Vec<Array>,
    router: Vec<Array>,
    experts: Vec<Array>,
    weights: Vec<Array>,
    indices: Vec<Array>,
}

#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) struct Trace {
    pub gdp_first: Array,
    pub gdp_last: Array,
    pub sparse: Array,
    pub router: Array,
    pub experts: Array,
    pub weights: Array,
    pub indices: Array,
}

impl Recorder {
    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(super) fn new(
        samples: &[usize],
        len: i32,
        config: &core_llm::nemochonk::Config,
    ) -> core_llm::Result<Self> {
        use core_llm::nemochonk::Layer;
        if samples.is_empty()
            || len <= 0
            || samples.iter().any(|&n| n >= len as usize)
            || samples.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(core_llm::Error::InvalidRequest(
                "proof rows must be strictly increasing positions inside the input".into(),
            ));
        }
        let layers = config.layers();
        Ok(Self {
            taps: Some(Taps {
                samples: samples.to_vec(),
                first: layers
                    .iter()
                    .position(|l| *l == Layer::Gdp)
                    .expect("checked GDP schedule"),
                last: layers
                    .iter()
                    .rposition(|l| *l == Layer::Gdp)
                    .expect("checked GDP schedule"),
                sparse: layers
                    .iter()
                    .position(|l| *l == Layer::SparseAttention)
                    .expect("checked index schedule"),
                ..Default::default()
            }),
        })
    }

    pub(super) fn begin(&mut self, _start: usize, _end: usize) {
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(taps) = self.taps.as_mut() {
            taps.start = _start;
            taps.rows = taps.positions(_start, _end);
        }
    }

    pub(super) fn wants_indices(&self, _index: usize, _begin: i32, _end: i32) -> bool {
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(taps) = &self.taps {
            return taps.sparse == _index
                && taps.rows.is_some()
                && taps.samples.iter().any(|p| {
                    (taps.start + _begin as usize..taps.start + _end as usize).contains(p)
                });
        }
        false
    }

    pub(super) fn indices(
        &mut self,
        _ids: &Array,
        _hidden: &Array,
        _begin: i32,
        _end: i32,
    ) -> Result<()> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(taps) = self.taps.as_mut() {
            use core_llm::nemochonk::INDEX_TOP_K;
            use mlx_rs::ops::{concatenate_axis, r#where};
            let rows = taps
                .positions(taps.start + _begin as usize, taps.start + _end as usize)
                .expect("checked index rows");
            let valid = r#where(
                _hidden,
                Array::from_int(-1),
                _ids.as_dtype(mlx_rs::Dtype::Int32)?,
            )?;
            let selected = valid.take_axis(rows, 0)?;
            let padding = INDEX_TOP_K as i32 - selected.shape()[1];
            if padding > 0 {
                let tail = mlx_rs::ops::broadcast_to(
                    Array::from_int(-1),
                    &[selected.shape()[0], padding],
                )?;
                taps.indices.push(concatenate_axis(&[&selected, &tail], 1)?);
            } else {
                taps.indices.push(selected);
            }
        }
        Ok(())
    }

    pub(super) fn mixer(&mut self, _index: usize, _output: &Array) -> Result<()> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(t) = self.taps.as_mut() {
            if let Some(rows) = &t.rows {
                if _index == t.first {
                    t.gdp_first.push(_output.take_axis(rows, 0)?);
                }
                if _index == t.last {
                    t.gdp_last.push(_output.take_axis(rows, 0)?);
                }
                if _index == t.sparse {
                    t.sparse_out.push(_output.take_axis(rows, 0)?);
                }
            }
        }
        Ok(())
    }

    pub(super) fn moe(&mut self, _index: usize, _route: &Routing) -> Result<()> {
        #[cfg(all(test, feature = "model-inference-proof"))]
        if let Some(t) = self.taps.as_mut() {
            if let Some(rows) = &t.rows {
                if _index == t.sparse {
                    t.router.push(_route.logits.take_axis(rows, 0)?);
                    t.experts.push(_route.ids.take_axis(rows, 0)?);
                    t.weights.push(_route.weights.take_axis(rows, 0)?);
                }
            }
        }
        Ok(())
    }

    #[cfg(all(test, feature = "model-inference-proof"))]
    pub(super) fn finish(self) -> Result<Trace> {
        let t = self.taps.expect("explicit trace only");
        Ok(Trace {
            gdp_first: join(t.gdp_first)?,
            gdp_last: join(t.gdp_last)?,
            sparse: join(t.sparse_out)?,
            router: join(t.router)?,
            experts: join(t.experts)?,
            weights: join(t.weights)?,
            indices: join(t.indices)?,
        })
    }
}

#[cfg(all(test, feature = "model-inference-proof"))]
impl Taps {
    fn positions(&self, start: usize, end: usize) -> Option<Array> {
        let rows = self
            .samples
            .iter()
            .filter(|&&r| (start..end).contains(&r))
            .map(|&r| (r - start) as i32)
            .collect::<Vec<_>>();
        (!rows.is_empty()).then(|| Array::from_slice(&rows, &[rows.len() as i32]))
    }
}
