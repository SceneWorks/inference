//! Sealed Glimmer components shared by resident, streamed and lazy vision loads.
//! Keep the original mapping so the stage loader never rescans the directory.
use super::block_draft::{glimmer_raw_range, DraftSource};
use crate::{error::to_core, primitives::Weights, Error, Result};
use candle_core::{safetensors::MmapedSafetensors, Device};
use core_llm::{
    adapter::glimmer::verify_base,
    glimmer::source::{Component, Header, Mode, Package, Plan, Weights as Storage},
    DecodeBackend, Error as CoreError, LoadSpec, Result as CoreResult,
};
use std::{collections::HashMap, sync::Arc};

struct Part {
    component: Component,
    tensors: Vec<(String, bool)>,
}

pub(crate) struct Source {
    pub(crate) plan: Plan,
    shards: Vec<MmapedSafetensors>,
    entries: HashMap<String, usize>,
    pieces: Vec<Part>,
    #[cfg(feature = "cuda")]
    loader: Option<crate::modelopt::glimmer::Loader>,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Glimmer")
            .field("mode", &self.plan.mode())
            .finish_non_exhaustive()
    }
}

pub(crate) fn check_device(mode: Mode, device: &Device) -> CoreResult<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        let cap = candle_quant_kernels::device_compute_cap(dev).map_err(CoreError::Unsupported)?;
        if cap < (8, 0) || crate::compute_dtype(device) != candle_core::DType::BF16 {
            return Err(CoreError::Unsupported(
                "Glimmer requires native BF16 CUDA".into(),
            ));
        }
        // All Glimmer targets use fixed text RMS and dense FP32 attention.
        candle_quant_kernels::glimmer_rms::require(device)
            .map_err(|e| CoreError::Unsupported(e.to_string()))?;
        candle_quant_kernels::glimmer_softmax::require(dev)
            .map_err(|e| CoreError::Unsupported(e.to_string()))?;
        // BF16 and W8A16 decode through the fixed-order products and attention.
        if matches!(mode, Mode::Bf16 | Mode::CandleQ8W8A16) {
            candle_quant_kernels::block_gemv::require(dev)
                .and_then(|()| candle_quant_kernels::decode_attention::require(dev))
                .map_err(|e| CoreError::Unsupported(e.to_string()))?;
        }
        // Resolve the packed operators' PTX entry points on this device.
        // This also rejects a CUDA build lacking the BF16 instructions.
        use candle_core::cuda_backend::kernels as k;
        let resolve = |module: &k::Module, symbols: &[&str]| -> CoreResult<()> {
            for symbol in symbols {
                dev.get_or_load_func(symbol, module).map_err(|e| {
                    CoreError::Unsupported(format!("Glimmer requires CUDA {symbol}: {e}"))
                })?;
            }
            Ok(())
        };
        resolve(&k::CAST, &["cast_f32_bf16", "cast_bf16_f32"])?;
        resolve(&k::REDUCE, &["fast_max_f32", "fast_sum_f32"])?;
        if matches!(mode, Mode::Int4 { .. }) {
            resolve(&k::CAST, &["cast_u8_f32", "cast_f16_f32"])?;
            resolve(
                &k::INDEXING,
                &["is_i64_u8", "is_i64_f16", "is_u32_u8", "is_u32_f16"],
            )?;
            resolve(&k::UNARY, &["ufloor_f32"])?;
            resolve(&k::CAST, &["cast_f32_f16", "cast_f32_u8"])?;
            resolve(&k::REDUCE, &["fast_min_f32"])?;
        }
        if mode == Mode::CandleQ8W8A16 {
            candle_layers::glimmer_q8::Execution::W8A16
                .require(device)
                .map_err(|e| CoreError::Unsupported(e.to_string()))?;
        }
        if matches!(
            mode,
            Mode::Nvfp4 {
                kv: core_llm::glimmer::source::Kv::Nvfp4
            }
        ) {
            candle_quant_kernels::nvfp4_kv::require(device)
                .map_err(|e| CoreError::Unsupported(e.to_string()))?;
        }
        return Ok(());
    }
    Err(CoreError::Unsupported(format!(
        "Glimmer {mode:?} requires CUDA, got {:?}",
        device.location()
    )))
}

/// Both the weightless router and the mapped reader must agree on the
/// exact native mode and optional components. Never infer another recipe
/// from the availability of a release row.
pub(crate) fn qualified_mode(
    spec: &LoadSpec,
    package: Package,
    requested: Option<Mode>,
) -> CoreResult<Mode> {
    let backend = DecodeBackend::CandleCuda;
    let mode = package.select(backend, requested)?;
    if spec.quantize.is_some() || spec.projector_source.is_some() {
        return Err(CoreError::Unsupported(
            "Glimmer requires its original CUDA checkpoint without repacking".into(),
        ));
    }
    core_llm::glimmer::qualification::require(
        backend,
        mode,
        spec.draft_source.is_some() || spec.block_draft_source.is_some(),
        spec.adapter.is_some(),
    )?;
    Ok(mode)
}

impl Source {
    /// A hardware-free estimate validates the same map without importing any
    /// model tensor. Executing a load additionally resolves the actual device.
    pub(crate) fn prepare(
        spec: &LoadSpec,
        raw: &serde_json::Value,
        requested: Option<Mode>,
        cuda: bool,
        device: Option<&Device>,
    ) -> CoreResult<Option<Arc<Self>>> {
        let package = Package::parse(raw)?;
        let mode = qualified_mode(spec, package, requested)?;
        if !cuda {
            return Err(CoreError::Unsupported(
                "Glimmer requires its original CUDA checkpoint without repacking".into(),
            ));
        }
        if let Some(d) = device {
            check_device(mode, d)?;
        }
        if mode == Mode::Bf16 {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        let loader = device
            .filter(|_| matches!(mode, Mode::Nvfp4 { .. }))
            .map(crate::modelopt::glimmer::Loader::require)
            .transpose()
            .map_err(|e| CoreError::Unsupported(e.to_string()))?;
        let base = verify_base(spec, package.variant())?;
        // Bind the configuration parsed by the router to this exact source.
        let metadata = |key: &str| -> CoreResult<serde_json::Value> {
            let bytes = std::fs::read(spec.source_path().join(key)).map_err(CoreError::backend)?;
            serde_json::from_slice(&bytes).map_err(CoreError::backend)
        };
        if metadata("config.json")? != *raw {
            return Err(CoreError::Load(
                "Glimmer configuration changed during load".into(),
            ));
        }
        core_llm::glimmer::Config::validate_generation(&metadata("generation_config.json")?)?;
        core_llm::glimmer::Config::validate_processor(&metadata("processor_config.json")?)?;
        base.ensure_unchanged()?;
        // One mapping per physical shard: collect every original name, even
        // if a second file also claims it. The shared plan validates ownership.
        let seals: Vec<_> = base
            .seals()
            .iter()
            .filter(|s| {
                s.loader_path()
                    .extension()
                    .is_some_and(|e| e == "safetensors")
            })
            .collect();
        let shards = seals
            .iter()
            .map(|seal| {
                spec.check_canceled()?;
                DraftSource::open_glimmer_shard(seal).map_err(to_core)
            })
            .collect::<CoreResult<Vec<_>>>()?;
        let mut entries = HashMap::new();
        let mut rows = Vec::new();
        for (i, mapped) in shards.iter().enumerate() {
            for (name, view) in mapped.tensors() {
                if entries.insert(name.clone(), i).is_some() {
                    return Err(CoreError::Load(format!("duplicate Glimmer tensor {name}")));
                }
                rows.push((
                    seals[i].loader_path(),
                    name,
                    format!("{:?}", view.dtype()),
                    view,
                ));
            }
        }
        let headers = rows
            .iter()
            .map(|(shard, name, dtype, view)| Header {
                shard,
                name,
                dtype,
                shape: view.shape(),
                bytes: view.data().len() as u64,
            })
            .collect::<Vec<_>>();
        let plan = Plan::new(
            &base,
            raw,
            DecodeBackend::CandleCuda,
            Some(mode),
            &headers,
            |key| {
                spec.check_canceled()?;
                let i = entries
                    .get(key)
                    .ok_or_else(|| CoreError::Load(format!("missing {key}")))?;
                glimmer_raw_range(&shards[*i], key, 0..4)
                    .map_err(CoreError::backend)?
                    .try_into()
                    .map_err(|_| CoreError::Load(format!("invalid scalar {key}")))
            },
        )?;
        // Resolve once, never scan the entire model for each streamed layer.
        let mut pieces = Vec::<Part>::new();
        for h in headers.iter().filter(|h| {
            h.dtype == "BF16" || h.name.ends_with(".weight") || h.name.ends_with(".weight_packed")
        }) {
            let component = h.component()?;
            let part = match pieces.iter().position(|p| p.component == component) {
                Some(i) => &mut pieces[i],
                None => {
                    pieces.push(Part {
                        component,
                        tensors: Vec::new(),
                    });
                    pieces.last_mut().unwrap()
                }
            };
            part.tensors.push((h.name.to_owned(), h.dtype == "BF16"));
        }
        drop(headers);
        drop(rows);
        Ok(Some(Arc::new(Self {
            plan,
            shards,
            entries,
            pieces,
            #[cfg(feature = "cuda")]
            loader,
        })))
    }

    pub(crate) fn load(
        &self,
        device: &Device,
        keep: impl Fn(Component) -> bool,
    ) -> Result<Weights> {
        let check = || {
            self.plan
                .base()
                .ensure_unchanged()
                .map_err(|e| Error::Config(e.to_string()))
        };
        check()?;
        let result = self.read(device, keep);
        check()?;
        result
    }

    /// The streaming ShardPlan checks the selected physical seals on both
    /// sides of this call, including after failed reads.
    pub(crate) fn read_layer(&self, device: &Device, layer: usize) -> Result<Weights> {
        self.read(device, |component| component == Component::Layer(layer))
    }

    fn read(&self, device: &Device, keep: impl Fn(Component) -> bool) -> Result<Weights> {
        let result = self.import(device, keep);
        core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
        crate::decode::cancel::check_canceled()?;
        result
    }

    fn import(&self, device: &Device, keep: impl Fn(Component) -> bool) -> Result<Weights> {
        let mut native = HashMap::new();
        let mut plain = HashMap::new();
        let read = |key: &str, range| {
            crate::decode::cancel::check_canceled().map_err(candle_core::Error::wrap)?;
            let i = self
                .entries
                .get(key)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing Glimmer operand {key}")))?;
            glimmer_raw_range(&self.shards[*i], key, range)
        };
        for (name, dense) in self
            .pieces
            .iter()
            .filter(|part| keep(part.component))
            .flat_map(|part| &part.tensors)
        {
            core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
            crate::decode::cancel::check_canceled()?;
            let shard = &self.shards[self.entries[name]];
            if *dense {
                plain.insert(name.clone(), shard.load(name, device)?);
                continue;
            }
            let stem = name
                .rsplit_once('.')
                .ok_or_else(|| Error::MissingTensor(name.clone()))?
                .0;
            let op: Arc<dyn candle_nn::linear::NativeLinearWeight> = match self.plan.weights() {
                Storage::Q8(map) if self.plan.mode() == Mode::CandleQ8W8A16 => {
                    let matrix = map
                        .matrix(stem)
                        .ok_or_else(|| Error::MissingTensor(name.clone()))?;
                    let blocks = shard.load(name, &Device::Cpu)?;
                    Arc::new(candle_layers::glimmer_q8::Packed::load_with_execution(
                        matrix,
                        &blocks,
                        device,
                        candle_layers::glimmer_q8::Execution::W8A16,
                    )?)
                }
                Storage::Int4(map) => Arc::new(candle_layers::glimmer_int4::Packed::load(
                    map, stem, device, read,
                )?),
                #[cfg(feature = "cuda")]
                Storage::Nvfp4(map) => Arc::new(
                    self.loader
                        .as_ref()
                        .ok_or_else(|| Error::Unsupported("missing native NVFP4 context".into()))?
                        .load(map, stem, read)?,
                ),
                _ => {
                    return Err(Error::Unsupported(
                        "unsupported packed Glimmer storage".into(),
                    ))
                }
            };
            native.insert(format!("{stem}.weight"), op);
        }
        Ok(Weights::from_map_with_native(plain, native, device.clone()))
    }
}
