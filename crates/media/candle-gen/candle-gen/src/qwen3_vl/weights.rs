//! Lazy checkpoint reads for the Qwen3-VL vision tower.

use crate::loader::MappedWeights;
use crate::quant::{read_packed_config, PackedConfig};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;
use std::path::Path;

/// A shared checkpoint's headers and quantization settings. Only requested vision tensors load.
pub struct VisionWeights {
    mapped: MappedWeights,
    device: Device,
    packed: Option<PackedConfig>,
}

impl VisionWeights {
    pub fn from_dir(dir: &Path, device: &Device) -> Result<Self> {
        let files = crate::sorted_safetensors(dir, "Qwen3-VL")
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        Self::open(&files, dir, device)
    }

    pub fn from_file(file: &Path, device: &Device) -> Result<Self> {
        Self::open(
            &[file.to_owned()],
            file.parent().unwrap_or_else(|| Path::new(".")),
            device,
        )
    }

    fn open(files: &[std::path::PathBuf], dir: &Path, device: &Device) -> Result<Self> {
        let st = crate::mmap_safetensors_multi(files)?;
        Ok(Self {
            mapped: MappedWeights::new(st, files, device)?,
            device: device.clone(),
            packed: read_packed_config(dir)?,
        })
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }
    pub(super) fn packed(&self) -> Option<PackedConfig> {
        self.packed
    }
    pub(super) fn contains(&self, name: &str) -> bool {
        self.mapped.mmap().get(name).is_ok()
    }
    pub(super) fn get_native(&self, name: &str) -> Result<Tensor> {
        self.mapped.mmap().load(name, &self.device)
    }
    pub(super) fn get_f32(&self, name: &str) -> Result<Tensor> {
        self.mapped.read(name, super::VISION_DTYPE, &self.device)
    }
    pub(super) fn native_header(&self, name: &str) -> Option<(DType, Vec<usize>)> {
        let view = self.mapped.mmap().get(name).ok()?;
        Some((DType::try_from(view.dtype()).ok()?, view.shape().to_vec()))
    }
    pub(super) fn vector_len(&self, name: &str) -> Result<usize> {
        match self.mapped.mmap().get(name)?.shape() {
            [n] => Ok(*n),
            shape => candle_core::bail!("{name}: expected a vector, got {shape:?}"),
        }
    }
    pub(super) fn vision_projection(
        &self,
        base: &str,
        bias: bool,
        shape: Option<&[usize]>,
    ) -> Result<Linear> {
        self.mapped
            .linear_shaped(base, bias, super::VISION_DTYPE, &self.device, shape)
    }
}
