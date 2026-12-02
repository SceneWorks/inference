//! Shared header-only safetensors tensor inventory and dtype helpers for iOS pricing (`SW-7015`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mlx_rs::Dtype;

use crate::gen_core::weightsmeta::{
    safetensors_path_tensor_headers, Dtype as StoredDtype, SafetensorsTensorHeader,
};
use crate::{Error, Result};

/// Map a backend-neutral safetensors header dtype to the corresponding MLX tensor dtype.
pub fn stored_to_mlx_dtype(dtype: StoredDtype) -> Dtype {
    match dtype {
        StoredDtype::F16 => Dtype::Float16,
        StoredDtype::BF16 => Dtype::Bfloat16,
        StoredDtype::F32 => Dtype::Float32,
        StoredDtype::F64 => Dtype::Float64,
        StoredDtype::U8 | StoredDtype::F8_E5M2 | StoredDtype::F8_E4M3 | StoredDtype::F8_E8M0 => {
            Dtype::Uint8
        }
        StoredDtype::I8 => Dtype::Int8,
        StoredDtype::BOOL => Dtype::Bool,
        StoredDtype::I16 => Dtype::Int16,
        StoredDtype::U16 => Dtype::Uint16,
        StoredDtype::I32 => Dtype::Int32,
        StoredDtype::U32 => Dtype::Uint32,
        StoredDtype::I64 => Dtype::Int64,
        StoredDtype::U64 => Dtype::Uint64,
    }
}

/// One tensor parsed from a safetensors header without reading any tensor payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeaderTensor {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub elements: u64,
    pub bytes: u64,
}

/// A component file/directory's safetensors tensor headers indexed by key name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeaderInventory(pub BTreeMap<String, HeaderTensor>);

impl HeaderInventory {
    /// Read raw safetensors headers under `path` without touching tensor payload bytes.
    pub fn read_raw(path: &Path) -> Result<Vec<SafetensorsTensorHeader>> {
        safetensors_path_tensor_headers(path)
            .map_err(|e| Error::Msg(format!("{}: {e}", path.display())))
    }

    /// Read raw safetensors headers across explicit shard `files` without touching payloads.
    pub fn read_raw_files(files: &[PathBuf]) -> Result<Vec<SafetensorsTensorHeader>> {
        let mut headers = Vec::new();
        for file in files {
            headers.extend(Self::read_raw(file)?);
        }
        Ok(headers)
    }

    /// Build a [`HeaderInventory`] map from parsed safetensors headers.
    pub fn from_raw_headers(headers: Vec<SafetensorsTensorHeader>) -> Self {
        Self(
            headers
                .into_iter()
                .map(|h| {
                    let tensor = HeaderTensor {
                        dtype: stored_to_mlx_dtype(h.dtype),
                        shape: h.shape.iter().map(|d| *d as u64).collect(),
                        elements: h.shape.iter().map(|d| *d as u64).product(),
                        bytes: h.data_bytes,
                    };
                    (h.name, tensor)
                })
                .collect(),
        )
    }

    /// Read every safetensors header under `path` without touching tensor payload bytes.
    pub fn read(path: &Path) -> Result<Self> {
        Self::read_raw(path).map(Self::from_raw_headers)
    }

    /// Read every safetensors header across `files` without touching tensor payload bytes.
    pub fn read_files(files: &[PathBuf]) -> Result<Self> {
        Self::read_raw_files(files).map(Self::from_raw_headers)
    }

    pub fn stored_bytes_for_prefix(&self, prefix: &str) -> u64 {
        self.stored_where(|k| k.starts_with(prefix))
    }

    pub fn stored_where(&self, pred: impl Fn(&str) -> bool) -> u64 {
        self.0
            .iter()
            .filter(|(k, _)| pred(k))
            .fold(0u64, |a, (_, t)| a.saturating_add(t.bytes))
    }

    pub fn f32_where(&self, pred: impl Fn(&str) -> bool) -> u64 {
        self.0
            .iter()
            .filter(|(k, _)| pred(k))
            .fold(0u64, |a, (_, t)| {
                a.saturating_add(t.elements.saturating_mul(4))
            })
    }

    pub fn get(&self, name: &str) -> Option<&HeaderTensor> {
        self.0.get(name)
    }

    pub fn require(&self, name: &str, context: &str) -> Result<&HeaderTensor> {
        self.0
            .get(name)
            .ok_or_else(|| Error::Msg(format!("{context}: tensor {name} not in the snapshot")))
    }

    pub fn is_packed(&self, base: &str) -> bool {
        self.0.contains_key(&format!("{base}.scales"))
    }
}

impl std::ops::Deref for HeaderInventory {
    type Target = BTreeMap<String, HeaderTensor>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for HeaderInventory {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<'a> IntoIterator for &'a HeaderInventory {
    type Item = (&'a String, &'a HeaderTensor);
    type IntoIter = std::collections::btree_map::Iter<'a, String, HeaderTensor>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a mut HeaderInventory {
    type Item = (&'a String, &'a mut HeaderTensor);
    type IntoIter = std::collections::btree_map::IterMut<'a, String, HeaderTensor>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}
