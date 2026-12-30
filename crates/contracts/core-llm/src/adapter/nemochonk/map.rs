use super::*;
use model::config::{Config, TensorSpec};
use std::sync::LazyLock;

/// Physical representation of the immutable base. LoRA operates on the
/// unpacked `[out, in]` matrix and leaves every block scale untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Storage {
    Bf16,
    /// BF16 matrix, F32 scale grid of `[out, in/32]` for E4M3.
    BlockFp8,
    /// U8 pairs of E2M1 values and one U8 E8M0 scale per 32 logical columns.
    Mxfp4,
}

/// A projection includes its physical layer: GDP and sparse attention share
/// suffixes but have different shapes. Expert numbers identify separate LoRAs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Projection {
    layer: usize,
    suffix: &'static str,
}

impl Projection {
    pub fn peft_suffix(self) -> &'static str {
        self.suffix
    }

    pub fn expert(self) -> Option<usize> {
        self.suffix
            .strip_prefix("experts.")?
            .split_once('.')?
            .0
            .parse()
            .ok()
    }

    pub fn module(self, layer: usize) -> String {
        format!("layers.{layer}.{}", self.suffix)
    }
}

impl From<Projection> for String {
    fn from(p: Projection) -> Self {
        p.module(p.layer)
    }
}

impl TryFrom<String> for Projection {
    type Error = String;
    fn try_from(name: String) -> std::result::Result<Self, String> {
        targets()
            .get(&name)
            .map(|t| t.projection)
            .ok_or_else(|| format!("unknown NemoChonk matrix {name}"))
    }
}

impl peft::Projection for Projection {
    const EXACT_OVERRIDES: bool = true;

    fn peft_suffix(self) -> &'static str {
        self.suffix
    }

    fn module_path(self, layer: usize, stem: &str) -> String {
        format!("base_model.model.layers.{layer}.{stem}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub layer: usize,
    pub projection: Projection,
    pub expert: Option<usize>,
    pub in_features: usize,
    pub out_features: usize,
    pub storage: Storage,
    pub weight_key: String,
    pub scale_key: Option<String>,
    pub physical_shape: [usize; 2],
    pub scale_shape: Option<[usize; 2]>,
}

/// Only 2-D language-backbone linear maps participate. This excludes MTP,
/// vision, embeddings, the readout, residual gates, depthwise FIRs and norms.
/// The publisher stores a shortcut MoE at the preceding attention index.
pub fn targets() -> &'static BTreeMap<String, Target> {
    // Own the finite inventory once so PEFT can borrow static names even for
    // experts. No adapter-controlled string is interned.
    static WEIGHTS: LazyLock<BTreeMap<String, TensorSpec>> = LazyLock::new(|| {
        Config::parse(include_bytes!("../../nemochonk/config/params.json"))
            .expect("pinned Nano config")
            .tensors()
    });
    static TARGETS: LazyLock<BTreeMap<String, Target>> = LazyLock::new(|| {
        let mut map = BTreeMap::new();
        for (key, tensor) in WEIGHTS.iter() {
            let Some(name) = key
                .strip_suffix(".weight")
                .filter(|s| s.starts_with("layers."))
            else {
                continue;
            };
            if tensor.shape.len() != 2 || name.ends_with("_conv1d") {
                continue;
            }
            let (layer, suffix) = name["layers.".len()..].split_once('.').unwrap();
            let layer = layer.parse().unwrap();
            let projection = Projection { layer, suffix };
            let (storage, scale_key) = if tensor.dtype == "U8" {
                (Storage::Mxfp4, Some(format!("{name}.weight_scale")))
            } else if WEIGHTS.contains_key(&format!("{name}.qscale_weight")) {
                (Storage::BlockFp8, Some(format!("{name}.qscale_weight")))
            } else {
                (Storage::Bf16, None)
            };
            let [out_features, in_features] = tensor.logical_shape().try_into().unwrap();
            let scale_shape = scale_key.as_ref().map(|key| {
                let scale = &WEIGHTS[key];
                assert_eq!(
                    scale.dtype,
                    if storage == Storage::Mxfp4 {
                        "U8"
                    } else {
                        "F32"
                    }
                );
                assert_eq!(scale.shape, [out_features, in_features / model::BLOCK_SIZE]);
                [out_features, in_features / model::BLOCK_SIZE]
            });
            let previous = map.insert(
                name.to_owned(),
                Target {
                    layer,
                    projection,
                    expert: projection.expert(),
                    in_features,
                    out_features,
                    storage,
                    weight_key: key.clone(),
                    scale_key,
                    physical_shape: tensor.shape.as_slice().try_into().unwrap(),
                    scale_shape,
                },
            );
            assert!(previous.is_none());
        }
        map
    });
    &TARGETS
}

pub fn target(layer: usize, projection: Projection) -> Result<&'static Target> {
    if projection.layer != layer {
        return Err(Error::Load(
            "NemoChonk projection belongs to a different layer".into(),
        ));
    }
    Ok(&targets()[&projection.module(layer)])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryMap;

impl Geometry for GeometryMap {
    type Target = Projection;
    fn family(&self) -> Family {
        Family::NemoChonk
    }
    fn shape(&self, projection: Projection) -> Result<(usize, usize)> {
        let t = target(projection.layer, projection)?;
        Ok((t.out_features, t.in_features))
    }

    fn declared_targets(&self, cfg: &PeftLoraConfig) -> Result<BTreeSet<(usize, Projection)>> {
        let mut found = BTreeSet::new();
        for name in &cfg.target_modules {
            let t = targets().get(name).ok_or_else(|| {
                Error::Unsupported(format!(
                    "NemoChonk requires a full publisher module path: {name}"
                ))
            })?;
            if !found.insert((t.layer, t.projection)) {
                return Err(Error::Load(format!("duplicate NemoChonk target {name}")));
            }
        }
        Ok(found)
    }

    fn tensor_projection(
        &self,
        key: &str,
        stem: &str,
        layer: usize,
        _targets: &BTreeSet<(usize, Projection)>,
    ) -> Result<Projection> {
        let name = format!("layers.{layer}.{stem}");
        if !matches!(
            key.strip_prefix(&format!("base_model.model.{name}")),
            Some(".lora_A.weight" | ".lora_B.weight")
        ) {
            return Err(Error::Load(format!("noncanonical NemoChonk tensor {key}")));
        }
        targets()
            .get(&name)
            .map(|t| t.projection)
            .ok_or_else(|| Error::Load(format!("unknown NemoChonk tensor {key}")))
    }
}
