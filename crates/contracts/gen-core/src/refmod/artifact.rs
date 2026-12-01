//! The RefMod `.safetensors` artifact: upstream-compatible read/write and untrusted-file validation.
//!
//! # Format (upstream `H3RefMod.save` / `.load`, `core:581-630`)
//!
//! * One tensor, **`latent`**, `[1, 24, T, H, W]`. Upstream always writes F16; F16, BF16 and F32
//!   are accepted on read.
//! * Header `__metadata__` key **`refmod_meta`** = a JSON **string** of an object (format version 2,
//!   fourteen keys). Legacy files carried the same object in a sidecar `<stem>.json` instead.
//! * Missing keys default exactly as upstream's loader does; `mode` aliases `full` → `encode` and
//!   `pooled` → `training` are normalized on read.
//!
//! # What this port adds (port decisions, not parity — upstream checks none of them)
//!
//! * Metadata `latent_t/h/w` must equal the tensor's, and `kind` must agree with `T` (`image` iff
//!   `T == 1`); upstream trusts the metadata and never cross-checks.
//! * Exactly one tensor; finite values; even, positive `H`/`W`; [`super::REFMOD_MAX_TOKENS`]; file
//!   and header byte bounds. A format-v5 RefLoRA `bundle` is refused by name.
//! * Keys this port does not model are **preserved** across read → write, and SceneWorks provenance
//!   rides under the namespaced [`SCENEWORKS_PROVENANCE_KEY`], which upstream's loader (it reads only
//!   its own fourteen keys) ignores.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{
    validate_latent_shape, RefModError, RefModLatentTensor, RefModSourceDtype,
    REFMOD_LATENT_CHANNELS,
};

/// The header metadata key upstream stores the JSON under.
pub const REFMOD_META_KEY: &str = "refmod_meta";
/// The single tensor key.
pub const REFMOD_TENSOR_NAME: &str = "latent";
/// The `_format_version` upstream writes (and never reads).
pub const REFMOD_FORMAT_VERSION: u64 = 2;
/// The namespaced metadata key SceneWorks provenance is stored under.
pub const SCENEWORKS_PROVENANCE_KEY: &str = "sceneworks";
/// Port decision: the largest safetensors header accepted (upstream RefMod headers are ~1 KB).
pub const REFMOD_MAX_HEADER_BYTES: u64 = 1024 * 1024;
/// Port decision: the largest RefMod file accepted — an F32 latent at the token bound plus the
/// header bound, rounded up.
pub const REFMOD_MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// Upstream's `CONCEPT_TYPES`, verbatim and in order (`core:59-66`). Not enforced on read (upstream
/// accepts any string and maps an empty one to `generic`); the extraction recipe validates against it.
pub const CONCEPT_TYPES: [&str; 6] = [
    "generic",
    "identity",
    "pose_motion",
    "clothing",
    "background",
    "style",
];

/// The fourteen keys upstream writes, in its order.
const UPSTREAM_KEYS: [&str; 14] = [
    "name",
    "kind",
    "latent_h",
    "latent_w",
    "latent_t",
    "mode",
    "source",
    "source_shape",
    "pool",
    "optimize_steps",
    "tags",
    "description",
    "concept_type",
    "_format_version",
];

/// Upstream's `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefModKind {
    /// One latent frame.
    Image,
    /// A stack of latent frames.
    Video,
}

impl RefModKind {
    /// The metadata spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }

    /// The kind a latent of `frames` latent frames is (`nodes:1479`).
    pub fn for_frames(frames: usize) -> Self {
        if frames > 1 {
            Self::Video
        } else {
            Self::Image
        }
    }
}

/// The VAE a RefMod was encoded with.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefModVaeIdentity {
    /// Model repository (e.g. `MiniMaxAI/MiniMax-H3`).
    pub repo: String,
    /// Exact revision.
    pub revision: String,
}

/// SceneWorks provenance, stored under [`SCENEWORKS_PROVENANCE_KEY`]. Every field is optional on
/// read so an older or partial block still loads; unknown fields are preserved.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RefModProvenance {
    /// `sha256` of every source, in source order.
    pub source_fingerprints: Vec<String>,
    /// The extraction recipe, as SceneWorks recorded it.
    pub recipe: Option<Value>,
    /// The VAE that encoded the latent.
    pub vae: Option<RefModVaeIdentity>,
    /// The inference engine revision (pin) that extracted it.
    pub engine_revision: Option<String>,
    /// The tensor backend that extracted it (`mlx` / `candle`).
    pub backend: Option<String>,
    /// What the extraction actually produced (written by the extractor).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extraction: Option<RefModExtractionRecord>,
    /// Fields this version does not model, preserved verbatim.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The extractor's record of what it produced, stored in [`RefModProvenance::extraction`]: the
/// actual latent geometry and token count, and which stacked frames the budget fit kept. The
/// effective recipe is [`RefModProvenance::recipe`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RefModExtractionRecord {
    /// The stored latent `[24, T, H, W]`.
    pub latent_shape: Vec<usize>,
    /// Tokens it injects.
    pub tokens: usize,
    /// Sources encoded.
    pub sources: usize,
    /// Latent frames after stacking and the multiplier, before the budget fit.
    pub stacked_frames: usize,
    /// Indices (into those stacked frames) the budget fit kept, in order.
    pub kept_frames: Vec<usize>,
}

/// `refmod_meta`, with upstream's defaults applied and everything else preserved.
#[derive(Clone, Debug, PartialEq)]
pub struct RefModMeta {
    /// Mod name (defaults to the file stem).
    pub name: String,
    /// `image` or `video`.
    pub kind: RefModKind,
    /// Latent height.
    pub latent_h: usize,
    /// Latent width.
    pub latent_w: usize,
    /// Latent frames (`1` for an image).
    pub latent_t: usize,
    /// `encode` / `training` (aliases normalized); any other string is preserved as written.
    pub mode: String,
    /// `image` / `video` / `stack` (free text upstream).
    pub source: String,
    /// Per-source pre-pool latent dims, `"TxHxW"` joined by `" +"`.
    pub source_shape: String,
    /// Human-readable pooling / resolution note.
    pub pool: String,
    /// Identity-refinement steps (`0` in encode mode).
    pub optimize_steps: u64,
    /// Auto-generated tags.
    pub tags: Vec<String>,
    /// Free-text description.
    pub description: String,
    /// One of [`CONCEPT_TYPES`] when written by an extractor; any string on read.
    pub concept_type: String,
    /// `_format_version` as read (`None` when absent); written as [`REFMOD_FORMAT_VERSION`].
    pub format_version: Option<u64>,
    /// SceneWorks provenance, when present.
    pub provenance: Option<RefModProvenance>,
    /// Keys neither upstream nor this port models, preserved verbatim across read → write.
    pub extra: Map<String, Value>,
}

impl RefModMeta {
    /// Parse a `refmod_meta` object with upstream's defaults. `stem` is the file stem the `name`
    /// defaults to; `shape` is the tensor `[T, H, W]` the geometry keys default to.
    pub fn from_json_object(
        object: &Map<String, Value>,
        stem: &str,
        shape: [usize; 3],
    ) -> Result<Self, RefModError> {
        let string = |field: &'static str, default: &str| -> Result<String, RefModError> {
            match object.get(field) {
                None | Some(Value::Null) => Ok(default.to_string()),
                Some(Value::String(s)) => Ok(s.clone()),
                Some(other) => Err(RefModError::MetadataField {
                    field,
                    expected: "a string",
                    got: json_type(other),
                }),
            }
        };
        let integer = |field: &'static str, default: u64| -> Result<u64, RefModError> {
            match object.get(field) {
                None | Some(Value::Null) => Ok(default),
                // Upstream's `int(...)` also accepts an integral float such as `2.0`.
                Some(Value::Number(n)) => n
                    .as_u64()
                    .or_else(|| {
                        n.as_f64()
                            .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
                            .filter(|f| *f <= u64::MAX as f64)
                            .map(|f| f as u64)
                    })
                    .ok_or_else(|| RefModError::MetadataField {
                        field,
                        expected: "a non-negative integer",
                        got: n.to_string(),
                    }),
                // Upstream's `int(meta.get(...))` also accepts an integer string.
                Some(Value::String(s)) => {
                    s.trim()
                        .parse::<u64>()
                        .map_err(|_| RefModError::MetadataField {
                            field,
                            expected: "a non-negative integer",
                            got: format!("{s:?}"),
                        })
                }
                Some(other) => Err(RefModError::MetadataField {
                    field,
                    expected: "a non-negative integer",
                    got: json_type(other),
                }),
            }
        };
        // Upstream defaults an absent `kind` to "image" (`core.H3RefMod.load`), which would refuse a
        // legacy multi-frame file that predates the key. Port decision (SW-6062): an absent `kind`
        // is inferred from the tensor — more than one latent frame is a video.
        let inferred_kind = if shape[0] > 1 { "video" } else { "image" };
        let kind_str = string("kind", inferred_kind)?;
        let kind = match kind_str.as_str() {
            "image" => RefModKind::Image,
            "video" => RefModKind::Video,
            other => {
                return Err(RefModError::UnsupportedKind {
                    kind: other.to_string(),
                    hint: if other == "bundle" {
                        " — this is a RefLoRA bundle (format v5: a LoRA plus `ref_N` latents), \
                         which is not a RefMod and is not supported"
                            .to_string()
                    } else {
                        String::new()
                    },
                })
            }
        };
        let usize_of = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
        let tags = match object.get("tags") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| match v {
                    Value::String(s) => Ok(s.clone()),
                    other => Err(RefModError::MetadataField {
                        field: "tags",
                        expected: "a list of strings",
                        got: json_type(other),
                    }),
                })
                .collect::<Result<_, _>>()?,
            Some(other) => {
                return Err(RefModError::MetadataField {
                    field: "tags",
                    expected: "a list of strings",
                    got: json_type(other),
                })
            }
        };
        let mode = normalize_mode(&string("mode", "training")?);
        // `str(meta.get("description", "") or "")` and `... or "generic"`: an empty value defaults.
        let description = string("description", "")?;
        let concept_type = match string("concept_type", "generic")? {
            s if s.is_empty() => "generic".to_string(),
            s => s,
        };
        // Upstream writes `_format_version` and never reads it, so an unreadable value is
        // ignored (kept as `None`) rather than failing the load.
        let format_version = match object.get("_format_version") {
            None | Some(Value::Null) => None,
            Some(_) => integer("_format_version", REFMOD_FORMAT_VERSION).ok(),
        };
        // A `sceneworks` key this version cannot read (another tool's value, or a malformed block)
        // is preserved verbatim as an extra key rather than failing the load: upstream ignores
        // every key it does not model, and the latent is still valid.
        let provenance = match object.get(SCENEWORKS_PROVENANCE_KEY) {
            Some(v @ Value::Object(_)) => {
                serde_json::from_value::<RefModProvenance>(v.clone()).ok()
            }
            _ => None,
        };
        let extra = object
            .iter()
            .filter(|(k, _)| {
                !UPSTREAM_KEYS.contains(&k.as_str())
                    && (k.as_str() != SCENEWORKS_PROVENANCE_KEY || provenance.is_none())
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut latent_t = usize_of(integer("latent_t", shape[0] as u64)?);
        // `H3RefMod.__post_init__` forces an image's `latent_t` to 1.
        if kind == RefModKind::Image {
            latent_t = 1;
        }
        Ok(Self {
            name: string("name", stem)?,
            kind,
            latent_h: usize_of(integer("latent_h", shape[1] as u64)?),
            latent_w: usize_of(integer("latent_w", shape[2] as u64)?),
            latent_t,
            mode,
            source: string("source", "")?,
            source_shape: string("source_shape", "")?,
            pool: string("pool", "")?,
            optimize_steps: integer("optimize_steps", 0)?,
            tags,
            description,
            concept_type,
            format_version,
            provenance,
            extra,
        })
    }

    /// The JSON object written into `refmod_meta`: upstream's fourteen keys in upstream's order,
    /// then the provenance block, then every preserved extra key. Serialized with Python
    /// `json.dumps`' default separators.
    pub fn to_json_string(&self) -> String {
        let mut parts: Vec<(String, Value)> = vec![
            ("name".into(), Value::from(self.name.clone())),
            ("kind".into(), Value::from(self.kind.as_str())),
            ("latent_h".into(), Value::from(self.latent_h)),
            ("latent_w".into(), Value::from(self.latent_w)),
            ("latent_t".into(), Value::from(self.latent_t)),
            ("mode".into(), Value::from(self.mode.clone())),
            ("source".into(), Value::from(self.source.clone())),
            (
                "source_shape".into(),
                Value::from(self.source_shape.clone()),
            ),
            ("pool".into(), Value::from(self.pool.clone())),
            ("optimize_steps".into(), Value::from(self.optimize_steps)),
            ("tags".into(), Value::from(self.tags.clone())),
            ("description".into(), Value::from(self.description.clone())),
            (
                "concept_type".into(),
                Value::from(self.concept_type.clone()),
            ),
            ("_format_version".into(), Value::from(REFMOD_FORMAT_VERSION)),
        ];
        if let Some(p) = &self.provenance {
            parts.push((
                SCENEWORKS_PROVENANCE_KEY.into(),
                serde_json::to_value(p).expect("provenance serializes"),
            ));
        }
        for (k, v) in &self.extra {
            // Typed provenance, when set, replaces a preserved foreign `sceneworks` value; upstream's
            // own keys are always the typed fields above. Neither is ever written twice.
            let shadowed = UPSTREAM_KEYS.contains(&k.as_str())
                || (k == SCENEWORKS_PROVENANCE_KEY && self.provenance.is_some());
            if !shadowed {
                parts.push((k.clone(), v.clone()));
            }
        }
        let body: Vec<String> = parts
            .iter()
            .map(|(k, v)| {
                format!(
                    "{}: {}",
                    Value::from(k.as_str()),
                    serde_json::to_string(v).expect("json value serializes")
                )
            })
            .collect();
        format!("{{{}}}", body.join(", "))
    }

    /// Tokens this metadata declares (`latent_t · (latent_h/2) · (latent_w/2)`).
    pub fn token_count(&self) -> usize {
        super::token_count(self.latent_t, self.latent_h, self.latent_w)
    }

    /// Port-decision geometry check: metadata agrees with the tensor, and `kind` agrees with `T`.
    pub fn check_geometry(&self, latent: &RefModLatentTensor) -> Result<(), RefModError> {
        for (field, meta, tensor) in [
            ("latent_t", self.latent_t, latent.frames()),
            ("latent_h", self.latent_h, latent.height()),
            ("latent_w", self.latent_w, latent.width()),
        ] {
            if meta != tensor {
                return Err(RefModError::GeometryMismatch {
                    field,
                    meta,
                    tensor,
                });
            }
        }
        let want = RefModKind::for_frames(latent.frames());
        if self.kind != want {
            return Err(RefModError::UnsupportedKind {
                kind: self.kind.as_str().to_string(),
                hint: format!(
                    " for a {}-frame latent — a RefMod is \"image\" exactly when it has one latent \
                     frame and \"video\" otherwise; this file's metadata disagrees with its latent",
                    latent.frames()
                ),
            });
        }
        Ok(())
    }
}

/// `core.normalize_mode`: `full` → `encode`, `pooled` → `training`, anything else unchanged.
pub fn normalize_mode(mode: &str) -> String {
    match mode {
        "full" => "encode".to_string(),
        "pooled" => "training".to_string(),
        other => other.to_string(),
    }
}

fn json_type(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => format!("a boolean ({b})"),
        Value::Number(n) => format!("a number ({n})"),
        Value::String(s) => format!("a string ({s:?})"),
        Value::Array(_) => "a list".into(),
        Value::Object(_) => "an object".into(),
    }
}

/// A validated RefMod: its latent and its metadata, guaranteed to agree.
#[derive(Clone, Debug, PartialEq)]
pub struct RefModArtifact {
    /// The latent, `[24, T, H, W]`.
    pub latent: RefModLatentTensor,
    /// The metadata.
    pub meta: RefModMeta,
}

impl RefModArtifact {
    /// Pair a latent with metadata, enforcing that they agree.
    pub fn new(latent: RefModLatentTensor, meta: RefModMeta) -> Result<Self, RefModError> {
        meta.check_geometry(&latent)?;
        Ok(Self { latent, meta })
    }

    /// Read and validate an artifact from bytes. `sidecar` is the legacy `<stem>.json`, used only
    /// when the header carries no parseable `refmod_meta`; `stem` is what `name` defaults to.
    pub fn read_safetensors_bytes(
        bytes: &[u8],
        sidecar: Option<&[u8]>,
        stem: &str,
    ) -> Result<Self, RefModError> {
        if bytes.len() as u64 > REFMOD_MAX_FILE_BYTES {
            return Err(RefModError::FileTooLarge {
                bytes: bytes.len() as u64,
                max: REFMOD_MAX_FILE_BYTES,
            });
        }
        let Some(len_bytes) = bytes.get(..8) else {
            return Err(RefModError::Container(format!(
                "{} bytes is too short to hold a safetensors header",
                bytes.len()
            )));
        };
        let header_len = u64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
        if header_len > REFMOD_MAX_HEADER_BYTES {
            return Err(RefModError::HeaderTooLarge {
                bytes: header_len,
                max: REFMOD_MAX_HEADER_BYTES,
            });
        }
        let st = safetensors::SafeTensors::deserialize(bytes)
            .map_err(|e| RefModError::Container(e.to_string()))?;
        let (_, header) = safetensors::SafeTensors::read_metadata(bytes)
            .map_err(|e| RefModError::Container(e.to_string()))?;

        let mut names: Vec<String> = st.names().into_iter().cloned().collect();
        names.sort();
        if !names.iter().any(|n| n == REFMOD_TENSOR_NAME) {
            let hint = if names.iter().any(|n| n.starts_with("ref_"))
                || names.iter().any(|n| n.starts_with("lora_"))
            {
                " — this looks like a RefLoRA bundle (a LoRA plus `ref_N` latents), which is not \
                 a RefMod and is not supported"
                    .to_string()
            } else {
                String::new()
            };
            return Err(RefModError::MissingTensor { found: names, hint });
        }
        let extra: Vec<String> = names
            .iter()
            .filter(|n| n.as_str() != REFMOD_TENSOR_NAME)
            .cloned()
            .collect();
        if !extra.is_empty() {
            return Err(RefModError::UnexpectedTensors { extra });
        }
        let view = st
            .tensor(REFMOD_TENSOR_NAME)
            .map_err(|e| RefModError::Container(e.to_string()))?;
        let dtype = match view.dtype() {
            safetensors::Dtype::F16 => RefModSourceDtype::F16,
            safetensors::Dtype::BF16 => RefModSourceDtype::Bf16,
            safetensors::Dtype::F32 => RefModSourceDtype::F32,
            other => {
                return Err(RefModError::UnsupportedDtype {
                    dtype: format!("{other:?}"),
                })
            }
        };
        let shape = view.shape().to_vec();
        validate_latent_shape(&shape)?;
        let raw = view.data();
        let elements = shape.iter().product::<usize>();
        let expected = elements * dtype.size_bytes();
        if raw.len() != expected {
            return Err(RefModError::PayloadSize {
                bytes: raw.len(),
                expected,
            });
        }
        let data: Vec<f32> = match dtype {
            RefModSourceDtype::F16 => raw
                .chunks_exact(2)
                .map(|b| crate::numeric::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            RefModSourceDtype::Bf16 => raw
                .chunks_exact(2)
                .map(|b| crate::numeric::bf16_value(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            RefModSourceDtype::F32 => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        };
        let latent = RefModLatentTensor::new(
            [REFMOD_LATENT_CHANNELS, shape[2], shape[3], shape[4]],
            data,
            dtype,
        )?;

        // Header metadata first, then the legacy sidecar; a parse failure in either is "absent",
        // exactly as upstream's `read_refmod_meta` treats it.
        let mut detail = String::new();
        let header_meta = header
            .metadata()
            .as_ref()
            .and_then(|m| m.get(REFMOD_META_KEY))
            .and_then(|s| match serde_json::from_str::<Value>(s) {
                Ok(Value::Object(o)) => Some(o),
                Ok(_) => {
                    detail = " (the header value is not a JSON object)".into();
                    None
                }
                Err(e) => {
                    detail = format!(" (header JSON: {e})");
                    None
                }
            });
        let object = match header_meta {
            Some(o) => o,
            None => match sidecar.map(serde_json::from_slice::<Value>) {
                Some(Ok(Value::Object(o))) => o,
                Some(Ok(_)) => {
                    detail.push_str(" (the sidecar `.json` is not a JSON object)");
                    return Err(RefModError::MissingMetadata { detail });
                }
                Some(Err(e)) => {
                    detail.push_str(&format!(" (sidecar JSON: {e})"));
                    return Err(RefModError::MissingMetadata { detail });
                }
                None => return Err(RefModError::MissingMetadata { detail }),
            },
        };
        let meta = RefModMeta::from_json_object(
            &object,
            stem,
            [latent.frames(), latent.height(), latent.width()],
        )?;
        Self::new(latent, meta)
    }

    /// Read and validate `path` (`<stem>.safetensors`), falling back to the legacy sidecar
    /// `<stem>.json` beside it when the header has no metadata. The file is size-checked before it
    /// is read, and read with a hard bound.
    pub fn read_path(path: &Path) -> Result<Self, RefModError> {
        let io = |e: std::io::Error| RefModError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        };
        let file = std::fs::File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        if len > REFMOD_MAX_FILE_BYTES {
            return Err(RefModError::FileTooLarge {
                bytes: len,
                max: REFMOD_MAX_FILE_BYTES,
            });
        }
        let mut bytes = Vec::with_capacity(len as usize);
        file.take(REFMOD_MAX_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(io)?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let sidecar_path = path.with_extension("json");
        let mut oversized_sidecar = None;
        let sidecar = match std::fs::File::open(&sidecar_path) {
            Ok(f) => {
                let sidecar_len = f.metadata().map_err(io)?.len();
                if sidecar_len > REFMOD_MAX_HEADER_BYTES {
                    // Not read: reported only if the header carries no metadata of its own.
                    oversized_sidecar = Some(sidecar_len);
                    None
                } else {
                    let mut s = Vec::new();
                    f.take(REFMOD_MAX_HEADER_BYTES)
                        .read_to_end(&mut s)
                        .map_err(io)?;
                    Some(s)
                }
            }
            Err(_) => None,
        };
        match Self::read_safetensors_bytes(&bytes, sidecar.as_deref(), &stem) {
            Err(RefModError::MissingMetadata { .. }) if oversized_sidecar.is_some() => {
                Err(RefModError::SidecarTooLarge {
                    path: sidecar_path.display().to_string(),
                    bytes: oversized_sidecar.unwrap_or_default(),
                    max: REFMOD_MAX_HEADER_BYTES,
                })
            }
            other => other,
        }
    }

    /// Serialize as an upstream-compatible `.safetensors`: one `latent` tensor `[1, 24, T, H, W]` in
    /// the latent's source dtype (F16 for everything an extractor produces) and `refmod_meta` in the
    /// header.
    pub fn to_safetensors_bytes(&self) -> Vec<u8> {
        let dtype = self.latent.source_dtype();
        let mut payload = Vec::with_capacity(self.latent.data().len() * dtype.size_bytes());
        for &v in self.latent.data() {
            match dtype {
                RefModSourceDtype::F16 => {
                    payload.extend_from_slice(&crate::numeric::f16_bits(v).to_le_bytes())
                }
                RefModSourceDtype::Bf16 => {
                    payload.extend_from_slice(&crate::numeric::bf16_bits(v).to_le_bytes())
                }
                RefModSourceDtype::F32 => payload.extend_from_slice(&v.to_le_bytes()),
            }
        }
        let [c, t, h, w] = self.latent.shape();
        let header = serde_json::json!({
            "__metadata__": { REFMOD_META_KEY: self.meta.to_json_string() },
            REFMOD_TENSOR_NAME: {
                "dtype": dtype.as_str(),
                "shape": [1, c, t, h, w],
                "data_offsets": [0, payload.len()],
            },
        });
        let mut header = serde_json::to_vec(&header).expect("header serializes");
        // safetensors aligns the payload to 8 bytes by space-padding the header.
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header.len() + payload.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(&payload);
        out
    }

    /// Tokens this RefMod injects.
    pub fn token_count(&self) -> usize {
        self.latent.token_count()
    }
}
