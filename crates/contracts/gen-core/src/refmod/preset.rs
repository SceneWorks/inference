//! Portable RefMod **graph presets** (SW-6059): the curve-sharing format upstream's Apply node reads
//! and writes (`debug_grid.py` `graph_pnginfo` / `read_graph_meta`, `nodes.py`
//! `_load_graph_preset` / `_save_graph_preset`).
//!
//! A preset is a `(direction, shape, value)` envelope stored as JSON
//! `{"direction": …, "shape": …, "value": …}`:
//!
//! * **PNG** (current): the JSON in a `tEXt` chunk with keyword `graph` — the rendered curve graph
//!   *is* the preset, so sharing the image shares the curve. [`import_graph_preset`] reads it from
//!   any PNG; [`export_graph_preset_png`] embeds it into a PNG the caller rendered.
//! * **JSON** (legacy `<name>.json`): the same object as a file. `value` defaults to `1.0`.
//!
//! Upstream's acceptance rules are kept: `direction` must be one of `CURVE_DIRECTIONS` (the legacy
//! `increase` / `decrease` aliases are **not** valid in a preset), `shape` one of `CURVE_SHAPES`, and
//! `value` anything Python's `float()` takes (a number, a numeric string, a boolean). Where
//! upstream silently falls back to the widget curve on an invalid preset, this returns a typed
//! error naming the defect. A port bound adds that `value` must lie in `0..=1`.
//!
//! The pre-split single-name curves (`flat`, `fade_in`, `fade_out`, `bump`, `dip`) import through
//! [`import_legacy_curve_name`].

use super::curve::{RefModCurveDirection, RefModCurveEnvelope, RefModCurveShape};

/// The PNG `tEXt` keyword upstream stores the graph under.
pub const GRAPH_PRESET_PNG_KEY: &str = "graph";
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
/// The largest preset file accepted (a 1024x1024 graph PNG is well under this).
pub const GRAPH_PRESET_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Typed, actionable preset failures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RefModPresetError {
    #[error("refmod preset: the file is {bytes} bytes, above the {max}-byte bound")]
    TooLarge { bytes: usize, max: usize },
    #[error(
        "refmod preset: not a graph preset — expected a PNG carrying a `graph` text chunk or a \
         JSON object {{\"direction\", \"shape\", \"value\"}}"
    )]
    NotAPreset,
    #[error("refmod preset: malformed PNG: {0}")]
    Png(String),
    #[error(
        "refmod preset: the PNG has no `graph` text chunk — it is an ordinary image, not a curve \
         preset; save the curve again to embed it"
    )]
    MissingGraphChunk,
    #[error(
        "refmod preset: the `graph` chunk is compressed ({0}); upstream writes it uncompressed — \
         re-save the preset"
    )]
    CompressedChunk(&'static str),
    #[error("refmod preset: the graph JSON is invalid: {0}")]
    Json(String),
    #[error(
        "refmod preset: direction {0:?} is not one of constant, concept_at_start, \
         concept_at_middle, concept_at_end, concept_at_ends"
    )]
    UnknownDirection(String),
    #[error(
        "refmod preset: shape {0:?} is not one of linear, ease, sigmoid, tanh, quadratic, cubic, \
         exponential, stair, elastic, bump, dip"
    )]
    UnknownShape(String),
    #[error("refmod preset: value {0} is not a number in 0..=1")]
    BadValue(String),
    #[error(
        "refmod preset: legacy curve {0:?} is unknown — the legacy names are flat, fade_in, \
         fade_out, bump, dip"
    )]
    UnknownLegacyCurve(String),
}

impl From<RefModPresetError> for crate::Error {
    fn from(e: RefModPresetError) -> Self {
        crate::Error::Msg(e.to_string())
    }
}

/// The preset JSON exactly as upstream's `json.dumps` writes it
/// (`{"direction": "…", "shape": "…", "value": 1.0}`).
pub fn export_graph_preset_json(curve: &RefModCurveEnvelope) -> String {
    // The shortest decimal that round-trips the f32 (`0.1` exports as `0.1`, not the widened
    // `0.10000000149011612`); Python's float repr always carries a fractional part.
    let value = curve.value;
    let value = if value.fract() == 0.0 && value.is_finite() {
        format!("{value:.1}")
    } else {
        format!("{value}")
    };
    format!(
        "{{\"direction\": \"{}\", \"shape\": \"{}\", \"value\": {value}}}",
        curve.direction.as_str(),
        curve.shape.as_str()
    )
}

/// Parse the preset JSON object with upstream's rules.
pub fn import_graph_preset_json(text: &str) -> Result<RefModCurveEnvelope, RefModPresetError> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| RefModPresetError::Json(e.to_string()))?;
    let obj = v
        .as_object()
        .ok_or_else(|| RefModPresetError::Json("the graph is not a JSON object".into()))?;
    let name = |k: &str| obj.get(k).and_then(|x| x.as_str()).unwrap_or_default();
    let direction = RefModCurveDirection::parse(name("direction"), false).ok_or_else(|| {
        RefModPresetError::UnknownDirection(
            obj.get("direction")
                .map(|d| d.to_string())
                .unwrap_or_default(),
        )
    })?;
    let shape = RefModCurveShape::parse(name("shape")).ok_or_else(|| {
        RefModPresetError::UnknownShape(obj.get("shape").map(|d| d.to_string()).unwrap_or_default())
    })?;
    // Python `float(data.get("value", 1.0))`.
    let value = match obj.get("value") {
        None => 1.0,
        Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(serde_json::Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(serde_json::Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        Some(other) => return Err(RefModPresetError::BadValue(other.to_string())),
    };
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(RefModPresetError::BadValue(
            obj.get("value").map(|d| d.to_string()).unwrap_or_default(),
        ));
    }
    Ok(RefModCurveEnvelope {
        direction,
        shape,
        value: value as f32,
    })
}

/// A legacy single-name curve (`flat`, `fade_in`, `fade_out`, `bump`, `dip`).
pub fn import_legacy_curve_name(name: &str) -> Result<RefModCurveEnvelope, RefModPresetError> {
    RefModCurveEnvelope::from_legacy_name(name)
        .ok_or_else(|| RefModPresetError::UnknownLegacyCurve(name.into()))
}

/// One PNG chunk: `(type, data)`.
type PngChunk<'a> = ([u8; 4], &'a [u8]);

/// Every chunk of a PNG, CRC-checked, through `IEND`.
fn png_chunks(bytes: &[u8]) -> Result<Vec<PngChunk<'_>>, RefModPresetError> {
    let mut chunks = Vec::new();
    let mut at = PNG_SIGNATURE.len();
    while at < bytes.len() {
        if bytes.len() - at < 12 {
            return Err(RefModPresetError::Png("truncated chunk header".into()));
        }
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().expect("4 bytes")) as usize;
        let kind: [u8; 4] = bytes[at + 4..at + 8].try_into().expect("4 bytes");
        let end = at
            .checked_add(12)
            .and_then(|n| n.checked_add(len))
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| {
                RefModPresetError::Png("a chunk runs past the end of the file".into())
            })?;
        let data = &bytes[at + 8..at + 8 + len];
        let crc = u32::from_be_bytes(bytes[end - 4..end].try_into().expect("4 bytes"));
        if crc != png_crc(&kind, data) {
            return Err(RefModPresetError::Png(format!(
                "chunk {} has a bad CRC",
                String::from_utf8_lossy(&kind)
            )));
        }
        chunks.push((kind, data));
        at = end;
        if &kind == b"IEND" {
            break;
        }
    }
    if chunks.first().map(|c| &c.0) != Some(b"IHDR") {
        return Err(RefModPresetError::Png("the first chunk is not IHDR".into()));
    }
    Ok(chunks)
}

/// The `graph` text of a PNG's `tEXt` / uncompressed `iTXt` chunk, if any.
fn png_graph_text(bytes: &[u8]) -> Result<Option<String>, RefModPresetError> {
    for (kind, data) in png_chunks(bytes)? {
        let Some(nul) = data.iter().position(|&b| b == 0) else {
            continue;
        };
        if &data[..nul] != GRAPH_PRESET_PNG_KEY.as_bytes() {
            continue;
        }
        let rest = &data[nul + 1..];
        match &kind {
            // Latin-1 text.
            b"tEXt" => return Ok(Some(rest.iter().map(|&b| char::from(b)).collect())),
            b"zTXt" => return Err(RefModPresetError::CompressedChunk("zTXt")),
            b"iTXt" => {
                // compression flag, method, language\0, translated keyword\0, UTF-8 text.
                if rest.len() < 2 {
                    return Err(RefModPresetError::Png("truncated iTXt chunk".into()));
                }
                if rest[0] != 0 {
                    return Err(RefModPresetError::CompressedChunk("iTXt"));
                }
                let mut fields = rest[2..].splitn(3, |&b| b == 0);
                let (_, _, text) = (fields.next(), fields.next(), fields.next());
                let text = text.ok_or_else(|| RefModPresetError::Png("truncated iTXt".into()))?;
                return String::from_utf8(text.to_vec())
                    .map(Some)
                    .map_err(|e| RefModPresetError::Png(e.to_string()));
            }
            _ => {}
        }
    }
    Ok(None)
}

/// Import a graph preset from file bytes — a PNG with an embedded `graph` chunk, or a legacy JSON
/// preset (detected by content, not by name).
pub fn import_graph_preset(bytes: &[u8]) -> Result<RefModCurveEnvelope, RefModPresetError> {
    if bytes.len() > GRAPH_PRESET_MAX_BYTES {
        return Err(RefModPresetError::TooLarge {
            bytes: bytes.len(),
            max: GRAPH_PRESET_MAX_BYTES,
        });
    }
    if bytes.starts_with(&PNG_SIGNATURE) {
        let text = png_graph_text(bytes)?.ok_or(RefModPresetError::MissingGraphChunk)?;
        if text.is_empty() {
            return Err(RefModPresetError::MissingGraphChunk);
        }
        return import_graph_preset_json(&text);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| RefModPresetError::NotAPreset)?;
    let text = text.trim_start_matches('\u{feff}');
    if !text.trim_start().starts_with('{') {
        return Err(RefModPresetError::NotAPreset);
    }
    import_graph_preset_json(text)
}

/// Embed `curve` into `png` as the upstream `graph` `tEXt` chunk (right after `IHDR`), replacing any
/// graph chunk already present. The image itself — normally the rendered curve graph — is the
/// caller's.
pub fn export_graph_preset_png(
    png: &[u8],
    curve: &RefModCurveEnvelope,
) -> Result<Vec<u8>, RefModPresetError> {
    curve
        .validate("graph preset")
        .map_err(|_| RefModPresetError::BadValue(curve.value.to_string()))?;
    if !png.starts_with(&PNG_SIGNATURE) {
        return Err(RefModPresetError::Png("not a PNG (bad signature)".into()));
    }
    let chunks = png_chunks(png)?;
    let mut text = GRAPH_PRESET_PNG_KEY.as_bytes().to_vec();
    text.push(0);
    text.extend_from_slice(export_graph_preset_json(curve).as_bytes());
    let mut out = PNG_SIGNATURE.to_vec();
    let mut push = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&png_crc(kind, data).to_be_bytes());
    };
    for (i, (kind, data)) in chunks.iter().enumerate() {
        let is_graph = matches!(kind, b"tEXt" | b"zTXt" | b"iTXt")
            && data.split(|&b| b == 0).next() == Some(GRAPH_PRESET_PNG_KEY.as_bytes());
        if !is_graph {
            push(kind, data);
        }
        if i == 0 {
            push(b"tEXt", &text);
        }
    }
    Ok(out)
}

/// PNG's CRC-32 (ISO-HDLC) over the chunk type and data.
fn png_crc(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in kind.iter().chain(data) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}
