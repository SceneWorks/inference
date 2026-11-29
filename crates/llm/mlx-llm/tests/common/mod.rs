//! Shared test-support for the mlx-llm suites (sc-17768).
//!
//! `tests/common/` is a module directory, not a test target, so this compiles into each integration
//! suite that declares `mod common;` rather than running as its own binary. The crate's own
//! `#[cfg(test)]` unit suites reach the same code through `#[path]` (see `src/lib.rs`) — an
//! integration test links against the public API and so cannot see a `#[cfg(test)]` module, and the
//! reverse (making this `pub` in the library) would put test scaffolding in the shipped surface and
//! force `tempfile` out of `[dev-dependencies]`. One file, both contexts, nothing to keep in step.

pub mod footprint;

use std::path::{Path, PathBuf};

/// A temp fixture path that owns its `TempDir` guard.
///
/// Derefs (and `AsRef`s) to `Path`, so call sites read exactly as they did when these helpers
/// returned a bare `PathBuf` — but the tree now leaves on `Drop`, **including out of a panicking
/// test**, rather than depending on trailing `remove_dir_all(..).ok()` lines. Those ran only on the
/// happy path, which is why the leak was invisible to a green run: measured on `main`, eleven
/// panicking probes left ten `mlx-llm-*` trees under `$TMPDIR`; with this type, none.
///
/// Bind it for as long as the path is read: a dropped `Fixture` takes the directory with it. That
/// matters more here than on the candle side — MLX's `Array::load_safetensors` is lazy, so a
/// `Weights` value or provider read after its fixture dropped would be reading a deleted tree.
pub struct Fixture {
    path: PathBuf,
    guard: tempfile::TempDir,
}

impl Fixture {
    /// A fresh fixture root. `name`, when given, names an entry *inside* that root to point at
    /// instead — the guard still owns the enclosing directory, so the entry cannot outlive it.
    ///
    /// Pass a `name` whenever the code under test wants to create the directory itself: the
    /// snapshot writers, the GGUF converter, and the preparer all refuse a non-empty output, and
    /// they allocate their staging directory as a *sibling* of it. Both land inside the guarded
    /// root this way. See [`assert_fixture_is_a_guarded_entry`].
    pub fn new(prefix: &str, name: Option<&str>) -> Self {
        let guard = tempfile::Builder::new()
            .prefix(prefix)
            .tempdir()
            .expect("fixture temp dir");
        let path = match name {
            Some(entry) => guard.path().join(entry),
            None => guard.path().to_path_buf(),
        };
        Self { path, guard }
    }

    /// The guarded root — the directory that leaves on `Drop`. Equal to the fixture path itself
    /// unless the fixture was minted with a `name`.
    pub fn root(&self) -> &Path {
        self.guard.path()
    }
}

impl std::ops::Deref for Fixture {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.path
    }
}

// `AsRef<Path>` as well as `Deref`: deref coercion does not fire for a generic `impl AsRef<Path>`
// parameter, which is what the `std::fs` entry points take.
impl AsRef<Path> for Fixture {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

// `PrepareSpec` and friends take `impl Into<PathBuf>`; without this, every such call site would
// have to spell out `&*fixture` or `.to_path_buf()`.
impl From<&Fixture> for PathBuf {
    fn from(fixture: &Fixture) -> Self {
        fixture.path.clone()
    }
}

/// Asserts a helper's fixture takes its whole tree with it. Every suite that mints fixtures calls
/// this on its own helper, because the risk this file cannot cover is a *helper* that drops the
/// guard before returning — the leak is invisible from the assertions the suites actually make.
///
/// Give [`Fixture::new`]'s builder `disable_cleanup(true)` and every caller of this goes RED.
pub fn assert_fixture_is_self_removing(fixture: Fixture) {
    let root = fixture.root().to_path_buf();
    assert!(
        root.is_dir(),
        "fixture root was never created: {}",
        root.display()
    );
    drop(fixture);
    assert!(
        !root.exists(),
        "fixture root survived its guard: {}",
        root.display()
    );
}

/// [`assert_fixture_is_self_removing`] plus the containment invariant: the helper points at an
/// entry *inside* its guarded root, not at the root itself.
///
/// Every helper feeding a snapshot writer, the GGUF converter, or the preparer must satisfy this.
/// Those allocate staging as a sibling of the output path (`.{name}.tmp-{pid}-{nonce}`), so a
/// helper quietly switched back to a root-level fixture would push staging *out* of the guard and
/// into `$TMPDIR` — a leak no assertion in the owning suite can see, because the test still passes.
/// Drop the `Some(..)` from the helper's `Fixture::new` and this goes RED.
// This module compiles into eight test binaries and each uses only the subset it needs: the suites
// whose helpers mint root fixtures (`conformance`, `contract_roundtrip`) never call this one.
#[allow(dead_code)]
pub fn assert_fixture_is_a_guarded_entry(fixture: Fixture) {
    assert_eq!(
        fixture.parent(),
        Some(fixture.root()),
        "fixture must point at an entry inside its guarded root ({}), not at the root itself; \
         otherwise the writer's staging sibling escapes the guard",
        fixture.root().display()
    );
    assert_fixture_is_self_removing(fixture);
}

/// Guards [`Fixture`] itself. Compiled into every suite that declares `mod common;` (and into the
/// lib's unit suite), so it runs once per test binary — cheap, and it keeps the guarantee local.
#[test]
fn fixture_removes_its_tree_on_drop() {
    let (root, file) = {
        let fixture = Fixture::new("mlx-llm-fixture-guard-", Some("inner.bin"));
        std::fs::write(&fixture, b"bytes").unwrap();
        let file = fixture.to_path_buf();
        let root = file.parent().unwrap().to_path_buf();
        assert!(file.is_file(), "fixture file not written");
        (root, file)
    };
    assert!(!file.exists(), "fixture file survived: {}", file.display());
    assert!(!root.exists(), "fixture root survived: {}", root.display());
}

/// Two fixtures with the same prefix get different roots — the property the old `{prefix}{pid}`
/// naming lacked, and the reason two `#[test]`s sharing a label (they run concurrently in one
/// process) could collide, or a recycled PID reopen a previous run.
#[test]
fn fixtures_with_the_same_prefix_do_not_collide() {
    let (a, b) = (
        Fixture::new("mlx-llm-fixture-guard-", None),
        Fixture::new("mlx-llm-fixture-guard-", None),
    );
    assert_ne!(a.to_path_buf(), b.to_path_buf());
}

/// Write a loadable snapshot into `dir`: `config.json`, one `model.safetensors` of `weights`, and a
/// word-level `tokenizer.json` (`t0` … `t{vocab-1}`), so a fixture can be loaded through the
/// production `LlamaProvider::load` path.
#[allow(dead_code)] // the integration suites use it; the unit suites do not
pub fn write_snapshot(
    dir: &Path,
    config: &serde_json::Value,
    weights: &std::collections::HashMap<String, mlx_rs::Array>,
    vocab: usize,
) {
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    mlx_rs::Array::save_safetensors(
        weights.iter().map(|(k, v)| (k.as_str(), v)),
        None,
        dir.join("model.safetensors"),
    )
    .unwrap();
    let entries: Vec<String> = (0..vocab).map(|i| format!("\"t{i}\": {i}")).collect();
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"version": "1.0", "added_tokens": [], "normalizer": null,
            "pre_tokenizer": {{ "type": "Whitespace" }}, "post_processor": null, "decoder": null,
            "model": {{ "type": "WordLevel", "vocab": {{ {} }}, "unk_token": "t0" }} }}"#,
            entries.join(", ")
        ),
    )
    .unwrap();
}

/// Write raw PEFT LoRA adapter files (`adapter_config.json` + `adapter_model.safetensors`) into
/// `dir`.
#[allow(dead_code)]
pub fn write_peft_lora_adapter(
    dir: &Path,
    config: &serde_json::Value,
    tensors: &std::collections::BTreeMap<String, mlx_rs::Array>,
) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("adapter_config.json"),
        serde_json::to_vec_pretty(config).unwrap(),
    )
    .unwrap();
    let metadata: std::collections::HashMap<String, String> =
        [("format".to_string(), "pt".to_string())].into();
    mlx_rs::Array::save_safetensors(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        &metadata,
        dir.join("adapter_model.safetensors"),
    )
    .unwrap();
}

/// Parameters for [`write_seeded_qwen_peft_adapter`].
#[allow(dead_code)]
pub struct SeededQwenAdapterOptions<'a> {
    pub targets: &'a [core_llm::adapter::QwenLoraProjection],
    pub rank: u32,
    pub lora_alpha: f64,
    pub use_rslora: bool,
    pub dtype: mlx_rs::Dtype,
    pub seed: u64,
}

/// Write a valid deterministic PEFT LoRA adapter targeting `opts.targets` over a dense Qwen3.5/3.8
/// base `base_config` using non-zero small factors (no learned forward/generate compute).
#[allow(dead_code)]
pub fn write_seeded_qwen_peft_adapter(
    dir: &Path,
    base_config: &serde_json::Value,
    opts: &SeededQwenAdapterOptions<'_>,
) {
    let geom = core_llm::adapter::QwenAdapterGeometry::from_json_value(base_config).unwrap();
    let short_targets: Vec<&str> = opts.targets.iter().map(|p| p.short_name()).collect();
    let cfg = serde_json::json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "Qwen/Qwen3.8-27B",
        "r": opts.rank,
        "lora_alpha": opts.lora_alpha,
        "use_rslora": opts.use_rslora,
        "use_dora": false,
        "fan_in_fan_out": false,
        "bias": "none",
        "target_modules": short_targets,
    });
    let mut state = opts.seed | 1;
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 32) as u32) as f32 / (u32::MAX as f32);
        (bits - 0.5) * 0.2
    };
    let mut tensors = std::collections::BTreeMap::new();
    let r = opts.rank as i32;
    for (layer, &kind) in geom.layer_types.iter().enumerate() {
        for &proj in opts.targets {
            if !proj.applies_to(kind) {
                continue;
            }
            let (out_f, in_f) = proj.projection_shape(&geom).unwrap();
            let a_vals: Vec<f32> = (0..(r as usize * in_f)).map(|_| next_f32()).collect();
            let b_vals: Vec<f32> = (0..(out_f * r as usize)).map(|_| next_f32()).collect();
            let a = mlx_rs::Array::from_slice(&a_vals, &[r, in_f as i32])
                .as_dtype(opts.dtype)
                .unwrap();
            let b = mlx_rs::Array::from_slice(&b_vals, &[out_f as i32, r])
                .as_dtype(opts.dtype)
                .unwrap();
            let pfx = format!(
                "base_model.model.model.language_model.layers.{layer}.{}",
                proj.peft_suffix()
            );
            tensors.insert(format!("{pfx}.lora_A.weight"), a);
            tensors.insert(format!("{pfx}.lora_B.weight"), b);
        }
    }
    write_peft_lora_adapter(dir, &cfg, &tensors);
}
