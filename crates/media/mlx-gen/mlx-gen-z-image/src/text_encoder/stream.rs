//! Z-Image text-encoder streaming source validation and iOS layer pricing metadata.
//!
//! Actual sequential block-windowed execution now lives in [`mlx_llm::CausalLm::from_source_sequential`]
//! (`mlx_llm::residency::SequentialStack`). This module retains:
//! - [`LayerPricingMeta`] and [`layer_counted`]: payload-free shape/dtype metadata used by
//!   `crate::quantum_pricing` and the iOS `TE_LAYER` quantum guard (no forward graph or transformer
//!   block implementation).
//! - [`ValidatedStreamGuard`]: rechecks the retained `ValidatedEncoderSource` before and after
//!   deferred window opens.

use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result, WeightsSource};

use super::ZTextEncoderConfig;

pub(crate) const ATTENTION_LINEAR_PATHS: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];
pub(crate) const MLP_LINEAR_PATHS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// Pure header/shape metadata for one Qwen3 decoder layer, used to price the iOS `TE_LAYER`
/// execution quantum without retaining a local transformer block or forward graph.
#[derive(Clone, Debug)]
pub(crate) struct LayerPricingMeta {
    hidden: u64,
    head_dim: u64,
    q_width: u64,
    kv_width: u64,
    intermediate: u64,
    dense_elements: u64,
    weight_width_bytes: Option<u64>,
    /// Precomputed packed-copy bytes produced if `quantize(bits)` is replayed on dense projections.
    quantize_bytes_q4: u64,
    quantize_bytes_q8: u64,
}

impl LayerPricingMeta {
    /// Extract pure pricing geometry from `view` at layer `prefix`, touching the exact keys that
    /// [`mlx_llm::CausalLm`] loads for one Qwen3 layer.
    pub(crate) fn from_weights(
        view: &Weights,
        prefix: &str,
        cfg: &ZTextEncoderConfig,
    ) -> Result<Self> {
        let input_ln = view.require(&super::join(prefix, "input_layernorm.weight"))?;
        let _post_ln = view.require(&super::join(prefix, "post_attention_layernorm.weight"))?;
        let attn_prefix = super::join(prefix, "self_attn");
        let _q_norm = view.require(&super::join(&attn_prefix, "q_norm.weight"))?;
        let _k_norm = view.require(&super::join(&attn_prefix, "k_norm.weight"))?;
        let mlp_prefix = super::join(prefix, "mlp");

        let q = crate::quant::lin(view, &super::join(&attn_prefix, "q_proj"), false)?;
        let k = crate::quant::lin(view, &super::join(&attn_prefix, "k_proj"), false)?;
        let v = crate::quant::lin(view, &super::join(&attn_prefix, "v_proj"), false)?;
        let o = crate::quant::lin(view, &super::join(&attn_prefix, "o_proj"), false)?;
        let gate = crate::quant::lin(view, &super::join(&mlp_prefix, "gate_proj"), false)?;
        let up = crate::quant::lin(view, &super::join(&mlp_prefix, "up_proj"), false)?;
        let down = crate::quant::lin(view, &super::join(&mlp_prefix, "down_proj"), false)?;

        let rows = |lin: &mlx_gen::adapters::AdaptableLinear| {
            lin.base_shape().first().map_or(0, |&d| d.max(0) as u64)
        };
        let projs = [&q, &k, &v, &o, &gate, &up, &down];
        let hidden = input_ln.size() as u64;
        let head_dim = cfg.head_dim.max(1) as u64;
        let q_width = rows(&q);
        let kv_width = rows(&k);
        let intermediate = rows(&gate);
        let dense_elements: u64 = projs
            .iter()
            .filter(|lin| !lin.is_quantized())
            .map(|lin| {
                lin.base_shape()
                    .iter()
                    .fold(1u64, |a, &d| a.saturating_mul(d.max(0) as u64))
            })
            .sum();
        let weight_width_bytes = q.weight_dtype().map(mlx_gen::ios_quantum::dtype_bytes);
        let quantize_bytes_q4: u64 = projs
            .iter()
            .map(|lin| crate::quantum::quantize_bytes(lin, 4))
            .sum();
        let quantize_bytes_q8: u64 = projs
            .iter()
            .map(|lin| crate::quantum::quantize_bytes(lin, 8))
            .sum();

        Ok(Self {
            hidden,
            head_dim,
            q_width,
            kv_width,
            intermediate,
            dense_elements,
            weight_width_bytes,
            quantize_bytes_q4,
            quantize_bytes_q8,
        })
    }

    /// Update metadata to reflect in-place quantization (dense projections become packed).
    pub(crate) fn mark_quantized(&mut self) {
        self.dense_elements = 0;
        self.weight_width_bytes = None;
        self.quantize_bytes_q4 = 0;
        self.quantize_bytes_q8 = 0;
    }

    /// Counted iOS quantum geometry over `[batch, tokens, hidden]` at `element_bytes`.
    pub(crate) fn quantum_geometry(
        &self,
        batch: i32,
        tokens: i32,
        element_bytes: u64,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> mlx_gen::ios_quantum::AttentionBlockGeometry {
        let units = |width: u64| width.div_ceil(self.hidden.max(1));
        let weight_width = self.weight_width_bytes.unwrap_or(element_bytes);
        let n = tokens.max(0) as u64;
        mlx_gen::ios_quantum::AttentionBlockGeometry {
            batch: batch.max(0) as u64,
            tokens: n,
            dim: self.hidden,
            heads: self.q_width / self.head_dim,
            context_tokens: 0,
            ff_hidden: self.intermediate,
            query_rows: n,
            element_bytes,
            weight_bytes: if weight_width < element_bytes {
                self.dense_elements.saturating_mul(element_bytes)
            } else {
                0
            },
            attn_hidden_live: 10
                + 8 * units(self.q_width)
                + 5 * units(self.kv_width)
                + 3 * units(self.intermediate),
            context_live: 0,
            scores: mlx_gen::ios_quantum::sdpa_scores(
                backend,
                self.head_dim,
                element_bytes,
                &[(n, n, n)],
            ),
            mlp_hidden_live: 0,
            ff_live: 0,
        }
    }

    /// [`Self::quantum_geometry`]'s counted scratch price.
    pub(crate) fn quantum_scratch(
        &self,
        batch: i32,
        tokens: i32,
        element_bytes: u64,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        mlx_gen::ios_quantum::attention_block_bytes(self.quantum_geometry(
            batch,
            tokens,
            element_bytes,
            backend,
        ))
    }

    /// The packed bytes `quantize(bits)` builds from the layer's dense projections (0 when packed).
    pub(crate) fn quantize_bytes(&self, bits: i32) -> u64 {
        match bits {
            4 => self.quantize_bytes_q4,
            8 => self.quantize_bytes_q8,
            _ => 0,
        }
    }
}

/// Inspect one encoder layer at `prefix` from `view` (lazy handles: nothing is read), drain the
/// view of exactly the tensors it read, and return `(LayerPricingMeta, read_bytes)` where
/// `read_bytes` is the page-rounded stored capacity of those tensors plus any replayed quantization
/// packed copies. Shared with header-only iOS pricing (`crate::quantum_pricing`).
pub(crate) fn layer_counted(
    view: &mut Weights,
    prefix: &str,
    cfg: &ZTextEncoderConfig,
    quant_bits: Option<i32>,
) -> Result<(LayerPricingMeta, u64)> {
    let meta = LayerPricingMeta::from_weights(view, prefix, cfg)?;
    let mut extra = view
        .accessed_entries()
        .iter()
        .fold(0u64, |total, (_, array)| {
            total.saturating_add(mlx_gen::ios_quantum::allocated_bytes(array.nbytes() as u64))
        });
    view.remove_accessed();
    if let Some(bits) = quant_bits {
        extra = extra.saturating_add(meta.quantize_bytes(bits));
    }
    Ok((meta, extra))
}

/// Retained validated-source guard for a streamed Z-Image text encoder, rechecked before and after
/// deferred window materializations so streaming cannot outlive the validation boundary.
pub(crate) struct ValidatedStreamGuard {
    validated: mlx_gen::gen_core::ValidatedEncoderSource,
    cfg: ZTextEncoderConfig,
    quant_bits: Option<i32>,
}

impl ValidatedStreamGuard {
    pub(crate) fn new(
        validated: mlx_gen::gen_core::ValidatedEncoderSource,
        cfg: ZTextEncoderConfig,
    ) -> Self {
        Self {
            validated,
            cfg,
            quant_bits: None,
        }
    }

    pub(crate) fn set_quant_bits(&mut self, bits: i32) {
        self.quant_bits = Some(bits);
    }

    /// Open a fresh lazy view of the validated source, rejecting post-validation tampering.
    #[cfg(test)]
    pub(crate) fn open(&self) -> Result<Weights> {
        let open = |source: &WeightsSource| match source {
            WeightsSource::Dir(dir) => Weights::from_dir(dir),
            WeightsSource::File(file) => Weights::from_file(file),
        };
        self.validated.read_unchanged(open)
    }

    /// Recheck that the validated source has not changed on disk since validation.
    pub(crate) fn ensure_source_unchanged(&self) -> Result<()> {
        self.validated.read_unchanged::<(), Error>(|_| Ok(()))
    }

    /// Compute the per-layer stored read capacity + optional load-time quantization bytes for iOS
    /// `TE_LAYER` quantum pricing under streamed execution.
    pub(crate) fn layer_read_bytes(&self, prefix: &str, layer_idx: usize) -> Result<u64> {
        let open = |source: &WeightsSource| match source {
            WeightsSource::Dir(dir) => Weights::from_dir(dir),
            WeightsSource::File(file) => Weights::from_file(file),
        };
        let mut view = self.validated.read_unchanged(open)?;
        let lp = super::join(prefix, &format!("layers.{layer_idx}"));
        let (_, read_bytes) = layer_counted(&mut view, &lp, &self.cfg, self.quant_bits)?;
        Ok(read_bytes)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod capacity_proofs {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Write;

    const CHILD: &str = "ZIMAGE_TE_SOURCE_CAPACITY_CPU_CHILD";
    const DONE: &str = "ZIMAGE_TE_SOURCE_CAPACITY_CPU_DONE";
    const FQN: &str = "text_encoder::stream::capacity_proofs::packed_local_layer_source_capacity_matches_full_logical_quantum";

    struct Completion;
    impl Drop for Completion {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                assert_eq!(
                    unsafe { mlx_sys::mlx_synchronize(mlx_rs::Stream::cpu().as_ptr()) },
                    0,
                    "TE source-capacity CPU synchronization after fixture owners dropped"
                );
                std::fs::write(std::env::var(DONE).expect("fresh completion path"), b"ok")
                    .expect("write TE source-capacity completion");
            }
        }
    }

    #[test]
    fn source_capacity_rounds_only_above_one_page() {
        let page = mlx_gen::ios_quantum::PAGE_BYTES;
        for bytes in [0, 1, page - 1, page, page * 2] {
            assert_eq!(mlx_gen::ios_quantum::allocated_bytes(bytes), bytes);
        }
        assert_eq!(mlx_gen::ios_quantum::allocated_bytes(page + 1), page * 2);
        assert_eq!(
            mlx_gen::ios_quantum::allocated_bytes(page * 2 + 1),
            page * 3
        );
    }

    fn packed_source(
        root: &std::path::Path,
        cfg: &ZTextEncoderConfig,
        bits: i32,
    ) -> (std::path::PathBuf, BTreeMap<String, u64>, BTreeSet<String>) {
        let mut header = serde_json::Map::new();
        let mut selected = BTreeMap::new();
        let mut offset = 0u64;
        let mut tensor = |name: String, shape: Vec<i32>, dtype: &str, width: u64, used: bool| {
            let bytes = shape.iter().fold(width, |n, &dim| n * dim as u64);
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]
                }),
            );
            offset += bytes;
            if used {
                selected.insert(name, bytes);
            }
        };
        for (path, out, input) in [
            (
                "self_attn.q_proj",
                cfg.n_heads * cfg.head_dim,
                cfg.hidden_size,
            ),
            (
                "self_attn.k_proj",
                cfg.n_kv_heads * cfg.head_dim,
                cfg.hidden_size,
            ),
            (
                "self_attn.v_proj",
                cfg.n_kv_heads * cfg.head_dim,
                cfg.hidden_size,
            ),
            (
                "self_attn.o_proj",
                cfg.hidden_size,
                cfg.n_heads * cfg.head_dim,
            ),
            ("mlp.gate_proj", cfg.intermediate_size, cfg.hidden_size),
            ("mlp.up_proj", cfg.intermediate_size, cfg.hidden_size),
            ("mlp.down_proj", cfg.hidden_size, cfg.intermediate_size),
        ] {
            let base = format!("model.layers.0.{path}");
            tensor(
                format!("{base}.weight"),
                vec![out, input * bits / 32],
                "U32",
                4,
                true,
            );
            for suffix in ["scales", "biases"] {
                tensor(
                    format!("{base}.{suffix}"),
                    vec![out, input / crate::quant::GROUP_SIZE],
                    "BF16",
                    2,
                    true,
                );
            }
        }
        for (path, size) in [
            ("input_layernorm", cfg.hidden_size),
            ("post_attention_layernorm", cfg.hidden_size),
            ("self_attn.q_norm", cfg.head_dim),
            ("self_attn.k_norm", cfg.head_dim),
        ] {
            tensor(
                format!("model.layers.0.{path}.weight"),
                vec![size],
                "BF16",
                2,
                true,
            );
        }
        let untouched = BTreeSet::from([
            "model.layers.0.mlp.gate_proj.bias".to_owned(),
            "model.layers.0.unused".to_owned(),
            "model.layers.1.unused".to_owned(),
        ]);
        for key in &untouched {
            tensor(key.clone(), vec![1], "BF16", 2, false);
        }
        let mut bytes = serde_json::to_vec(&header).unwrap();
        while !bytes.len().is_multiple_of(8) {
            bytes.push(b' ');
        }
        let path = root.join(format!("packed-q{bits}.safetensors"));
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&bytes).unwrap();
        file.set_len(8 + bytes.len() as u64 + offset).unwrap();
        (path, selected, untouched)
    }

    #[test]
    fn packed_local_layer_source_capacity_matches_full_logical_quantum() {
        let mut completion: Option<Completion> = None;
        if std::env::var_os(CHILD).is_none() {
            let dir = tempfile::tempdir().unwrap();
            let marker = dir.path().join("done");
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", FQN, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env(DONE, &marker)
                .status()
                .unwrap();
            assert!(status.success(), "TE source-capacity CPU child failed");
            assert_eq!(
                std::fs::read(marker).expect("fresh normal-completion marker"),
                b"ok"
            );
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        assert!(crate::test_metal_guard::metal_forbidden());
        assert_eq!(
            mlx_rs::Device::try_default().unwrap(),
            mlx_rs::Device::cpu()
        );
        assert_eq!(
            unsafe { mlx_sys::mlx_set_default_stream(mlx_rs::Stream::cpu().as_ptr()) },
            0
        );
        assert_eq!(
            mlx_rs::Stream::new().get_index().unwrap(),
            mlx_rs::Stream::cpu().get_index().unwrap()
        );
        eprintln!("ZIMAGE_CPU_GUARDS_READY_V1 device=cpu native_stream=cpu fatal_metal_trap=1");
        let mut completed = 0u8;
        {
            let dir = tempfile::tempdir().unwrap();
            let cfg = ZTextEncoderConfig::z_image();
            let page = mlx_gen::ios_quantum::PAGE_BYTES;
            for (tier, stored_bits) in [4, 8].into_iter().enumerate() {
                let (path, selected, untouched) = packed_source(dir.path(), &cfg, stored_bits);
                let headers =
                    mlx_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(&path).unwrap();
                let selected_headers = headers
                    .iter()
                    .filter(|h| selected.contains_key(&h.name))
                    .collect::<Vec<_>>();
                assert_eq!(
                    selected_headers
                        .iter()
                        .map(|h| h.name.clone())
                        .collect::<BTreeSet<_>>(),
                    selected.keys().cloned().collect::<BTreeSet<_>>()
                );
                let raw = selected_headers.iter().map(|h| h.data_bytes).sum::<u64>();
                let capacity = selected_headers
                    .iter()
                    .map(|h| {
                        let bytes = h.data_bytes;
                        if bytes > page {
                            bytes.div_ceil(page) * page
                        } else {
                            bytes
                        }
                    })
                    .sum::<u64>();
                assert!(
                    capacity > raw,
                    "derived packed geometry must discriminate source capacity"
                );
                for (replay, quant_bits) in [None, Some(4), Some(8)].into_iter().enumerate() {
                    let mut view = Weights::from_file(&path).unwrap();
                    let key = selected.keys().next().unwrap();
                    view.require(key).unwrap();
                    view.require(key).unwrap();
                    let (layer, read) =
                        layer_counted(&mut view, "model.layers.0", &cfg, quant_bits).unwrap();
                    assert_eq!(
                        view.keys().map(str::to_owned).collect::<BTreeSet<_>>(),
                        untouched,
                        "TE-CAPACITY-EXACT-DRAIN: only actual constructor keys leave the view"
                    );
                    assert!(view.accessed_entries().is_empty());
                    assert_eq!(layer.quantize_bytes(quant_bits.unwrap_or(stored_bits)), 0);
                    let scratch = layer.quantum_scratch(
                        1,
                        crate::loader::MAX_LENGTH as i32,
                        4,
                        mlx_gen::ios_quantum::Backend::Metal,
                    );
                    let total = scratch + read;
                    assert_eq!(total, scratch + capacity,
                        "TE-CAPACITY-FULL-QUANTUM: SAME layer scratch plus independent source-key capacity");
                    let old_total = scratch + raw;
                    let reserve = mlx_gen::ios_quantum::PROCESS_RESERVE_BYTES;
                    mlx_gen::ios_quantum::with_cpu_diagnostic_headroom(old_total + reserve, || {
                        assert!(mlx_gen::ios_quantum::take_refusal().is_none());
                        mlx_gen::ios_quantum::before(crate::quantum::TE_LAYER, old_total)?;
                        assert!(mlx_gen::ios_quantum::before(crate::quantum::TE_LAYER, total).is_err(),
                            "TE-CAPACITY-FULL-BUDGET: corrected logical total refuses before graph construction");
                        let refusal = mlx_gen::ios_quantum::take_refusal().expect("actual logical guard refusal");
                        assert_eq!((refusal.scratch_bytes, refusal.reserve_bytes), (total, reserve));
                        Ok(())
                    }).unwrap();
                    let index = tier * 3 + replay;
                    completed |= 1 << index;
                    eprintln!("ZIMAGE_TE_SOURCE_CAPACITY_MECHANISM_V1 index={index}");
                }
            }
        }
        assert_eq!(
            completed, 63,
            "all packed source-capacity mechanisms completed"
        );
        eprintln!(
            "ZIMAGE_TE_SOURCE_CAPACITY_BODY_COMPLETED_V1 mechanisms=6 fullmask=63 payload_eval=0"
        );
        let _ = completion.replace(Completion);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validated_stream_rechecks_source_before_each_deferred_open() {
        let fixture = tempfile::tempdir().unwrap();
        let contract = crate::bounded_encoder_contract();
        gen_core_testkit::write_encoder_contract_fixture(fixture.path(), contract).unwrap();
        let source = contract
            .validate_source(&WeightsSource::Dir(fixture.path().to_path_buf()))
            .unwrap();
        let guard = ValidatedStreamGuard::new(source, ZTextEncoderConfig::z_image());

        std::fs::write(fixture.path().join("config.json"), b"{}\n").unwrap();
        let error = guard
            .open()
            .err()
            .expect("a deferred reopen must reject a post-validation replacement")
            .to_string();
        assert!(error.contains("changed after load"), "{error}");
    }

    #[test]
    fn validated_stream_rechecks_source_after_a_lazy_view_was_opened() {
        let fixture = tempfile::tempdir().unwrap();
        let contract = crate::bounded_encoder_contract();
        gen_core_testkit::write_encoder_contract_fixture(fixture.path(), contract).unwrap();
        let source = contract
            .validate_source(&WeightsSource::Dir(fixture.path().to_path_buf()))
            .unwrap();
        let guard = ValidatedStreamGuard::new(source, ZTextEncoderConfig::z_image());

        let _lazy_view = guard.open().unwrap();
        std::fs::write(fixture.path().join("config.json"), b"{}\n").unwrap();
        let error = guard
            .ensure_source_unchanged()
            .expect_err("payload evaluation must retain the source guard after lazy open")
            .to_string();
        assert!(error.contains("changed after load"), "{error}");
    }
}
