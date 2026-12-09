//! Reopenable Ideogram 4 DiT block windows (`SW-7437` / OPT-10).
//!
//! The non-block trunk remains resident (`input_proj`, `llm_cond_*`, `t_embedding`, `adaln_proj`,
//! `embed_image_indicator`, `final_layer`). When bounded transformer residency (rung 4) is active,
//! `layers.{0..num_layers}` are reconstructed window-by-window through the shared single-owner
//! [`mlx_gen::block_stack::MlxBlockStack`], evaluated, and dropped without holding the full
//! 34-block stack resident.
//!
//! Because `ideogram_4_turbo` installs the bundled `TurboTime` LoRA onto the conditional DiT (and
//! callers may attach user LoRA/LoKr overlays), [`IdeogramBlockStream`] implements
//! [`AdaptableHost`] using shape-only placeholder slots so adapters are registered without
//! materializing any base block tensors and re-applied verbatim onto each rebuilt block.

use std::collections::BTreeMap;

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear, AdapterStack, LinearFacts};
use mlx_gen::weights::{join, Weights};
use mlx_gen::{Error, Result, WeightsSource};
#[cfg(test)]
use mlx_rs::Array;

use crate::config::Ideogram4DitConfig;
use crate::transformer::Ideogram4Block;

const BLOCK_LEAVES: [&str; 6] = [
    "attention.qkv",
    "attention.o",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
    "adaln_modulation",
];

/// Logical `[out, in]` shape of one adaptable projection inside an [`Ideogram4Block`].
fn block_leaf_shape(cfg: &Ideogram4DitConfig, leaf: &str) -> Option<[i32; 2]> {
    let emb = cfg.emb_dim;
    let mlp = cfg.mlp_dim;
    let adaln = cfg.adaln_dim;
    match leaf {
        "attention.qkv" => Some([3 * emb, emb]),
        "attention.o" | "attention.to_q" | "attention.to_k" | "attention.to_v"
        | "attention.to_out.0" => Some([emb, emb]),
        "feed_forward.w1" => Some([mlp, emb]),
        "feed_forward.w2" => Some([emb, mlp]),
        "feed_forward.w3" => Some([mlp, emb]),
        "adaln_modulation" => Some([4 * emb, adaln]),
        _ => None,
    }
}

#[derive(Clone)]
struct CapturedSlot {
    stack: AdapterStack,
    has_live_adapters: bool,
    adapter_count: usize,
}

/// Re-openable description of an Ideogram 4 DiT's `layers.{i}` stack.
#[derive(Clone)]
pub(crate) struct IdeogramBlockStream {
    source: WeightsSource,
    prefix: String,
    cfg: Ideogram4DitConfig,
    quant_bits: Option<i32>,
    on_disk_quantized: bool,
    diffusers: bool,
    /// Compacted per-target adapter stacks (residuals + ordered folds) without retained
    /// placeholder base weights.
    adapters: BTreeMap<(usize, String), CapturedSlot>,
    /// Temporary staging slots created during `AdaptableHost::adaptable_mut` and drained into
    /// `adapters` by [`Self::compact_adapters`].
    adapter_slots: BTreeMap<(usize, String), AdaptableLinear>,
}

impl IdeogramBlockStream {
    #[cfg(test)]
    pub(crate) fn new(
        source: WeightsSource,
        prefix: impl Into<String>,
        cfg: Ideogram4DitConfig,
        on_disk_quantized: bool,
    ) -> Self {
        Self::from_layout(source, prefix, cfg, on_disk_quantized, false)
    }

    pub(crate) fn from_layout(
        source: WeightsSource,
        prefix: impl Into<String>,
        cfg: Ideogram4DitConfig,
        on_disk_quantized: bool,
        diffusers: bool,
    ) -> Self {
        Self {
            source,
            prefix: prefix.into(),
            cfg,
            quant_bits: None,
            on_disk_quantized,
            diffusers,
            adapters: BTreeMap::new(),
            adapter_slots: BTreeMap::new(),
        }
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.cfg.num_layers.max(0) as usize
    }

    pub(crate) fn set_quant_bits(&mut self, bits: i32) {
        self.compact_adapters();
        self.quant_bits = Some(bits);
    }

    pub(crate) fn is_quantized(&self) -> bool {
        self.on_disk_quantized || self.quant_bits.is_some()
    }

    /// Snapshot any staged adapter stacks (both forward-time residuals and ordered dense folds)
    /// into [`Self::adapters`] and drop all placeholder `AdaptableLinear` base weights.
    pub(crate) fn compact_adapters(&mut self) {
        for (key, slot) in std::mem::take(&mut self.adapter_slots) {
            let adapter_count = slot.adapters().len() + slot.ordered_folds().len();
            if adapter_count == 0 {
                continue;
            }
            self.adapters.insert(
                key,
                CapturedSlot {
                    stack: slot.snapshot_adapter_stack(),
                    has_live_adapters: slot.has_live_adapters(),
                    adapter_count,
                },
            );
        }
    }

    pub(crate) fn open(&self) -> Result<Weights> {
        match &self.source {
            WeightsSource::Dir(path) if self.diffusers => {
                crate::loader::load_46_weights(path, "diffusion_pytorch_model")
            }
            WeightsSource::Dir(path) => Weights::from_dir(path),
            WeightsSource::File(path) => Weights::from_file(path),
        }
        .map_err(|error| Error::Msg(format!("ideogram block stream: open snapshot: {error}")))
    }

    pub(crate) fn materialize(&self, view: &mut Weights, index: usize) -> Result<Ideogram4Block> {
        let count = self.num_layers();
        if index >= count {
            return Err(Error::Msg(format!(
                "ideogram block stream: layer {index} is outside the {count}-layer stack"
            )));
        }
        let layer_prefix = join(&self.prefix, &format!("layers.{index}"));
        let head_dim = self.cfg.emb_dim / self.cfg.num_heads;
        let mut block = Ideogram4Block::from_layout(
            view,
            &layer_prefix,
            self.cfg.num_heads,
            head_dim,
            self.cfg.norm_eps,
            self.diffusers,
        )?;
        // Drain every accessed handle so dropping a finished window frees its materialized buffers.
        view.remove_accessed();
        // Match `load_heavy_owned`'s quantize-before-adapters order: dense BF16 replays ordered
        // folds (DoRA/BoRA) onto real weights, and quantized loads fail closed consistently with
        // the resident path.
        if let Some(bits) = self.quant_bits {
            block.quantize(bits)?;
        }
        for ((slot_idx, leaf), captured) in self
            .adapters
            .range((index, String::new())..(index + 1, String::new()))
        {
            debug_assert_eq!(*slot_idx, index);
            let segments: Vec<&str> = leaf.split('.').collect();
            let target = block.adaptable_mut(&segments).ok_or_else(|| {
                Error::Msg(format!(
                    "ideogram block stream: adapter target `layers.{index}.{leaf}` missing on rebuilt block"
                ))
            })?;
            target.try_restore_adapter_stack(&captured.stack)?;
        }
        for ((slot_idx, leaf), slot) in self
            .adapter_slots
            .range((index, String::new())..(index + 1, String::new()))
        {
            debug_assert_eq!(*slot_idx, index);
            if slot.adapters().is_empty() && slot.ordered_folds().is_empty() {
                continue;
            }
            let segments: Vec<&str> = leaf.split('.').collect();
            let target = block.adaptable_mut(&segments).ok_or_else(|| {
                Error::Msg(format!(
                    "ideogram block stream: adapter target `layers.{index}.{leaf}` missing on rebuilt block"
                ))
            })?;
            target.try_restore_adapter_stack(&slot.snapshot_adapter_stack())?;
        }
        Ok(block)
    }

    fn placeholder_slot(&self, shape: [i32; 2]) -> AdaptableLinear {
        let group_size = crate::quant::GROUP_SIZE;
        if self.is_quantized() && shape[1] > 0 && shape[1] % group_size == 0 {
            let bits = self.quant_bits.unwrap_or(4);
            let packed_in = (shape[1] * bits) / 32;
            let groups = shape[1] / group_size;
            let weight =
                mlx_rs::ops::zeros::<u32>(&[shape[0], packed_in]).expect("zero packed placeholder");
            let scales =
                mlx_rs::ops::zeros::<f32>(&[shape[0], groups]).expect("zero scales placeholder");
            let biases =
                mlx_rs::ops::zeros::<f32>(&[shape[0], groups]).expect("zero biases placeholder");
            AdaptableLinear::from_quantized_parts(weight, scales, biases, None, group_size, bits)
        } else {
            let weight = mlx_rs::ops::zeros::<f32>(&shape).expect("zero placeholder shape");
            AdaptableLinear::dense(weight, None)
        }
    }

    fn adapter_slot_mut(&mut self, index: usize, rest: &[&str]) -> Option<&mut AdaptableLinear> {
        if index >= self.num_layers() {
            return None;
        }
        let leaf = rest.join(".");
        let shape = block_leaf_shape(&self.cfg, &leaf)?;
        let key = (index, leaf);
        if !self.adapter_slots.contains_key(&key) {
            let mut slot = self.placeholder_slot(shape);
            if let Some(captured) = self.adapters.remove(&key) {
                if slot.try_restore_adapter_stack(&captured.stack).is_err() {
                    // Preserve captured ordered folds on a quantized stream rather than silently
                    // dropping them; `materialize` will also fail closed on the quantized block.
                    self.adapters.insert(key, captured);
                    return None;
                }
            }
            self.adapter_slots.insert(key.clone(), slot);
        }
        self.adapter_slots.get_mut(&key)
    }

    /// Build the prefix for layer 0 used to probe on-disk `.scales` packing.
    pub(crate) fn layer0_prefix(prefix: &str) -> String {
        let base = join(prefix, "layers.0");
        format!("{base}.")
    }
}

impl AdaptableHost for IdeogramBlockStream {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["layers", idx, rest @ ..] => {
                let index = idx.parse::<usize>().ok()?;
                self.adapter_slot_mut(index, rest)
            }
            _ => None,
        }
    }

    fn adaptable_facts(&mut self, path: &[&str]) -> Option<LinearFacts> {
        let ["layers", idx, rest @ ..] = path else {
            return None;
        };
        let index = idx.parse::<usize>().ok()?;
        if index >= self.num_layers() {
            return None;
        }
        let leaf = rest.join(".");
        let shape = block_leaf_shape(&self.cfg, &leaf)?;
        let key = (index, leaf);
        let (has_live_adapters, adapter_count) = if let Some(slot) = self.adapter_slots.get(&key) {
            (
                slot.has_live_adapters(),
                slot.adapters().len() + slot.ordered_folds().len(),
            )
        } else if let Some(captured) = self.adapters.get(&key) {
            (captured.has_live_adapters, captured.adapter_count)
        } else {
            (false, 0)
        };
        Some(LinearFacts {
            base_shape: shape.to_vec(),
            is_quantized: self.is_quantized(),
            source_packed: self.on_disk_quantized,
            has_live_adapters,
            adapter_count,
            bias_shape: None,
        })
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.num_layers() * BLOCK_LEAVES.len());
        for i in 0..self.num_layers() {
            for leaf in BLOCK_LEAVES {
                out.push(format!("layers.{i}.{leaf}"));
            }
        }
        out
    }
}

/// Detect whether any layer-0 weight inside `w` is stored pre-quantized (`.scales` companion).
pub(crate) fn has_packed_layer_weights(w: &Weights, prefix: &str) -> bool {
    let layer0 = IdeogramBlockStream::layer0_prefix(prefix);
    w.keys()
        .any(|key| key.starts_with(&layer0) && key.ends_with(".scales"))
}

/// Utility helper used by synthetic tests to save a named tensor map to safetensors.
#[cfg(test)]
pub(crate) fn save_test_safetensors(
    path: &std::path::Path,
    tensors: &[(String, Array)],
) -> Result<()> {
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    Array::save_safetensors(refs, None, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::adapters::{Adapter, OrderedFoldOp};

    fn det_matrix(rows: i32, cols: i32, seed: u32) -> Array {
        let len = (rows * cols) as usize;
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(1664525)
                    .wrapping_add(seed.wrapping_mul(1013904223));
                ((x >> 8) as f32 / ((1u32 << 24) as f32) - 0.5) * 0.4 + 0.1
            })
            .collect();
        Array::from_slice(&data, &[rows, cols])
    }

    fn quant_aligned_cfg(num_layers: i32) -> Ideogram4DitConfig {
        Ideogram4DitConfig {
            emb_dim: crate::quant::GROUP_SIZE,
            num_layers,
            num_heads: 2,
            head_dim: crate::quant::GROUP_SIZE / 2,
            mlp_dim: crate::quant::GROUP_SIZE,
            adaln_dim: crate::quant::GROUP_SIZE,
            in_channels: 8,
            llm_features_dim: crate::quant::GROUP_SIZE,
            mrope_section: [2, 1, 1],
            rope_theta: 1000.0,
            norm_eps: 1e-5,
        }
    }

    fn tiny_cfg(num_layers: i32) -> Ideogram4DitConfig {
        Ideogram4DitConfig {
            emb_dim: 16,
            num_layers,
            num_heads: 2,
            head_dim: 8,
            mlp_dim: 32,
            adaln_dim: 8,
            in_channels: 8,
            llm_features_dim: 16,
            mrope_section: [2, 1, 1],
            rope_theta: 1000.0,
            norm_eps: 1e-5,
        }
    }

    fn write_block_fixture(
        tmp: &tempfile::TempDir,
        cfg: &Ideogram4DitConfig,
    ) -> std::path::PathBuf {
        let path = tmp.path().join("ideogram_block_fixture.safetensors");
        let e = cfg.emb_dim;
        let hd = cfg.emb_dim / cfg.num_heads;
        let m = cfg.mlp_dim;
        let a = cfg.adaln_dim;
        let z = |shape: &[i32]| mlx_rs::ops::zeros::<f32>(shape).unwrap();
        let o = |shape: &[i32]| mlx_rs::ops::ones::<f32>(shape).unwrap();
        let mut tensors: Vec<(String, Array)> = Vec::new();
        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            tensors.push((format!("{p}.attention.qkv.weight"), z(&[3 * e, e])));
            tensors.push((format!("{p}.attention.o.weight"), z(&[e, e])));
            tensors.push((format!("{p}.attention.norm_q.weight"), o(&[hd])));
            tensors.push((format!("{p}.attention.norm_k.weight"), o(&[hd])));
            tensors.push((format!("{p}.feed_forward.w1.weight"), z(&[m, e])));
            tensors.push((format!("{p}.feed_forward.w2.weight"), z(&[e, m])));
            tensors.push((format!("{p}.feed_forward.w3.weight"), z(&[m, e])));
            tensors.push((format!("{p}.attention_norm1.weight"), o(&[e])));
            tensors.push((format!("{p}.attention_norm2.weight"), o(&[e])));
            tensors.push((format!("{p}.ffn_norm1.weight"), o(&[e])));
            tensors.push((format!("{p}.ffn_norm2.weight"), o(&[e])));
            tensors.push((format!("{p}.adaln_modulation.weight"), z(&[4 * e, a])));
            tensors.push((format!("{p}.adaln_modulation.bias"), z(&[4 * e])));
        }
        save_test_safetensors(&path, &tensors).unwrap();
        path
    }

    #[test]
    fn block_stream_drains_exactly_what_the_block_read_and_reinstalls_adapters() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_cfg(2);
        let path = write_block_fixture(&tmp, &cfg);
        let mut stream = IdeogramBlockStream::new(WeightsSource::File(path), "", cfg, false);

        // Attach a synthetic LoRA residual onto layer 0's attention.o slot without materializing weights.
        let lora_a = mlx_rs::ops::zeros::<f32>(&[2, cfg.emb_dim]).unwrap();
        let lora_b = mlx_rs::ops::zeros::<f32>(&[cfg.emb_dim, 2]).unwrap();
        stream
            .adaptable_mut(&["layers", "0", "attention", "o"])
            .expect("layer 0 slot")
            .set_adapters(vec![Adapter::Lora {
                a: lora_a,
                b: lora_b,
                scale: 1.0,
            }]);

        // Verify quantized reporting reflects runtime quant bits cleanly.
        assert!(!stream.is_quantized());
        stream.set_quant_bits(8);
        assert!(stream.is_quantized());
        let facts = stream
            .adaptable_facts(&["layers", "0", "attention", "o"])
            .expect("facts");
        assert!(facts.is_quantized);
        assert!(!facts.source_packed);

        // Reset quant bits (emb_dim=16 < group_size=64) and verify drain + adapter re-install.
        stream.quant_bits = None;
        let mut view = stream.open().unwrap();
        let initial_keys = view.keys().count();
        let mut block0 = stream.materialize(&mut view, 0).unwrap();
        let after_0 = view.keys().count();
        assert_eq!(
            after_0 * 2,
            initial_keys,
            "block 0 drained exactly half the keys"
        );
        assert_eq!(
            block0
                .adaptable_mut(&["attention", "o"])
                .unwrap()
                .adapters()
                .len(),
            1,
            "adapter residual re-installed onto rebuilt block 0"
        );
        let _block1 = stream.materialize(&mut view, 1).unwrap();
        assert_eq!(view.keys().count(), 0, "block 1 drained all remaining keys");
        assert!(stream.materialize(&mut view, 2).is_err());
    }

    #[test]
    fn block_stream_replays_ordered_dense_folds_matching_resident_and_compacts_placeholders() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = quant_aligned_cfg(1);
        let e = cfg.emb_dim;
        let hd = cfg.emb_dim / cfg.num_heads;
        let m = cfg.mlp_dim;
        let a = cfg.adaln_dim;
        let o = |shape: &[i32]| mlx_rs::ops::ones::<f32>(shape).unwrap();
        let z = |shape: &[i32]| mlx_rs::ops::zeros::<f32>(shape).unwrap();
        let path = tmp.path().join("ideogram_dora_fixture.safetensors");
        let tensors = vec![
            (
                "layers.0.attention.qkv.weight".to_owned(),
                det_matrix(3 * e, e, 1),
            ),
            (
                "layers.0.attention.o.weight".to_owned(),
                det_matrix(e, e, 2),
            ),
            ("layers.0.attention.norm_q.weight".to_owned(), o(&[hd])),
            ("layers.0.attention.norm_k.weight".to_owned(), o(&[hd])),
            (
                "layers.0.feed_forward.w1.weight".to_owned(),
                det_matrix(m, e, 3),
            ),
            (
                "layers.0.feed_forward.w2.weight".to_owned(),
                det_matrix(e, m, 4),
            ),
            (
                "layers.0.feed_forward.w3.weight".to_owned(),
                det_matrix(m, e, 5),
            ),
            ("layers.0.attention_norm1.weight".to_owned(), o(&[e])),
            ("layers.0.attention_norm2.weight".to_owned(), o(&[e])),
            ("layers.0.ffn_norm1.weight".to_owned(), o(&[e])),
            ("layers.0.ffn_norm2.weight".to_owned(), o(&[e])),
            (
                "layers.0.adaln_modulation.weight".to_owned(),
                det_matrix(4 * e, a, 6),
            ),
            ("layers.0.adaln_modulation.bias".to_owned(), z(&[4 * e])),
        ];
        save_test_safetensors(&path, &tensors).unwrap();

        let dora_op = OrderedFoldOp::Dora {
            down: det_matrix(2, e, 10),
            up: det_matrix(e, 2, 11),
            magnitude: mlx_rs::ops::ones::<f32>(&[e]).unwrap(),
            alpha: 2.0,
            scale: 0.75,
            eps: 1e-6,
        };
        let lora_residual = Adapter::Lora {
            a: det_matrix(e, 2, 12),
            b: det_matrix(2, e, 13),
            scale: 0.5,
        };

        // Resident reference block: fold DoRA + attach residual onto real base weights.
        let res_view = Weights::from_file(&path).unwrap();
        let mut resident =
            Ideogram4Block::from_weights(&res_view, "layers.0", cfg.num_heads, hd, cfg.norm_eps)
                .unwrap();
        let res_lin = resident.adaptable_mut(&["attention", "o"]).unwrap();
        let orig_weight = res_lin.dense_weight().unwrap().0.clone();
        res_lin
            .fold_dense_ordered(std::slice::from_ref(&dora_op))
            .unwrap();
        res_lin.push(lora_residual.clone());

        // Streamed block: apply the same DoRA + LoRA onto the stream, compact placeholders,
        // and verify rebuilt block weights match resident identically.
        let mut stream = IdeogramBlockStream::new(WeightsSource::File(path), "", cfg, false);
        let slot = stream
            .adaptable_mut(&["layers", "0", "attention", "o"])
            .expect("layer 0 slot");
        slot.fold_dense_ordered(std::slice::from_ref(&dora_op))
            .unwrap();
        slot.push(lora_residual);
        stream.compact_adapters();
        assert!(
            stream.adapter_slots.is_empty(),
            "compaction must drop temporary mutated dense zero-placeholder weights"
        );
        let facts = stream
            .adaptable_facts(&["layers", "0", "attention", "o"])
            .expect("compacted facts");
        assert_eq!(facts.adapter_count, 2);
        assert!(facts.has_live_adapters);

        let mut view = stream.open().unwrap();
        let mut rebuilt = stream.materialize(&mut view, 0).unwrap();
        let rebuilt_lin = rebuilt.adaptable_mut(&["attention", "o"]).unwrap();
        assert_eq!(rebuilt_lin.adapters().len(), 1);
        assert_eq!(rebuilt_lin.ordered_folds().len(), 1);

        let res_w = resident
            .adaptable_mut(&["attention", "o"])
            .unwrap()
            .dense_weight()
            .unwrap()
            .0
            .clone();
        let reb_w = rebuilt_lin.dense_weight().unwrap().0.clone();
        let diff = mlx_rs::ops::abs(mlx_rs::ops::subtract(&res_w, &reb_w).unwrap())
            .unwrap()
            .max(None)
            .unwrap();
        let delta_from_orig =
            mlx_rs::ops::abs(mlx_rs::ops::subtract(&orig_weight, &reb_w).unwrap())
                .unwrap()
                .max(None)
                .unwrap();
        mlx_rs::transforms::eval([&diff, &delta_from_orig]).unwrap();
        assert!(
            diff.item::<f32>() < 1e-6,
            "streamed DoRA replay must match resident dense fold identically: max|delta|={}",
            diff.item::<f32>()
        );
        assert!(
            delta_from_orig.item::<f32>() > 1e-3,
            "DoRA fold must materially modify the rebuilt dense weight"
        );
    }

    #[test]
    fn block_stream_rejects_ordered_dense_folds_on_quantized_loads() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = quant_aligned_cfg(1);
        let e = cfg.emb_dim;
        let path = write_block_fixture(&tmp, &cfg);
        let dora_op = OrderedFoldOp::Dora {
            down: det_matrix(2, e, 20),
            up: det_matrix(e, 2, 21),
            magnitude: mlx_rs::ops::ones::<f32>(&[e]).unwrap(),
            alpha: 2.0,
            scale: 1.0,
            eps: 1e-6,
        };

        // 1. Runtime-quantized stream (matching `load_heavy_owned`'s quantize-before-adapters
        //    order): ordered dense folds fail closed immediately at apply time.
        let mut runtime_q =
            IdeogramBlockStream::new(WeightsSource::File(path.clone()), "", cfg, false);
        runtime_q.set_quant_bits(8);
        let err = runtime_q
            .adaptable_mut(&["layers", "0", "attention", "o"])
            .expect("quantized placeholder slot")
            .fold_dense_ordered(std::slice::from_ref(&dora_op))
            .unwrap_err();
        assert!(
            err.to_string().contains("quantized/packed"),
            "runtime-quantized stream must reject DoRA at apply time: {err}"
        );

        // 2. On-disk pre-quantized stream: fails closed immediately at apply time as well.
        let mut on_disk_q =
            IdeogramBlockStream::new(WeightsSource::File(path.clone()), "", cfg, true);
        let err = on_disk_q
            .adaptable_mut(&["layers", "0", "attention", "o"])
            .expect("on-disk quantized placeholder slot")
            .fold_dense_ordered(std::slice::from_ref(&dora_op))
            .unwrap_err();
        assert!(
            err.to_string().contains("quantized/packed"),
            "on-disk quantized stream must reject DoRA at apply time: {err}"
        );

        // 3. Even if an ordered fold was recorded before `set_quant_bits`, `materialize` quantizes
        //    before replaying the adapter stack and fails closed consistently with resident.
        let mut deferred_q = IdeogramBlockStream::new(WeightsSource::File(path), "", cfg, false);
        deferred_q
            .adaptable_mut(&["layers", "0", "attention", "o"])
            .expect("dense slot")
            .fold_dense_ordered(&[dora_op])
            .unwrap();
        deferred_q.set_quant_bits(8);
        let mut view = deferred_q.open().unwrap();
        let err = deferred_q
            .materialize(&mut view, 0)
            .err()
            .expect("must fail");
        assert!(
            err.to_string().contains("quantized/packed"),
            "quantize-before-restore must fail closed on materialize: {err}"
        );
    }
}
