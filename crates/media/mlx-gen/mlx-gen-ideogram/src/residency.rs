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

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear, LinearFacts};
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
        "attention.o" => Some([emb, emb]),
        "feed_forward.w1" => Some([mlp, emb]),
        "feed_forward.w2" => Some([emb, mlp]),
        "feed_forward.w3" => Some([mlp, emb]),
        "adaln_modulation" => Some([4 * emb, adaln]),
        _ => None,
    }
}

/// Re-openable description of an Ideogram 4 DiT's `layers.{i}` stack.
#[derive(Clone)]
pub(crate) struct IdeogramBlockStream {
    source: WeightsSource,
    prefix: String,
    cfg: Ideogram4DitConfig,
    quant_bits: Option<i32>,
    on_disk_quantized: bool,
    adapter_slots: BTreeMap<(usize, String), AdaptableLinear>,
}

impl IdeogramBlockStream {
    pub(crate) fn new(
        source: WeightsSource,
        prefix: impl Into<String>,
        cfg: Ideogram4DitConfig,
        on_disk_quantized: bool,
    ) -> Self {
        Self {
            source,
            prefix: prefix.into(),
            cfg,
            quant_bits: None,
            on_disk_quantized,
            adapter_slots: BTreeMap::new(),
        }
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.cfg.num_layers.max(0) as usize
    }

    pub(crate) fn set_quant_bits(&mut self, bits: i32) {
        self.quant_bits = Some(bits);
    }

    pub(crate) fn is_quantized(&self) -> bool {
        self.on_disk_quantized || self.quant_bits.is_some()
    }

    pub(crate) fn open(&self) -> Result<Weights> {
        match &self.source {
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
        let mut block = Ideogram4Block::from_weights(
            view,
            &layer_prefix,
            self.cfg.num_heads,
            head_dim,
            self.cfg.norm_eps,
        )?;
        // Drain every accessed handle so dropping a finished window frees its materialized buffers.
        view.remove_accessed();
        if let Some(bits) = self.quant_bits {
            block.quantize(bits)?;
        }
        for ((slot_idx, leaf), slot) in self
            .adapter_slots
            .range((index, String::new())..(index + 1, String::new()))
        {
            debug_assert_eq!(*slot_idx, index);
            if slot.adapters().is_empty() {
                continue;
            }
            let segments: Vec<&str> = leaf.split('.').collect();
            let target = block.adaptable_mut(&segments).ok_or_else(|| {
                Error::Msg(format!(
                    "ideogram block stream: adapter target `layers.{index}.{leaf}` missing on rebuilt block"
                ))
            })?;
            target.set_adapters(slot.adapters().to_vec());
        }
        Ok(block)
    }

    fn adapter_slot_mut(&mut self, index: usize, rest: &[&str]) -> Option<&mut AdaptableLinear> {
        if index >= self.num_layers() {
            return None;
        }
        let leaf = rest.join(".");
        let shape = block_leaf_shape(&self.cfg, &leaf)?;
        let entry = self.adapter_slots.entry((index, leaf)).or_insert_with(|| {
            let weight = mlx_rs::ops::zeros::<f32>(&shape).expect("zero placeholder shape");
            AdaptableLinear::dense(weight, None)
        });
        Some(entry)
    }

    /// Materialize any lazy adapter tensors held across streamed block slots so per-block evals
    /// never pull lazy adapter-file reads into the block stream.
    #[allow(dead_code)]
    pub(crate) fn materialize_adapters(&self) -> Result<()> {
        for slot in self.adapter_slots.values() {
            slot.materialize_adapters()?;
        }
        Ok(())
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
        let is_quantized = self.is_quantized();
        let source_packed = self.on_disk_quantized;
        let slot = self.adapter_slot_mut(index, rest)?;
        let facts = LinearFacts::of(slot);
        Some(LinearFacts {
            is_quantized,
            source_packed,
            ..facts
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
    use mlx_gen::adapters::Adapter;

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
}
