//! Family-side bounded-residency loader for Krea 2's 28-block DiT trunk (SC-16352).
//!
//! Window scheduling and teardown stay in [`mlx_gen::block_residency::run_windowed`]. This module
//! only knows how to reopen Krea's transformer snapshot, rebuild one exact `SingleStreamBlock`, replay
//! the resident block's quantization and forward-time adapters, and drain the lazy view of the tensors
//! that constructor read.

use mlx_gen::adapters::{AdaptableHost, AdapterStack};
use mlx_gen::block_stack::{AtomicBlockStackDiagnostics, BlockStackDiagnostics};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, PinnedWeightsFile, Result, WeightsSource};

use crate::config::Krea2Config;
use crate::transformer::block::SingleStreamBlock;

static DIAGNOSTICS: AtomicBlockStackDiagnostics = AtomicBlockStackDiagnostics::new();

/// Process-wide diagnostics for Krea's bounded transformer-residency path.
///
/// Backed by the shared [`mlx_gen::block_stack::AtomicBlockStackDiagnostics`] (`SW-7007` /
/// `COMP-3`). These counters intentionally observe completed operations rather than requested
/// flags: a native reopen increments only after the pinned File was revalidated and parsed, and a
/// materialization increments only after the exact block and any forward-time adapters were
/// assembled.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BlockStreamDiagnostics {
    pub native_window_reopens: u64,
    pub block_materializations: u64,
}

impl From<BlockStackDiagnostics> for BlockStreamDiagnostics {
    fn from(diag: BlockStackDiagnostics) -> Self {
        Self {
            native_window_reopens: diag.windows_opened,
            block_materializations: diag.blocks_materialized,
        }
    }
}

/// Reset the process-wide block-stream diagnostics before a serialized on-device measurement.
pub fn reset_block_stream_diagnostics() {
    DIAGNOSTICS.reset();
}

/// Snapshot completed native-window operations since the last reset.
pub fn block_stream_diagnostics() -> BlockStreamDiagnostics {
    BlockStreamDiagnostics::from(DIAGNOSTICS.snapshot())
}

/// Snapshot full unified [`BlockStackDiagnostics`] since the last reset (`SW-7007`).
pub fn block_stack_diagnostics() -> BlockStackDiagnostics {
    DIAGNOSTICS.snapshot()
}

#[derive(Clone, Default)]
struct BlockAdapters {
    per_path: Vec<(String, AdapterStack)>,
}

impl BlockAdapters {
    fn install_ordered_folds(&self, block: &mut SingleStreamBlock) -> Result<()> {
        for (path, adapters) in &self.per_path {
            if adapters.ordered_folds().is_empty() {
                continue;
            }
            let segments: Vec<&str> = path.split('.').collect();
            let target = block.adaptable_mut(&segments).ok_or_else(|| {
                Error::Msg(format!(
                    "krea block stream: ordered-fold target `{path}` is absent from a materialized block"
                ))
            })?;
            target.try_restore_ordered_folds(adapters)?;
        }
        Ok(())
    }

    fn install_residuals(&self, block: &mut SingleStreamBlock) -> Result<()> {
        for (path, adapters) in &self.per_path {
            let segments: Vec<&str> = path.split('.').collect();
            let target = block.adaptable_mut(&segments).ok_or_else(|| {
                Error::Msg(format!(
                    "krea block stream: adapter target `{path}` is absent from a materialized block"
                ))
            })?;
            target.restore_adapter_stack(adapters);
        }
        Ok(())
    }
}

/// Re-openable description of Krea's uniform `transformer_blocks` stack.
#[derive(Clone)]
pub(crate) struct KreaBlockStream {
    source: KreaBlockSource,
    cfg: Krea2Config,
    quant_bits: Option<i32>,
    adapters: Vec<BlockAdapters>,
    #[cfg(test)]
    test_blocks: Option<Vec<SingleStreamBlock>>,
    #[cfg(test)]
    test_materializations: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
}

#[derive(Clone)]
enum KreaBlockSource {
    Diffusers(WeightsSource),
    /// Native/ComfyUI keys are normalized on every fresh view. The retained source path is the
    /// extension-bearing loader path and is lstat/target pinned; it is never canonicalized to an HF
    /// cache blob.
    Native(Box<PinnedWeightsFile>),
}

impl KreaBlockStream {
    pub(crate) fn new(source: WeightsSource, cfg: Krea2Config) -> Self {
        let n_blocks = cfg.num_layers;
        Self {
            source: KreaBlockSource::Diffusers(source),
            cfg,
            quant_bits: None,
            adapters: vec![BlockAdapters::default(); n_blocks],
            #[cfg(test)]
            test_blocks: None,
            #[cfg(test)]
            test_materializations: None,
        }
    }

    pub(crate) fn new_native(source: PinnedWeightsFile, cfg: Krea2Config) -> Self {
        let n_blocks = cfg.num_layers;
        Self {
            source: KreaBlockSource::Native(Box::new(source)),
            cfg,
            quant_bits: None,
            adapters: vec![BlockAdapters::default(); n_blocks],
            #[cfg(test)]
            test_blocks: None,
            #[cfg(test)]
            test_materializations: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        cfg: Krea2Config,
        blocks: Vec<SingleStreamBlock>,
        materializations: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> Self {
        let mut stream = Self::new(WeightsSource::File(std::path::PathBuf::new()), cfg);
        stream.test_blocks = Some(blocks);
        stream.test_materializations = Some(materializations);
        stream
    }

    pub(crate) fn n_blocks(&self) -> usize {
        self.cfg.num_layers
    }

    pub(crate) fn set_quant_bits(&mut self, bits: i32) {
        self.quant_bits = Some(bits);
    }

    /// Capture only forward-time residuals. Diff-patch loads never construct a stream: their full
    /// weight deltas mutate the resident base and cannot be reconstructed from the pristine snapshot.
    pub(crate) fn capture_adapters(&mut self, blocks: &mut [SingleStreamBlock]) {
        self.adapters = blocks
            .iter_mut()
            .map(|block| {
                let mut per_path = Vec::new();
                for path in block.adaptable_paths() {
                    let segments: Vec<&str> = path.split('.').collect();
                    // SC-18319 — a capture walks EVERY projection, so it resolves through the PROBE
                    // half and takes the `&mut` only where something is actually installed.
                    if block
                        .adaptable_facts(&segments)
                        .is_some_and(|f| f.adapter_count > 0)
                    {
                        let adapters = block
                            .adaptable_mut(&segments)
                            .expect("resolved through the probe above")
                            .snapshot_adapter_stack();
                        per_path.push((path, adapters));
                    }
                }
                BlockAdapters { per_path }
            })
            .collect();
    }

    /// Drop every captured forward-time residual while preserving the immutable reopen source.
    pub(crate) fn clear_adapters(&mut self) {
        self.adapters = vec![BlockAdapters::default(); self.n_blocks()];
    }

    /// Build a temporary full adapter-routing surface without evaluating or retaining the base block
    /// tensors. Adapter loaders need each block's module paths and base shapes to classify LoRA/LoKr;
    /// they do not run the base forward. The caller applies adapters, snapshots only their residual
    /// stacks via [`Self::capture_adapters`], then drops these lazy proxies before generation.
    pub(crate) fn adapter_proxy_blocks(&self) -> Result<Vec<SingleStreamBlock>> {
        #[cfg(test)]
        if let Some(blocks) = &self.test_blocks {
            let mut blocks = blocks.clone();
            for (index, block) in blocks.iter_mut().enumerate() {
                if let Some(adapters) = self.adapters.get(index) {
                    adapters.install_ordered_folds(block)?;
                    adapters.install_residuals(block)?;
                }
            }
            return Ok(blocks);
        }
        let view = self.open_view(false)?;
        (0..self.n_blocks())
            .map(|index| {
                let mut block = self.assemble_block(&view, index)?;
                if let Some(adapters) = self.adapters.get(index) {
                    adapters.install_ordered_folds(&mut block)?;
                }
                if let Some(bits) = self.quant_bits {
                    block.quantize(bits)?;
                }
                if let Some(adapters) = self.adapters.get(index) {
                    adapters.install_residuals(&mut block)?;
                }
                Ok(block)
            })
            .collect()
    }

    pub(crate) fn open(&self) -> Result<Weights> {
        self.open_view(true)
    }

    fn open_view(&self, record_native_window: bool) -> Result<Weights> {
        #[cfg(test)]
        if self.test_blocks.is_some() {
            return Ok(Weights::empty());
        }
        match &self.source {
            KreaBlockSource::Diffusers(WeightsSource::Dir(dir)) => Weights::from_dir(dir),
            KreaBlockSource::Diffusers(WeightsSource::File(file)) => Weights::from_file(file),
            KreaBlockSource::Native(file) => file.read_unchanged(|path| {
                // The stream owns the architecture config, so every reopened window plans at the
                // architecture's true logical shapes (sc-20644) — the same declaration the
                // whole-file load used, so a window can never disagree with it about geometry.
                let weights = crate::loader::normalized_native_weights_lazy(
                    path,
                    crate::native_remap::DeclaredLogicalShapes::FromConfig(&self.cfg),
                )?;
                if record_native_window {
                    DIAGNOSTICS.record_window_open();
                }
                Ok(weights)
            }),
        }
    }

    pub(crate) fn materialize(
        &self,
        view: &mut Weights,
        index: usize,
    ) -> Result<SingleStreamBlock> {
        if index >= self.n_blocks() {
            return Err(Error::Msg(format!(
                "krea block stream: block {index} is out of range for a {}-block stack",
                self.n_blocks()
            )));
        }
        #[cfg(test)]
        if let Some(blocks) = &self.test_blocks {
            let mut block = blocks.get(index).cloned().ok_or_else(|| {
                Error::Msg(format!(
                    "krea test block stream: block {index} is absent from a {}-block fixture",
                    blocks.len()
                ))
            })?;
            if let Some(adapters) = self.adapters.get(index) {
                adapters.install_ordered_folds(&mut block)?;
                adapters.install_residuals(&mut block)?;
            }
            if let Some(counter) = &self.test_materializations {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            DIAGNOSTICS.record_block_materialization();
            return Ok(block);
        }
        if let KreaBlockSource::Native(file) = &self.source {
            return file.read_unchanged(|_| self.materialize_from_view(view, index, true));
        }
        self.materialize_from_view(view, index, false)
    }

    fn materialize_from_view(
        &self,
        view: &mut Weights,
        index: usize,
        source_guarded: bool,
    ) -> Result<SingleStreamBlock> {
        let mut block = self.assemble_block(view, index)?;
        if source_guarded {
            // Evaluate only this block's exact read set before the native pin's post-check. Evaluating
            // the whole normalized map would make File reopening physically correct but memory-bound
            // in name only; the accessed subset preserves the real windowed implementation.
            view.materialize_accessed()?;
        }
        // `Array` handles are refcounted. Removing the exact read set prevents the view from retaining
        // a second handle after the materialized window is dropped.
        view.remove_accessed();
        if let Some(adapters) = self.adapters.get(index) {
            adapters.install_ordered_folds(&mut block)?;
        }
        if let Some(bits) = self.quant_bits {
            block.quantize(bits)?;
        }
        if let Some(adapters) = self.adapters.get(index) {
            adapters.install_residuals(&mut block)?;
        }
        DIAGNOSTICS.record_block_materialization();
        Ok(block)
    }

    fn assemble_block(&self, view: &Weights, index: usize) -> Result<SingleStreamBlock> {
        let cfg = &self.cfg;
        SingleStreamBlock::from_weights(
            view,
            &format!("transformer_blocks.{index}"),
            cfg.num_attention_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.attention_head_dim as i32,
            cfg.hidden_size as i32,
            cfg.norm_eps,
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BlockWindow<'a> {
    pub(crate) plan: mlx_gen::block_residency::BlockPlan,
    pub(crate) cancel: &'a mlx_gen::CancelFlag,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_window_reopen_rejects_a_changed_pinned_file_before_parsing() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("imported-krea.safetensors");
        std::fs::write(&file, b"initial invalid fixture").expect("write initial fixture");
        let pinned = PinnedWeightsFile::pin(&file).expect("pin fixture");
        let stream = KreaBlockStream::new_native(pinned, Krea2Config::turbo());

        std::fs::write(&file, b"replacement invalid fixture with a different size")
            .expect("replace fixture");
        let error = match stream.open() {
            Ok(_) => panic!("the next transformer window must reject changed bytes"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("artifact seal mismatch after load"),
            "MLX window reopen must expose the shared seal grammar: {error}"
        );
    }

    #[test]
    fn block_stream_diagnostics_projects_from_unified_block_stack_diagnostics() {
        let stack_diag = BlockStackDiagnostics {
            windows_opened: 7,
            blocks_materialized: 28,
            ..BlockStackDiagnostics::default()
        };
        let legacy = BlockStreamDiagnostics::from(stack_diag);
        assert_eq!(legacy.native_window_reopens, 7);
        assert_eq!(legacy.block_materializations, 28);
        let _ = block_stack_diagnostics();
    }
}
