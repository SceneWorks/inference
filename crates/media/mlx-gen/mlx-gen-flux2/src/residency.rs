//! Reopenable FLUX.2 transformer block windows (Klein and Dev).
//!
//! The non-block trunk remains resident. When rung 4 is selected the two block stacks are
//! reconstructed independently from the exact transformer directory, evaluated, and released one
//! window at a time. No converted or temporary artifact is created.

use std::path::PathBuf;

use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use crate::config::{Flux2Config, Flux2Quant};
use crate::transformer::{DoubleBlock, SingleBlock};

#[derive(Clone)]
enum Flux2BlockSource {
    KleinInventory(crate::artifact_inventory::KleinArtifactInventory),
    SnapshotDir(PathBuf),
}

#[derive(Clone)]
pub(crate) struct Flux2BlockStream {
    source: Flux2BlockSource,
    cfg: Flux2Config,
    quant: Option<Flux2Quant>,
    runtime_quant_bits: Option<i32>,
}

impl Flux2BlockStream {
    pub(crate) fn new(
        inventory: crate::artifact_inventory::KleinArtifactInventory,
        cfg: Flux2Config,
        quant: Option<Flux2Quant>,
    ) -> Self {
        Self {
            source: Flux2BlockSource::KleinInventory(inventory),
            cfg,
            quant,
            runtime_quant_bits: None,
        }
    }

    pub(crate) fn from_snapshot_dir(
        transformer_dir: PathBuf,
        cfg: Flux2Config,
        quant: Option<Flux2Quant>,
    ) -> Self {
        Self {
            source: Flux2BlockSource::SnapshotDir(transformer_dir),
            cfg,
            quant,
            runtime_quant_bits: None,
        }
    }

    pub(crate) fn double_blocks(&self) -> usize {
        self.cfg.num_double_layers
    }

    pub(crate) fn single_blocks(&self) -> usize {
        self.cfg.num_single_layers
    }

    pub(crate) fn set_runtime_quant_bits(&mut self, bits: i32) {
        self.runtime_quant_bits = Some(bits);
    }

    pub(crate) fn quant_bits(&self) -> Option<i32> {
        self.quant.map(|q| q.bits).or(self.runtime_quant_bits)
    }

    pub(crate) fn is_quantized(&self) -> bool {
        self.quant_bits().is_some()
    }

    pub(crate) fn open(&self) -> Result<Weights> {
        match &self.source {
            Flux2BlockSource::KleinInventory(inventory) => {
                inventory
                    .ensure_unchanged()
                    .map_err(|error| Error::Msg(error.to_string()))?;
                let view = Weights::from_dir(inventory.transformer_dir()).map_err(|error| {
                    Error::Msg(format!(
                        "flux2 block stream: open transformer snapshot: {error}"
                    ))
                })?;
                inventory
                    .ensure_unchanged()
                    .map_err(|error| Error::Msg(error.to_string()))?;
                Ok(view)
            }
            Flux2BlockSource::SnapshotDir(dir) => Weights::from_dir(dir).map_err(|error| {
                Error::Msg(format!(
                    "flux2 block stream: open transformer snapshot: {error}"
                ))
            }),
        }
    }

    pub(crate) fn verify_materialized_window(&self) -> Result<()> {
        match &self.source {
            Flux2BlockSource::KleinInventory(inventory) => inventory
                .ensure_unchanged()
                .map_err(|error| Error::Msg(error.to_string())),
            Flux2BlockSource::SnapshotDir(_) => Ok(()),
        }
    }

    pub(crate) fn materialize_double(
        &self,
        view: &mut Weights,
        index: usize,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<DoubleBlock> {
        if index >= self.double_blocks() {
            return Err(Error::Msg(format!(
                "flux2 block stream: double block {index} is outside the {}-block stack",
                self.double_blocks()
            )));
        }
        crate::loader::alias_transformer_double_block(view, index);
        let mut block = DoubleBlock::from_weights(
            view,
            &format!("transformer_blocks.{index}"),
            self.cfg.num_heads as i32,
            self.cfg.head_dim as i32,
            self.quant,
        )?;
        // Drain pending reads for this block on the CPU before the denoise graph can
        // wait on disk I/O inside a Metal command buffer. Only the accessed keys
        // are materialized; unopened blocks stay lazy and the window stays bounded.
        view.materialize_accessed_cancelable(cancel)?;
        view.remove_accessed();
        if let Some(bits) = self.runtime_quant_bits {
            block.quantize(bits)?;
        }
        Ok(block)
    }

    pub(crate) fn materialize_single(
        &self,
        view: &mut Weights,
        index: usize,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<SingleBlock> {
        if index >= self.single_blocks() {
            return Err(Error::Msg(format!(
                "flux2 block stream: single block {index} is outside the {}-block stack",
                self.single_blocks()
            )));
        }
        let mut block = SingleBlock::from_weights(
            view,
            &format!("single_transformer_blocks.{index}"),
            self.cfg.num_heads as i32,
            self.cfg.head_dim as i32,
            self.quant,
        )?;
        // Drain pending reads for this block on the CPU before the denoise graph can
        // wait on disk I/O inside a Metal command buffer. Only the accessed keys
        // are materialized; unopened blocks stay lazy and the window stays bounded.
        view.materialize_accessed_cancelable(cancel)?;
        view.remove_accessed();
        if let Some(bits) = self.runtime_quant_bits {
            block.quantize(bits)?;
        }
        Ok(block)
    }
}

pub(crate) fn evict_resident_blocks<Joint, Single>(
    joint: &mut Vec<Joint>,
    single: &mut Vec<Single>,
    expected_joint: usize,
    expected_single: usize,
) -> Result<()> {
    if joint.len() != expected_joint || single.len() != expected_single {
        return Err(Error::Msg(format!(
            "flux2: cannot finalize double/single stream {expected_joint}/{expected_single} from resident stacks {}/{}",
            joint.len(), single.len()
        )));
    }
    joint.clear();
    single.clear();
    Ok(())
}
