//! Ladder rung 4 — **bounded transformer residency** for the ChatGLM3-6B conditioning tower
//! (SC-15521), i.e. the `TransformerComponent::TextEncoder` scope.
//!
//! Windowed execution is delegated to [`mlx_llm::CausalLm::from_source_sequential_with_dtypes`]
//! over [`mlx_llm::residency::WeightsSource`] (shard-selective opening, exact key draining, and
//! MLX buffer-cache flushing every `window` blocks). This module records the snapshot source,
//! stack depth, compute dtype, and load-time quantization replay needed to open that stream from
//! [`ChatGlmModel`](crate::chatglm3::ChatGlmModel).

use mlx_rs::Dtype;

use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::WeightsSource;
use mlx_llm::primitives::{QuantGrid, QuantSpec};
use mlx_llm::residency::WeightsSource as LlmWeightsSource;

/// Everything needed to stream ChatGLM3 blocks from the `text_encoder/` snapshot on demand.
///
/// Held by [`ChatGlmModel`](crate::chatglm3::ChatGlmModel) and consumed by
/// [`ChatGlmModel::encode_prompt_windowed`](crate::chatglm3::ChatGlmModel::encode_prompt_windowed).
#[derive(Clone, Debug)]
pub(crate) struct GlmBlockStream {
    /// The re-openable `text_encoder/` directory (three shards plus an index on the `bf16` tier)
    /// or single `.safetensors` file.
    source: WeightsSource,
    n_blocks: usize,
    dtype: Dtype,
    /// Load-time quantization the resident stack received, replayed per materialized window so a
    /// streamed pass is byte-identical to its resident twin. `None` for a dense tier. On a
    /// pre-quantized (packed) snapshot `.scales` on disk takes precedence automatically inside
    /// `mlx-llm`.
    quant_bits: Option<i32>,
}

impl GlmBlockStream {
    pub(crate) fn new(
        source: WeightsSource,
        n_blocks: usize,
        dtype: Dtype,
        quant_bits: Option<i32>,
    ) -> Self {
        Self {
            source,
            n_blocks,
            dtype,
            quant_bits,
        }
    }

    pub(crate) fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub(crate) fn set_quant_bits(&mut self, bits: Option<i32>) {
        self.quant_bits = bits;
    }

    pub(crate) fn quant_spec(&self) -> Option<QuantSpec> {
        self.quant_bits.map(|bits| QuantSpec {
            group_size: DEFAULT_GROUP_SIZE,
            bits,
            grid: QuantGrid::Computed,
        })
    }

    pub(crate) fn llm_source(&self) -> LlmWeightsSource {
        match &self.source {
            WeightsSource::File(path) => LlmWeightsSource::File(path.clone()),
            WeightsSource::Dir(path) => LlmWeightsSource::Dir(path.clone()),
        }
    }

    /// Declarative [`mlx_gen::block_stack::BlockStackLayout`] for this ChatGLM3 text-encoder
    /// block stack (`SW-7009` / `MEM-1`).
    #[allow(dead_code)]
    pub(crate) fn block_stack_layout(&self) -> mlx_gen::block_stack::BlockStackLayout {
        mlx_gen::block_stack::BlockStackLayout::single_group(
            "kolors_chatglm3",
            mlx_gen::block_stack::BlockGroupLayout::new(
                "encoder_layers",
                "transformer.encoder.layers.",
                mlx_gen::block_stack::BlockGroupKind::SingleStream,
                self.n_blocks,
            )
            .with_streamable(true),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chatglm3::ChatGlmConfig;
    use std::path::PathBuf;

    /// The stream's block count is the config's layer count. A stream that under-reported it would
    /// silently window a prefix of the tower and leave the tail unrun.
    #[test]
    fn the_stack_depth_is_the_configured_layer_count() {
        assert_eq!(ChatGlmConfig::chatglm3_6b().num_layers, 28);
        let s = GlmBlockStream::new(
            WeightsSource::Dir(PathBuf::from("/tmp/text_encoder")),
            28,
            Dtype::Bfloat16,
            None,
        );
        assert_eq!(s.n_blocks(), 28);
        assert_eq!(s.dtype(), Dtype::Bfloat16);
        assert!(s.quant_spec().is_none());
    }

    #[test]
    fn source_maps_file_and_dir_to_llm_weights_source() {
        let dir = PathBuf::from("/tmp/kolors/text_encoder");
        let dir_stream =
            GlmBlockStream::new(WeightsSource::Dir(dir.clone()), 28, Dtype::Float32, Some(4));
        assert!(matches!(dir_stream.llm_source(), LlmWeightsSource::Dir(p) if p == dir));
        assert_eq!(
            dir_stream.quant_spec(),
            Some(QuantSpec {
                group_size: DEFAULT_GROUP_SIZE,
                bits: 4,
                grid: QuantGrid::Computed,
            })
        );

        let file = PathBuf::from("/tmp/kolors/model.safetensors");
        let file_stream =
            GlmBlockStream::new(WeightsSource::File(file.clone()), 2, Dtype::Bfloat16, None);
        assert!(matches!(file_stream.llm_source(), LlmWeightsSource::File(p) if p == file));
    }
}
