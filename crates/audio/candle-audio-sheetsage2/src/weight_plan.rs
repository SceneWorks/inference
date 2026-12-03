//! Declarative [`WeightPlan`] for SheetSage2 + MERT-v2-FullSong (`SW-7018`, `E1`, `WGT-1`).

use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

pub fn sheetsage2_mert_component_plan() -> ComponentPlan {
    audio_component_plan(
        "mert_v2",
        true,
        None,
        "sheetsage2-mert-v2-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "sheetsage2-mert-f32-floor",
            "MERT-v2-FullSong feature extractor runs dense in F32",
        ),
        BlockLayout::IndexedBlocks {
            prefix: "encoder.layers.".into(),
            count: 24,
            streamable: false,
        },
        &[],
    )
}

pub fn sheetsage2_decoder_component_plan() -> ComponentPlan {
    audio_component_plan(
        "sheetsage2_decoder",
        true,
        None,
        "sheetsage2-decoder-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "sheetsage2-decoder-f32-floor",
            "SheetSage2 autoregressive transcription decoder runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for SheetSage2 + MERT-v2-FullSong.
pub fn sheetsage2_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "sheetsage2_candle",
        vec![
            sheetsage2_mert_component_plan(),
            sheetsage2_decoder_component_plan(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheetsage2_weight_plan_is_valid() {
        sheetsage2_weight_plan().validate_definition().unwrap();
    }
}
