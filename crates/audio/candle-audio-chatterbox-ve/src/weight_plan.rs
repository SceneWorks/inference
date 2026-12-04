//! Declarative [`WeightPlan`] for Chatterbox Voice Encoder (`SW-7018`, `E1`, `WGT-1`).

use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

pub fn chatterbox_ve_component_plan() -> ComponentPlan {
    audio_component_plan(
        "voice_encoder",
        true,
        None,
        "chatterbox-ve-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "chatterbox-ve-f32-floor",
            "Chatterbox GE2E LSTM voice encoder runs dense in F32",
        ),
        BlockLayout::Monolithic,
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for Chatterbox Voice Encoder.
pub fn chatterbox_ve_weight_plan() -> WeightPlan {
    WeightPlan::new("chatterbox_ve_candle", vec![chatterbox_ve_component_plan()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatterbox_ve_weight_plan_is_valid() {
        chatterbox_ve_weight_plan().validate_definition().unwrap();
    }
}
