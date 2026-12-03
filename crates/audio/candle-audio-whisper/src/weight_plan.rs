//! Declarative [`WeightPlan`] for Whisper ASR (`SW-7018`, `E1`, `WGT-1`).

use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

pub fn whisper_model_component_plan() -> ComponentPlan {
    audio_component_plan(
        "whisper",
        true,
        None,
        "whisper-base-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "whisper-f32-dense-floor",
            "Whisper encoder-decoder ASR loads dense/native weights",
        ),
        BlockLayout::NamedGroups {
            groups: vec!["model.encoder".into(), "model.decoder".into()],
        },
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for Whisper ASR.
pub fn whisper_weight_plan() -> WeightPlan {
    WeightPlan::new("whisper_base_candle", vec![whisper_model_component_plan()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_weight_plan_is_valid() {
        whisper_weight_plan().validate_definition().unwrap();
    }
}
