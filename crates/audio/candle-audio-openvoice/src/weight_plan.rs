//! Declarative [`WeightPlan`] for OpenVoice V2 voice conversion (`SW-7018`, `E1`, `WGT-1`).

use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

pub fn openvoice_converter_component_plan() -> ComponentPlan {
    audio_component_plan(
        "converter",
        true,
        None,
        "openvoice-v2-converter-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "openvoice-v2-f32-floor",
            "OpenVoice V2 reference encoder + VITS converter run dense in F32",
        ),
        BlockLayout::NamedGroups {
            groups: vec![
                "ref_enc".into(),
                "enc_q".into(),
                "flow".into(),
                "dec".into(),
            ],
        },
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for OpenVoice V2.
pub fn openvoice_weight_plan() -> WeightPlan {
    WeightPlan::new(
        "openvoice_v2_candle",
        vec![openvoice_converter_component_plan()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openvoice_weight_plan_is_valid() {
        openvoice_weight_plan().validate_definition().unwrap();
    }
}
