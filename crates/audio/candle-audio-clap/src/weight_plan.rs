//! Declarative [`WeightPlan`] for LAION CLAP audio-text embedder (`SW-7018`, `E1`, `WGT-1`).

use candle_audio::weight_plan::{
    audio_component_plan, BlockLayout, ComponentPlan, ComponentTier, PlannedDtype, WeightPlan,
};

pub fn clap_model_component_plan() -> ComponentPlan {
    audio_component_plan(
        "clap",
        true,
        None,
        "laion-clap-htsat-roberta-candle-v1",
        PlannedDtype::F32,
        ComponentTier::dense_only(
            "clap-f32-dense-floor",
            "LAION CLAP HTSAT audio + RoBERTa text towers run dense in F32",
        ),
        BlockLayout::NamedGroups {
            groups: vec!["audio_model".into(), "text_model".into()],
        },
        &[],
    )
}

/// Complete declarative [`WeightPlan`] for LAION CLAP.
pub fn clap_weight_plan() -> WeightPlan {
    WeightPlan::new("laion_clap_candle", vec![clap_model_component_plan()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clap_weight_plan_is_valid() {
        clap_weight_plan().validate_definition().unwrap();
    }
}
