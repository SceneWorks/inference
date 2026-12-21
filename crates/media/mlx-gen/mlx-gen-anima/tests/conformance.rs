//! Manual model-proof conformance for the three registered native Anima variants.
use gen_core_testkit::Profile;
use mlx_gen::{LoadSpec, WeightsSource};
use mlx_gen_anima::config::Variant;

#[test]
#[ignore = "model inference; explicit model-proof workflow; requires ANIMA_SPLIT_FILES"]
fn anima_variants_satisfy_gen_core_contract() {
    let root = std::env::var_os("ANIMA_SPLIT_FILES")
        .expect("set ANIMA_SPLIT_FILES to the snapshot's split_files directory");
    let spec = LoadSpec::new(WeightsSource::Dir(root.into()));
    let registry = mlx_gen_anima::provider_registry().unwrap();
    let profile = Profile {
        width: 512,
        height: 512,
        ..Profile::cheap()
    };
    for variant in [Variant::Base, Variant::Aesthetic, Variant::Turbo] {
        gen_core_testkit::conformance(|| registry.load(variant.id(), &spec).unwrap(), &profile);
    }
    crate::common::metal_guard::record_model_inference_device();
    eprintln!(
        "\nMODEL_INFERENCE_BODY_COMPLETED conformance::anima_variants_satisfy_gen_core_contract"
    );
}
