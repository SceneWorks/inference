//! Explicit registry proofs for pinned Ideogram 4.6 checkpoint variants.

use std::path::PathBuf;

use candle_gen::gen_core::{
    GenerationMemory, LoadShape, LoadSpec, OffloadPolicy, Quant, TransformerComponent,
    WeightsSource,
};
use gen_core_family::ideogram_4_6::artifacts::{AffineComponent, AffineTier, PACK_MANIFEST};

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_generation_and_edit() {
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &staged_dev_spec())
        .expect("registered Ideogram 4.6 model");
    gen_core_testkit::ideogram_4_6_probe::run_with_memory(
        generator.as_ref(),
        &output(),
        Some(staged_dev_memory()),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_4096_generation() {
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &staged_dev_spec())
        .expect("registered Ideogram 4.6 model");
    let memory = GenerationMemory {
        tile_vae_decode: true,
        decode_tile_edge: Some(512),
        decode_overlap: Some(64),
        ..staged_dev_memory()
    };
    gen_core_testkit::ideogram_4_6_probe::run_4k(generator.as_ref(), &output(), memory);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_4096_generation");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_magic_prompt() {
    let output = output();
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &dev_spec())
        .expect("registered Ideogram 4.6 model");
    gen_core_testkit::ideogram_4_6_probe::run_magic_prompt(
        generator.as_ref(),
        &output,
        Default::default(),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_magic_prompt");
}

fn snapshot(env: &str) -> WeightsSource {
    WeightsSource::Dir(PathBuf::from(
        std::env::var_os(env).unwrap_or_else(|| panic!("missing pinned {env}")),
    ))
}

fn dev_spec() -> LoadSpec {
    LoadSpec::new(snapshot("IDEOGRAM_4_6_SNAPSHOT")).with_resolved_route("ideogram_4_6_dev")
}

fn staged_dev_spec() -> LoadSpec {
    dev_spec()
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization)
}

fn staged_dev_memory() -> GenerationMemory {
    GenerationMemory {
        stage_residency: true,
        chunk_attention: true,
        attention_chunk_size: Some(67_108_864),
        stream_transformer_blocks: true,
        transformer_window_size: Some(4),
        transformer_window_component: Some(TransformerComponent::Dit),
        ..Default::default()
    }
}

fn output() -> PathBuf {
    PathBuf::from(std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("proof output directory"))
}

fn run_affine(quant: Quant, tier: AffineTier, label: &str) {
    let mut spec = staged_dev_spec().with_quant(quant);
    let pack = PathBuf::from(
        std::env::var_os("IDEOGRAM_4_6_AFFINE_PACK").expect("private CPU-prepared affine pack"),
    );
    for component in [AffineComponent::Transformer, AffineComponent::TextEncoder] {
        spec = spec.with_component(
            component.id(),
            WeightsSource::Dir(pack.join(tier.component_subdir(component))),
        );
    }
    std::fs::copy(pack.join(PACK_MANIFEST), output().join(PACK_MANIFEST))
        .expect("publish affine manifest receipt");
    run_variant(spec, label);
}

fn run_variant(spec: LoadSpec, tier: &str) {
    let output = output();
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &spec)
        .expect("registered Ideogram 4.6 variant");
    let attempt = candle_gen::execution::Attempt::begin();
    gen_core_testkit::ideogram_4_6_probe::run_with_memory(
        generator.as_ref(),
        &output,
        Some(staged_dev_memory()),
    );
    // Each successful render records the artifact used by its text encoder, transformer and VAE.
    let observations = attempt.finish_probe_policies();
    let selected = observations
        .get("ideogram/weight_artifact")
        .expect("selected artifact observation");
    assert_eq!(
        *selected,
        serde_json::json!([{"value": {"tier": tier}, "repetitions": 8}])
    );
    std::fs::write(
        output.join("weight-artifact.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "provider": generator.descriptor().id,
            "ideogram/weight_artifact": selected,
        }))
        .expect("serialize observed variant"),
    )
    .expect("write weight artifact receipt");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_q4_generation_and_edit() {
    run_affine(Quant::Q4, AffineTier::Q4, "q4");
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_q4_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_q8_generation_and_edit() {
    run_affine(Quant::Q8, AffineTier::Q8, "q8");
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_q8_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_fp8_generation_and_edit() {
    run_variant(
        staged_dev_spec().with_component(
            candle_gen_ideogram::FP8_SNAPSHOT,
            snapshot("IDEOGRAM_4_6_FP8_SNAPSHOT"),
        ),
        "fp8",
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_fp8_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_nf4_generation_and_edit() {
    run_variant(
        staged_dev_spec().with_component(
            candle_gen_ideogram::NF4_SNAPSHOT,
            snapshot("IDEOGRAM_4_6_NF4_SNAPSHOT"),
        ),
        "nf4",
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_nf4_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_convrot_generation_and_edit() {
    run_variant(
        staged_dev_spec().with_component(
            candle_gen_ideogram::CONVROT_SNAPSHOT,
            snapshot("IDEOGRAM_4_6_CONVROT_SNAPSHOT"),
        ),
        "int8-convrot",
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED verifies_registered_convrot_generation_and_edit");
}
