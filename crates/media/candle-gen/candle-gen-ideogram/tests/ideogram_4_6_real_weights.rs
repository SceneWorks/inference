//! Explicit registry proofs for pinned Ideogram 4.6 checkpoint variants.

use std::path::PathBuf;

use candle_gen::gen_core::{
    standard_memory_behavior_context, GenerationOutput, GenerationRequest, Generator, LoadShape,
    LoadSpec, MemoryBehaviorRoute, MemoryMode, MemoryNumericTier, MemoryRunOutcome,
    MemorySafetyDecision, MemoryStrategy, OffloadPolicy, Precision, Progress, Quant, Result,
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
    gen_core_testkit::ideogram_4_6_probe::run_with_execution(
        generator.as_ref(),
        &output(),
        None,
        &|request, progress| generate_staged(generator.as_ref(), None, request, progress),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_4096_generation() {
    let generator = candle_gen_ideogram::provider_registry()
        .expect("provider registry")
        .load("ideogram_4_6_dev", &staged_dev_spec())
        .expect("registered Ideogram 4.6 model");
    gen_core_testkit::ideogram_4_6_probe::run_4k(
        generator.as_ref(),
        &output(),
        &|request, progress| generate_staged(generator.as_ref(), None, request, progress),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_4096_generation");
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
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_magic_prompt");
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

fn generate_staged(
    generator: &dyn Generator,
    quant: Option<Quant>,
    request: &GenerationRequest,
    progress: &mut dyn FnMut(Progress),
) -> Result<GenerationOutput> {
    let plan = gen_core_family::ideogram_4_6::plan_request(request)?;
    let mode = if plan.references.is_empty() {
        MemoryMode::TextToImage
    } else {
        MemoryMode::Edit
    };
    let contract = generator
        .memory_strategy_contract()
        .expect("loaded strategy contract");
    let mut context = standard_memory_behavior_context(
        contract,
        MemoryStrategy::BoundedTransformerResidency,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant,
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode,
            reference_count: plan.references.len() as u32,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    (context.geometry.width, context.geometry.height) = plan.generation_size;
    context.reference_resources = plan.reference_resources();
    if let MemorySafetyDecision::Reject { reason } =
        generator.memory_strategy_safety_check(&context)
    {
        return Err(candle_gen::gen_core::Error::Unsupported(reason));
    }
    let mut request = request.clone();
    let mut handle = generator
        .prepare_memory_execution(&request, &context, None)?
        .expect("registered staged Ideogram execution");
    handle.apply_to_request(&mut request)?;
    let result = generator.generate(&request, progress);
    let outcome = match &result {
        Ok(_) => MemoryRunOutcome::Complete,
        Err(error) => MemoryRunOutcome::Error {
            message: error.to_string(),
        },
    };
    handle.finish(outcome)?;
    result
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
    gen_core_testkit::ideogram_4_6_probe::run_with_execution(
        generator.as_ref(),
        &output,
        None,
        &|request, progress| generate_staged(generator.as_ref(), spec.quantize, request, progress),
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
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_q4_generation_and_edit");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn verifies_registered_q8_generation_and_edit() {
    run_affine(Quant::Q8, AffineTier::Q8, "q8");
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_q8_generation_and_edit");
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
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_fp8_generation_and_edit");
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
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_nf4_generation_and_edit");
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
    println!("\nMODEL_INFERENCE_BODY_COMPLETED ideogram_4_6_real_weights::verifies_registered_convrot_generation_and_edit");
}
