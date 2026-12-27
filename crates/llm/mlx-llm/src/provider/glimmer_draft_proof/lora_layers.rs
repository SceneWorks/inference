//! Native capture of the LoRA layer check on BF16 and W4A8 (SW-7687, `lora_layers_v1.md`).
//!
//! It loads the published fixture for the seven frozen cases, then the generated adapter with all
//! 416 targets for `short`. Every case runs once without and once with the capture, and both must
//! return the same bytes. The controller owns the guards and grades the files.
use super::*;
use crate::models::llama::glimmer_components::steps::{capture_lora, Lora};
use crate::primitives::weights::{footprint, process_footprint_bytes};
use core_llm::adapter::glimmer::layer_check;
use half::bf16;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// The matrices that one pass returns, by case and name.
#[derive(Default)]
struct Matrices(RefCell<BTreeMap<String, Vec<f32>>>);

impl packed::TargetProof for Matrices {
    fn inputs(&self, case: &reference::Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        case.verify_inputs(ids, positions, media).unwrap();
    }
    fn row(&self, case: &reference::Case, key: &str, values: &[f32]) {
        assert!(!values.is_empty() && values.iter().all(|value| value.is_finite()));
        let name = format!("{}.{key}", case.name);
        assert!(self.0.borrow_mut().insert(name, values.to_vec()).is_none());
    }
}

impl Matrices {
    /// The first matrix whose bits differ from those of `other`.
    fn difference(&self, other: &Self) -> Option<String> {
        let (left, right) = (self.0.borrow(), other.0.borrow());
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if !left.keys().eq(right.keys()) {
            return Some("the inventory".into());
        }
        left.iter()
            .find(|(name, values)| bits(values) != bits(&right[*name]))
            .map(|(name, _)| name.clone())
    }

    /// The files beside the captured steps: FP32 logits and BF16 vision tower rows.
    fn write(&self, root: &Path) {
        for (name, values) in self.0.borrow().iter() {
            let bytes: Vec<u8> = match name.rsplit_once('.').unwrap().1 {
                "logits" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "projection" => {
                    let short = |value: &f32| {
                        let result = bf16::from_f32(*value);
                        assert_eq!(result.to_f32().to_bits(), value.to_bits());
                        result.to_le_bytes()
                    };
                    values.iter().flat_map(short).collect()
                }
                _ => continue,
            };
            let path = root.join(name);
            assert!(!path.exists());
            std::fs::write(path, bytes).unwrap();
        }
    }
}

/// Load `spec`, whose adapter has this digest, and capture its cases. Returns what was observed.
fn serve(
    proof: &NativeProof,
    spec: &LoadSpec,
    mode: Mode,
    lora: Lora,
    digest: &str,
    root: &Path,
) -> Value {
    // The product refuses the generated adapter on INT4. Only this guard admits its exact bytes.
    let _admission = (lora == Lora::Full).then(layer_check::admit);
    // Metal may still return the memory of the model that ran before.
    footprint::wait_until_at_most(&mut process_footprint_bytes, 8 << 30);
    mlx_rs::memory::reset_peak_memory();
    let provider = if mode == Mode::Bf16 {
        LlamaProvider::load(spec)
    } else {
        LlamaProvider::load_glimmer(spec, mode)
    }
    .unwrap();
    assert_eq!(provider.glimmer_mode(), Some(mode));
    super::super::glimmer_proof::decodes_by_row(&provider);
    let (layers, vision) = provider.glimmer_residency().unwrap();
    assert_eq!(
        (layers, vision),
        (spec.layer_residency, spec.offload_policy)
    );
    assert!(!layers.is_sequential());
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    let runtime = provider.glimmer.as_ref().unwrap();
    assert!(runtime.draft.is_none() && provider.block_draft.is_none());
    let base = provider.glimmer_base().unwrap();
    let adapter = provider.adapter_identity().unwrap();
    assert_eq!(adapter.adapter_digest, digest);
    let admission = runtime.admission.unwrap();
    let cap = proof.plan["policy"]["childFootprintCapBytes"].as_u64();
    assert!(admission.required_bytes + admission.working_room_bytes <= cap.unwrap());

    let cases = || {
        let cases = proof.reference.cases.iter();
        cases.filter(|case| lora == Lora::Fixture || case.name == "short")
    };
    let forward = |rows: &Matrices, case: &reference::Case| {
        let input = case.request().unwrap();
        let (_, prompt) = glimmer::render(&input, &provider.tokenizer).unwrap();
        packed::observe(rows, case, model, runtime, prompt);
        mlx_rs::memory::clear_cache();
    };
    let (plain, captured) = (Matrices::default(), Matrices::default());
    std::fs::create_dir(root).unwrap();
    for case in cases() {
        forward(&plain, case);
        let dense = mode == Mode::Bf16;
        let adapted = capture_lora(&case.name, root, lora, dense, || forward(&captured, case));
        // The full adapter reaches every projection of every layer in each one-token step.
        let targets = match lora {
            Lora::Fixture => 8,
            Lora::Full => adapter.mapped_projection_count,
        };
        assert_eq!(adapted, targets, "{}", case.name);
    }
    assert_eq!(plain.difference(&captured), None);
    captured.write(root);
    provider.synchronize_before_release().unwrap();
    runtime.check_source().unwrap();
    let global = if mode.kv(g::Attention::Global) == Kv::Int4 {
        "q4"
    } else {
        "bf16"
    };
    let placement = |staged| if staged { "sequential" } else { "resident" };
    json!({"repo":base.repository(),"revision":base.revision(),"config_sha256":base.config_sha256(),
        "device":"mlx-metal","local_kv":"bf16","global_kv":global,
        "layer_residency":placement(layers.is_sequential()),"offload_policy":placement(vision.is_sequential()),
        "load_required_bytes":admission.required_bytes,"working_room_bytes":admission.working_room_bytes,
        "peak_allocated_bytes":mlx_rs::memory::get_peak_memory(),
        "adapter_digest":adapter.adapter_digest,"targets":adapter.mapped_projection_count,
        "capture_changed_output":false})
}

pub(super) fn run(proof: &NativeProof, mut spec: LoadSpec, mode: Mode) {
    let plan = &proof.plan["lora_layers"];
    assert_eq!(plan["schema"], "glimmer-lora-layers-v1");
    assert!(proof.draft_path.is_none());
    let generated = PathBuf::from(std::env::var_os("GLIMMER_LORA_LAYERS_FULL").unwrap());
    assert!(generated.is_absolute());
    let mut observed = serde_json::Map::new();
    for (name, lora, dir) in [
        (
            "fixture",
            Lora::Fixture,
            proof.adapter_path.as_ref().unwrap(),
        ),
        ("full", Lora::Full, &generated),
    ] {
        let digest = plan["adapters"][name].as_str().unwrap();
        let source = dir.display().to_string();
        let source = core_llm::adapter::LlmAdapterSpec::from_source(source);
        spec.adapter = Some(source.with_expected_digest(digest));
        let root = proof.output_dir().join(name);
        let mut runtime = serve(proof, &spec, mode, lora, digest, &root);
        // `serve` has checked that the loaded model runs the mode that these names select.
        let request = &proof.plan["request"];
        let name_of_mode = request["mode"].as_str().unwrap();
        runtime["build"] = request["build"].clone();
        runtime["mode"] = name_of_mode.into();
        runtime["activation"] = name_of_mode.split('-').next().unwrap().into();
        observed.insert(name.into(), runtime);
        mlx_rs::memory::clear_cache();
    }
    let bytes = serde_json::to_vec(&observed).unwrap();
    std::fs::write(proof.output_dir().join("runtime.json"), bytes).unwrap();
}

#[test]
fn a_changed_or_missing_matrix_is_reported() {
    let rows = |name: &str, values: &[f32]| {
        Matrices(RefCell::new([(name.to_owned(), values.to_vec())].into()))
    };
    let left = rows("short.logits", &[0., 1.]);
    assert_eq!(left.difference(&left), None);
    let zero = rows("short.logits", &[-0., 1.]);
    assert_eq!(left.difference(&zero).unwrap(), "short.logits");
    let other = rows("short.tap1", &[0., 1.]);
    assert_eq!(left.difference(&other).unwrap(), "the inventory");
}
