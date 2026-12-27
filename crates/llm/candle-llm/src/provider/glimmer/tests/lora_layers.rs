//! Native capture of the LoRA layer checks (SW-7687): on NVFP4 (`nvfp4_lora_layers_v1.md`), and on
//! BF16 and W4A16 (`lora_layers_v1.md`).
//!
//! One load serves one adapter: the published fixture over the seven frozen cases, or the generated
//! adapter with all 416 targets over `short`. Every case runs once without and once with the
//! capture, and both must return the same bytes. The controller owns the guards and grades the files.
use super::glimmer_native::NativeProof;
use super::*;
use crate::models::llama::glimmer_components::{probe_attention, steps};
use core_llm::adapter::glimmer::layer_check;
use half::bf16;
use serde_json::json;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// The matrices that a forward returns, by case and name.
#[derive(Default)]
pub(super) struct Matrices(RefCell<BTreeMap<(String, String), Vec<f32>>>);

impl Matrices {
    pub(super) fn keep(&self, case: &Case, key: &str, values: &[f32]) -> Result<(), String> {
        if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
            return Err(format!("nonfinite or empty {}.{key}", case.name));
        }
        let name = (case.name.clone(), key.to_owned());
        match self.0.borrow_mut().insert(name, values.to_vec()) {
            None => Ok(()),
            Some(_) => Err(format!("{}.{key} was returned twice", case.name)),
        }
    }

    /// The first matrix whose bits differ from those of `other`.
    fn difference(&self, other: &Self) -> Option<String> {
        let (left, right) = (self.0.borrow(), other.0.borrow());
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        if !left.keys().eq(right.keys()) {
            return Some("the inventory".into());
        }
        left.iter()
            .find(|(name, values)| bits(values) != bits(&right[*name]))
            .map(|((case, key), _)| format!("{case}.{key}"))
    }

    /// The files beside the captured steps: FP32 logits and BF16 vision tower rows.
    fn write(&self, root: &Path) {
        for ((case, key), values) in self.0.borrow().iter() {
            let bytes: Vec<u8> = match key.as_str() {
                "logits" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "projection" => values
                    .iter()
                    .flat_map(|v| short(*v).to_le_bytes())
                    .collect(),
                _ => continue,
            };
            let path = root.join(format!("{case}.{key}"));
            assert!(!path.exists());
            std::fs::write(path, bytes).unwrap();
        }
    }
}

fn short(value: f32) -> bf16 {
    let result = bf16::from_f32(value);
    assert_eq!(result.to_f32().to_bits(), value.to_bits());
    result
}

fn path(name: &str) -> PathBuf {
    let path = PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));
    assert!(path.is_absolute(), "{name} must be absolute");
    path
}

/// Attend the prescribed keys and values with zero queries: 1 and 8 rows in the one-token kernel,
/// 32 rows in the prompt path. The operands come from the controller, which derives them again to
/// grade the result.
fn probe(model: &CausalLm, plan: &Value, operands: &Path, root: &Path) {
    let device = model.device();
    for (name, shape) in plan.as_object().unwrap() {
        let [total, window]: [usize; 2] = serde_json::from_value(shape.clone()).unwrap();
        let read = |key: &str| {
            let bytes = std::fs::read(operands.join(format!("{name}.{key}"))).unwrap();
            let shape = [1, total, g::KV_HEADS, g::HEAD_DIM];
            assert_eq!(bytes.len(), 2 * shape.iter().product::<usize>());
            let rows = Tensor::from_raw_buffer(&bytes, DType::BF16, &shape, device).unwrap();
            rows.transpose(1, 2).unwrap().contiguous().unwrap()
        };
        let (k, v) = (read("k"), read("v"));
        for (rows, prompt) in [(1, false), (8, false), (32, true)] {
            let q = Tensor::zeros((1, 32, rows, g::HEAD_DIM), DType::BF16, device).unwrap();
            let out = probe_attention(model, [&q, &k, &v], window > 0, prompt).unwrap();
            assert_eq!((out.dtype(), out.dims()), (DType::BF16, q.dims()));
            let out = out.transpose(1, 2).unwrap().flatten_all().unwrap();
            let bytes: Vec<u8> = out
                .to_vec1::<bf16>()
                .unwrap()
                .into_iter()
                .flat_map(bf16::to_le_bytes)
                .collect();
            std::fs::write(root.join(format!("{name}.{rows}")), bytes).unwrap();
        }
    }
}

/// Load `spec` with one adapter and capture its cases. `after` sees the loaded model and its plain
/// and captured matrices agree. Returns what was observed.
fn serve(
    spec: &LoadSpec,
    requested: GlimmerMode,
    policy: &Value,
    digest: &Value,
    full: bool,
    capture: &Path,
    after: impl FnOnce(&CausalLm),
) -> Value {
    // The product refuses the generated adapter. Only this guard admits its exact bytes.
    let _admission = full.then(layer_check::admit);
    let visibility = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert_eq!(policy["cudaDeviceUuid"], visibility);
    let estimate = LlamaProvider::glimmer_load_memory_estimate(spec, requested, true).unwrap();
    let (host, device) = (
        estimate.host_required_bytes,
        estimate.device_required_bytes.unwrap(),
    );
    assert!(host <= policy["childFootprintCapBytes"].as_u64().unwrap());
    assert!(device <= policy["childGpuCapBytes"].as_u64().unwrap());

    let provider = LlamaProvider::load_glimmer(spec, requested).unwrap();
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected causal decoder")
    };
    assert_eq!(provider.glimmer_mode().unwrap(), requested);
    assert_eq!(
        provider.glimmer_residency().unwrap(),
        (
            core_llm::LayerResidency::Resident,
            core_llm::OffloadPolicy::Resident
        )
    );
    assert!(provider.block_draft.is_none());
    let identity = provider.adapter_identity.as_ref().unwrap();
    assert_eq!(*digest, identity.adapter_digest.as_str());
    let base = provider.glimmer_base().unwrap();

    let frozen: Value = serde_json::from_str(include_str!(
        "../../../../../testdata/glimmer/reference_inputs.json"
    ))
    .unwrap();
    let cases: Vec<_> = frozen
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| Case::inputs_only(entry).unwrap())
        .filter(|case| !full || case.name == "short")
        .collect();
    let encoder = provider.glimmer_vision.as_ref().unwrap();
    let encoder = encoder.get_glimmer().unwrap();
    let forward = |rows: &Matrices| {
        for case in &cases {
            let req = case.request().unwrap();
            provider.validate(&req).unwrap();
            let prompt = g::Chat::for_request(&req)
                .unwrap()
                .encode(&req, &provider.tokenizer)
                .unwrap();
            let rows = Some(native::Rows::Layers(rows));
            verify_rows(case, model, &encoder, &prompt, rows);
        }
    };
    let (plain, captured) = (Matrices::default(), Matrices::default());
    forward(&plain);
    std::fs::create_dir(capture).unwrap();
    let w4a4 = matches!(requested, GlimmerMode::Nvfp4 { .. });
    let paths = steps::capture_lora(capture, full, w4a4, || forward(&captured));
    assert_eq!(plain.difference(&captured), None);
    captured.write(capture);
    after(model);
    provider.synchronize_before_release().unwrap();
    base.ensure_unchanged().unwrap();
    let global = match model.new_step_cache().glimmer_packed_tier() {
        None => "bf16",
        Some(g::Tier::Int4) => "q4",
        _ => panic!("unexpected KV tier"),
    };
    json!({"repo":base.repository(),"revision":base.revision(),"config_sha256":base.config_sha256(),
        "device":"candle-cuda","local_kv":"bf16","global_kv":global,"layer_residency":"resident",
        "offload_policy":"resident","cuda_ordinal":0,"cuda_visibility":visibility,
        "host_required_bytes":host,"device_required_bytes":device,
        "adapter_digest":identity.adapter_digest,"targets":identity.mapped_projection_count,
        "capture_changed_output":false,"paths":paths})
}

pub(super) fn run() {
    core_llm::template::with_template_clock(1788307200, || {
        let plan: Value =
            serde_json::from_slice(&std::fs::read(path("GLIMMER_NVFP4_LORA_PLAN")).unwrap())
                .unwrap();
        assert_eq!(plan["schema"], "glimmer-nvfp4-lora-native-plan-v1");
        let full = match std::env::var("GLIMMER_NVFP4_LORA_ADAPTER").as_deref() {
            Ok("fixture") => false,
            Ok("full") => true,
            other => panic!("unexpected adapter {other:?}"),
        };
        let (model_path, adapter) = (
            path("GLIMMER_NVFP4_LORA_MODEL"),
            path("GLIMMER_NVFP4_LORA_ADAPTER_PATH"),
        );
        let output = path("GLIMMER_NVFP4_LORA_OUTPUT");
        assert!(std::fs::read_dir(&output).unwrap().next().is_none());

        let spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(&model_path));
        let mut spec = spec.with_adapter(adapter.to_str().unwrap());
        spec.layer_residency = core_llm::LayerResidency::Resident;
        spec.offload_policy = core_llm::OffloadPolicy::Resident;
        let (_, _, requested, _) = native_modes()
            .into_iter()
            .find(|(build, mode, _, _)| (*build, *mode) == ("nvfp4", "mixed-bf16kv"))
            .unwrap();
        let digest = &plan[if full { "full_adapter" } else { "adapter" }];
        let capture = output.join("capture");
        let mut runtime = serve(
            &spec,
            requested,
            &plan["policy"],
            digest,
            full,
            &capture,
            |model| {
                if !full {
                    let root = output.join("probe");
                    std::fs::create_dir(&root).unwrap();
                    let operands = path("GLIMMER_NVFP4_LORA_PROBE");
                    probe(model, &plan["probe"], &operands, &root);
                }
            },
        );
        runtime["build"] = "nvfp4".into();
        runtime["mode"] = "mixed-bf16kv".into();
        runtime["activation"] = "mixed".into();
        let bytes = serde_json::to_vec(&runtime).unwrap();
        std::fs::write(output.join("runtime.json"), bytes).unwrap();
    });
}

/// Both adapters of BF16 or W4A16, one load after the other, inside the adapter proof.
pub(super) fn components(proof: &NativeProof, spec: LoadSpec, requested: GlimmerMode) {
    let plan = &proof.plan["lora_layers"];
    assert_eq!(plan["schema"], "glimmer-lora-layers-v1");
    assert!(proof.draft_path.is_none());
    assert_eq!(
        (spec.layer_residency, spec.offload_policy),
        (
            core_llm::LayerResidency::Resident,
            core_llm::OffloadPolicy::Resident
        )
    );
    let generated = path("GLIMMER_LORA_LAYERS_FULL");
    let mut runtime = serde_json::Map::new();
    for (name, dir) in [
        ("fixture", proof.adapter_path.as_ref().unwrap()),
        ("full", &generated),
    ] {
        let spec = spec.clone().with_adapter(dir.to_str().unwrap());
        let policy = &proof.plan["policy"];
        let capture = proof.output_dir().join(name);
        let full = name == "full";
        let mut observed = serve(
            &spec,
            requested,
            policy,
            &plan["adapters"][name],
            full,
            &capture,
            |_| {},
        );
        // `serve` has checked that the loaded model runs the mode that these names select.
        let request = &proof.plan["request"];
        let mode = request["mode"].as_str().unwrap();
        observed["build"] = request["build"].clone();
        observed["mode"] = mode.into();
        observed["activation"] = mode.split('-').next().unwrap().into();
        runtime.insert(name.into(), observed);
    }
    let bytes = serde_json::to_vec(&runtime).unwrap();
    std::fs::write(proof.output_dir().join("runtime.json"), bytes).unwrap();
}

#[test]
fn a_changed_or_repeated_matrix_is_reported() {
    let frozen: Value = serde_json::from_str(include_str!(
        "../../../../../testdata/glimmer/reference_inputs.json"
    ))
    .unwrap();
    let cases = frozen.as_array().unwrap();
    let case = Case::inputs_only(&cases[0]).unwrap();
    case.request().unwrap();
    let (left, right) = (Matrices::default(), Matrices::default());
    left.keep(&case, "logits", &[0., 1.]).unwrap();
    assert_eq!(left.difference(&right).unwrap(), "the inventory");
    right.keep(&case, "logits", &[-0., 1.]).unwrap();
    assert_eq!(left.difference(&right).unwrap(), "short.logits");
    assert_eq!(left.difference(&left), None);
    assert!(left.keep(&case, "logits", &[0., 1.]).is_err());
    assert!(left.keep(&case, "tap1", &[f32::NAN]).is_err());
}
