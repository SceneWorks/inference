use std::path::{Path, PathBuf};

use core_llm::{
    detect_format, Error as CoreError, LoadSpec, ModelFormat, PrepareReport, PrepareSpec, Quantize,
    Result as CoreResult,
};

use crate::error::to_core;
use crate::gguf::{convert_file, ConvertOptions};
use crate::primitives::projection::QuantSpec;

use crate::primitives::Weights;
use crate::snapshot::write_hf_snapshot;

fn backend() -> &'static str {
    "mlx"
}

fn to_quant_spec(q: Quantize) -> CoreResult<QuantSpec> {
    match q {
        Quantize::Q4 => Ok(QuantSpec::q4()),
        Quantize::Q8 => Ok(QuantSpec::q8()),
        // NVFP4 is a load-time CUDA capability (sc-24135), never a persisted snapshot format.
        Quantize::Nvfp4 => Err(CoreError::Unsupported(
            "nvfp4: NVFP4 is a load-time format for CUDA sm_120 and is never persisted by \
             snapshot preparation; the MLX backend has no NVFP4 GEMM"
                .into(),
        )),
    }
}

pub fn can_prepare(spec: &PrepareSpec) -> bool {
    match detect_format(&spec.source) {
        Ok(ModelFormat::Gguf) => true,
        Ok(ModelFormat::Safetensors) => crate::provider::read_json(&spec.source, "config.json")
            .is_none_or(|cfg| {
                !core_llm::glimmer::Config::recognizes(&cfg)
                    || (spec.quantize.is_none() && crate::config::glimmer_bf16(&cfg).is_ok())
            }),
        Err(_) => false,
    }
}

pub fn prepare(spec: &PrepareSpec) -> CoreResult<PrepareReport> {
    let format = detect_format(&spec.source)?;
    let quant = spec.quantize.map(to_quant_spec).transpose()?;

    match format {
        ModelFormat::Gguf => {
            let gguf_path = resolve_gguf_path(&spec.source)?;
            // A write into a directory holding an earlier tier would leave its shards for the
            // loader to read beside (and over) the new ones.
            core_llm::check_prepare_output(&spec.source, &spec.out_dir)?;
            let report = convert_file(
                &gguf_path,
                &spec.out_dir,
                ConvertOptions { quantize: quant },
            )
            .map_err(to_core)?;
            Ok(PrepareReport {
                input_format: format,
                quantized: spec.quantize,
                out_dir: report.out_dir,
                num_tensors: report.num_tensors,
                passthrough: false,
            })
        }
        ModelFormat::Safetensors => match spec.quantize {
            None => {
                let num_tensors = validate_loadable_snapshot(&spec.source)?;
                Ok(PrepareReport {
                    input_format: format,
                    quantized: None,
                    out_dir: spec.source.clone(),
                    num_tensors,
                    passthrough: true,
                })
            }
            Some(_) => {
                let config = validate_supported_hf_architecture(&spec.source)?;
                crate::config::reject_generic_glimmer(&config).map_err(to_core)?;
                core_llm::check_prepare_output(&spec.source, &spec.out_dir)?;
                let report =
                    write_hf_snapshot(&spec.source, &spec.out_dir, quant).map_err(to_core)?;
                Ok(PrepareReport {
                    input_format: format,
                    quantized: spec.quantize,
                    out_dir: report.out_dir,
                    num_tensors: report.num_tensors,
                    passthrough: false,
                })
            }
        },
    }
}

fn resolve_gguf_path(source: &Path) -> CoreResult<PathBuf> {
    if source.is_file() {
        return Ok(source.to_path_buf());
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(source)
        .map_err(CoreError::Io)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
        .collect();
    found.sort();
    found.into_iter().next().ok_or_else(|| {
        CoreError::Unsupported(format!(
            "cannot prepare '{}': directory contains no *.gguf file",
            source.display()
        ))
    })
}

fn validate_supported_hf_architecture(source: &Path) -> CoreResult<serde_json::Value> {
    let config_path = source.join("config.json");
    let text = std::fs::read_to_string(&config_path).map_err(|e| {
        CoreError::Unsupported(format!(
            "cannot prepare '{}': read config.json: {e}",
            source.display()
        ))
    })?;
    let config = serde_json::from_str::<serde_json::Value>(&text).map_err(|e| {
        CoreError::Unsupported(format!(
            "cannot prepare '{}': config.json is not valid JSON: {e}",
            source.display()
        ))
    })?;
    let load_spec = LoadSpec::dense(source.to_string_lossy().to_string());
    if !crate::provider::can_load(&load_spec) && !crate::joycaption::can_load(&load_spec) {
        return Err(CoreError::Unsupported(format!(
            "cannot prepare '{}': architecture is not supported by mlx-llm",
            source.display()
        )));
    }
    Ok(config)
}

fn validate_loadable_snapshot(source: &Path) -> CoreResult<usize> {
    let config = validate_supported_hf_architecture(source)?;
    if core_llm::glimmer::Config::recognizes(&config) {
        let spec = LoadSpec::from_weights_source(core_llm::WeightsSource::from_path(source));
        let base = crate::provider::glimmer::verify(&spec)?;
        crate::load_memory::SnapshotFacts::read(source)?;
        base.ensure_unchanged()?;
        return Ok(crate::config::glimmer_bf16(&config)
            .map_err(to_core)?
            .tensors()
            .len());
    }
    let weights = Weights::from_configured_dir(source, &config).map_err(to_core)?;
    if weights.is_empty() {
        return Err(CoreError::Unsupported(format!(
            "cannot prepare '{}': snapshot has no weight tensors",
            source.display()
        )));
    }
    Ok(weights.len())
}

pub const REGISTRATION: core_llm::SnapshotPreparerRegistration =
    core_llm::SnapshotPreparerRegistration {
        backend,
        can_prepare,
        prepare,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{
        assert_fixture_is_a_guarded_entry, assert_fixture_is_self_removing, Fixture,
    };
    use mlx_rs::Array;
    use serde_json::json;

    /// An existing, guarded fixture root for the *source* side (sc-17768). Uniqueness now comes
    /// from the call — `tempfile` mints a fresh name per invocation — rather than from a PID plus a
    /// clock stamp, and the tree leaves on `Drop` instead of on the trailing `remove_dir_all` lines,
    /// which never ran out of a panicking test.
    fn unique_dir(label: &str) -> Fixture {
        let fixture = Fixture::new(&format!("mlx-llm-prepare-{label}-"), None);
        std::fs::create_dir_all(&fixture).unwrap();
        fixture
    }

    /// A guarded path that does *not* exist yet — for the `out_dir` side, which the preparer either
    /// creates itself or (on a passthrough) must deliberately leave absent.
    fn unique_out(label: &str) -> Fixture {
        Fixture::new(&format!("mlx-llm-prepare-{label}-"), Some("out"))
    }

    fn write_hf_dir(dir: impl AsRef<Path>) {
        let dir = dir.as_ref();
        let config = json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        Array::save_safetensors(
            [("model.embed_tokens.weight", &a)],
            None,
            dir.join("model.safetensors"),
        )
        .unwrap();
    }

    #[test]
    fn glimmer_routes_native_bf16_but_rejects_missing_shards_and_generic_quantization() {
        let root = unique_dir("glimmer");
        let out = unique_out("glimmer-out");
        let raw = include_str!("../../../contracts/core-llm/src/glimmer/config.json");
        let config = serde_json::from_str(raw).unwrap();
        std::fs::write(root.join("config.json"), raw).unwrap();
        let mut load = LoadSpec::dense(root.to_str().unwrap());
        assert!(crate::provider::can_load(&load));
        assert!(crate::provider::weightless_vision(&load));
        assert!(crate::config::ModelConfig::from_json(&config).is_ok());
        assert!(crate::provider::LlamaProvider::load(&load).is_err());
        assert!(can_prepare(&PrepareSpec::dense(&root, &out)));
        assert!(prepare(&PrepareSpec::dense(&root, &out)).is_err());
        for quant in [Quantize::Q4, Quantize::Q8] {
            load.quantize = Some(quant);
            assert!(!crate::provider::can_load(&load));
            assert!(!crate::provider::weightless_vision(&load));
            let spec = PrepareSpec::quantized(&root, &out, quant);
            assert!(!can_prepare(&spec));
            assert!(
                matches!(prepare(&spec),Err(CoreError::Unsupported(reason)) if reason.contains("Glimmer"))
            );
        }
        assert!(write_hf_snapshot(&root, &out, Some(QuantSpec::q8())).is_err());
        assert!(!out.exists());
    }

    #[test]
    fn can_prepare_accepts_hf_dir_and_rejects_unknown() {
        let hf = unique_dir("canprep-hf");
        write_hf_dir(&hf);
        assert!(can_prepare(&PrepareSpec::dense(&hf, hf.join("out"))));

        let empty = unique_dir("canprep-empty");
        assert!(!can_prepare(&PrepareSpec::dense(&empty, empty.join("out"))));
    }

    #[test]
    fn dense_hf_is_a_no_rewrite_passthrough() {
        let hf = unique_dir("passthrough-src");
        write_hf_dir(&hf);
        let out = unique_out("passthrough-out");

        let report = prepare(&PrepareSpec::dense(&hf, &out)).unwrap();
        assert!(report.passthrough, "dense HF must be a passthrough");
        assert_eq!(report.out_dir, *hf, "passthrough returns the source dir");
        assert_eq!(report.quantized, None);
        assert!(report.num_tensors > 0);
        assert!(!out.exists(), "passthrough must not write the out_dir");
    }

    /// SW-7099 review: a quantized prepare refuses an output that already holds files (a stale
    /// shard would load beside the new tier) or sits inside the source, before writing anything.
    #[test]
    fn a_quantized_prepare_refuses_a_stale_or_nested_output() {
        let src = unique_dir("refuse-src");
        let config = json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false
        });
        std::fs::write(src.join("config.json"), config.to_string()).unwrap();
        std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
        let header =
            br#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(header);
        shard.extend_from_slice(&[0; 4]);
        std::fs::write(src.join("model.safetensors"), &shard).unwrap();

        let stale = unique_out("refuse-stale");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join("model.safetensors"), b"old tier").unwrap();
        let err = prepare(&PrepareSpec::quantized(&*src, &*stale, Quantize::Q4)).unwrap_err();
        assert!(err.to_string().contains("not empty"), "{err}");
        assert_eq!(
            std::fs::read(stale.join("model.safetensors")).unwrap(),
            b"old tier"
        );

        for out in [src.to_path_buf(), src.join("q4")] {
            let err = prepare(&PrepareSpec::quantized(&*src, &out, Quantize::Q4)).unwrap_err();
            assert!(
                err.to_string().contains("inside it"),
                "{}: {err}",
                out.display()
            );
        }
        assert!(!src.join("q4").exists());
    }

    #[test]
    fn unknown_source_is_unsupported() {
        let empty = unique_dir("unknown");
        match prepare(&PrepareSpec::dense(&empty, empty.join("out"))) {
            Err(CoreError::Unsupported(_)) => {}
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn quantized_hf_writes_a_loadable_quantized_snapshot() {
        let src = unique_dir("q-src");
        let out = unique_out("q-out");

        let (h, v, inter, qd, kvd) = (64i32, 4i32, 128i32, 64i32, 32i32);
        let mut tensors: Vec<(String, Array)> = Vec::new();
        let randn = |shape: &[i32]| {
            let n: i32 = shape.iter().product();
            Array::from_slice(&vec![0.05f32; n as usize], shape)
        };
        tensors.push(("model.embed_tokens.weight".into(), randn(&[v, h])));
        tensors.push((
            "model.norm.weight".into(),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        tensors.push(("lm_head.weight".into(), randn(&[v, h])));
        tensors.push((
            "model.layers.0.input_layernorm.weight".into(),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        tensors.push((
            "model.layers.0.post_attention_layernorm.weight".into(),
            Array::ones::<f32>(&[h]).unwrap(),
        ));
        tensors.push((
            "model.layers.0.self_attn.q_proj.weight".into(),
            randn(&[qd, h]),
        ));
        tensors.push((
            "model.layers.0.self_attn.k_proj.weight".into(),
            randn(&[kvd, h]),
        ));
        tensors.push((
            "model.layers.0.self_attn.v_proj.weight".into(),
            randn(&[kvd, h]),
        ));
        tensors.push((
            "model.layers.0.self_attn.o_proj.weight".into(),
            randn(&[h, qd]),
        ));
        tensors.push((
            "model.layers.0.mlp.gate_proj.weight".into(),
            randn(&[inter, h]),
        ));
        tensors.push((
            "model.layers.0.mlp.up_proj.weight".into(),
            randn(&[inter, h]),
        ));
        tensors.push((
            "model.layers.0.mlp.down_proj.weight".into(),
            randn(&[h, inter]),
        ));
        let config = json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": v,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": false
        });
        std::fs::write(
            src.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        let refs: Vec<(&str, &Array)> = tensors.iter().map(|(k, a)| (k.as_str(), a)).collect();
        Array::save_safetensors(refs, None, src.join("model.safetensors")).unwrap();

        let report = prepare(&PrepareSpec::quantized(&src, &out, Quantize::Q4)).unwrap();
        assert!(
            !report.passthrough,
            "a quantization request must write a snapshot"
        );
        assert_eq!(report.quantized, Some(Quantize::Q4));
        assert_eq!(report.out_dir, *out);

        let cfg = crate::config::ModelConfig::from_dir(&out).unwrap();
        assert_eq!(cfg.quantization, Some(QuantSpec::q4()));
        let model =
            crate::models::CausalLm::from_weights(&Weights::from_dir(&out).unwrap(), "", cfg)
                .unwrap();
        assert!(
            model.is_quantized(),
            "quantized snapshot must load as quantized"
        );
    }

    /// Drop-regression for this suite's two fixture helpers: both take their guarded root with
    /// them. Flip [`Fixture::new`]'s builder to `disable_cleanup(true)` and this goes RED.
    #[test]
    fn prepare_fixtures_are_self_removing() {
        assert_fixture_is_self_removing(unique_dir("guard-src"));
        assert_fixture_is_a_guarded_entry(unique_out("guard-out"));
    }
}
