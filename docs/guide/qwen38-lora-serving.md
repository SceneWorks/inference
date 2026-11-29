# Serving Qwen3.8 with Native PEFT LoRA Adapters

> **Audience:** downstream LLM-only consumers (including DevWorks `DW-478`) embedding
> SceneWorks inference to serve dense `Qwen/Qwen3.8-27B` with an external PEFT LoRA adapter.
> **Release train:** `runtime-2026.11.3` (see [`release/qwen38-lora-matrix.json`](../../release/qwen38-lora-matrix.json)).

## 1. LLM-only bundle composition

Pin the immutable `runtime-2026.11.3` tag on the platform runtime bundle with
`default-features = false` so the consumer composes only the validated LLM and
snapshot-preparer catalogs without compiling the media or audio provider graphs:

```toml
# Apple Silicon macOS (MLX Metal)
[target.'cfg(target_os = "macos")'.dependencies]
runtime-macos = { git = "https://github.com/SceneWorks/inference", tag = "runtime-2026.11.3", default-features = false }

# NVIDIA Windows / Linux (Candle CUDA)
[target.'cfg(any(target_os = "windows", target_os = "linux"))'.dependencies]
runtime-cuda = { git = "https://github.com/SceneWorks/inference", tag = "runtime-2026.11.3", default-features = false }
```

With `default-features = false`, both bundles re-export `core_llm`, `gen_core`,
`RuntimeCatalog`, and the library function `capabilities_export()` (`sga.capabilities/2`).
(The `sga-capabilities-export-macos` CLI binary requires `features = ["media", "audio"]`, and
`runtime-cuda` exposes `capabilities_export()` purely through its library API.)

## 2. Capability discovery and honest combination boundaries

Inspect provider capabilities and the released serving matrix before staging or loading an adapter:

- Within `runtime-macos` and `runtime-cuda`, registry descriptors and `capabilities_export()`
  set `supports_lora_adapter = true` **only** on `mlx-llama` (`runtime-macos`) and
  `candle-llama` (`runtime-cuda`). All other text/multimodal LLM providers
  (`mlx-joycaption`, `candle-llava`, `*-starvector-{1b,8b}`) report
  `supports_lora_adapter = false` and refuse adapter loads with `Error::Unsupported`.
- On a loaded dense `Qwen/Qwen3.8-27B` model (`qwen3_5` / `qwen3_5_text`),
  `provider.descriptor().capabilities.supports_lora_adapter` remains `true`, and
  `provider.adapter_identity()` returns `Option<&core_llm::AdapterIdentity>` carrying the
  verified `adapter_digest`, `config_sha256`, `weights_sha256`, `base_config_sha256`, and
  `mapped_projection_count`. Loaded non-Qwen3.5, Prism, SenseNova-Loop, MoE, GGUF, and
  quantized models report `supports_lora_adapter = false`.
- **Dense-only qualification (fail-closed):** quantized Qwen3.8 profiles (pre-quantized MLX,
  packed/GGUF, runtime `Quantize::{Q4, Q8, Nvfp4}`, and Bonsai 1-bit/2-bit checkpoints) are
  explicitly distinguished in `release/qwen38-lora-matrix.json` (`status: "unsupported"`) and
  fail closed with `Error::Unsupported` until separately qualified.
- **Accelerator-only 27B scope:** `runtime-cpu` and `runtime-ios` compose the same underlying
  `candle-llama` / `mlx-llama` provider crates (so static `candle-llama` / `mlx-llama`
  descriptors carry `supports_lora_adapter = true` for CPU micro parity and shared crate
  surfaces), while `release/qwen38-lora-matrix.json` explicitly marks 27B serving
  `serving_eligible: true` **only** on `runtime-macos` (`mlx-metal`) and `runtime-cuda`
  (`candle-cuda`) and `status: "unqualified"` on `runtime-cpu`. Consumers must gate 27B
  serving selection on the released matrix.

## 3. Loading a dense Qwen3.8 model with a PEFT LoRA adapter

Stage both the base checkpoint directory and the PEFT adapter directory (`adapter_config.json`
+ `adapter_model.safetensors`) locally, then attach `LlmAdapterSpec` to `LoadSpec`:

```rust
use runtime_macos as runtime; // or `use runtime_cuda as runtime;` on Windows/Linux CUDA
use runtime::core_llm::{LlmAdapterSpec, LoadSpec, ModelRequirements};

let catalog = runtime::catalog()?;
let spec = LoadSpec::dense("/models/Qwen3.8-27B")
    .with_adapter_spec(LlmAdapterSpec::from_source("/models/Qwen3.8-27B-pi-adapted"));
// Equivalent shorthand: LoadSpec::dense("/models/Qwen3.8-27B").with_adapter("/models/Qwen3.8-27B-pi-adapted")

let reqs = ModelRequirements {
    lora_adapter: true,
    ..Default::default()
};
let provider = catalog.text().load_for_model_with(&spec, &reqs)?;
let identity = provider
    .adapter_identity()
    .expect("loaded adapter exposes canonical AdapterIdentity");
println!("adapter_digest={}", identity.adapter_digest);
```

## 4. Adapter precision, caching, and operational contracts

- **Precision:** PEFT `lora_A` / `lora_B` factors keep their stored `F32` precision at runtime
  on both MLX Metal and Candle CUDA (never narrowed to BF16/F16), applying `scale = alpha / r`
  (or `alpha / sqrt(r)` when `use_rslora = true`) across any of the 12 canonical Qwen3.8 linear
  projection targets (`mlp.{gate,up,down}_proj`, `self_attn.{q,k,v,o}_proj`, and
  `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`).
- **Fail-closed validation:** unknown tensor keys, mismatched factor shapes, non-finite values,
  unsupported PEFT options (`use_dora`, `use_qalora`, `fan_in_fan_out`, `bias != "none"`,
  `lora_bias`, `modules_to_save`), or base-model incompatibility are rejected before execution.
- **Prefix-cache isolation:** `core_llm::ResolvedExecutionIdentity` and
  `core_llm::prefix::{PrefixIndex, PrefixStore}` key cached prefixes by `adapter_digest` (used
  by the backend prefix caches in `mlx-llm` and `candle-llm`); base and adapted sessions never
  share KV or recurrent state across adapters.
- **DW-F22 surface:** both qualified 27B combinations are verified on real hardware for
  reasoning efforts (`Low`, `Medium`, `XHigh`), tool calling + `Role::Tool` continuation,
  `Constraint::Json` + `Constraint::JsonSchema`, image vision conditioning, prefix-cache reuse,
  eviction/reload parity, load/request memory admission refusal + recovery, and pre/mid-stream
  cancellation + recovery.

## 5. Machine-readable matrix and license disclosure

- **Serving matrix:** [`release/qwen38-lora-matrix.json`](../../release/qwen38-lora-matrix.json)
  records the exact pinned base revision, compatibility adapter revision and digests,
  supported/unsupported combinations, capabilities, DW-F22 witnesses, cross-backend parity,
  and immutable CI proof run IDs.
- **Fixture & micro reference:** [`release/qwen38-lora-fixture.json`](../../release/qwen38-lora-fixture.json)
  and [`release/qwen38-lora-micro-reference.json`](../../release/qwen38-lora-micro-reference.json).
- **Rights separation:** [`release/model-weight-licenses-qwen38-lora.json`](../../release/model-weight-licenses-qwen38-lora.json)
  (automatically merged into `<tag>.model-licenses.json` by `scripts/release/build_release.py`)
  discloses the Apache-2.0 base and Apache-2.0 Pi compatibility fixture separately from external
  DevWorks pilot training artifacts.
