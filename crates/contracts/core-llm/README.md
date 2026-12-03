# core-llm

The **backend-neutral core** of an on-device LLM serving library: the provider contract (streaming,
cancellable, multimodal text + vision), host-side policy (chat templates, sampling policy, tokenizer
text ↔ ids, constrained decoding), and the provider registry — with **no tensor dependencies**.

`core-llm` builds standalone on Linux, Windows, and macOS and depends on nothing from any tensor
backend or image-generation stack. Backends implement the [`TextLlm`] contract and expose ordinary
registration values. Platform bundles compose exactly the providers they ship into a deterministic
registry; consumers select one and stream a generation entirely through this contract.

The contract is **extracted from the working mlx-llm engine**, not designed in a vacuum, and is
provisional until `candle-llm` validates it.

## Surface

- **`TextLlm`** — streaming, cancellable, multimodal provider trait (`descriptor` / `validate` /
  `generate`).
- **`TextLlmRequest` / `Message` / `Content`** — multi-turn, multimodal (text + image) request model.
- **`StreamEvent` / `TextLlmOutput` / `Usage` / `FinishReason`** — streaming + result types.
- **`Sampling`** — backend-neutral sampling policy (temperature / top-p / top-k / repetition penalty).
- **`Constraint` + `JsonState`** — constrained-decoding policy (a pure, incremental JSON grammar).
- **`Tokenizer` + `ChatTemplate`** — host-side text policy (HF tokenizers; typed Llama-3 / ChatML
  templates, with a Jinja renderer to follow).
- **`TextLlmRegistry`** — explicit provider composition, id-based routing, and model-first loading.

```rust
use core_llm::{LoadSpec, Message, StreamEvent, TextLlmRegistry, TextLlmRequest};

fn generate(registry: &TextLlmRegistry) -> core_llm::Result<()> {
let provider = registry.load_textllm("mlx-llama", &LoadSpec::dense("/path/to/snapshot"))?;
let req = TextLlmRequest {
    messages: vec![Message::user("Hello!")],
    max_new_tokens: 64,
    ..Default::default()
};
provider.generate(&req, &mut |ev| {
    if let StreamEvent::Token { text, .. } = ev { print!("{text}"); }
})?;
Ok(())
}
```

[`TextLlm`]: https://docs.rs/core-llm

## Unified Runtime Lifecycle & External Consumer Compatibility (`XL-2` / `XL-3` / `XL-4`)

`core-llm` remains strictly tensor-free and shares its 5 runtime lifecycle contracts directly with
`sceneworks-gen-core` (zero duplicate runtime wrappers):

1. **Cancellation**: `core_llm::CancelFlag` IS `gen_core::CancelFlag` (with additive
   `LoadSpec::cancel` / `.with_cancel(...)` and thread-scoped `install_load_cancel` /
   `check_load_canceled`).
2. **Progress**: `core_llm::LoadPhase` IS `gen_core::LoadPhase`, while
   `GenerationProgressObserver` / `GenerationPhase` / `StreamEvent` remain unchanged and bridge
   into `gen_core::runtime::{generation_progress_observer_for, UnifiedProgressSink}`.
3. **Load activity**: `core_llm::load_activity` re-exports `sceneworks-load-progress` directly
   (zero transitive dependencies); both `candle-llm` and `mlx-llm` emit load activity on
   safetensors and GGUF loads.
4. **Weight source & residency**: `core_llm::WeightsSource` IS `gen_core::WeightsSource` and
   `core_llm::OffloadPolicy` IS `gen_core::OffloadPolicy` and `mlx_llm::residency::EncoderResidency`.
   `LoadSpec::source: String` is preserved intact alongside additive `LoadSpec::weights_source`.
5. **Source pins**: `core_llm::SourceSeal` (`ArtifactSeal`) and `PreparedSourcePins`
   (`PreparedFilePins`) enforce portable stat + SHA-256 verification on `LoadSpec::source_seal`
   and `LoadSpec::prepared_pins`, with lossless conversion from `gen_core::ArtifactSeal` /
   `gen_core::PreparedFilePins`.

### Consumer surface compatibility & migration notes (`XL-4`)
- **ChatWorks**: LLM-only (`--no-default-features`) and LLM+audio
  (`--no-default-features --features audio`) partitions on `runtime-{cpu,cuda,macos}` plus public
  `core_llm` / `candle_llm` / `mlx_llm` APIs remain additive and backward-compatible.
  `LoadSpec` intentionally omits `#[non_exhaustive]` so `LoadSpec { source, ..Default::default() }`
  struct literals continue compiling unchanged; callers that construct `LoadSpec` with exhaustive
  field lists (without `..Default::default()` or builder constructors like `LoadSpec::dense` /
  `LoadSpec::from_weights_source`) must add the four additive optional fields (`weights_source`,
  `cancel`, `source_seal`, `prepared_pins`) or switch to `..Default::default()`.
- **SceneWorks-Art**: `gen_core::CancelFlag` is intentionally unified as `pub use core_llm::CancelFlag;`
  (true `XL-2` single-type unification with zero duplicate wrapper types; `CancelFlag::to_llm` is
  retained as a zero-cost clone helper). Downstream crates that previously held distinct conversions
  or duplicate trait impls for both `gen_core::CancelFlag` and `core_llm::CancelFlag` (such as
  `SceneWorks/crates/sceneworks-worker/src/progress.rs`) migrate to the single shared type in
  `SW-7022`. Existing `LoadSpec::dense`, `LoadSpec { source, ..Default::default() }`, `ArtifactSeal`,
  and `PreparedFilePins` paths gain zero-copy LLM source-pin / cancel bridging.
- **SceneWorks-mobile (`runtime-ios`)**: Strict `XL-3` feature partitioning is preserved — default
  (`media`) and `--no-default-features` (LLM-only) pull zero Candle, audio, video, or training
  crates.

## License

Apache-2.0.
