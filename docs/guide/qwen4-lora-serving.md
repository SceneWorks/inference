# Qwen 4 LoRA serving

Pin the final `runtime-*` tag named in the release's `qwen4-lora-matrix.json` asset and consume
`release/qwen4-official-manifest.json` from the same immutable tagged source.
The platform bundle works with `default-features = false`. It re-exports the LLM
backend as `llm` and the common types as `core_llm`. Select `runtime-macos` for
Apple silicon or `runtime-cuda` for Windows CUDA.

## Offer qualified combinations

Match the exact backend, model tier, base repository, base revision, subfolder,
and adapter digest against a row with `status: "qualified"`. Absence of a match
means `all_other_combinations: "unqualified"`. This includes other adapters using
supported PEFT targets, such as a routed-expert adapter. `TextLlmDescriptor::capabilities` describes the loader's supported operations.
The matching matrix row establishes qualification on a particular checkpoint
and adapter.

Verify the base files against their hashes in the official manifest. Download
the adapter at the matrix's revision and verify the config, weights and license
hashes. Attach it when constructing the ordinary `core_llm::LoadSpec`.

```rust,ignore
let adapter = core_llm::LlmAdapterSpec::from_source(adapter_dir)
    .with_expected_base_model("Qwen/Qwen4-35B-A3B")
    .with_expected_digest(matrix_adapter_digest);

let spec = core_llm::LoadSpec::dense(snapshot_dir).with_adapter_spec(adapter);
let provider = llm::LlamaProvider::load(&spec)?;
```

Keep the adapter digest with the loaded provider's identity. A base load has no
adapter. Create a separate load for a new adapter and release the old provider
when it is safe. Generate, batch, stream, constrain output, or cancel through the
existing LLM contract. The lookup-table files must remain available for the
lifetime of the loaded model.

An installed adapter uses one-token prompt steps so a cold request and a request
resumed from a saved prefix use the same arithmetic. This can increase time to
first token on long, uncached prompts. Base Qwen 4 uses grouped prompt processing.

The matrix carries the measured resident or mandatory-staged endpoint and the
measured lower-memory endpoint for each build. Both replay the same pinned chat
fixture, ordered turns and tool rounds, and requested new-token budgets for the
base and adapted loads. The `observed_requests` field records actual prompt and
generated token counts for each request. The initial prompt-token count must
match across endpoints because the first reply has no generated history. Later
prompt-token counts and all generated lengths can vary across endpoints.
Each optimized observation records the capacity the guard tested and the
selected MTP and prefix-cache state. The smallest capacity observed in this
campaign is a working observation for the stated scope. Use the runtime's live
admission for other prompts, image sizes, simultaneous requests and machine
conditions.

## Reproduce the terminal evidence

Use the exact integrated qualification revision and the dedicated
`real-weights.yml` dispatcher. Select the profile, the tier and the size settings for the lower-memory
endpoint.

| Proof | Profile | `qwen4_request` |
| --- | --- | --- |
| Independent Transformers and PEFT BF16 oracle | `qwen4-reference` | `{"lora":"reference"}` |
| Native Apple silicon, each of q4, q8 and bf16 | `qwen4-mlx` | `{"lora":"q4","reference_run":"<reference-run-id>"}` |
| Native Windows CUDA, each of q4, q8 and bf16 | `qwen4-cuda` | `{"lora":"q4","reference_run":"<reference-run-id>"}` |
| Verified smaller Mac, each tier | `qwen4-mlx` | `{"lora":"q4","optimized_anchor":true,"mac_memory_gib":36}` |
| Verified lower free VRAM, each tier | `qwen4-cuda` | `{"lora":"q4","optimized_anchor":true,"card_free_gib":24}` |

The last two rows illustrate input syntax. Select each tier's candidate capacity
from its native admission estimates and prior scope-matched captures and retain
its successful guard receipt. An optimized run only passes when the device cap
is verified, admission actually omits native MTP on both loads, and both loads
disable the prefix cache. The native runner sets a load-only budget just below
the full load estimate and restores the separately guarded available capacity
for generation. The receipt reports both scopes and uses the verified free VRAM
or emulated Mac working set for the complete load and request sequence. Candle
keeps the untied token embedding in host RAM and loads the vision encoder on the
first image. It can retain the encoder when memory is available and evict it
under pressure. The receipt records whether each load retained the encoder at
both endpoints and verifies eviction at the optimized endpoint. Both backends
stream lookup-table rows from disk at both endpoints.

When the guarded CUDA capacity leaves enough room for the encoder to stay
resident, the optimized proof first verifies typed request refusal and then
runs the same image and constrained requests at the admitted memory budget.
The proof records the physical guard, request budget and encoder placement for
both loads. Each vision request still runs within the guarded card capacity.

The oracle freezes its numeric tolerance before the native runs using eager vs
SDPA rounding of the same pinned PEFT and Transformers BF16 model. Native runs
compare the full vocabulary at the final prompt token, with equal input IDs and
positions, and verify that the adapter changes the logits. Native q4 and q8
results report their difference against the same backend's paired BF16 base
and adapted logits on the same hardware class, driver and numerical settings.
The matrix reports quantization drift and delta alignment as measured values
and requires a nonzero adapter effect beyond the repeated unadapted output.

Use `model-inference-proofs.yml` for the registered MLX and CUDA Qwen 4 tiny
model cases and the two Qwen 3.8 LoRA cases per backend. Use the Metal
`nax-cv-validation` request route for the provisioned Mac and the
`source-fixed-candle-cuda` configuration for Qwen 3.8 CUDA. Select each exact
binding printed by the matrix or declared in `scripts/release/qwen4_lora.py`.
Use the explicit target-appropriate resource policy. The tiny cases separately
exercise the full adapter target surface and isolation among multiple model
identities.

Provide `scripts/release/qwen4_lora.py --evidence <index> --output
release/qwen4-lora-matrix.json` the detached evidence index. It contains
`source_sha`, `release_tag`, the independent `reference` archive, the twelve
`native` archives, the `tiny` archives keyed by `mlx-tiny` and `candle-tiny`,
and the `qwen38` archives keyed by `mlx-micro`, `mlx-real`, `candle-micro` and
`candle-real`. Each archive entry names its ZIP path relative to the index, an
optional `directory` inside the ZIP for the selected capacity row, and an
`artifact` object. Use the original GitHub run's attempt, artifact ID and
artifact SHA-256 as `run_id`, `run_attempt`, `artifact_id` and
`artifact_sha256`. Supply IDs as decimal strings and omit the `sha256:` prefix. For each registered proof,
include its original dispatch request as `proof_request`.

The generator checks each run attempt and archive identity against
the live read-only GitHub API. It rebuilds native summaries and uses the
registered proof verifier for each tiny and Qwen 3.8 archive. For the frozen
measurement commit, the generator can replay authenticated native records that
hit a known verifier error. It requires a successful native process and guard,
applies the full acceptance checks, and preserves the original failed GitHub
verdict alongside the replay result.

Publish `qwen4-lora-matrix.json` as an asset of the release named in the matrix.
Run `scripts/release/qwen4_lora.py --check-published-source <matrix>` to verify the
asset's SHA-256 and the actual published Git tag's tree. The matrix records the
observed commit and tree and the exact tree to publish. For verifier-only replay,
the publication candidate must descend from the frozen measurement commit.
Only the qualification verifier, this guide, the final-tag consumer script,
the associated tests and the two reviewed CUDA conversation proof blobs may
differ. The verifier checks that the producer's pins, scenario and numerical
contract are unchanged. The runtime, workflows and model fixtures are identical
to the frozen source. The matrix records the source and verification outcome of each
native run. When replaying the frozen campaign, successful CUDA optimized runs
with a pressure receipt from each load may come from the exact publication
candidate or the pinned CUDA pressure observation revision. The release must
descend from that revision with identical reviewed pressure proof blobs and
changes limited to this guide, the verifier and its tests. The reference,
registered proofs and other native observations use the frozen commit. A new
campaign can collect all evidence against one exact source tree and needs
pressure receipts for each CUDA optimized run.
