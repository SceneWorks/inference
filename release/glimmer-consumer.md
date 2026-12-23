# Glimmer runtime release evidence

`glimmer-evidence.json` supplements the frozen base and assistant manifests.
It pins the omitted publisher files, including the tokenizer, Apache-2.0
license and usage policy, and the exact PEFT fixture files shipped in the tag.
These entries identify bytes. **An empty qualifications array grants no
serving capability.** Only the manual release consumer verifies actual evidence.

## Preparing a release

For a local metadata check, run from the inference checkout with the managed
dev-host environment. Use fresh output directories. The command generates the
external manifests and checks Cargo metadata without dependencies. It does not
open a model, build a consumer, or grant a qualification.

```sh
for backend in mlx candle; do
  python3.12 -I scripts/release/qwen4_runtime_consumer.py prepare \
    --family glimmer --backend "$backend" --preflight \
    --output "$TMPDIR/glimmer-consumer-$backend"
done
```

Add a row to `qualifications` only after successful dedicated native proofs.
Use exactly these fields, enforced by `scripts/release/glimmer_qualification.py`.

| Field | Meaning |
|---|---|
| `backend` | `mlx` or `candle-cuda` |
| `build` | `bf16`, native `mlx_q8` or `candle_q8`, `int4`, or CUDA `nvfp4` |
| `mode` | `native-bf16kv` for BF16 and Q8, otherwise one explicit mode from `glimmer_quant_reference_formats.MODES` |
| `draft` | Null or the assistant tier. BF16 and both Q8 variants pair with `bf16`. QAD pairs with its exact tier. |
| `adapter_digest` | Null or the exact canonical reference digest of the origin tier. No transfer to a QAD base follows from BF16 acceptance. |
| `capabilities` | Ordered array of `image`, `video`, `atem`, `continuation`, `always_on_reasoning`, then `adapter` and/or `draft` when active |
| `proofs` | Mandatory `native` and `memory` links and a separate `adapter` and/or `draft` link for each active option |

Each link has positive integer `run_id`, `run_attempt`, `artifact_id`, full
`source_sha` and bare lowercase `artifact_sha256` and `receipt_sha256` of
the Actions ZIP and exact receipt bytes. The controller checks the successful
manual workflow and artifact against GitHub, verifies the bytes and requires
the observed commit to be an ancestor with unchanged runtime inputs.
Keep these artifacts available through release verification. Record the links
in the versioned companion before cutting the candidate.

* The BF16 case uses the exact model-inference-proofs selection. Packed
  builds require the native quantization receipt for that backend and mode.
* The memory link names the SW-7636 artifact containing the plan, raw
  `resident` and `optimized` request, policy, scenario, run and record JSON
  files, and `glimmer-memory-receipt.json`. The verifier replays both anchors
  from those records. A build estimate cannot stand in for a measurement.
* SW-7602 and SW-7603 must provide their own native parity evidence before
  the adapted consumer can run. The expected transfer interface is
  `glimmer-{adapter|draft}-<source>-<run>-<attempt>/receipt.json` from the
  manual real-weights workflow. The controller requires schema
  `glimmer-{adapter|draft}-receipt-v1`, matching `source_sha`, `run_id`,
  `run_attempt`, `backend`, `build`, `mode`, `adapter_digest`, `base_revision`,
  `base_config_sha256`, nullable `draft_revision`, actual `device` (`mlx-metal`
  or `candle-cuda`), and true `accepted`, `body_completed`, `target_parity`
  and `cache_isolation`. Adapter evidence additionally requires true
  `exact_base_reference` and `peft_parity`, plus `bf16_transfer` equal to
  `refused` or `qualified` with true `transfer_parity`. Draft evidence must
  prove `draft_parity` and `rollback`. These are required producer fields,
  not claims that such runs already exist.

## Running the dedicated proof

Use the immutable tag as the workflow ref. The exact tag's successful
`ci.yml` push supplies the run ID. For an RC use `proof_mode=candidate`
and the RC tag and run. Repeat with the promoted final tag and its own
passing push CI. The controller verifies the peeled RC and final revision.

```sh
for backend in mlx candle; do
  gh workflow run qwen4-runtime-consumer.yml --repo SceneWorks/inference \
    --ref "$TAG" -f family=glimmer -f runtime_tag="$TAG" \
    -f proof_mode=final -f bundle_run="$TAG_CI_RUN_ID" -f backend="$backend"
done
```

Each backend requires two qualified configurations without a drafter.
The first uses its native Q8 build without an adapter. The second uses
INT4 `w4a8-q4kv` with the shipped INT4 PEFT reference. Each process loads
through the ordinary text catalog, sends an image and a two-frame video,
checks a typed lookup call, appends the ordered ATEM messages and the fixed
tool result, then checks the answer. The accepted artifact records the
Cargo resolution, tag and bundle provenance, model files, actual adapter,
accelerator observation and both turns. The original Qwen route remains the
default. Only final-tag receipts count toward SW-7607.
