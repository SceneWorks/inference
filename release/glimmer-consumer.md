# Glimmer runtime release evidence

`glimmer-evidence.json` pins the frozen base and assistant manifests, the
shared `glimmer-supplemental-manifest.json` and the exact PEFT fixtures in the
tag. Native proofs and clean consumers use the same file sizes and digests
for the tokenizer, Apache-2.0 license, usage policy and other publisher files.
These entries identify bytes. **An empty qualifications array grants no
serving capability.**

**A result is checked once, when it is recorded, and stays valid afterwards.** The workflow run of a proof
graded it. The candidate check below confirms that run and its bytes on GitHub before the link is committed.
Later code changes and expired GitHub artifacts do not void a recorded result, and results may come from
different commits, trial branches included. A release reads only this file. The owner decided this on
2026-12-28: see [the note](../docs/evidence/glimmer/release_check_2026-12-28.md).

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

Add a row to `qualifications` after its proof runs succeeded. 56 combinations exist. Both backends have BF16,
native Q8 and four INT4 modes, and CUDA also has two NVFP4 modes. Each of these 14 can run plain, with an
adapter, with a draft model, or with both. A release needs only the four that its consumer proof loads, listed
below. The checks print every combination without a row, and the runtime refuses it. The one exception is plain
BF16, which the runtime always serves. The four rows of one mode share its generation proof. Modes that load the
same weights share a memory capture. Other combinations of build, draft model and adapter are refused.

**On MLX, INT4 `w4a8-q4kv` with an adapter is not recorded, with or without a draft model.** This is the default
INT4 mode, and the text catalog always loads the default. So on a Mac the runtime refuses INT4 with a LoRA
adapter, unless the caller selects another INT4 mode with `LlamaProvider::load_glimmer`.

Use exactly these fields, enforced by `scripts/release/glimmer_qualification.py`.

| Field | Meaning |
|---|---|
| `backend` | `mlx` or `candle-cuda` |
| `build` | `bf16`, native `mlx_q8` or `candle_q8`, `int4`, or CUDA `nvfp4` |
| `mode` | `native-bf16kv` for BF16 and Q8, otherwise one explicit mode from `glimmer_quant_reference_formats.MODES` |
| `draft` | Null or the assistant tier. BF16 and both Q8 variants pair with `bf16`. QAD pairs with its exact tier. |
| `adapter_digest` | Null or the exact canonical reference digest of the origin tier. No transfer to a QAD base follows from BF16 acceptance. |
| `capabilities` | Ordered array of `image`, `video`, `atem`, `continuation`, `always_on_reasoning`, then `adapter` and/or `draft` when active |
| `proofs` | A `native` link, an `adapter` and/or `draft` link for each active option, and optionally a `memory` link |

Each link has positive integer `run_id`, `run_attempt`, `artifact_id`, full `source_sha` and bare lowercase
`artifact_sha256` and `receipt_sha256` of the Actions ZIP and the exact receipt bytes. A packed native link also
carries the original `request` object of its run. One artifact can prove only one thing, except that one run
with an adapter and a draft model can fill both links of its own row.

| Link | Artifact name before `-<source>-<run>-<attempt>` | Receipt |
|---|---|---|
| `native`, BF16 | `glimmer-bf16-native`, or `model-proof-<source>-<backend>-<run>-<attempt>` | `receipt.json` |
| `native`, other builds | `glimmer-quant-native` | `receipt.json` |
| `adapter`, `draft` | `glimmer-adapter` or `glimmer-draft` | `receipt.json` |
| `memory` | `glimmer-memory-<backend>-<build>` | `glimmer-memory-receipt.json` |
| `step_proofs` | `glimmer-w4a8-components` on CUDA, `glimmer-mlx-w4a8-steps` on MLX | `diagnostic.json` |
| `layer_proofs` | `glimmer-lora-layers`, or `glimmer-nvfp4-lora-native` for NVFP4 | `diagnostic.json`, or `receipt.json` for NVFP4 |
| `attention_proofs` | `model-proof-<source>-<backend>-<run>-<attempt>` | `receipt.json` |
| training | `glimmer-native-training` | `receipt.json` |

Some receipts say `"accepted": false` by design, because another check decides instead of their whole-model
limits. Such a row also needs the record of that check in a top-level array beside `qualifications`. The runtime
does not read these arrays. Only the release scripts do. Omit an array that no row needs.

* `step_proofs`: `int4` with `w4a8-q4kv` or `w4a8-bf16kv` on both backends, and with `w4a16-q4kv` or
  `w4a16-bf16kv` on MLX, need one accepted
  [step check](../crates/llm/testdata/glimmer/quant_native.md#whole-model-limits-replaced-by-this-check) per
  backend and mode. The link has the fields of a packed native link, and `request` is the step request. It
  must use the same `quant_reference` and `bf16_reference` as the native proof, whose decoder and vision tower
  must be `resident`. The same record serves the draft proof of that mode without an adapter.
* `layer_proofs`: an adapter, with or without a draft model, needs one accepted layer check per backend and mode
  for BF16 on both backends, `w4a16-q4kv` on CUDA and `w4a8-q4kv` on MLX
  ([LoRA layer check](../crates/llm/testdata/glimmer/lora_layers_v1.md)), and `mixed-bf16kv` on CUDA
  ([NVFP4 layer check](../crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.md)). `request` is its exact request.
* `attention_proofs`: a backend with any step or layer record needs one accepted run of its FP64 attention
  test, `glimmer_attention_keeps_fp32_sums_on_cuda` or `glimmer_attention_kernels`. One run per backend is
  enough. The link has the common fields and `"backend"`. On MLX the request in `model-inference-proofs.yml`
  must set `"runner":"nax-cv-validation"`, because a GitHub-hosted Mac has too little memory for the test.
* `older_mac_proofs` is optional. It holds a second generation proof of an MLX build and mode, with the kernels
  that M1 to M4 use. These runs use an M5 that takes the kernels of an M4 Max. They did not run on an older Mac,
  their requests say so, and neither kind passes as the other. A packed request names the older Mac in its
  policy. A BF16 request adds `"metal_architecture": "applegpu_g16s"` and `"configuration": "resident_decoder"`.
  The link of the Q8 build with its adapter alone adds `"proof": "adapter"`. A step-checked mode recorded here
  also needs a step record with the older kernels.

`training_qualifications` holds at most one row per backend. It needs all three proofs, `numerical`,
`supervised` and `grpo`, which may come from different commits, and the BF16 rows with and without the adapter.

**A release needs the rows that the consumer proof of the tag loads**, on both backends: the training row, native
Q8 alone, and INT4 with its adapter, in `w4a8-bf16kv` on MLX and `w4a8-q4kv` on CUDA. `CONSUMERS` in
`scripts/release/glimmer_release.py` lists them. The candidate check only reports a missing one.

## Checking new links before committing them

Copy `release/glimmer-evidence.json` to a path outside the checkout and set `CANDIDATE_EVIDENCE` to it. Add the
new rows and links to the copy. Keep the checkout clean and supply an Actions read token in `GH_TOKEN`. Do this
before GitHub deletes the artifacts, which it does after 90 days at most.

```sh
python3.12 -I scripts/release/glimmer_qualification.py \
  --expected-sha "$(git rev-parse HEAD)" --candidate-evidence "$CANDIDATE_EVIDENCE"
```

For each link that is not already committed, the check requires:

* a successful manual run of the right workflow in SceneWorks/inference at the link's `source_sha`,
* the right artifact name and ID, not expired, with the recorded ZIP and receipt digests,
* a receipt that names the same source, run, build, mode, adapter and draft model as far as it states them,
* a receipt that says accepted, or that names the step or layer check that decides instead, and
* on MLX, the app's own build (optimized, for macOS 26.2) in every receipt that records its build. Memory and
  training receipts do not record it.

It does not repeat the grading, and it does not compare the receipts of two runs with each other. Everything
outside the arrays above must stay unchanged. The check prints `verified_artifacts` (the IDs it checked now),
`already_recorded_artifacts`, `recorded`, `not_recorded`, `training_recorded` and `training_not_recorded`. Copy
the file to `release/glimmer-evidence.json`, confirm that it matches `candidate_sha256`, and commit it.

## Checking the exact source before tagging

Use a clean checkout. This check reads only the committed record. It needs no token or network and runs no model.

```sh
python3.12 -I scripts/release/glimmer_qualification.py --expected-sha "$(git rev-parse HEAD)"
```

For Glimmer delivery, add `--glimmer` to both the normal `cut_release.py
--release` and `cut_release.py --promote` commands. This runs the same gate
before building and tagging. Promotion must run from the exact RC revision.
A malformed record, or one without a row that the consumer proof loads, fails both commands. Other missing
combinations are printed and do not. Other release families retain their
existing path.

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

Each backend requires its training row and two qualified configurations without a drafter.
The first uses its native Q8 build without an adapter. The second uses
INT4 with the shipped INT4 PEFT reference, in `w4a8-q4kv` on CUDA and
`w4a8-bf16kv` on MLX. Each process loads through the ordinary text catalog,
except that MLX INT4 selects its mode with `LlamaProvider::load_glimmer`.
It sends an image and a two-frame video,
checks a typed lookup call, appends the ordered ATEM messages and the fixed
tool result, then checks the answer. The accepted artifact records the
Cargo resolution, tag and bundle provenance, model files, actual adapter,
accelerator observation and both turns. Each receipt includes the provider's
sealed base, mode, projection census, settled cache budget and both measured
decode paths, including prefix hits and any fallback reasons. The original Qwen route remains the
default. Only final-tag receipts count toward SW-7607.
