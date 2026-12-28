# Glimmer runtime release evidence

`glimmer-evidence.json` pins the frozen base and assistant manifests, the
shared `glimmer-supplemental-manifest.json` and the exact PEFT fixtures in the
tag. Native proofs and clean consumers use the same file sizes and digests
for the tokenizer, Apache-2.0 license, usage policy and other publisher files.
These entries identify bytes. **An empty qualifications array grants no
serving capability.** The pre-tag release gate and manual consumers both verify actual evidence.

## Preparing a release

For a local metadata check, run from the inference checkout with the managed
dev-host environment. Use fresh output directories. The command generates the
external manifests and checks Cargo metadata without dependencies. It does not
open a model, build a consumer, or grant a qualification.

This check needs a memory link on every committed row. While rows wait for their
memory captures, it fails with "missing qualification or unsupported capability".
Use the candidate check below during that time.

```sh
for backend in mlx candle; do
  python3.12 -I scripts/release/qwen4_runtime_consumer.py prepare \
    --family glimmer --backend "$backend" --preflight \
    --output "$TMPDIR/glimmer-consumer-$backend"
done
```

Add a row to `qualifications` only after successful dedicated native proofs.
The online gate requires 56 exact identities. Both backends need BF16, native
Q8 and all four INT4 modes. CUDA also needs both NVFP4 modes. Each of those
14 routes needs plain, adapted, draft and adapted-draft evidence. Reuse the
same native base proof across its four rows and the same measured pair for
modes loading the same exact weights. These are evidence identities, not
additional memory captures. The gate rejects unoffered backend and assistant
pairings. A refused BF16 transfer to a QAD tier still requires the exact
QAD adapter proof. Refusal cannot replace a mandatory serving row.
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
the observed commit to be an ancestor with unchanged runtime, workflow,
proof producer, fixture, guard and verification sources. A packed native link
also carries the original `request` object with both oracle coordinates and
the original resource policy. Keep that request byte-for-byte reproducible
as a JSON value.
Keep these artifacts available through release verification. Record the links
in the versioned companion before cutting the candidate.

* The BF16 case uses the exact model-inference-proofs selection. Packed
  builds require the native quantization receipt for that backend and mode.
  The gate authenticates the independent references and replays the original
  raw native artifact verifiers. Keep the producer artifacts and both sets
  of independent reference artifacts available for candidate and final checks.
* For `int4` with `w4a8-q4kv` or `w4a8-bf16kv` on CUDA and MLX, the native receipt alone is not
  complete. The [step check](../crates/llm/testdata/glimmer/quant_native.md#whole-model-limits-replaced-by-this-check)
  replaces its whole-model limits. Add one link per backend and mode to the top-level array
  `step_proofs`, beside `qualifications`. The link has the same fields as a packed native link.
  It names the artifact `glimmer-w4a8-components-<source>-<run>-<attempt>` on CUDA and
  `glimmer-mlx-w4a8-steps-<source>-<run>-<attempt>` on MLX,
  `receipt_sha256` is the digest of its `diagnostic.json`, and `request` is the
  exact step request. The gate requires the native proof's `source_sha`,
  `quant_reference` and `bf16_reference`, rebuilds the plan and replays the report.
  It also requires `layer_residency` and `offload_policy` of the native request to be
  `resident`, and every whole-model matrix of the two runs to have the same SHA-256
  digest. Run both on the same card model or the same kind of Mac. The CUDA receipts do not
  record that model. On MLX the proof in `older_mac_proofs` needs its own link, with the
  policy `glimmer-w4a8-steps-mlx-applegpu_g16s-v2`. An MLX step receipt lists the v1 misses
  of its rows, and the gate requires the same list in the proof beside it.
  The same link also completes the `draft` proof of that mode without an adapter: that
  proof needs the same source, references and resident placement, and target matrices
  with the same digests.
  The same rules apply to `int4` with `w4a16-q4kv` or `w4a16-bf16kv` on MLX, with the policy
  `glimmer-w4a16-steps-mlx-v1`, and `glimmer-w4a16-steps-mlx-applegpu_g16s-v1` for the proof in
  `older_mac_proofs`. Its [step check](../crates/llm/testdata/glimmer/quant_native.md#mlx-w4a16-step-check-on-identical-inputs)
  has its own projection bound. The artifact has the same name as for W4A8, because the same controller writes it.
  W4A16 on CUDA, and W4A16 with an adapter on either backend, take no step receipt. They keep their
  whole-model limits, except `w4a16-q4kv` with an adapter on CUDA, which the LoRA layer check below decides.
  A missing, refused, repeated or foreign step receipt fails the gate. The array is
  not inside `proofs` because the runtime admission refuses unknown links there.
  The runtime does not read `step_proofs`. Only this gate enforces it. Omit the array
  when no such row is present.
  The step check is loose at long contexts, so these modes also need an accepted run of the
  FP64 attention test of their backend from the same source:
  `glimmer_attention_keeps_fp32_sums_on_cuda` on CUDA and `glimmer_attention_kernels` on MLX. Add one link per backend and source to the top-level array `attention_proofs`,
  with the common link fields and `"backend": "candle-cuda"` or `"mlx"`. One run serves all step-checked
  modes and the drafting proofs, and on MLX the kernels of older Macs too. The gate
  replays the published receipt for that exact test. A missing or refused run, or one of
  another source or test, fails the gate. The runtime does not read `attention_proofs`.
  The request for `glimmer_attention_kernels` in `model-inference-proofs.yml` must set
  `"runner":"nax-cv-validation"`. Without it the job goes to a GitHub-hosted Mac, which has too
  little memory: the job stops at the memory check before the test runs. The CUDA request takes
  no `runner`. Each LoRA layer check below, the one for NVFP4 included, needs this run from its own source too.
* For CUDA `nvfp4` with `mixed-bf16kv` and an adapter, with or without a drafter, the adapter receipt alone
  is not complete. It says `"accepted": false` and names the
  [layer check](../crates/llm/testdata/glimmer/nvfp4_lora_layers_v1.md#1-what-it-replaces-and-disclosure)
  that decides instead of its whole-model limits. Add one link to the top-level array
  `layer_proofs`, with the same fields as a packed native link. It names the
  `glimmer-nvfp4-lora-native-<source>-<run>-<attempt>` artifact, and `request` is its exact request.
  One link serves the row without a drafter and the row with one. With a drafter, the run must also name the v3 `draft` limits
  ([section B](../crates/llm/testdata/glimmer/lora_q8_draft_rules_v1.md#b-lora-with-drafting-where-the-adapter-has-no-valid-v3-limits)).
  The gate requires the adapter proof's `source_sha`, a resident adapter run, and an accepted layer
  check of the same base and adapter. It replays the check from its published report. The logits of
  all seven cases must have the same SHA-256 digest in both runs, so run both on the same card model.
  The runtime does not read this array. Omit it when no such row is present.
* Four builds with an adapter, each with and without a drafter, need the
  [LoRA layer check](../crates/llm/testdata/glimmer/lora_layers_v1.md) in the same way: BF16 on CUDA, BF16 on MLX, `w4a16-q4kv` on CUDA and
  `w4a8-q4kv` on MLX. Their adapter and combined receipts say `"accepted": false` and
  `"requires": "glimmer-lora-layers-v1"`, and list every miss of the older whole-model limits. Add one link
  per backend and build to `layer_proofs`. It names the `glimmer-lora-layers-<source>-<run>-<attempt>` artifact of the
  ordinary adapter workflow, `receipt_sha256` is the digest of its `diagnostic.json`, and `request` is its exact
  request. One accepted check serves the adapter row and the combined row, and both links of the combined row.
  The gate requires the same source, mode, adapter and reference runs, and equal digests of the logits of all
  seven cases. With a drafter, the run must also name the v3 `draft` limits, and on MLX `w4a8-q4kv` only those. The other
  three builds also need their v3 `adapter` limits. An adapter proof that kept the old limits of these builds does not count.
* For `mlx_q8` with an adapter, the receipt must contain the exact `q8_drift_limit` of
  [section A](../crates/llm/testdata/glimmer/lora_q8_draft_rules_v1.md#a-q8-drift-with-lora-on-mlx). No other row may contain that field.
* Each MLX build and mode needs a second generation proof, because M1 to M4 run the same app
  without MLX's accelerator kernels. Add its link to the top-level array `older_mac_proofs`,
  with the fields of the native link. The gate requires the same `source_sha`, references and
  limits, and replays it like the native proof. A packed request names the older Mac in its
  policy, `glimmer-quant-native-mlx-nax-applegpu_g16s-q8-resident-v1` or
  `-packed-resident-v1`. A BF16 request adds `"metal_architecture": "applegpu_g16s"` and
  `"configuration": "resident_decoder"`. These runs use an M5 that takes the kernels of an
  M4 Max. They did not run on an older Mac. The receipts say so, and neither kind passes as
  the other. The Q8 build needs one more with its adapter alone, because adapted prefills take
  LoRA products that no generation proof runs. Its policy is
  `glimmer-adapter-native-mlx-nax-applegpu_g16s-q8-resident-v1` and its link adds
  `"proof": "adapter"`. BF16 and INT4 with an adapter have only the kernel checks with the
  kernels of older Macs, not a whole-model proof. The runtime does not read `older_mac_proofs`.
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
  `refused` on QAD or `qualified` with true `transfer_parity`. Draft evidence must
  prove `draft_parity` and `rollback`. When the run exercises both components,
  both proof links may identify the same artifact from either producer. Each
  replay must verify both sets of results against the same adapter digest and
  draft revision. A standalone run requires its own producer schema.
  The native controllers must expose
  `scripts.ci.glimmer_{adapter,draft}_native.fetch_verified_receipt(coordinate, out)`.
  Each verifier authenticates the exact manual run and artifact, replays its
  raw members and reference comparisons, writes `out/receipt.json`, and returns
  that verified receipt as a dictionary. The gate rejects missing verifiers.

## Checking candidate rows before adding them to the runtime

After the dedicated native proofs succeed, the coordinator copies
`release/glimmer-evidence.json` to a task-owned path outside the checkout.
Set `CANDIDATE_EVIDENCE` to that file. Edit only `qualifications`,
`older_mac_proofs`, for the W4A8 modes, and on MLX the W4A16 modes, `step_proofs` and `attention_proofs`, and for LoRA on CUDA
`mixed-bf16kv` and on the four builds of the LoRA layer check `layer_proofs` and `attention_proofs` in the copy.
Keep the source checkout clean and supply an Actions read token in `GH_TOKEN`.

```sh
python3.12 -I scripts/release/glimmer_qualification.py \
  --expected-sha "$(git rev-parse HEAD)" --candidate-evidence "$CANDIDATE_EVIDENCE"
```

The candidate check replays every proposed row against the committed inventory
and the exact proof sources. Each row needs native evidence and all active
adapter and draft links. A candidate may omit memory until the terminal captures.
If supplied, the memory link must pass both anchor checks. An empty list fails.
The coordinator checks `verified_rows`, copies the verified bytes to
`release/glimmer-evidence.json` and confirms the file matches `candidate_sha256`
before committing. Repeat the check after any edit. The embedded runtime uses
the committed data locally. The release gate still requires all 56 combinations
and their memory evidence.

## Checking the exact source before tagging

Use a clean full checkout and an Actions read token in `GH_TOKEN`. The
standalone gate reads proof artifacts and performs no inference.

```sh
python3.12 -I scripts/release/glimmer_qualification.py --expected-sha "$(git rev-parse HEAD)"
```

For Glimmer delivery, add `--glimmer` to both the normal `cut_release.py
--release` and `cut_release.py --promote` commands. This runs the same gate
before building and tagging. Promotion must run from the exact RC revision.
An empty, incomplete or unverifiable companion fails both commands. Other
release families retain their existing path.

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
accelerator observation and both turns. Each receipt includes the provider's
sealed base, mode, projection census, settled cache budget and both measured
decode paths, including prefix hits and any fallback reasons. The original Qwen route remains the
default. Only final-tag receipts count toward SW-7607.
