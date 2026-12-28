# Dedicated native Glimmer DFlash2 and PEFT qualification (SW-7643)

The two registered manual profiles `glimmer-draft-native` and
`glimmer-adapter-native` use the same strict `glimmer_qualification_request`
carrier. Select the profile explicitly in the `real-weights` workflow. A proof
uses one native backend, one exact target build and physical execution mode, one
resident/staged configuration and one independently sealed combination. Normal
CI checks inputs, routing and metadata and compiles the ignored native test
bodies. It never runs these learned bodies.

The request contains exactly these fields:

```json
{
  "selection": "glimmer-draft-native",
  "source_sha": "<exact inference commit>",
  "backend": "mlx",
  "policy": "glimmer-draft-native-mlx-nax-v1",
  "build": "bf16",
  "mode": "native-bf16kv",
  "layer_residency": "resident",
  "offload_policy": "resident",
  "download_missing": true,
  "bf16_reference": {"source_sha":"<source>","run_id":1,"run_attempt":1,"artifact_id":2,"artifact_sha256":"<SHA-256>"},
  "base_reference": {"source_sha":"<source>","run_id":1,"run_attempt":1,"artifact_id":2,"artifact_sha256":"<SHA-256>"},
  "draft_tier": "bf16",
  "draft_reference": {"source_sha":"<source>","run_id":3,"run_attempt":1,"artifact_id":4,"artifact_sha256":"<SHA-256>"},
  "adapter_origin": null,
  "adapter_digest": null,
  "adapter_reference": null,
  "adapted_bf16_reference": null
}
```

Replace every coordinate with an actual successful independently authenticated
reference artifact. The BF16 target uses the same exact `bf16_reference` and
`base_reference`. Packed and Q8 targets use their exact build/mode quantized
`base_reference`; Q8 must have passed independent base fidelity. The draft uses
its original matched BF16, INT4 or NVFP4 publisher assistant (`bf16` for native
Q8 target builds). The adapter uses the exact same-origin frozen PEFT fixture.
A QAD source requires its own origin; actual BF16-origin transfer refusal is
recorded. When Q8 carries a BF16-origin adapter, name the independently adapted
BF16 reference. Its same-origin adapted fidelity must pass as well. No implicit
precision, alternate source, fallback model or historical checkpoint selection
is admitted. Both profiles admit the actual combined draft+adapter path when
all the exact component coordinates are supplied. Otherwise the counterpart
fields must explicitly be `null`.

Use the selected profile's name as the prefix of the resource policy. CUDA
`-gpu0-v1` and `-gpu1-v1` pin the actual registered physical card by UUID. MLX
`-mlx-nax-v1`, `-mlx-nax-cv-validation-v1`, and their `-staged-v1` variants have
the existing native guard caps and registered host routes. A staged policy
requires sequential layers and vision; Candle sequential layers likewise
require sequential vision. Native validation has a 360-minute workflow limit
and the selected guard's exact child/admission deadline. Actual host/device
samples, isolated checkout and dev-host Cargo slot are verified. Resource caps
are guard policy, not learned memory fit measurements.

Dispatch using the final reviewed source and the exact JSON request:

```sh
gh workflow run real-weights.yml --ref feature/sw-f411-glimmer-1-5 \
  -f profile=glimmer-draft-native \
  -f glimmer_qualification_request="$(cat reviewed-request.json)"
```

The compiler discovery phase runs the exact selected ignored backend FQN from
its dedicated data registry and checks the executable/feature set. The guarded
native binary emits actual in-scope device, body and successful reader receipts;
the controller checks the exact target tokenizer/config and all loaded target,
draft and adapter weight files. Independent reference coordinates and snapshot
bytes are validated before execution and again at completion. `glimmer_native.rs`
is the proof-only sidecar input/writer seam. The resulting native child emits
`rows/native.json`, binding exact source, proof, plan, reference receipts,
actually observed target inputs, matrix shapes, matrix SHA-256 and native runtime
and generation observations.

## Raw outputs and numerical acceptance

- `target.CASE.KEY.native.f32le` contains the real native target logits and
  media projections for each of the seven independently frozen cases. Packed
  and adapted paths also emit the selected post-layer taps 1, 13, 25, 37 and 49.
  Compare each raw row with the independently produced exact source reference
  under its frozen numerical gates. BF16 unadapted target taps are used by the
  real DFlash path; the original standalone BF16 oracle has only logits and
  media projection matrices.
- The draft body emits the exact three-case matrix and candidate-ID inventory
  in `draft/reference.md`, including canonical candidate scores and the actual
  selected candidate scores and axes. Recompute actual FP32 score cells using
  selected original BF16 codebook entries. The real producer hashes the complete
  original draft file before and after reading the small set of used rows,
  recording those finite BF16 rows and exact source/reference seals into the
  bounded `selector-codebooks.json`. Later release replay uses these authenticated
  raw rows and checks the exact used row inventory and every actual table cell.
- For PEFT emit `witness.TARGET.PLANE.f32le` for all eight logical projections
  and all four planes (original input, base, residual, adapted). Independently
  recompute the residual with the immutable factors and verify single BF16
  rounding. Also compare every actual plane with the independent short-case
  witness under the precommitted row bounds in `draft/reference.md`. The entire
  native adapted target case matrix set is checked against the oracle and its
  Q8 adapted-BF16 fidelity where applicable.
- Ordinary requests must execute actual plain and selected greedy text, image,
  video, tool, constrained schema and long-context cases with identical ordered
  rendered input IDs, committed tokens, parsed tool calls and finish. Every
  mandatory active-draft request records actual positive draft forwards and
  verify proposals, exact requested/effective depth (1 on packed MLX, 3 on BF16
  MLX and Candle), linear verifier, no demotion and exact original proposal
  format/precision. The separate intentional unsupported-route control records
  its actual refusal or fallback; mandatory cases cannot silently fall back. For actual sampled DFlash, raw
  `sampled.baseline.f32le` and `sampled.selected.f32le` carry target decision
  logits on the same committed sampled prefix; the selected rows must originate
  from actual verifier decisions. The controller recomputes top-k 64, top-p .95
  and temperature 1 processed distributions with neutral repetition/presence
  penalties, requires actual committed IDs in their support and checks JS <= .005,
  total variation <= .05 and sampled logprob difference <= .15. Each actual
  selected decision row and same-history ordinary replay row declares its
  absolute predictive position, exact previously committed IDs, selected ID,
  actual processed logprob and actual source. The controller independently
  derives the order and checks observed logprobs within 1e-3 of the processed
  raw score, using the same f32 top-p threshold. Only the initial actual target
  draw and a final remaining-budget direct draw at the full 64-token cap may be
  non-verifier rows in a draft sampled run; at least one actual verifier decision
  is required. Adapter-only can use explicitly labelled actual ordinary decisions
  or same-history target replay. All raw sampled tokens and path counts are recorded.
- Real prefix observations identify cold, warm, fresh and changed source,
  adapter or media identity. Warm output must equal fresh, with positive warm
  reuse. The raw normal keys must match the independently frozen image/video
  request. MLX reconstructs both media keys from the independent source RGB seeds,
  frame geometry, timestamps and exact first-frame XOR-one mutation, with no
  learned preprocessing. Candle reconstructs both pre-vision lookup keys from
  actual ordered rendered IDs through the first visual delimiter. The verifier
  computes their common prefix and foreign key hash itself, requires the reported
  boundary to equal that result, and compares changed-request output to the same
  request freshly generated. The opposite adapter namespace must produce an
  actual miss. A draft run binds one real rejected mandatory case to its exact
  reported aggregate counts, prior and post-rejection target/draft positions,
  committed anchor and accepted proposal IDs, actual final cached generated
  history prefix, bounded 2,047-row context and restored prefix position/rows.
  Cancellation must be typed and followed by recovered generation exactly equal
  to a fresh same-input run. Fallback/refusal has actual requested/effective route
  and reason. Synchronized same-request plain and selected runs supply real
  generated-token rates and a measured ratio; only an observed ratio > 1 is
  reported as improved.

The accepted artifact is `glimmer-{draft|adapter}-SOURCE-RUN-ATTEMPT` with exact
native plan, raw matrices, logs, guard and reader receipts, and `receipt.json`.
`fetch_verified_receipt(coordinate, out)` on the relevant dedicated controller
authenticates the completed manual Actions run and archive, verifies unchanged
full shared release source closure (root Cargo patches, vendor, all linked crates,
workflow/toolchain, supervisors and proof scripts) and independent-reference closure, separately authenticates paired references,
replays the raw native evidence and derives the exact accepted receipt fields.
The original receipt bytes in `out/receipt.json` remain immutable. A composed
proof may qualify both kinds only when every raw and runtime proof for both
components actually passed. There is no source-only or summary-only acceptance.
The controller accepts a bounded native artifact (384 MiB), never embeds full
checkpoint weights, and publishes separate unaccepted diagnostics on failure.

## LoRA layer check

For LoRA on BF16 (both backends), on CUDA `w4a16-q4kv` and on MLX `w4a8-q4kv`, with and without drafting, the
older whole-model limits still list every miss but no longer refuse. The receipt is not accepted alone. It
names `glimmer-lora-layers-v1`, which checks every decoder layer with the adapter: [lora_layers_v1.md](lora_layers_v1.md).

This check, and the one for LoRA on CUDA NVFP4 with BF16 K/V ([nvfp4_lora_layers_v1.md](nvfp4_lora_layers_v1.md)), also need an accepted FP64 attention run of
the same backend, from any source, in the release evidence: `glimmer_attention_keeps_fp32_sums_on_cuda` or `glimmer_attention_kernels`. Section 8 of `lora_layers_v1.md` says what it covers.

## The v3 pass rules

[pass_rules_v3.md](pass_rules_v3.md) defines new limits for the draft matrices and the
adapter witnesses. The limits above stay in force until a request names sealed, valid v3 limits
in the optional `pass_rules` field:

```json
"pass_rules": {"input": "first", "limits": {"draft": {"source_sha": "<commit>", "run_id": 1, "run_attempt": 1,
               "artifact_id": 1, "artifact_sha256": "<64 lowercase hex digits>"}}}
```

- Name the limits of `draft`, `adapter` or both, exactly as the request uses them.
- Exception: with an adapter and a draft model, `w4a8-q4kv` on either backend and `mixed-bf16kv` on CUDA name only `draft`.
  The adapter keeps the rules it has without drafting. See [lora_q8_draft_rules_v1.md](lora_q8_draft_rules_v1.md), section B.
- With `"limits": null` the job only records its rows and ends red without a verdict. Add the run to a committed
  list `docs/evidence/glimmer/pass_rules_native_runs.json` with `scripts/ci/glimmer_pass_rules_grade.py describe`,
  commit the list, run `grade`, and commit its `outcomes.json` beside the list as `pass_rules_native_outcomes.json`.
- With `"input": "second"` the proof runs the confirmation input of section 10.2. Its limits must already be
  sealed, and the run is always graded from the list.
- A refusal stands for every later run of the same build. A proof job publishes it as the artifact
  `glimmer-pass-rules-refusal`. To close it, add a `fixed` entry with the repairing commit to the outcomes file, or
  confirm it on the second input.
- When the campaign of one component failed its validation, the job reports the other component and the old verdict
  of this one. It never accepts the run.

The whole-model rows and the generation checks keep their own limits.

## Q8 with an adapter on MLX

For the logits and taps, the relative RMSE limit of 0.1 and the cosine distance limit of 0.005 against adapted BF16 apply to the FP32 output of the
sealed adapted Q8 reference, and the native drift is recorded and printed. For the image and video projections they apply to the native output, and the FP32 drift is recorded and printed.
All other checks of the native output stay, above all those against its Q8 reference. The receipt names the limited outputs in `q8_drift_limit`. See [lora_q8_draft_rules_v1.md](lora_q8_draft_rules_v1.md), section A.
