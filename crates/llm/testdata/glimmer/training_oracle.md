# Glimmer BF16 training reference v1

This manual proof permits local numerical training on the exact synthetic
arithmetic inputs and the independently generated PEFT 0.22 fixture in
`glimmer_training_contract.GRANT`. The grant covers their derived numerical
rows and disposable updates. It grants no use of real data, DevWorks captures
or external training. Neither probe counts as a fresh rollout or promotion.

Dispatch the registered `real-weights.yml` profile `glimmer-training-reference`
with `glimmer_training_reference_request` set to the following JSON, substituting
the exact inference commit and selecting physical card 0 or 1.

```json
{"selection":"glimmer-training-reference","source_sha":"<40 lowercase hex>","policy":"glimmer-training-v1","gpu":1,"download_missing":true}
```

The hosted planner and Windows runner independently seal the checkout, selected
caller mapping, BF16 snapshot, inherited [publisher equations](reference.md),
fixture files, numerical protocol, tools and reusable workflow. The selected
GPU UUID is exclusive for the supervised child. The existing watchdog charges
80 GiB device and 96 GiB host with 6 GiB and 8 GiB reserves respectively.
These caps are guards. Actual peak, admission, release and completion evidence
live in the receipt. No local or ordinary CI path evaluates learned weights.

## Numerical probes

Start each probe independently with zero moments and the same 16 nonzero
FP32 factors, including both gates, rank overrides and RS-LoRA scales.
Use all 52 layers of the pinned BF16 decoder. Keep the FP32 residual until
adding to each rounded output, then narrow once. PyTorch recomputes one
block during reverse traversal. The FP32 shadow promotes one layer at a time.
Each objective exercises an independent first AdamW update. To exercise
clipping, the disposable probes set the global norm limit to 0.0001.

* Supervised training uses all 169 causal input positions and the exact 15
  next-token labels with active loss weights. Report those 15 logit rows in
  order, ending at the prediction of EOT. Loss is mean cross-entropy.
* GRPO uses four synthetic one-action turns from the first 159 input IDs.
  The same prefix permits one shared logit row. Evaluate the current adapter
  and the frozen base separately at temperature 4, top-k 64 and top-p 0.95.
  The elevated temperature avoids a degenerate one-token support. Each
  distribution independently applies f64 weights and f32 top-p, with ties
  resolved by token ID. The deterministic seed orders the sixteen highest
  minimum-probability common candidates below 1/8, or all such candidates
  if fewer. Require four distinct actions. This teacher-forced arithmetic
  probe sets synthetic behavior probabilities to the BF16 probabilities
  divided by 1.5, 0.5, 1 and 1 respectively. This leaves positive mass for
  the remaining support. It exercises both clip directions and unclipped
  gradients. Use population-normalized rewards 1, 0, 1, 0, asymmetric clip
  limits 0.2 and 0.15 and k3 KL with beta 0.1. Every action carries weight
  one, with zero weight on the prompt. The manifest binds the IDs and
  behavior log probabilities for identical native replay.

## Native consumers

Use `scripts.ci.glimmer_training_artifact.fetch(ref, root, native_sha)`
with the exact `source_sha`, `run_id`, `run_attempt`, `artifact_id`,
`artifact_sha256` and `gpu`. It accepts only an ancestral successful run
with unchanged producer closure. Keep its returned receipt hash for the
final comparison. The artifact contains exactly `receipt.json`, `device.json`,
`manifest.json`, `bf16.f32le` and `fp32.f32le`.

Native proof bodies must attest their own device and input reads. Emit a
single little-endian f32 buffer using the manifest's keyed `layout`.
Absolute offsets count elements. Shapes are row-major with no padding.
The 143 extents occupy 18,113,912 bytes. Factor names use the canonical PEFT
keys. Report raw gradients before clipping, first and second moments after
clipping, and the updated FP32 masters. Supply each case's mean loss,
unclipped norm and clip scale. GRPO also reports current and frozen processed
log probabilities, importance ratios, clamped ratios, signed surrogate
before negation, and k3 KL terms. Call
`checked_result(root, source_sha, run_id, run_attempt, gpu, native=bytes)`
and require the same receipt hash. Preserve its per-field results and
native output hash with the native device and training witnesses.

## Criteria frozen before device execution

For each logit row and each factor independently, follow the existing BF16
forward reference calibration. Bound maximum absolute error and RMSE by
twice the BF16 versus FP32 shadow difference and cosine distance by four
times that difference. The two linear factors allow each independent path
one shadow deviation. Angular distance is quadratic. Require positive
alignment and compare updated **deltas** so initial values cannot hide
missing updates. Compare scalars individually with twice the shadow
difference. The floor for FP32 reduction and pointwise noise is 32 FP32
epsilons at the row peak or unit-scaled scalar magnitude, squared for
cosine distance. This covers a binary reduction of 202,048 terms plus the
pointwise operations. It is an acceptance criterion, not a guarantee that
each backend meets it. Independently recompute masked CE, positive filtered
support, sampled probabilities, ratios, clipping, KL, global gradient norm
and each AdamW equation from each path's own outputs using that FP32 floor.
Require nonzero gradients, nonzero moments and changed factors throughout.
No native measurement adjusts these rules.
