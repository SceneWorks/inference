# Native Glimmer packed reference proof

Dispatch `real-weights.yml` with `profile=glimmer-quant-native` and the exact
`glimmer_quant_native_request` JSON. This route calls the separately registered
native proof for one target, numerical mode, residency composition and device
policy. It is excluded from generic proof selection and ordinary CI.

```json
{"selection":"glimmer-quant-native","source_sha":"<full git SHA>","backend":"mlx","policy":"glimmer-quant-native-mlx-nax-q8-staged-v3","build":"mlx_q8","mode":"native-bf16kv","layer_residency":"sequential","offload_policy":"sequential","download_missing":true,"quant_reference":{"source_sha":"<quant reference SHA>","run_id":123,"run_attempt":1,"artifact_id":456,"artifact_sha256":"<bare SHA-256>"},"bf16_reference":{"source_sha":"<BF16 reference SHA>","run_id":321,"run_attempt":1,"artifact_id":654,"artifact_sha256":"<bare SHA-256>"}}
```

Select `mlx_q8` on MLX with `native-bf16kv` or `candle_q8` on Candle CUDA
with `w8a16-bf16kv`. Candle v4 retains the original BF16 input to each
Q8_0 gate and up projection, multiplies in FP32 and rounds the output to BF16.
Earlier Candle Q8_1 activation receipts do not qualify this mode.
Both providers accept the exact official `int4` package with `w4a8-q4kv`,
`w4a8-bf16kv`, `w4a16-q4kv` or `w4a16-bf16kv`. Candle CUDA alone accepts
`nvfp4` with `mixed-bf16kv` or `mixed-nvfp4kv`. Each run selects exactly one
mode. Candle sequential decoder residency stages vision, so its request must
also select sequential component offload when decoder residency is sequential.

For an official INT4 model with both placements set to `resident`, the
`glimmer-quant-native-mlx-nax-packed-resident-v1` policy and the diagnostic
`glimmer-w4a8-rope-mlx-v1` policy also accept
`"materialization":"verified-local-int4-v1"`. Omit this field to keep using
the shared snapshot. The explicit option requires a complete, warm Hub cache.
The runner hashes the pinned source, copies each file to private internal APFS
storage under dev-host, and checks the hashes, file identities and actual reader
paths. It reserves the full copy, 20 GiB for the build and 384 MiB for evidence.
It rechecks both snapshots after execution and removes only this run's copy
after uploading evidence. This option changes neither the memory guard nor
the diagnostic's exclusion from qualification.

| Policy | Runner selection | Guard |
| --- | --- | --- |
| `glimmer-quant-native-gpu0-v1` | Registered CUDA physical GPU0 | 80 GiB GPU cap, 6 GiB GPU reserve, 96 GiB host cap, 8 GiB host reserve, 7,200 s |
| `glimmer-quant-native-gpu1-v1` | Registered CUDA physical GPU1 | Same fixed guard on GPU1 |
| `glimmer-quant-native-mlx-nax-v1` | Existing NAX real-weight MLX route | 96 GiB host cap, 8 GiB reserve, 7,200 s |
| `glimmer-quant-native-mlx-nax-cv-validation-v1` | Existing NAX CV-validation real-weight MLX route | Same fixed MLX guard |
| `glimmer-quant-native-mlx-nax-staged-v1` | Existing NAX real-weight MLX route | 32 GiB host cap, 8 GiB reserve, 18,000 s |
| `glimmer-quant-native-mlx-nax-cv-validation-staged-v1` | Existing NAX CV-validation real-weight MLX route | Same fixed staged MLX guard |

The staged policies require sequential decoder and vision residency. The 32 GiB
route excludes MLX Q8. For Q8 v3, both NAX routes support the explicit
`-q8-staged-v3` suffix (34 GiB, 18,000 s) and `-q8-resident-v3` suffix
(66 GiB, 7,200 s) in place of `-staged-v1`. Both keep the 8 GiB reserve.
The resident policy requires resident decoder and vision weights.
The header estimates for combined draft and adapter proofs are 35,747,126,136
bytes staged and 70,679,759,736 bytes resident. Each includes the full vision
tower. These estimates do not replace measured memory anchors.
The policy is explicit. A short-of-memory or busy selected device waits or
refuses under the existing guard. The controller does not change the selected
policy or fall back to a different CUDA UUID. The selected MLX route uses
the existing host Metal lease. The loaded model's estimates and observed
peak memory must fit the selected guard; runner labels alone establish no
memory capacity or qualification.

The metadata plan binds the exact native Git tree, source files, backend,
test FQN and feature set, model row, numerical mode, residency and reference
coordinates. The producer authenticates both completed reference artifacts,
including their shared BF16 receipt, selected source bytes and ancestor
closure. It discovers one ignored native test executable under a metadata
supervisor, hashes it, and runs that exact test with the selected physical
lease. The test records actual consumed base shard, config and tokenizer
reader receipts. The child writes every frozen case's observed token IDs,
absolute positions and media ranges, actual native f32le logits, media
projection rows and post-layer taps 1, 13, 25, 37 and 49, plus the actual
runtime mode, cache, source, load estimates and ordinary short generation
result. The parent recomputes each comparison from the independent stored
primary/shadow rows with the frozen limits and checks Q8's BF16 fidelity gate.
QAD fidelity remains report-only against the separately optimized BF16 source.
For the INT4 W4A8 modes, and for the W4A16 modes on MLX, the
[step check replaces the whole-model limits](#whole-model-limits-replaced-by-this-check).

The uploaded `glimmer-quant-native-<sha>-<run>-<attempt>` archive includes the
plan, exact child receipt, native rows, discovery and body supervision logs
and accepted parent receipt. The parent verifier checks actual device/body
completion, release and resource evidence, all output digests, frozen cases,
source binding and comparisons. Unaccepted runs publish a separate diagnostic
artifact. Neither the native base proof nor the reference artifacts qualify
adapter, draft or training behavior; those require their separately registered
device proofs. Native generation across task types, lifecycle, memory and
performance evidence remain part of the tier qualification.

## NVFP4 schema component diagnostic

The policies `glimmer-nvfp4-components-gpu0-v1` and
`glimmer-nvfp4-components-gpu1-v1` select the existing explicit manual route
for the resident Candle CUDA `nvfp4` package with `mixed-bf16kv` only.
They use the same GPU and host guard as the ordinary native proof. They are
diagnostic policies and cannot produce an accepted native receipt.

The diagnostic runs the exact frozen schema case (206 prompt tokens, nine
forced tokens) through the normal provider prefill and one-token decode steps.
It observes the ten predictor rows from every one of the 52 decoder layers,
and all component boundaries at layers 0, 1, 3, 13, 25 and 37. Layer 3 is full
attention without RoPE. The other selected layers use sliding attention and
RoPE. The native W4A4 MLP projections record the actual E2M1 activation
nibbles, local E4M3 scale bytes and both global FP32 scalar bit patterns before
the existing cuBLASLt call. Native W4A16 text projections retain their ordinary
path. MXFP8 serves the vision tower and has no operation on this text-only case.

The separately guarded independent stage uses the selected official checkpoint,
unchanged quantized equations and exact frozen primary logits and five taps.
It compares each native component with the full independent forward and with
the independent operation using the same observed native input. In addition,
it compares the exact activation pack and recomputes each W4A4 projection from
the observed activation planes and independent checkpoint weights. This
distinguishes activation packing from projection arithmetic and accumulated
difference across layers. The report includes per-predictor RMSE, maximum
absolute error, the worst channel and exact row hashes. These observations do
not change the frozen native proof limits.

The chunk-schedule comparison records the native row counts of all 52 layers
and verifies that every layer saw the same prompt chunks followed by the nine
forced single-token steps. In the independent stage, the frozen full forward
is compared with a second forward using the same equations and weights but
the observed linear, normalization and causal query chunk boundaries. The
attention calculation sees exactly the legal prefix of each query chunk. The
report binds both independent schedules and native rows at all 52 predictor
layers, and compares the two independent schedules on each selected native
component input. The full independent logits and five selected taps still
have to match the original primary artifact byte for byte.

Layer 0 also reconstructs the native FP32 strided RMS reduction and the
independent FP32 vectorized mean reduction on the captured BF16 operands.
This compares the native reduction order and divide, the same sum with a
rounded reciprocal mean multiplier, and the independent vector reduction
against the full-reference operation. The reduction reconstructions are
diagnostic calculations, not captured native intermediate sums. The native
Glimmer CUDA text RMS uses the vectorized row order at the two pinned text
widths, 128 and 6656, independent of the number of rows in a prefill or decode
launch. The report compares native rows directly against both reconstructions.
The fixed row schedule matches the observed full-schema reference geometry.
Tiny/nonvector shapes retain generic RMS, and composable training retains
the differentiable path.
The independent mean order follows [PyTorch 2.11 Reduce.cuh](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Reduce.cuh)
and its [MeanOps factor and projection](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/SharedReduceOps.h#L154-L180).

The job verifies the exact scratch file inventory, geometry, native multipliers
and independent reference digests. The diagnostic scratch cap is 420 MiB,
and the comparison report cap is 4 MiB. The guarded job uploads only the
sealed plan and compact `glimmer-nvfp4-components-<sha>-<run>-<attempt>`
diagnostic report, explicitly `accepted=false`. It does not publish activation
planes or weights. The full ordinary native qualification must independently
pass all frozen cases against the same limits.

### MLX W4A8 image projection diagnostic

The manual `glimmer-w4a8-image-mlx-v1` policy requires resident INT4
`w4a8-bf16kv` and `verified-local-int4-v1`. It uses the 56 GiB child limit,
8 GiB reserve and original independent BF16 and W4A8 references. Both passes
run the normal vision tower and start with an empty decoder cache. In the
second pass the test replaces only image rows 150 and 151 with the independent
BF16 projection. Both passes record the native tower output.

The controller verifies the seven original image matrix hashes and the
layer 25 maximum error of 11 on predictor zero before comparing all six
predictors against the frozen limits. The report includes the layer zero
query activation codes and scales as digests and error summaries, along with
the layer 25 projections, normalization, attention and residual comparisons
on each pass's own inputs. The controller bounds private comparison files
to 12 MiB and removes them even on failure. Only a plan and a diagnostic
report up to 256 KiB for the comparison are published on success. The report
always records `accepted=false`.

### MLX W4A8 image arithmetic diagnostic

The manual `glimmer-w4a8-vision-mlx-v1` policy uses the same resident
W4A8/BF16KV guard, private INT4 snapshot and authenticated failed run as
the image projection diagnostic. It runs the full tower three times on
the same eight patches. Each pass starts a fresh text cache. No pass
reads teacher features as inputs.

1. The ordinary pass must reproduce all seven image matrix hashes from
   run 51363566357, including the layer 25 maximum error of 11.
2. The device pass changes only the two 48-dimensional rotary axes.
   For each even index it multiplies by the rounded FP32 reciprocal of
   48 and uses the Glimmer Metal FP32 positive power and reciprocal.
3. The Welford pass changes only the 102 vision LayerNorm calls. It
   follows [PyTorch v2.11 vectorized LayerNorm](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L132-L289)
   and its [thread count](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/thread_constants.h#L14-L19).
   Each row has 1,536 contiguous values. Each of 128 lanes reads three
   vectors of four in order with a 512-element stride. FP32 Welford
   updates use fused multiply-add, then descending shuffles within
   each warp. Warps merge at offsets 2 then 1. Each join has two equal
   populations. The kernel divides by 1,536, adds the original epsilon,
   computes reciprocal square root, applies the original FP32 affine
   equation and rounds to BF16 once. Device arithmetic may still differ.

The controller compares 516 stage records per pass and all 38 frozen
image rows. It checks identical patch inputs, first-layer Q/K/V before
the rotary change, and identical rotary tables during the norm change.
It binds the last features to the observed projection. Only the diagnostic
report (comparison capped at 512 KiB) and plan leave the runner. The
controller records `accepted=false` and removes the private rows only
after it verifies completion and release.

The estimated per-request `vision_workspace` ceiling here is 714,365,184
bytes. This covers eight patches, the 1,536-wide residual stream, the
8,960-wide MLP, tiled attention with 16 heads of width 96 and the normal
MLX command buffer and decoder feature allowances. The probe reads back
one stage at a time. Two FP32 conversion buffers and one host copy use
at most 159,744 bytes for 13,312 elements. Each Welford launch writes a
24,576-byte BF16 result in place of a normal LayerNorm result and uses
12 reciprocal constants, one epsilon and 32 bytes of threadgroup statistics
per row. Private disk usage including runtime metadata is bounded at
92,607,784 bytes under the 96 MiB limit. The 56 GiB child cap and 8 GiB
host reserve remain unchanged. These are estimates and limits. Device
acceptance still requires a separate ordinary full proof.

### MLX Glimmer text rotary frequencies

The guarded W4A8 tool diagnostic on source `3714524b6634c081b9bc4e8733bf07886282a118`
([run 51312840095](https://github.com/SceneWorks/inference/actions/runs/51312840095), artifact
17653349396, SHA-256 `9a4f4d0fd7f7de3f3a735f2c7f9aa9a131c1887edeadb8cc143bd5dfeeb8b4fd`)
reproduced the earlier six-row native tap37 output exactly. The owning Metal stream's FP32
positive-power and reciprocal equation changed 20 of 64 inverse-frequency values. The first
predictor's maximum absolute error fell from 15 to 8.75 against the frozen limit 10.169342,
and all 36 predictor rows across the six reported matrices met their frozen gates.

The normal Glimmer text decoder now evaluates the same 128-wide inverse-frequency schedule on
its owning Metal stream at load. Original matching Glimmer DFlash2 uses that schedule for its
context and block positions. The independent draft's `frequencies` and `neox` compute FP32
angles and split-half products, then narrow the rotation once to BF16. The native draft follows
those boundaries while keeping the BF16 context cache and attention output. CPU and nonpublisher
fixtures retain their existing schedule.

The `glimmer-w4a8-rope-mlx-v1` manual diagnostic remains an unaccepted regression comparison.
Its v2 report runs the legacy host schedule only inside a scoped test override, restores the
production Metal schedule, and repeats the same frozen tool request with a fresh cache. The
historical v1 receipt remains replayable from its exact source. Both arms publish only compact
metrics and hashes. Full target and matching-draft qualification continues under the original
native gates.

## Candle W4A8 step check on identical inputs

The whole-model limits for the four W4A8 references do not reliably catch RoPE
inverse frequencies rounded to BF16. For the base modes the BF16/FP32 pair limits
refuse that defect on 1 of 44 matrices. For the adapter modes they refuse it on
none, and its worst result is 0.888 of the limit. The limits from eight
accumulation orders refuse it on none. This check adds a test of each decoder step
on the inputs that the native step itself received. It changes no whole-model
limit, sealed reference or earlier verdict. The whole-model proof must still run.

This method was written after the existing W4A8 whole-model results, including the
missed RoPE defect, were known. An independent review of the first version then found
that its projection bound accepted three rounding defects. The projection rounding
check, its controls and the retained evidence were added in response. No run of
either version had been made. Every limit
below comes from the arithmetic, not from an observed native error. A change to a
bound, case, layer or control after a run needs a recorded reason and a new run.

The second version (`glimmer-w4a8-steps-v2`, 2026-12-24) adds layer 37, eight rows of
every layer, the embedding, the final norm, the output head and the binding of the
whole-model rows. Both runs of the first version had passed. The reason is that this
check now carries the weight of the whole-model limits, so a wrong tensor or scale in
a layer that it does not see would go unnoticed. The added bounds were derived and
committed before any native value was compared with them. Two whole-model misses were
known: `window.tap37` (`w4a8-q4kv`, run 51697350084, 15.75 against 12.88) and
`tool.tap37` (`w4a8-bf16kv`, run 51697359775, 17.75 against 10.17). Step receipts of
the first version no longer count.

#### Versions of the rule

`scripts/ci/glimmer_w4a8_steps.py` holds every bound, count, case and control. The list has
every commit that changed that file:

| Commit | Time (UTC-5) | Change |
| --- | --- | --- |
| `12b525231` | 2026-12-24 02:24 | First version, `glimmer-w4a8-steps-v1` |
| `ee661dadf` | 2026-12-24 02:42 | Projection rounding counts, their controls and kept evidence |
| `bfa645ccd` | 2026-12-24 22:29 | Second version, `glimmer-w4a8-steps-v2` |

The owner's decision below came between `ee661dadf` and `bfa645ccd`. The second version
followed from the independent review of that decision's code. It adds the checks named above.
It removes no check, and it changes no bound, rounding count or control of the first version.
No commit since then has changed the file.

`test_the_rule_is_the_locked_version` pins the SHA-256 of this file as of `bfa645ccd`, and that
of `glimmer_w4a8_components.py`, whose equations the rule replays and which has not changed
since `12b525231`. The PyTorch reference model is among the files that the
[v3 limits](pass_rules_v3.md) seal.

### Whole-model limits replaced by this check

On 2026-12-24 the owner decided that, for the two Candle CUDA W4A8 modes
(`int4` with `w4a8-q4kv` or `w4a8-bf16kv`), this check replaces the whole-model
numerical limits, and that the generation checks must still pass. The reference
variants for these modes failed their own controls, so no v2 limits exist, and the
v1 limits do not reliably catch the RoPE defect described above.

One v1 miss was known before the grading code for this decision was written. Run
51697350084 (`w4a8-q4kv`, source `e25d851de`) completed its native body and missed
one limit: `window.tap37` row 0, `max_abs` 15.75 against 12.878. The decision is
older than that miss. A second miss, `tool.tap37` of `w4a8-bf16kv` in run 51697359775
(17.75 against 10.17), was known before the second version of this check. Both runs
stay refused, and a new source needs new runs.

The whole-model proof of these two modes now works as follows:

- It computes every v1 value and lists every v1 miss in `result.whole_model_misses`.
  A miss of a logit or tap limit does not refuse by itself.
- Its receipt has `accepted: false` and `whole_model_limits` with `verdict: replaced`
  and `requires: glimmer-w4a8-steps-v2`. It counts only together with an accepted step
  receipt. The [release check](../../../../release/glimmer-consumer.md) requires both,
  and requires the SHA-256 digest of every whole-model matrix to be equal in the two
  runs. A step capture can take another code path than production, for example separate
  query and key kernels in place of a joined one. Equal rows show that the path it
  checked gives the output that production gives.
- Both runs must use the same card model, because equal rows are not expected across
  models. The receipts record the card's UUID and total memory, not its model, so the
  release check cannot test this directly. Both permitted cards are the same model, and
  another card is likely to fail the row comparison.
- It takes no `limits_reference`.
- Missing, extra, misshapen, nonfinite and all-zero rows, identity, hashes,
  generation, cancellation, cache, device and memory checks refuse as before.

Two checks held only because of a v1 limit. They stay as checks of their own:

- **Top token.** On every logit row, the reference logit of the native top token may be
  at most `2 * max_abs` (the v1 limit of that matrix) below the reference top. A row
  within v1 cannot break this. It includes the earlier check of stable top tokens,
  which covers a row only if its reference margin exceeds the same value. That was
  1 of the 48 rows for `w4a8-q4kv`. The permitted gap is wide, 14.5 to 24.6 for that
  mode, so this check refuses only gross errors.
- **Vision tower output.** The `projection` rows of the image and video cases keep
  their v1 limits, because no decoder step covers the vision tower.

On 2026-12-25 the owner extended the decision to the plain target inside the
drafting proof of the same two modes. `glimmer-draft-native` without an adapter
grades its `target.*` rows with the code of the generation proof:

- The receipt lists every v1 miss in `result.target.whole_model_misses` and carries
  the same `accepted: false` and `whole_model_limits`, with `target_parity: false`.
- The draft model's own rows, the greedy and sampled comparisons, rollback and every
  other check refuse as before. `draft_parity` still states their result.
- The release check requires the step receipt of that mode, with the drafting proof's
  source and references, and equal digests of every target matrix. The drafting proof
  must keep layers and vision resident.
- No miss from a drafting proof of these modes was known when this was written. The
  two misses above belong to the same model and references, so a drafting proof is
  likely to repeat them.

Later on 2026-12-25 the owner extended both decisions to MLX W4A8, `int4` with
`w4a8-q4kv` or `w4a8-bf16kv`. The
[MLX step check](#mlx-w4a8-step-check-on-identical-inputs) then decides its generation
proof and the plain target of its drafting proof, with the same receipts, the same
listed misses and the same release rules as above.

On 2026-12-26 the owner extended them to MLX W4A16, `int4` with `w4a16-q4kv` or `w4a16-bf16kv`, after one
whole-model miss. The [MLX W4A16 step check](#mlx-w4a16-step-check-on-identical-inputs) then decides
its generation proof and the plain target of its drafting proof. Those receipts name
`glimmer-w4a16-steps-v1` in `requires`. Everything else in this section applies to them.

These decisions do not cover any other build or mode (Candle W4A16, BF16, Q8
and NVFP4), the Q8 fidelity limits, training, or the draft and adapter rules. The
adapter proofs and the combined adapter and draft proofs of the W4A8 and W4A16 modes keep their
own whole-model limits.

The step rule is loose at long contexts. Its attention bound grows with the number
of keys, and at 17,161 keys it does not refuse sums rounded to BF16. The CUDA test
`glimmer_attention_keeps_fp32_sums_on_cuda` compares the attention of these two modes
with FP64 sums at that length. Its limit refuses such sums. It covers prompt pieces,
verified blocks and single rows, over BF16 and packed Q4 K/V, over the local window in
order and in a wrapped ring, with flat and with peaked softmax weights. The release check
requires an accepted run of that test from the source of the step receipts.
The verified blocks, the wrapped ring and the peaked weights came after the test's first
CUDA run (51786468039) had passed. They use its limit unchanged and were committed before
the values of that run were read.

### Procedure

The policies `glimmer-w4a8-steps-gpu0-v1` and `glimmer-w4a8-steps-gpu1-v1` accept
resident Candle CUDA INT4 `w4a8-bf16kv` and `w4a8-q4kv`. The native test runs its
ordinary seven frozen cases, with ordinary prefill chunks and one-token forced
steps, and copies operands without changing them. The guarded PyTorch process then
checks them. Layers 37 and 49 are whole-model taps: their captured predictor rows must
equal the ordinary taps byte for byte. The captured image and video rows of the first
decoder input must equal the ordinary `projection` rows in the same way.

| Case | Checked positions (end excluded) |
| --- | --- |
| short | 0-32, 129-161 |
| window | 2032-2064, 2335-2367 |
| long | 8192-8224, 16368-16400, 17135-17167 |
| image | 132-164 |
| video | 149-181 |
| tool | 697-729 |
| schema | 183-215 |

The layers are 0, 37 and 49 (local attention, window 2048, RoPE) and 3 and 51 (global
attention, no RoPE, Q4 KV in `w4a8-q4kv`). Rotated keys and values are saved for
every earlier row, so attention uses the real history. Q4 KV codes, scales and
offsets are checked for every row of the global layers.

All 52 layers are checked for the short case at positions 153-161: the last three
prompt rows and the five forced tokens. Each step reads the published weights of its
own layer, so a wrong tensor, scale or norm in any layer fails there. On these rows the
input of each layer must equal the output of the layer before, byte for byte, and
layers 1, 13, 25, 37 and 49 must equal their ordinary taps. Eight rows are used because
32 rows of every layer would need about 1.3 GiB. The capture holds 962 MiB
(`w4a8-bf16kv`) or 976 MiB (`w4a8-q4kv`), below the 1 GiB that a test permits.

Two parts outside the decoder layers are checked for every case:

- **Embedding.** The first decoder input of every captured text row is compared with the
  RMSNorm of the published embedding of its token.
- **Final norm and output head.** For every predictor row, the final norm is compared
  with the captured output of layer 51. The head is one more projection with its
  own codes, scale, bound and rounding count. The logits are the ordinary whole-model
  logits. The BF16 head output is not captured: it is recovered from each logit, by
  inverting the cap and the multiplier and rounding to BF16, and the logit must then
  match that value within the bound below.

### Exact steps

These must be equal to the sealed quantizer on the native input:

- the activation codes and scale that each of the eight projections and the output
  head multiplied;
- the packed KV codes, scales and offsets of the global layers. The check divides by
  a tensor of 15. PyTorch CUDA replaces division by a Python number with
  multiplication by a rounded reciprocal, which can move an FP16 scale by one step.
  The native cache divides.

### Floating-point steps

Each step is evaluated in FP64 on the native BF16 inputs, giving `y` and a bound
`B` on the error of the FP32 calculation. The native BF16 value `a` passes only if
`bf16(y-B) <= a <= bf16(y+B)`, where `bf16` rounds once, ties to even. With
`u = 2^-24` and `g(n) = nu/(1-nu)`:

| Step | Bound |
| --- | --- |
| projection, `K` inputs | `scale * (g(K+2) * sum(abs(code*weight)) + K*2^-126)` |
| RMSNorm, `n` inputs | relative `(1-g(n+3))^(-1/2) * (1+4u) * (1+u)^3 - 1` |
| query scale | relative `g(2)`, then its own BF16 rounding before RoPE |
| RoPE | `(abs(a)+abs(b))*t + g(2)*(size + (abs(a)+abs(b))*t)`; `size` sums the absolute products and `t = angle*((1+8u)*(1+u)^2/(1-8u)-1) + 4u` |
| attention | score error `g(131)*sum(abs(q*k))/sqrt(128)`, carried through the exponential, each product, both sums over `N` keys (`g(2N+4)`) and the division; tiled Q4 KV adds `ceil(N/256)` exponential rescales |
| gate, SiLU gate | relative `4u + g(3)` on the activation, its BF16 rounding, then the product |
| residual, layer output | `u*abs(y)` |
| logit, `y = 20*tanh(h*m/20)` | relative `(1+g(4))*(1+4u)*(1+u) - 1`, compared in FP32 without a BF16 rounding |

These bounds hold for any summation order. `4u` and `8u` are 2 and 4 ULP, the
maximum errors that NVIDIA documents for CUDA `expf`, `sinf`, `cosf`, `rsqrtf`, `tanhf`
(2) and `powf` (4). NVIDIA states that those figures come from extensive but not
exhaustive tests and are not guaranteed.

The logit bound has four roundings before the hyperbolic tangent: the multiplier `m`,
the reciprocal of the cap, and both products. A relative error `e` of its argument
changes `tanh` by at most `abs(e)` relative, because `tanh` is concave above zero. The
tangent itself and the product with the cap follow. The bound is about 5 `u`, or
`1e-5` at a logit of 20. The final norm uses the RMSNorm bound with its weight as
stored; the decoder norms add one to theirs.

Q4 KV attention reads K and V decoded from the captured native bytes. The
unmodified sealed equations also run on the same inputs and must pass the same
bounds. That detects an error in the FP64 equations.

### Projection rounding

The worst-case projection bound is loose. Its median is 2.5 BF16 steps at 4,096
inputs, 6 at 6,656 and 29 at 19,968. It accepts activations rounded to BF16 before
the product, an accumulator rounded to BF16 before scaling, and weights that were not
rounded to BF16. A second check therefore counts, for each projection, layer and
position range, the native values that differ from `bf16(y)`.

The permitted count comes from `y`, the products `p` and `u`, never from native output:

1. A code has 7 bits and a BF16 weight 8, so each product is exact in FP32. Only the
   `K-1` additions and the scale product round.
2. Rounding errors are taken as mean zero given the earlier ones, each at most `u`
   relative. By Azuma's inequality the sum's error exceeds `4*u*sqrt(sum(s^2))` with
   probability at most `2*exp(-8)`, where `s` are the partial sums.
3. Column order is taken as unrelated to the products. For any order or tree, the
   mean of `s^2` is then at most `y^2 + norm(p)^2*K/(4*(K-1))`. The check uses the
   larger `(abs(y)+norm(p))^2`.
4. A value may differ if `y +- r` round to different BF16 values, with
   `r = 4*u*sqrt(K-1)*(abs(y)+norm(p)) + u*abs(y)`. The permitted count is the number
   of such values. Cancellation raises it through `norm(p)`.
5. Chebyshev's inequality with the variance in step 3 and each value's distance to its
   midpoint gives the expected count `E`. If values round independently, Chernoff's
   bound gives the probability of exceeding the permitted count. The count is raised
   until that is at most `1e-12`.

The native kernel sends all `K` columns to one FP32 cuBLAS GEMM and splits output rows
only. NVIDIA does not document the accumulation order. Steps 2 and 3 hold for
sequential, blocked, lane and tree sums, but not for a fast matrix algorithm that
forms other sums.

The run makes 823 such native comparisons, so correct code is refused with
probability below `9e-10` under these assumptions. Without independence, Markov's
inequality gives only `E` divided by the permitted count, about 0.3 for one
comparison. The tested correct sums differed on at most 0.06% of values, or 0.62%
under strong cancellation, which is less than 1/50 of the permitted share.

### Controls

Each control is a sealed step with one defect, evaluated on the same native inputs
in the same process. A control must have at least one refused value in every case,
layer and position range where it applies, for each step it changes. The run fails
if even one of those places refuses none.

- RoPE inverse frequencies rounded to BF16: queries and keys of the local layers.
- Q4 KV omitted: attention of the global layers in `w4a8-q4kv`.
- Activation codes truncated, not rounded: all eight projections and the output head.
- Activation scale divided by 128, not 127: all eight projections and the output head.
- Embedding of the next token ID: the first decoder input.
- Final norm multiplied by `1 + 2^-7`: the final norm.
- Output multiplier rounded to BF16 (0.196289 for 0.196116): the logits.
- Activations rounded to BF16 before the product: rounding count, all projections and the output head.
- Accumulator rounded to BF16 before scaling: rounding count, all projections and the output head.
- Weights not rounded to BF16: rounding count, all projections and the output head.

A control with a non-finite value is an error, not a refusal.

Rounding halves away from zero is not a control. It differs only on exact ties,
which a captured row need not contain. The Rust quantizer unit test covers it.

### Offline separation

`scripts/tests/test_glimmer_w4a8_steps.py` was run on random operands before any
model run, with PyTorch 2.9.1 on a CPU, real head and key sizes and 512-wide hidden
rows. The bounds refused no value of the sealed FP32 arithmetic. The table gives
the share of values refused for the RoPE control (lower of query and key).

| Positions | Refused |
| --- | --- |
| 0-32 | 15.8% |
| 129-161 | 31.6% |
| 132-164 | 32.0% |
| 149-181 | 32.5% |
| 183-215 | 34.0% |
| 697-729 | 43.1% |
| 2032-2064 | 50.8% |
| 2335-2367 | 52.2% |
| 8192-8224 | 60.4% |
| 16368-16400 | 64.8% |
| 17135-17167 | 65.0% |

Omitted Q4 KV was refused on 96.0% to 98.7% of attention values. Truncated codes
were refused on 45.8% to 50.1% of codes and the wrong scale on every row. Random
operands do not predict the shares on real activations.

Projection rounding, as shares of all values. The weights are the first 256 rows of
four published INT4 projections: `o_proj` and `down_proj` of layer 49, `q_proj` of
layer 3 and `v_proj` of layer 0. The activations are 32 random normal rows.

| Inputs | Permitted | Correct FP32 | Activation BF16 | Accumulator BF16 | Weight FP32 |
| --- | --- | --- | --- | --- | --- |
| 4,096 (`o_proj`) | 3.1% | 0.00% | 43.9% | 25.7% | 43.2% |
| 6,656 (`q_proj`) | 4.0% | 0.00% | 42.5% | 25.9% | 42.6% |
| 6,656 (`v_proj`) | 4.0% | 0.01% | 39.9% | 24.8% | 42.3% |
| 19,968 (`down_proj`) | 6.9% | 0.01% | 39.2% | 24.2% | 43.1% |

When random weights and activations were made to cancel at 19,968 inputs, so that the
median `abs(y)` was 2% of `norm(p)`, the permitted share was 62.9%. The activation and
weight controls were still refused (93.5% and 96.6%), but the accumulator control was
not (25.0%). If a real projection cancels that strongly across a whole position
range, its accumulator control fails and the run stays red.

### Not covered

- The other 47 decoder layers outside positions 153-161 of the short case. They run the
  same code with other weights.
- The vision tower. The whole-model proof keeps a limit for it.
- The logits of rows that are not predictors. No caller reads them.
- Positions outside the table, except keys, values and Q4 KV bytes as inputs.
- Batches, padding, verifier and draft paths, and sequential residency.
- Small attention errors at long context, which the FP64 test named above checks. The attention bound stays worst case. On
  random operands its median is 0.15 BF16 steps at 161 keys, 0.4 to 2.1 for the local
  window, and 2.4 to 29 for 17,167 global keys. There it accepts, for example, softmax
  weights rounded to BF16, which it refuses at 161 keys. The rounding count is not
  used, because one score error enters 128 outputs, so they are not independent, and
  the documented exponential error is a maximum with no claim of zero mean.
- Rounding defects of a projection that change fewer values than the permitted count.
- The decoded Q4 KV tensors, which are checked only through attention.
- The adapted W4A8 modes. Their LoRA residual enters between a projection and its
  captured output, and their proof uses another controller. For `w4a8-q4kv` on MLX,
  [lora_layers_v1.md](lora_layers_v1.md) checks them layer by layer. They share the
  quantizer, RoPE, Q4 KV and attention code that this check covers, and the adapter
  reference checks the adapter products on their own inputs.

### Dispatch and result

Use the ordinary request with one of the two policies, `build: int4`, the W4A8 mode,
both residencies `resident`, and the sealed quantized reference of the same mode.
Omit `limits_reference`. `diagnostic.json` holds the result in `comparison`, whose
`accepted` is true only if all steps pass and every control is refused. Otherwise
the job fails. `comparison` also holds every count, the SHA-256 digest of each captured
file and, for each layer, raw operands of position 17166 of the long case. These allow
the quantizer, one projection, RMSNorm and RoPE to be recomputed from the published
weights. A failed check prints the same report, with `accepted` false, the number of
failures and the first 100, to `components.stdout.log`. The failed job keeps that log
in its diagnostic artifact. The outer `accepted` stays false because this check alone cannot
qualify the model. The release check reads this result beside the whole-model proof
of the same source, mode, references and whole-model rows.

## MLX W4A8 step check on identical inputs

The policy `glimmer-w4a8-steps-mlx-v2` applies the rule of the section above to resident
MLX INT4 in `w4a8-bf16kv` and `w4a8-q4kv`. Since the owner's decision of 2026-12-25 it
decides these modes in place of the v1 whole-model limits, as on CUDA: one refused value,
one accepted control or one refused reference step refuses the source.

The generation proof with the kernels of an older Mac needs a step receipt too, because
those kernels give other steps. Its policy is `glimmer-w4a8-steps-mlx-applegpu_g16s-v2`.
The release check compares each step receipt with the rows of the proof that ran the same
kernels.

### What was known before the first run

Run 51738934558 (`w4a8-bf16kv`, source `13b127f49`) passed its generation checks and missed
three v1 limits: `image.tap25` row 0 `max_abs` 8.5 against 7.04, `tool.tap37` row 0
`max_abs` 13.25 against 10.17, and `tool.logits` row 2 RMSE 1.877 against 1.488. No MLX
step had been checked. The rule, the code and all limits were committed before the
first run. No limit comes from an MLX result.

### What was known before it decided

The first version, `glimmer-w4a8-steps-mlx-v1`, only reported. Its two runs of source
`92df5b285` refused values, so that source fails this check:
51770804616 (`w4a8-bf16kv`) and 51770808387 (`w4a8-q4kv`). The attention kernels of MLX
round partial sums to BF16 or read softmax weights with 10 fraction bits. The owner's
decision assumes that these attention routes change to FP32 sums. They have since changed: the
pieces of a prompt and one-row steps, over BF16 and packed K/V, now keep FP32 sums and full
softmax weights at every key count. The two runs also missed three
v1 limits, all in row 0 `max_abs`: `image.tap25` (7.5 against 7.04) and `tool.tap37` (11.25
against 10.17) in `w4a8-bf16kv`, and `tool.tap37` (19.5 against 13.25) in `w4a8-q4kv`.

### Rule and limits

The cases, positions, layers, steps, bounds, rounding counts and controls are those of
`glimmer-w4a8-steps-v2`, from the same Python functions. Two things differ:

- **PyTorch 2.11.0 evaluates them on the Mac's CPU.** Metal has no FP64. The bounds need
  FP64, and CPU FP64 is IEEE arithmetic, so the equations stay the same. The comparison is
  a second process after the native one, under the same memory limit.
- **The report of a refusal has more detail.** The run fails and prints the report to
  `components.stdout.log`, like the CUDA check. For each refused floating-point step of a
  position range it adds the value that needs the largest bound: row, column, value,
  target, bound and the factor by which the bound must grow. An accepted control or a
  refused reference step is listed apart, in `method_failures`. If that list is not empty,
  the check did not work for those steps.

The bounds use the function errors that NVIDIA documents: 2 ULP for the exponential, sine,
cosine, reciprocal square root and hyperbolic tangent, 4 ULP for the power. They were kept
for MLX and were not compared with Apple's documented errors. If Metal permits more, a
correct Metal function can be refused with a factor slightly above 1. A refusal is
therefore a place to look, not proof of a fault. It still refuses the source.

At 17,161 keys the attention bound of this rule does not refuse sums rounded to BF16. The
release check therefore also requires an accepted run of `glimmer_attention_kernels` from
the same source. It compares the attention kernels with FP64 sums, on the Mac's own kernels
and on those of the imitated older Macs. It covers prompt pieces, lone steps and blocks of up to
13 rows, over BF16 and packed K/V, with flat and with peaked softmax weights. Its limit must refuse
softmax weights rounded to BF16 and partial sums rounded to BF16 in every case of 16 or more keys.
Each row of a block must have the bits of the same row alone. The release check also requires that the step
receipt and the proof beside it list the same whole-model misses. `release/glimmer-consumer.md` names
the runner that the request for `glimmer_attention_kernels` must set.

### Build and comparison with the earlier run

This policy takes the registered build of the MLX proofs, which is the app's: optimized, with
MLX for macOS 26.2. It runs on a runner labeled `nax`. The check refuses a log without
the app's build record. Run 51738934558 predates that build: its MLX was unoptimized and for
macOS 15.0, without the M5's matrix kernels. Its rows can therefore differ from the rows of
this build, mostly in prefill. The two sources also differ, but no arithmetic of the
`w4a8-bf16kv` decoder changed between them. Equality with that run is not required.

The check records its build, all v1 misses of its own rows (`whole_model_misses`) and
the 44 row matrices (artifact `glimmer-mlx-w4a8-rows-…`). This command compares them with the
rows of another run, value by value, with no limit:

`python3 -I scripts/ci/glimmer_mlx_w4a8_steps.py --rows <rows of one run> <rows of the other>`

A miss that appears in only one of the builds points at the kernels that differ between
them. Row 0 of each case comes from prefill and the later rows from one-row steps. A later
row also reads the keys and values that prefill wrote.

The full native proof in this same build must give the same 44 digests, and the release
check requires it. A Mac with other kernels can give other rows, so run both on the same
kind of Mac.

### MLX forms that differ from CUDA

These come from the source of MLX 0.32.0 and of this repository at `92df5b285`, not from a run.
Since then the attention of prompt pieces (`prompt_attention.metal`) and of decode steps
(`glimmer_attention.metal`) has kernels with FP32 sums and full softmax weights. The items below on
BF16 attention, partial sums and softmax weights describe only the source before that change.

- **Projections.** Codes and BF16 weights are exact in FP32, and also with 10 fraction bits.
  A prompt uses MLX's FP32 matrix product, and a one-row step and the output head use a
  fixed-order FP32 sum. The rounding count holds for both.
- **BF16 attention** takes MLX's fused kernels, which use the fast exponentials of Metal.
  No documented error for those was confirmed, so the bound has none.
- **Partial sums in BF16.** A one-row step over 1,024 or more keys can use a kernel that
  splits the keys into blocks and stores the weighted sum of each block in BF16. That adds
  up to `2^-8 * sum(w*abs(v))` to the error, with `w` the softmax weights. The locked
  attention bound does not include it, so forced rows of `window` and `long` may be
  refused. This is a real rounding of MLX, less exact than the reference.
- **Packed attention of one-row steps** has its own kernel. It deals the keys to 128 parts and
  keeps FP32 sums. It reads no operand with 10 fraction bits, so the locked bound applies.
- **Softmax weights with 10 fraction bits.** In this build the M5 matrix unit can read FP32
  operands with 10 fraction bits. That adds up to `2^-11 * sum(w*abs(v))`.

To tell these two roundings from another fault, `attention_forms` gives two counts for each
position range: `locked`, with the bound above, and `mlx`, with the bound widened by the
first amount on forced rows over 1,024 or more unpacked keys and by the second on all other
rows. A value refused under `mlx` is explained by neither. Only the locked count decides.

### Capture

The native process runs each frozen case twice on the same load. The first pass is the
ordinary proof body and writes the 44 whole-model matrices. The second pass saves the steps,
and every one of its matrices must equal the first pass in every bit, or the run fails. The
report carries the 44 digests. The generation checks do not run; the native proof owns them.

The capture writes the same files as the Candle capture, one row range at a time, 962 MiB or
976 MiB in all. The native process and the comparison run one after the other, each under
the 56 GiB limit and the 8 GiB host reserve of the resident INT4 proof (68.7 GB together).
One long position range at full size took 7.8 seconds and 8.7 GB on a development Mac, to
which the 16 GB checkpoint is added.

### Offline checks

`scripts/tests/test_glimmer_mlx_w4a8_steps.py` checks the report and the two attention forms
on random operands. Once, before any model run, a 52-layer decoder with random INT4 weights,
full-size heads and 256-wide hidden rows ran on MLX's CPU backend in both modes, and the
locked rule read its capture. It refused no projection, norm, RoPE, gate, residual, packed
KV or packed attention value and no output head value, and it refused every control. It
refused about half of the unpacked attention values: the CPU backend has no fused kernel and
rounds the attention scores to BF16. A Metal run is still needed for every Metal kernel.

## MLX W4A16 step check on identical inputs

The policy `glimmer-w4a16-steps-mlx-v1` checks resident MLX INT4 in `w4a16-bf16kv` and `w4a16-q4kv`,
and `glimmer-w4a16-steps-mlx-applegpu_g16s-v1` checks them with the kernels of an older Mac. One
refused value, one accepted control or one refused reference step refuses the source.
`scripts/ci/glimmer_w4a16_steps.py` holds the rule, `glimmer-w4a16-steps-v1`.

### What was known before

This check was chosen after a failure was seen. Run 51960364235 (`w4a16-bf16kv`) failed the v2
whole-model limits in one of its 44 matrices: `tool.tap49` row 0, `max_abs` 3.125 against 2.515. The attention kernels had
just changed to FP32 sums, which changed the rounding. The same build passed all its limits with the
kernels of an older Mac, and `w4a16-q4kv` passed too. On 2026-12-26 the owner decided to check INT4
W4A16 on the Mac layer by layer, as for W4A8. The miss stays published and that run stays refused.
The decision does not cover CUDA W4A16, and not W4A16 with a LoRA adapter on either backend. Both keep
their whole-model limits. A later decision covers `w4a16-q4kv` with a LoRA adapter on CUDA: see
[lora_layers_v1.md](lora_layers_v1.md).

Those two facts are what the author of this rule was told about native MLX W4A16 results. More was known in
the project:

- Two CUDA W4A16 runs had missed whole-model limits before: 51380485257 (`tool.tap13` row 1, `max_abs` 1.0
  against 0.693) and 51380674536 (`short.tap37` row 0, 1.5 against 1.49995). Two CUDA controllers,
  `glimmer_w4a16_components.py` and `glimmer_w4a16_q4_components.py`, were written to look at the steps behind
  those misses. No MLX W4A16 step had been checked.
- The coordinator of this work, who proposed this check to the owner, had compared the `tool` tap rows of run
  51960364235 with those of an earlier passing MLX run and with the reference. The author did not see that
  comparison. It gave no limit.

The author read no native output, and every limit below was committed before the first run.
A change to a bound, case, layer or control after a run needs a recorded reason and a new run.

### What it decides

Its accepted receipt decides the generation proof of the same mode, kernels and source, and the plain
target of its drafting proof, in place of the v2 whole-model limits. Those requests take no
`limits_reference`. As for W4A8, the proofs list every miss of the v1 whole-model limits. The generation,
cache, cancellation, top-token and draft checks refuse as before. Two checks took their numbers from v2 for
W4A16 and now take them from v1, as for W4A8: the largest gap of the native top token, and the limit of the
vision tower output.

### Changed after the v3 lock

`pass_rules_v3.md` section 11 lists `scripts/ci/glimmer_quant_native.py` among the files that must not change
after its lock. Commit `22ae9bf16` changed that file again, after `c82308675`, `01bcc2c7d`, `ca388982e`
and `cba29a0a1`. It adds the two MLX W4A16 modes to the step-checked modes, registers the two policies above,
names the rule of each mode in the receipts, and names W4A8 or W4A16 in messages. It changes no limit, no
resource policy and none of the shared guards that the v3 programs call. The file is in no seal of the v3,
quantized, draft, adapter, training or variant references. `nvfp4_lora_layers_v1.lock.json` does list it, with a
hash that was already out of date before this commit. That check allows it: it runs its method from the locked
commit, and its native replay refuses changes only to the files that decide.

### What differs from W4A8

W4A16 does not quantize activations. From the code, `Matrix::dynamic_input` is false for every matrix
in this mode, and `QuantReference.linear` quantizes only in a `w4a8-` mode:

- The eight projections of a layer multiply their BF16 input by the decoded BF16 weights.
- **The output head** does the same with the BF16 final norm.
- **The vision tower and the embedding** never quantize their inputs in either mode. They run the
  same code as in W4A8, so the vision tower keeps its whole-model limit and the embedding its step.

So there are no activation codes and scales to compare. Everything else is the locked code of
`glimmer_w4a8_steps.py`: the cases, positions, layers, bounds of the norms, RoPE, attention, gates,
residuals and logits, the packed KV bytes, and the binding to the whole-model rows. The module runs
that file a second time and replaces only the names in `REPLACED`. A test compares the code of every
other function. The locked file and its accepted reports do not change.

### Projection bound

The value is `y = sum(x*w)` over `K` inputs, with BF16 `x` and `w`, rounded once to BF16.

1. A BF16 value has 8 significant bits, so each product has at most 16 and is exact in FP32. A product
   below the normal range may be lost, at most `2^-126` each.
2. Any order or tree adds `K` terms with `K-1` FP32 additions. The error is therefore at most
   `g(K-1) * sum(abs(x*w)) + K*2^-126`, with `g(n) = nu/(1-nu)` and `u = 2^-24`.
3. The native BF16 value must lie between `bf16(y-B)` and `bf16(y+B)`, as for every step.

W4A8 has two more roundings and a factor, because it multiplies the sum by the activation scale.

**Rounding count.** The bound alone is loose, as for W4A8, so the locked count of values that differ from
`bf16(y)` applies unchanged. It assumes `K-1` additions and one FP32 rounding of a scale product. W4A16
has no such product. That widens the permitted distance by `u*abs(y)`, less than 1/250 of it at 4,096
inputs. One correct projection is refused with probability below `1e-12`, and all 823 of a run below
`9e-10`, under the assumptions stated for W4A8.

### How MLX adds these products

The bound assumes FP32 sums. This was read in the pinned MLX source (0.32.0, fingerprint `8da43452`; paths
below `mlx/backend/metal/`). No MLX code adds in BF16. Apple's part
of the M5 paths is described below the table:

| Path | When | Accumulator |
| --- | --- | --- |
| Row kernel, `mlx-layers/src/block_gemv.rs` | One-row steps, row blocks and the head | FP32 `fma`, 32 lanes |
| Vector product | One row or column in `matmul`, `matmul.cpp:1293` | `gemv.h`, `DefaultAccT` is `float` |
| Steel GEMM | Older kernels, `matmul.cpp:1011` | `steel_gemm_fused.metal` passes `float`; tiles in `mma.h:446-478` |
| Steel split GEMM | Older kernels, many inputs, `matmul.cpp:923` | Partial results are FP32 arrays, `matmul.cpp:537-541`, `steel_gemm_splitk.metal:61` |
| M5 GEMM | `matmul.cpp:983` | `NAXTile<float>`, `gemm_nax.h:25,45` |
| M5 split GEMM | `matmul.cpp:946` | Partial results are FP32 arrays, `matmul.cpp:701`, `steel_gemm_splitk_nax.metal:28` |

MLX picks the M5 paths by GPU generation (`device.cpp:1157-1175`), so the kernels of `applegpu_g16s`
take the older ones. Each path rounds to BF16 once, when it stores the result.

**One part is not documented.** The two M5 paths call Apple's `matmul2d` with `relaxed_precision`
(`nax.h:401-448`). It takes BF16 inputs and adds to FP32. Apple does not state how it adds the 16 products
inside one call, so FP32 sums are an assumption there. The W4A8 check uses the same function with FP32 inputs, so its
accepted runs say nothing about BF16 inputs.

The limits do not allow for a less exact unit. A reviewer simulated one with random operands: sums rounded to 14
bits were refused, and sums rounded to 17 to 22 bits were accepted. So a much less exact unit refuses a correct
source, and a slightly less exact one passes unnoticed. Every accepted value still lies inside the
FP32 bound above.

### Controls

As for W4A8, the run fails if a control refuses no value in any case, layer and position range where it
applies. These replace the projection controls of W4A8 (truncated codes, a scale divided by 128,
activations and totals rounded to BF16). The last two are what W4A16 does correctly, so they cannot be
controls here. All five use the rounding count, for the eight projections and the head:

- `activation-int8`: activations quantized to 8 bits, which is the W4A8 path.
- `partial-bf16`: the running sum is rounded to BF16 after every 256 inputs.
- `weight-fp32`: weights not rounded to BF16.
- `scale-bf16`: weights decoded with their FP16 scale rounded to BF16.
- `weights-swapped`: the same projection of the next layer. The head gets the embedding matrix.

Two are new for other steps:

- `gate-silu`: the attention gate uses SiLU in place of the sigmoid. Every layer.
- `kv-quantized`: Q4 KV applied in `w4a16-bf16kv`: attention of the global layers.

The locked controls for RoPE frequencies rounded to BF16, Q4 KV omitted in `w4a16-q4kv`, the embedding of
the next token, a scaled final norm and a rounded output multiplier apply unchanged.

### Offline separation

Random operands, PyTorch 2.16.0 on a CPU, before any model run. No native output was used.
256 output rows, 32 normal activation rows. "Cancelling" activations leave a result of about 2% of
`norm(p)`. Shares are of all values that differ from `bf16(y)`.

| Inputs | Permitted | Correct FP32 | `activation-int8` | `partial-bf16` | `weight-fp32` | `scale-bf16` | `weights-swapped` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4,096 | 3.3% | 0.04% | 80.2% | 62.9% | 41.9% | 55.3% | 99.9% |
| 4,096 cancelling | 40.4% | 0.62% | 99.3% | 97.0% | 96.6% | 98.4% | 100.0% |
| 6,656 | 3.8% | 0.00% | 80.8% | 68.8% | 42.0% | 56.0% | 100.0% |
| 6,656 cancelling | 46.9% | 0.83% | 99.3% | 97.9% | 96.6% | 98.0% | 100.0% |
| 19,968 | 6.3% | 0.07% | 82.5% | 81.4% | 41.8% | 56.4% | 99.9% |
| 19,968 cancelling | 64.2% | 1.97% | 99.5% | 98.8% | 97.0% | 98.2% | 100.0% |

The largest effect of each control against the worst-case bound, as the factor by which the bound would have
to grow to permit its worst value. A factor above 1 means that the bound alone also refuses it:

| Control | 4,096 | 6,656 | 19,968 |
| --- | --- | --- | --- |
| `activation-int8` | 3.5 | 1.8 | 0.35 |
| `partial-bf16` | 3.5 | 1.6 | 0.60 |
| `weight-fp32` | 0.66 | 0.32 | 0.06 |
| `scale-bf16` | 1.3 | 0.56 | 0.10 |
| `weights-swapped` | 610 | 299 | 49 |

For the other steps, over the position ranges tested, the largest factor was between 2,430 and 3,020 for
rounded RoPE frequencies, between 1,350 and 187,000 for Q4 KV applied, and at least 802 for Q4 KV omitted. The
gate has a bound near zero, and 100% of its values were refused. The lowest share refused was 15.8%
for RoPE at positions 0-32 and 95.9% for either KV control.

### What the controls do not separate

- **The bound alone** does not refuse `weight-fp32`, and at 19,968 inputs it refuses only swapped weights.
  Those defects are refused by the rounding count, which rests on the assumption that column order is unrelated
  to the products.
- **A rounding defect that changes fewer values than permitted** passes. Two halves of the inputs summed
  in FP32 and each rounded once to BF16, the mildest BF16 accumulation, still changed 37% of values,
  or 88% when cancelling.
- **BF16 softmax weights and BF16 attention sums at 17,161 keys** pass the attention bound, as for W4A8.
  The release check therefore requires `glimmer_attention_kernels` from the same source here too.
- **Q4 KV applied to a local layer** has no control. The attention bound of those layers would see it.
- What the W4A8 check does not cover, this one does not cover.

### Run and capture

As for MLX W4A8: PyTorch 2.11.0 on the Mac's CPU, the app's build, a runner labeled `nax` and
`cv-validation`, the 56 GiB limit and the 8 GiB host reserve, and the same deadline. The capture has no code or
scale files. It holds 701 MiB (`w4a16-bf16kv`) or 714 MiB (`w4a16-q4kv`), about 73% of W4A8. The native
capture asserts that each projection of a norm reads exactly the saved norm, and saves the other inputs as the
projection receives them. A projection that quantized its input would write code files, which the check refuses.
The comparison makes five FP32 products and three FP64 products for each weight tile,
where W4A8 makes four and three.

## Candle W8A16 window diagnostic

Select `glimmer-w8a16-components-gpu1-v3` on the manual native route with
`candle_q8`, `w8a16-bf16kv`, resident layers and resident vision. The existing
GPU1 guard runs the normal native provider and the independent comparison in
separate, consecutive processes. Both use the same pinned v4 checkpoint.
The comparison first reproduces the sealed primary window logits and five taps
byte for byte. The native trace records seven predictors at all 52 layers,
plus all 2,367 rows of the layer 0 and 1 components.

For each operator, the report compares the independent teacher with native
execution, then replays the operation on the captured native input using
both the full teacher geometry and the actual native chunks. The latter keep
the static local cache width, masked history and group-major attention rows.
Nine 256-row chunks and a 57-row tail precede six forced one-token calls.
The first predictor therefore precedes every one-token GEMV.

For layer 0 gate and up, the job compares each device Q8_0 tile digest
with the original interleaved FP16 scales and signed codes. It records FP32
outputs before the BF16 cast for the first and last prefill chunks and six
forced steps. The independent comparison widens the actual BF16 operand,
decodes the weights in FP32 and runs both matrix geometries. A diagnostic
replay runs the tiled path on the same singleton inputs without feeding the
replay into the decoder. The report includes the GEMV difference before
and after rounding.

Version 3 retains the exact reference coordinates and raw trace digest
from GPU1 diagnostic 51322152381, attempt 1. The independent child creates
its own nonblocking CUDA stream and cuBLAS handle. It replays each layer 0
projection on the captured inputs. Starting with a strided batch of one,
it changes one setting per step.

1. Use a single GEMM call and, for the FP32 controls, switch from GemmEx to SGEMM.
2. Bind the 32 MiB workspace that Torch 2.11 derives from `:4096:8`.
3. For FP32 only, use default math with TF32 disabled. BF16 always prohibits
   reduced-precision reductions.
4. Replace the native token chunks with the complete 2,367-row teacher shape.

Each step compares the output with the preceding step and both independent
geometries. The first step compares against captured Candle output, including
the separate tiled replay of the six singletons. The independent process's
default workspace may differ from Candle's. Check this first comparison
before attributing a difference to the API. For gate and up, the job also
compares the results after BF16 rounding. The controls never feed the model.

Version 3 adds a separate experiment on the normal provider’s owned CUDA
stream and handle. It refuses a preinstalled proof pool. For each of short,
window and tool, it runs the original handle, binds 32 MiB on that stream,
then synchronizes and resets the handle to its original stream and default
workspace pool before the third run. Each arm uses a fresh cache. The report
records the native cuBLAS version, ambient workspace and TF32 settings,
verified math mode and stream ownership.

The original 104 hashes must match. All 18 stock logits and tap matrices
must reproduce the preserved outputs from GPU1 run 51312923254, attempt 1.
The original frozen gates score both arms. The job also replays every
layer 0 projection on the original final 57 prefill inputs and compares the
outputs with the matched and full independent geometries. This includes the
FP32 output before BF16 rounding for each packed expansion. The restored
handle must reproduce every original output and projection byte for byte.
Earlier diagnostic versions remain replayable only at their original source.

The job caps scratch at 1.5 GiB and checks the exact inventory before
comparison. Only the plan and compact `accepted=false` diagnostic are
published as `glimmer-w8a16-components-<sha>-<run>-<attempt>`. Ordinary
qualification still requires every frozen matrix and generation check.
