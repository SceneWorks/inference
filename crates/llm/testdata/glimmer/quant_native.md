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
