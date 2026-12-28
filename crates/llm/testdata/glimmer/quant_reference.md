# Glimmer packed-format reference

This is the independently generated stored-weight oracle for the learned
acceptance in SW-7597, SW-7598, and SW-7599. It evaluates one explicit
checkpoint and one compute/cache mode on the guarded Windows CUDA lane. It
uses the original frozen `reference_inputs.json` (seven cases), the image and
video patch bytes, their exact rendered token IDs and positions, and the
architecture equations of `scripts/ci/glimmer_reference_model.py`. The original
BF16 reference implementation, workflow, fixture bytes, and closure are
unchanged. The packed producer does **not** invoke the native Candle or MLX
provider and does not claim to run the vLLM server. It uses the pinned
Windows PyTorch environment with eager equations to establish independent
numerical evidence before the native qualification.

The source contract is the publisher's immutable `config.json`, exact tensor
inventory and index, the packed format description, and the quantization
recipe. The model chooses no source or comparison limit itself. The controller
binds the source revision, selected release manifest row, every exact file
digest, guard policy, frozen cases, and inherited BF16 oracle artifact. It
streams hashes and validates the complete safetensors headers, shard lengths,
offsets, index and tensor dtype/shape map before allocating weights. The child
keeps one resident set of raw packed tensors and exact dense retained tensors.
It reads one source tensor at a time through safetensors' `pread` backend.
Projection decoding is limited to 1,024 output rows and embedding dequantization
to 256 requested vocabulary rows per tile. FP32 matrix tiles never expand a
whole model. Full activations, output rows and attention scratch still have to
fit the externally enforced memory limits.

## Source and execution modes

The full QAD format descriptions are pinned in
[`Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf)
and
[`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604).
The upstream architectural, ModelOpt, activation and embedding equations are
also checked against pinned [vLLM db427dc2](https://github.com/vllm-project/vllm/tree/db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9),
in `vllm/model_executor/models/muse_glimmer.py`,
`vllm/model_executor/layers/quantization/modelopt.py`,
`vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py`,
`vllm/model_executor/layers/quantization/utils/mxfp8_utils.py`,
and `csrc/quantization/fp4/nvfp4_utils.cuh`. The upstream serving recipe at
`recipes/models/meta-models/Muse-Glimmer-1.5-30B.yaml` covers its NVFP4 checkpoint,
including RTX 5090 support, with a special Docker image. It does not expose the
fractional Q4 checkpoint. The pinned Windows reference dependency set has
PyTorch 2.11.0+cu130 and safetensors, so the independent equation implementation
does not depend on vLLM extensions, FlashInfer, or model-repository Python.

| Build | Exact stored weights | Mode |
|---|---|---|
| `int4` | 2,772 tensors; 16,019,885,056 data bytes | `w4a8-q4kv`, `w4a8-bf16kv`, `w4a16-q4kv`, `w4a16-bf16kv` |
| `nvfp4` | 2,778 tensors; 17,401,086,400 data bytes | `mixed-bf16kv`, `mixed-nvfp4kv` |
| `mlx_q8` | 2,664 tensors, 40,852,170,752 data bytes | `native-bf16kv` |
| `candle_q8` | 1,436 tensors, 46,594,820,096 data bytes | `w8a16-bf16kv` |

The producer refuses absent Q8 manifest rows. Both Q8 builds must be the exact
separately published source-derived conversion of official BF16
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. Verify the prepared configuration,
all file sizes and digests, the complete `PRECISION.json` precision map, and
`SOURCE_REVISION.json` source, output, and producer identity (including its
ancestral Git commit, exact tree and Cargo.lock digest). The independent
reader derives both maps from the dense publisher tensors. MLX v3 packs 312
decoder matrices, 300 vision matrices and the two untied vocabulary matrices.
Its 822 original BF16 tensors include every attention output and MLP down
projection in the 52 decoder layers. Candle v4 packs the 104 MLP gate and up
projections. All 1,332 other tensors, including attention, MLP down projections,
vision and both vocabulary matrices, retain their original BF16 bytes.
MLX affine Q8 keeps low-byte-first U32 words,
BF16 group-32 scale and bias, and weight-only activations. Candle Q8_0 uses
34-byte blocks of 32 signed codes with an FP16 scale. For the 104 stored
projections, W8A16 widens the original BF16 input exactly and multiplies
each signed code by its stored scale in FP32. The FP32 dot product rounds
once to BF16 on output. The shadow keeps its input and output in FP32.
Both paths disable TF32. Embeddings gather only the requested rows.
The native proof must identify the actual selected weight-only path. Both
Q8 formats preserve the single rounding after the BF16-origin vision bias
epilogue.

Candle v1 failed the frozen window NLL gate in run `51236005542`. Both v1
and v2 (run `51250592626`) failed the image and video projection gates. The
Candle v3 and MLX v1 builds passed the standalone gates but missed the
adapted BF16 hidden-state limits at layer 49 in runs `51265182218` and
`51265179425`, respectively. Candle v4 with Q8_1 activations missed the
window NLL limit in run `51293077939`. The weight-only diagnostic
`51303321093` passed the base and adapted checks with the same weights.
Only fresh ordinary base, draft and adapter references for
`w8a16-bf16kv` can qualify the new Candle mode.
MLX v2 missed adapted layer 49 limits in run `51296595483`.
MLX v3 requires fresh base, draft and adapted references at the original
limits. Consumers may replay the six pinned INT4 and NVFP4 references from
`a4e510aa2` and the unchanged Candle v4 W8A16 base, draft and adapted
runs `51310186123`, `51310185771` and `51311637970` after verifying both
complete source closures, the original receipts and all raw rows.
Fresh producers verify their own source.

INT4 preserves low-even and high-odd nibbles, per-256 FP16 fractional offset
and scale, and BF16 `(q + offset) * scale` decoded values for the 418 language
matrices. Vision uses per-32 affine Q4 (`q * scale + min`) for 200 matrices
or signed symmetric Q8 (`q * scale`) for 100, with BF16 decoded values and
BF16 activations. The W4A8 language projection calculates a per-token FP16
static-for-that-token scale `max(amax/127, 2^-24)` rounded to FP16 and RTNE
signed codes clipped to [-127,127]. The integer-valued activation participates
in the FP32 dot product, then its scale is applied once before the BF16
narrowing. W4A16 explicitly omits activation quantization. Q4 KV mode applies
fractional per-token/per-head groups of 32 to K after normalization and V
after projection on the 13 global NoPE layers only. It preserves the exact
span fallback, FP16 grid and RTNE calculation. The local 2,048-token sliding
layers keep BF16 K/V. The eager teacher-forced equation quantizes all incoming
global keys and values before using them; it makes no claim about native
storage, rollback or cache reuse. The BF16 KV mode is a separate explicit mode.

NVFP4 preserves all 624 positive F32 input/weight scalar bits (and verifies
the fused group equalities). Static W4A4 applies only to the 156 language FFN
projections. It uses the calibrated reciprocal input multiplier, local
per-16 E4M3 RTNE scales and E2M1 RTNE codes, and multiplies the accumulation
by input scale and stored weight global scale once. The mathematical FP32
reciprocal models the published operation order; native `rcp.approx.ftz`
can differ at near-midpoints and must be checked by the Blackwell device
proof. W4A16 preserves the 312 packed attention/gate/embedding/lm_head and
vision fc1 matrices; E2M1 times local E4M3 is exact, the weight global scale
is applied to the FP32 accumulation (or to the gathered vocabulary row).
MXFP8 vision preserves the 250 matrices' raw E4M3FN codes and E8M0 blocks
`2^(u8-127)`: the scale called `weight_scale_inv` is already a dequantization
scale. Runtime E8M0 activation scales are dynamic, per-32, with the ceiling
of `log2(amax/448)`, biased by 127 and clamped to [0,254]. The quantized
vision projections follow the checked vLLM Marlin/FlashInfer BF16 matmul
rounding and subsequent BF16 bias. The default mixed mode has BF16 KV.
Optional `mixed-nvfp4kv` models the publisher's unit global multiplier and
local block-16 NVFP4 quantization on global K/V only. It is relevant only if
the actual native runtime exposes that mode. Unsupported cache/compute modes
must refuse explicitly.

## Frozen numerical conditions and quality decision

Each mode produces a primary BF16-state execution and a widened FP32-state
shadow execution with TF32 disabled and the **same stored quantized weights**,
activation quantization choices, cache scheme, and cases. The shadow is a
diagnostic wider equation execution, not a claimed alternate native mode.
Both passes preserve INT4's published BF16 decoded weight grid, all exact
quantization planes, and the declared mode. The text and media positions,
forced continuation rows, and raw logit multiplier/softcap follow the
existing frozen BF16 equations. For each output the artifact contains every
column of every controlled logit or projection row. It also stores the five
zero-based target taps 1, 13, 25, 37 and 49 (post-layer, pre-final-norm) at
the same selected predictor rows for the later DFlash2 proof. It does not
collect hidden states over the whole sequence. SGLang fe4a794a
`spec_aux_hidden_state.py` maps these indices to the one-based layer outputs.
The separate draft proposal must gather the raw target embedding and apply
the raw target head, bypassing input RMS normalization and the target's logit
multiplier/softcap for proposal only. Target verification uses normal logits.

The pre-native same-format error rule is the inherited triangular hypothesis:
calculate in f64 the maximum per-row absolute error, RMSE and cosine distance
between the independent quantized primary and shadow. Freeze twice the first
two maxima and four times the cosine distance maximum as limits relative to
the independent primary. Nonfinite vectors, zero-norm vectors, missing rows,
wrong shapes and wrong digests refuse. Native stable top-one must agree for
the primary's margin above twice its frozen absolute limit. These necessary
limits test an explicit hypothesis and do not prove equivalence alone. Native
learned evidence and actual packed-kernel code/scale and projection witnesses
remain required. Do not tune the threshold from candidate results or compare
the actual INT4/NVFP4 model against BF16 rounding noise as its numeric oracle.

Cross-tier fidelity is a second calculation over the exact same seven logit
and media projection cases, comparing the quantized independent primary to
the authenticated original BF16 primary output. For each matrix report the
maximum row RMSE relative to the BF16 row RMS, maximum absolute error relative
to the BF16 row's largest magnitude, and maximum cosine distance. For logits
also report the per-case mean BF16-to-quantized KL and symmetric Jensen-Shannon
divergence in nats, mean overlap of the top-five IDs (smallest ID breaks ties),
and the change in mean negative log-likelihood of only the fixed continuation
tokens (the unforced last prediction row is not scored).

The prepared Q8 builds must pass this high-fidelity hypothesis independently:
maximum relative RMSE 0.10, maximum relative absolute error 0.20, maximum
cosine distance 0.005, per-case mean KL at most 0.02 nats, mean JS at most
0.01 nats, and mean NLL increase at most 0.10 nats. These are explicit
premeasurement application acceptance choices, not empirical guarantees:
0.005 cosine distance bounds directional drift to about 5.7 degrees and
0.10 nats bounds the fixed-sample perplexity ratio to about 1.105. The artifact
reports whether each immutable build met the stated hypothesis, separate
from whether the numeric oracle is valid. An honest fidelity miss is evidence,
not authority to label an unqualified build as high fidelity. INT4 and NVFP4
are distinct publisher QAD checkpoints, so report the same cross-tier metrics
and task outcomes without asserting BF16 source equivalence or transferring
Q8's fidelity gate. Actual native generation, tool/schema behavior, latency,
memory and cache lifecycle remain required in the tier stories.

The raw operator witnesses are generated on the same guarded reference device
from the fixed vectors in `glimmer_quant_reference_formats.py`. They check
fractional/affine/signed grids, ties-even dynamic INT8, fractional global Q4,
E2M1 decoding and E4M3 scale values, static W4A4 calibrated reciprocal,
raw E8M0 dynamic and weight scales, unit-global NVFP4 KV, little-endian MLX
Q8 and weight-only Q8_0 arithmetic. Their independent equation projection witnesses
cover M=1,8,9,1025 (tail after 1,024) with exact small synthetic outputs.
The native device proof consumes these fixtures and checks the actual kernel
outputs/code bytes, supported hardware/selected cuBLASLt algorithm, packed
gather IDs across scale atom and source tile boundaries, long/strided inputs,
and valid retries after invalid IDs without GPU context corruption. These
equation witnesses do not execute or qualify a learned native kernel.

## Guarded manual workflow

Dispatch the registered `.github/workflows/real-weights.yml` with
`profile=glimmer-quant-reference`. Set `glimmer_quant_reference_request` to exactly
this JSON, selecting the intended source ref:

```json
{"selection":"glimmer-quant-reference","policy":"glimmer-quantized-gpu0-v1","source_sha":"<full git SHA>","download_missing":true,"build":"int4","mode":"w4a8-q4kv","bf16_reference":{"source_sha":"<verified BF16 reference git SHA>","run_id":123,"run_attempt":1,"artifact_id":456,"artifact_sha256":"<verified bare SHA-256>"}}
```

Select `glimmer-quantized-gpu0-v1` for physical index 0
(`GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0`) or
`glimmer-quantized-gpu1-v1` for physical index 1
(`GPU-e4b79931-7be6-f216-460a-f5405cfafffe`). Each policy waits for its named
card and exposes only that device as `cuda:0`. The plan, claim, watchdog,
observed CUDA device and reference receipt must agree with that selection.
The independent BF16 reference retains its existing fixed GPU0 policy.

The manual caller invokes `.github/workflows/glimmer-quant-reference.yml` as a
same-commit reusable workflow after successful profile validation. Its hosted
plan and Windows producer bind the outer `workflow_dispatch` event, caller path,
profile, exact request and commit. The quantized receipt includes a fingerprint
of the selected caller route and full child workflow. Adding unrelated profiles
does not change that fingerprint. The BF16 reference closure is independent of
both workflows. The Actions-run receipt is authenticated against the registered
outer caller.

The producer plans without importing PyTorch, authenticates the BF16 run and
archive and checks ancestry, and repeats the metadata plan on the selected
Windows runner. Both exact card policies use the existing shared resource supervisor with an 80 GiB
device cap plus 6 GiB reserve, and a 96 GiB owned Job host cap plus 8 GiB
reserve. These are conservative ceilings reused from the accepted BF16 guard,
not measured packed reference fit estimates. Packed resident payload is
approximately 14.92 GiB INT4, 16.21 GiB NVFP4, 38.05 GiB MLX Q8 v3 and
43.39 GiB Candle Q8 v4. At the
longest case 17,167 rows, a FP32 `[rows,19968]` activation has about 1.28 GiB,
and one 1,024 by 19,968 FP32 weight tile about 78 MiB. Only one model and one
mode execute per dispatch. Use the exact device, process, completed lease and
peak allocator/watchdog evidence; do not convert supervision failure into
an accepted reference. Seven cases, their projection outputs, five retained
tap rows per case, and both precision passes occupy approximately 91 MB of
f32le data; the bounded archive remains below 192 MiB. Both proofs use exact
source hashes and actual input/output receipts. A failed job publishes a
separate unaccepted diagnostic rather than a qualifying reference.
