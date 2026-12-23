# Glimmer numerical reference

The manual `model-inference-proofs.yml` workflow has a separate
`glimmer-reference` selection. Its controller stages only the BF16 model
configuration, index and 12 shards from
[Meta's 1.5 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).
It checks every file against `release/glimmer-official-manifest.json`.
The controller uses the existing Windows CUDA 13 PyTorch wheel lock and
GPU0 resource supervisor. Only the child imports PyTorch.

## Sources and changes

`scripts/ci/glimmer_reference_model.py` adapts the Apache-2.0
[vLLM implementation](https://github.com/vllm-project/vllm/blob/db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9/vllm/model_executor/models/muse_glimmer.py)
to eager single-device PyTorch. Copyright contributors to the vLLM
project. See the repository LICENSE. The adaptation uses the HF names directly,
replaces parallel and fused linears with individual projections, and evaluates
all positions causally in one teacher-forced sequence without an engine cache.
It groups queries by KV head and computes attention scores, softmax, and weighted
sums in FP32. Both passes use FP32 trigonometry, reductions and final softcap.
The primary pass rounds residual states, matmul outputs and attention outputs
to BF16. The shadow pass computes in FP32 from the same BF16 checkpoint with
TF32 disabled. Both pass the same explicit inputs. The implementation runs
independently of the native engine and does not measure a deployed vLLM server.

Vision uses the existing `geometry.json` RGB patches generated with vLLM and
[the SGLang processor](https://github.com/sgl-project/sglang/blob/fe4a794aaf700b3800eaa78a699262dc09740e81/python/sglang/srt/configs/muse_glimmer_processing.py).
Each temporal group attends independently. The equivalent raster-order window
mask avoids a physical permutation. The small image and video grids each fit a
single window. The existing separate geometry fixture covers multi-window
permutation. Normalized video input retains the processor's BF16 rounding even
in the FP32 pass. Image patches are normalized from RGB8. The reference stores
every projected row after final weightless RMS normalization.

`reference_inputs.py` freezes the full Meta template and tokenizer results for
a short text, 2,361 tokens, 17,161 tokens, image, timestamped video, tool
history and JSON schema. The tool case forces the assistant reply after a tool
result. The JSON case forces the valid object. Both compare raw model output
before any grammar mask. Generation behavior belongs to the native proof.
Regenerate metadata with the command at the top of that script. Its
`--check` mode requires byte equality. The smaller, separately named
synthetic fixture has four local/local/local/global decoder layers and four
vision layers. The generator derives each BF16 tensor from its name and a
fixed SHAKE-256 byte stream. Its vocab has 256 tokens and it also crosses the
2,048-position window.

## Frozen comparison rule

For each output matrix the reference records contiguous little-endian f32 rows
for both passes. Row zero predicts the first continuation from the last prompt
token. Each subsequent row predicts after one more forced ID. Use every column
of every row. Top IDs use the smallest ID on ties. Compute the margin between
the two highest logits after widening the stored values to f64.

Before any native run, calculate per-row max absolute error, RMS error and
cosine distance between the BF16 and FP32 files in f64. Reject nonfinite values
and zero vectors. For each metric use the maximum over the matrix's rows.
The comparison tests an explicit hypothesis that a candidate's error relative
to FP32 is no larger than the measured BF16 reference error. The triangle
inequality then bounds its distance from BF16 by twice the measured maximum
absolute and RMS errors. Squared Euclidean distance between unit vectors equals
twice cosine distance, giving four times the measured cosine distance.
These are necessary bounds under that hypothesis. Passing them alone cannot
prove the hypothesis. Where the top-two margin exceeds twice the resulting
absolute limit, the top ID must match. Each matrix has its own measured
limits. No candidate output sets a threshold. The upstream FP32 vision
batching and positional interpolation tolerances apply only to their original
component comparisons.

## Resource bounds and dispatch

The real BF16 tensors occupy 59,553,253,376 bytes. At the longest frozen
sequence the FP32 gate and up activations take about 1.28 GiB each, a hidden
state about 0.43 GiB, and a dense attention score tile at most 0.27 GiB
(128 queries, 32 heads). The largest temporary weight cast is the 5.01 GiB
output projection after decoder scratch is released. FP32 expands only the
current linear's weights. These are estimates. The guard requires 80 GiB of
GPU budget plus 6 GiB free reserve on physical GPU0. The owned Windows Job
has a 96 GiB host cap, 8 GiB host reserve and 7,200 second deadline.

The Windows guard compares peak Job commit with the sum of each owned
process's larger working-set or private-commit reading. The higher value
controls admission during execution. [Run 51205397416](https://github.com/SceneWorks/inference/actions/runs/51205397416)
exceeded the earlier 48 GiB cap before the first real-case log. The failed
run preserved no counters to distinguish working set from commit.
Version 2 budgets for possible device backing up to the 80 GiB device cap,
8 GiB for checkpoint reads and 8 GiB for process and driver overhead.
The [safetensors 0.8.0 pread backend](https://github.com/huggingface/safetensors/blob/v0.8.0/bindings/python/src/lib.rs)
uses a temporary header mapping and reads one host tensor at a time. The
largest shard (4.92 GiB) and largest tensor (2.51 GiB) together fit within
8 GiB. A blocking CUDA
copy finishes before the loader releases each tensor. The supervisor still
requires 104 GiB of available host physical memory at launch and checks
the free reserve during execution. These are estimates until a successful
run measures the actual guarded peak. A supervisor rejection publishes only
a separate `glimmer-diagnostic-*` record with `accepted=false`, admission
and available watchdog counters. A failed run cannot supply an oracle.

The receipt includes observed device identity, PyTorch allocation peaks,
pass counts, supervised process results, lease release and actual source hashes.
This is a correctness run on a shared host. It makes no isolated speed claim.

For the manual reference select backend `candle-cuda` and `flux1_pair=none`.
Set `request` to the following object with the dispatched Git SHA.

```json
{"selection":"glimmer-reference","source_sha":"<40 lowercase hex>","policy":"glimmer-bf16-gpu0-v2","download_missing":true}
```

A successful run publishes `glimmer-reference-<sha>-<run_id>-<attempt>`.
The artifact root contains `receipt.json`, `device.json`, `manifest.json` and
the BF16 and FP32 rows. The `tiny/` directory holds its own manifest and rows
plus `config.json` and `model.safetensors`. Never treat a plan as execution.

For native proofs use one exact registered binding in
`scripts/ci/glimmer_reference_artifact.py::PROOFS`, the normal explicit backend
resource policy, and `runner="nax"` on MLX. Add this request field, substituting
the actual run and artifact numbers and bare digests.

```json
{"glimmer_reference":{"source_sha":"<reference source SHA>","run_id":123,"run_attempt":1,"artifact_id":456,"artifact_sha256":"<64 lowercase hex>"}}
```

The native source must contain the successful reference revision as an ancestor
or be that revision. Both jobs compare the reference code, fixtures, pinned
model, guard and dependency lock. The transfer checks the successful manual
run and exact archive digest before accepting its file set. The standard Hub
step supplies the full pinned model and tokenizer in `GLIMMER_BF16_DIR`.
The native proof receives the verified artifact root in `GLIMMER_REFERENCE_DIR`.
Its receipt binds both Git revisions, the run, artifact, and reference receipt.
