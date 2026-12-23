# Independent DFlash2 body oracle v1 (SW-7635)

This manual-only oracle produces source-sealed independent body references for SW-7600.
The equations follow the pinned DFlash2 implementation in vLLM
`db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9` (`qwen3_dflash.py`, `qwen3_dflash2.py`)
and SGLang `fe4a794aaf700b3800eaa78a699262dc09740e81` (`models/dflash.py`,
`model_runner_components/spec_aux_hidden_state.py`). The companion publisher metadata
and exact SHA-256 identities are described in `README.md`. The independent eager
PyTorch body consumes each exact original draft tensor. Fractional group-256 INT4
uses low-nibble-even codes plus stored fractional FP16 offset and scale, then BF16
weight rounding. NVFP4 W4A16 uses group-16 E2M1 codes and E4M3 block scales, with the
stored global multiplier applied after accumulation. Neither path quantizes the
BF16 draft activations or draft KV. All 45 dense arrays stay BF16. The raw target
embedding and LM head are taken from the exact sealed target build, using the
independent target projection equations. These omit the target input RMSNorm,
output multiplier and softcap, as required by DFlash2.

## Input and output contract

Every case uses the formula in `glimmer_draft_reference_formats.py` to generate
exact representable BF16 tap inputs for the five concatenated target-output
positions 1/13/25/37/49. They are deterministic body-only fixtures, not learned
target hidden states. Three cases cover trained 16-row noncausal forward at short
proposal depth, final-budget five-row block and a fully occupied 2,047 committed-row
context crossing absolute position 2,048. The window case evaluates positions
13–2059 for the committed context and 2060–2075 for the block. Only the actual
anchor and mask ID 201818 are gathered from the paired target. The reference retains
sampled context FC/norm, K norm/rotary and V at the first/middle/last legal context
rows. It retains all block convolution input/output, Q/K norm and rotary, residual,
final normalized hidden, full vocabulary unary logits, selector hidden rank 256 and
candidate path scores. Case geometry and candidate-axis ordering are exact in the
manifest. No generated numbers live in ordinary CI.

The static acceptance policy is committed before any model execution. Compare
all f32le matrices row-wise with relative RMSE (denominator is reference RMS),
peak-relative absolute error (denominator is reference peak magnitude), and cosine
distance. The first two denominators have a floor of 2^-10. Both zero rows have
zero cosine distance, a single zero row has distance one. All three bounds must
pass for each row; the maximum allowed per-category values are in `LIMITS` and must
not be fitted to observed native error. Candidate IDs must top-rank the native raw
head with cutoff ties permitted. If native and reference sets differ, require all
swapped IDs to be within twice the measured maximum raw-unary error and compare
selector scores on the exact archived reference candidates (forced candidate IDs
for numerical comparison). Every native case also emits `actual_selector_scores.f32le`
from the actual native selector and `actual_selector_axes.json` with `senders` and
`receivers` ID rows. The receiver axis must match the current native candidate IDs,
and the sender axis must match the previous row's candidates (the anchor repeated
for row zero). `SelectorCodebooks` independently reads selected BF16 predecessor
and successor rows from the exact original draft file, hashing that same file before
and after the comparison. `compare_native_case` requires both witnesses and verifies
every actual score against the FP32 unary and selector-hidden witnesses already
compared against the independent oracle. The absolute allowance is 2^-14 plus
2^-14 times the magnitude sum of unary and the 256 edge terms. A missing or misordered
actual table or axis fails even when candidate membership changes within the unary
error bound. The artifact reader verifies the canonical independent top-K from
full-vocabulary logits using a lower-token-ID tie break. It exposes the cutoff
margins and native comparison functions. A mismatch in shape, source, mode, IDs,
nonfinite values, numerical bound, or actual candidate-score axis fails proof.

## Manual execution and consumption

The dedicated `real-weights.yml` profile `glimmer-draft-reference` requires an
exact JSON request in `glimmer_draft_reference_request`. Example (the revision must
be the real reviewed inference commit):

```json
{"selection":"glimmer-draft-reference","source_sha":"<40 lowercase hex>","policy":"glimmer-draft-gpu0-v1","download_missing":true,"backend":"mlx","build":"mlx_q8","mode":"native-bf16kv","draft_tier":"bf16"}
```

`backend` selects the native target pairing being qualified; the independent
producer always runs on the explicitly selected registered Windows CUDA card.
`glimmer-draft-gpu1-v1` selects the other registered card. Both use the shared
owned CUDA lease, bounded host/device watchdog and exact reviewed PyTorch. The
32 GiB GPU and 48 GiB host guard caps allow for the <11 GiB largest stored operand
set, temporary dequantization, context and driver allocations. They are admission
limits, not native fit measurements. BF16
and the prepared Q8 targets require the original BF16 assistant. Official INT4
and NVFP4 require their own original assistant. All exact supported backend,
target mode and draft combinations are enumerated in `PAIRINGS` and `TARGET_MODES`.
Neither Q8 target is paired with a converted draft. The producer checks both
entire staged source byte inventories, source header and geometry, exact prepared
Q8 provenance, plan identity, complete used tensor inventories, selected physical
GPU, all case completions and measured resource bounds before upload. Diagnostics
are a separate unaccepted artifact.

SW-7600 must use `glimmer_draft_reference_artifact.fetch` with the exact successful
run, attempt, artifact ID, archive SHA-256, ancestor source commit and requested
native backend/build/mode/draft tier. The reader rejects altered closure, route,
checkpoint, manifest or matrix content. It returns the sealed receipt SHA-256;
include this and actual device/source identity in native proof receipts. For all
cases use `with SelectorCodebooks(reference_root, draft_snapshot) as books:` and
`compare_native_case(reference_root, native_root, case_name, books)`; accept a
comparison only after the context manager completes successful source revalidation.
Native proofs must execute the original native draft constructor and real normal target
load/generation path for each of the seven backend/build pairs. The actual target
layers must provide independent compared post-layer taps and raw head/embedding
behavior, including media, text and tools. Cover greedy and sampled distribution,
short proposal/final budget, rollback and committed-only append, prefix identity
and restoration, cancellation/fallback, adapter isolation and measured speed and
memory. The body oracle does not establish any of those end-to-end generation or
performance claims.
