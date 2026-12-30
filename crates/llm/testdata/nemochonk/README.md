# NemoChonk Nano numerical reference

The [publisher sources](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
define the reference. `publisher.json` pins the inspected files. The sibling
core-llm snapshot manifest binds the official revision, four shards, index,
license, parameters and Tekken vocabulary by size and SHA-256.

## Reproduction without inference

Use Python 3.12 with `mistral-common[image]==2.0.0rc1`, tiktoken 0.14.0,
Pillow 13.0.0, OpenCV headless 5.1.0.95 and NumPy 2.6.0. From this folder run
`python generate_chat.py "$SNAPSHOT" --check` against the local snapshot and
`python generate_math.py --check`. Omit `--check` to regenerate.

From the repository root, verify the shared renderer against all pinned IDs
with the local vocabulary.

```sh
NEMOCHONK_TEKKEN="$SNAPSHOT/tekken.json" cargo test --locked -p core-llm --lib publisher_chat_goldens -- --ignored
```

The publisher's `vllm/tokenizers/mistral.py` passes effort through to Mistral
Common. The pinned V15 renderer encodes High for omission and null. Tools
and results follow call order, even when the caller returned results in
reverse. Call IDs bind results in the request and disappear from the wire.
Image regions include break/end markers and use half-open token ranges.
Reconstruct RGB images as solid colors with the supplied pixel dimensions.
Compare token IDs and segment order exactly.

The scalar cases exercise operators independently of learned parameters.
They adapt these formulas from `vllm/models/mistral/mistral_large5/nvidia`
at the pinned revision.

- `moe.py` ranks sigmoid scores plus bias with lower expert ID winning ties.
  Normalize the ten selected unbiased scores to a sum of 3.16. Compare
  weights by ID. Expert 511 wins despite its small uncorrected score.
- `gdp.py` applies decay once, three sequential updates, then a scaled query
  read. Inputs start after Q/K normalization. Zero-fill the omitted 126
  columns and 63 rows. Compare the first output channel and state after
  every token under all chunkings, preserving the supplied nonzero initial
  state. Restart from the saved state at each split.
- `indexer.py` and `sparse_mqa.py` select causally within one sequence.
  Start from reduced index scores. Check the last row of each specified
  prefix, including one-shot prefills and single-token extensions. Strip
  only -1 padding, require the stated count and reject duplicates or future
  positions. Hash the ascending sequence of little-endian u32 indices.
  Repeat with an unrelated request interleaved and distinct cache slots.

## Learned reference on the manual worker

Use `model-inference-proofs.yml` at the reviewed feature SHA with
`backend=candle-cuda`, `flux1_pair=none`, and this standalone request
(replace the placeholder with the same lowercase 40-digit revision).

```json
{"selection":"nemochonk-reference","policy":"nemochonk-gpu1-v1","source_sha":"<commit>","download_missing":true}
```

The plan checks the source, shard manifest and frozen case inventory without
loading weights. The Windows worker stages the exact model on the runner
and runs the independent PyTorch implementation in
`scripts/ci/nemochonk_oracle` under the physical GPU1 guard. The worker checks
device identity inside the child, reads the packed projection blocks and
uses the frozen prompts, including publisher-resized images. This route
evaluates the published equations on Windows. It uses different reduction
orders from the Linux serving kernels. Retain the implementation identity,
GPU receipt, license and exact file hashes with the returned rows.

The independent publisher implementation can also produce comparison rows
on a supported vLLM host through
`scripts.ci.nemochonk_reference.capture(llm, snapshot, output_dir)`.
Use the source hashes in `publisher.json` and verify the inputs before
loading. That recorder requires a single eager worker, prefix reuse off,
speculation off, at least 2,051 positions, a 2,050-token batch, two images
allowed and one active sequence. Keep the two implementations identifiable
in their receipts. Use a new output directory for each capture.

The recorder measures each final prefill token before sampling. It saves
the first and last GDP mixer outputs after projection, the first indexed
sparse mixer output and request-relative positions, the adjacent MoE gate
logits, IDs and weights from reapplying the publisher's own top-k kernel
to that gate, and every vocabulary logit. `reference.json` identifies the
inputs and offsets in `rows.f32le`. Reject partial runs, stale hashes and
missing cases. Freeze the artifact digest before comparing either backend.

Apply `rules.json` independently to each case and row, including every native
chunk schedule. Compute relative L2 as norm(candidate − publisher) divided
by norm(publisher). Compute cosine using the full vectors. Accumulate metrics
in float64. For a zero reference norm require exact zero. Reject nonfinite
values, any missed limit, or differing discrete results. Compare sparse
membership as sets. Compare expert weights paired by ID. Reuse the same
teacher-forced token prefixes for cold prefill, incremental decode and
restored caches. Record deviations before any change to the limits.

The scalar fixtures cover the update and selection operations. Learned
reference rows require the separate publisher run. The three-token MTP
acceptance belongs to SW-7716.
