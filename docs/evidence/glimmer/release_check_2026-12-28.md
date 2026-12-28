# Release check of the Glimmer results, 2026-12-28

The owner decided on 2026-12-28 that a recorded proof result stays valid when the code changes later. The
workflow run of a proof graded it. We check each result once, when we record it, and a release then reads only
`release/glimmer-evidence.json`. `release/glimmer-consumer.md` describes both checks.

The rule files in `crates/llm/testdata/glimmer` are locked, so these sentences still stand there. They no longer
apply to the release check:

- `quant_native.md`: the release check reads the step check beside the proof "of the same source, mode,
  references and whole-model rows", requires `glimmer_attention_kernels` "from the same source", and requires
  that the step receipt and the proof beside it list the same whole-model misses. It still requires both records
  and the same references. It does not compare their source, rows or misses.
- `lora_layers_v1.md`, section 8: the attention run must come "from the same source as this check". One accepted
  run per backend is enough.
- `lora_q8_draft_rules_v1.md`, section B: the layer check has the "same source" and "byte-identical logits". The
  release check requires an accepted layer check of the same build, mode and adapter, and compares neither.
- `nvfp4_lora_layers_v1.md`: the layer check needs an adapter run "of the same source commit". Any commit counts.
- `native_training.md`, "Release verification", and `native_qualification.md`: the release check no longer
  rebuilds plans, fetches references or replays raw rows, and the three training proofs may come from different
  commits.

The limits, the grading and the proof jobs are unchanged. The runtime still refuses a combination without a row.
