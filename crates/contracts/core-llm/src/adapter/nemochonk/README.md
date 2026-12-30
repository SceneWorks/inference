# Nano language LoRA

`targets()` lists the exact 29,100 supported publisher modules. Its keys serve
as PEFT 0.22 `target_modules`, `rank_pattern` and `alpha_pattern` names. Select
an explicit subset by full name. Suffixes and regexes can match unrelated
projections of different shapes. The loader rejects both. The lora_A and
lora_B tensor keys wrap each module with `base_model.model.` and end in
`.lora_A.weight` and `.lora_B.weight`.

| Publisher path below layers.N | Supported projections |
| --- | --- |
| GDP attention | wq, wk, wv, wo, wo_gate, w_beta, w_decay |
| Sparse attention | wq, wk, wv, wo, indexer.wq_b, indexer.wk, indexer.weights_proj |
| Dense ffn.ffn | w1, w2 |
| Shortcut MoE | gate, routed_expert_down_proj, routed_expert_up_proj |
| shared_experts | w1, w2 |
| experts.E | w1, w2, one pair per expert E from 0 through 511 |

The shortcut weights use the physical layer immediately before their logical
MoE operation. Use the published names even if a backend fuses matrices.
Factors have the logical shapes A = [rank, input] and B = [output, rank].
Scale the adapter update by alpha/rank, or alpha/sqrt(rank) when `use_rslora`
is true. `resolve_targets` returns F32 master geometry. PEFT factors may be
F32, BF16 or F16. Both factors of a pair must agree. The adapter never
replaces a router correction, embedding, readout, norm, FIR kernel, residual
gate, block scale, image encoder, image adapter or MTP weight.

## Identity and interoperability

`write_peft_adapter` publishes the two standard PEFT files. It embeds the SHA-256
of the publisher inventory, params, Tekken vocabulary, raw PEFT config and
ordered tensor records in string-valued safetensors metadata. Every record
includes the full unwrapped module and factor, router expert if present,
storage and logical geometry, scale geometry, factor dtype, shape and payload
hash. The receipt seals both files with the shared canonical adapter digest.
Pass the approved receipt digest in `LlmAdapterSpec.expected_digest`. The only
built-in serving digest belongs to the deterministic reference below. Import
checks these identities and the actual base snapshot before device allocation.
Keep the seals through reading and recheck them before publishing a loaded model.

## Reproducing the serving fixture

Call `reference::write` with a fresh destination. The 41-module fixture includes
the 16 sparse attention pilot targets, every other matrix type, independent
experts 0, 1 and 511, rsLoRA scaling, a rank override and an alpha override.
Both providers consume the same receipt and artifact.

Run `python3 generate_reference.py "$NEMOCHONK_SNAPSHOT"` from this directory
to reproduce `reference.json`. The independent script checks all four physical
header hashes, hashes the complete sorted module inventory, then writes
independent shapes, rank, alpha, scale, per-factor hashes and explicit row and
column samples. The samples store signed integers in units of 1/256. No model
weights are retained. The Rust tests verify the exported pair against every
record before checking corruptions.
