# SW-7720 portable Nano interchange

This private CPU example consumes two synthetic DevWorks groups. It checks
the on-wire job and draws, native policy and group validation, permission
lookup and canonical receipt. All scores and sampler rows are test inputs.
The response records metadata only. It supplies no permission pipe, learned
output, optimization evidence or resume checkpoint.

| Input or output | Frozen base | Committed reference PEFT |
| --- | --- | --- |
| Native job | job.json | job.json |
| Private stdin | base.request.json | reference.request.json |
| Draw response | rollout.json | reference.json |
| Expected stdout | base.receipt.json | reference.receipt.json |
| Serving state | base | base-step-1 with pinned S6 bytes |

The requests use `sceneworks.nano_fixture.v1` and bind policy, job, group
and `training_grant=false`. Each draw uses the versioned DevWorks rollout
schema. In each turn, the action mask covers all six positions. Four prompt
positions contribute zero loss. Both sampled positions, including EOS, carry
mask 1 and processed log probabilities under the same full-softmax support.
Each group has two attempts and four trainable positions. The two groups have
distinct challenges and attempt, episode and bundle identities.

## CPU reproduction

Use a fresh private work directory under the active dev-host scratch root.
Run from the inference checkout with the approved build slot. The base and
adapted consumer each read exactly one fixture request to EOF. Require zero
exit status and byte parity with the corresponding receipt.

```sh
eval "$(dev-host env)"
cargo test --locked --offline -p runtime-catalog --example nano_bridge
test -z "$(git status --porcelain)"
export DW_NANO_RUNTIME_COMMIT="$(git rev-parse HEAD)"
cargo build --locked --offline -p runtime-catalog --example nano_bridge
consumer="$CARGO_TARGET_DIR/debug/examples/nano_bridge"
fixtures=crates/llm/testdata/nemochonk/training
work="$(mktemp -d "$TMPDIR/nano.XXXXXXXX")"
"$consumer" reference "$work/peft"
"$consumer" --job-spec "$fixtures/job.json" --group-input "$fixtures/rollout.json" \
  --consumer-commit "$DW_NANO_RUNTIME_COMMIT" < "$fixtures/base.request.json" > "$work/base.json"
cmp "$work/base.json" "$fixtures/base.receipt.json"
"$consumer" --job-spec "$fixtures/job.json" --group-input "$fixtures/reference.json" \
  --consumer-commit "$DW_NANO_RUNTIME_COMMIT" --reference-peft "$work/peft" < "$fixtures/reference.request.json" > "$work/reference.json"
cmp "$work/reference.json" "$fixtures/reference.receipt.json"
```

The receipt's `fixture_producer_revision` identifies the synthetic producer.
The consumer requires the parent process to supply a separate reviewed
40-character inference commit. It compares that value to its compile-time
pin before accepting either group. Keep the process command, candidate
commit and verified executable digest with the comparison results.

Use the private DW-699 binary at the paired candidate revision to independently
regenerate the case. `reference OUT` and `reference OUT PEFT` write job.json,
rollout.json and receipt.json. Compare all three files byte for byte using
the matching column above. The producer assigns deterministic tokens and
grades a disposable parser task. The sealed S6 exporter creates a serving
adapter with immutable content. The step spelling is the bridge's policy
identifier. The same job still describes the 16 pilot training targets.
Resuming the optimizer requires its own committed state and PEFT binding.

The CLI accepts only the frozen bytes, including request whitespace and
field order. This catches a producer serialization change independently of
the schema's canonical digests. It also checks the adapter bytes against
the native reference digest for the adapted case. Unknown requests, live
approvals, receipt replay and changing any field fail before a response.
Use fresh trainer challenges and an independent permission authority for
live draws. Persisted fixture claims have no standing on that path.
