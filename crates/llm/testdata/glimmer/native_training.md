# Native Glimmer BF16 training qualification

A manual `real-weights.yml` dispatch selects `glimmer-native-training`.
Pass one JSON object in `glimmer_qualification_request` with the actual
published commit, run, attempt and artifact identity. The following is a
template for the request.

```json
{
  "selection": "glimmer-native-training",
  "source_sha": "<inference commit>",
  "mode": "numerical",
  "backend": "candle-cuda",
  "policy": "gpu1",
  "download_missing": true,
  "training_reference": {
    "source_sha": "<training reference commit>",
    "run_id": 1,
    "run_attempt": 1,
    "artifact_id": 1,
    "artifact_sha256": "<64 lowercase hex digits>",
    "gpu": 0
  }
}
```

Use `gpu0` or `gpu1` for `candle-cuda`. Use `mlx-nax` or
`mlx-nax-cv-validation` for `mlx`. Each dispatch selects one of the following
three modes. Each requires the exact, independently verified
[training reference](training_oracle.md). The checker requires unchanged
producer files, caller selection and BF16 model identity. The native process
runs only its registered ignored test under the physical device lease.

* `numerical` compares all 143 extents from two independent first updates
  against the producer's frozen criteria. The only allowed training data
  consists of the synthetic arithmetic probes identified in the reference
  grant. The sampled support arithmetic case does not authorize a rollout.
* `supervised` authorizes the exact embedded disposable supervised fixture
  and its derived state for local qualification. It cancels during the second
  update, restores the first committed checkpoint and compares the result
  with uninterrupted training, including optimizer and adapter identity.
  It requires the serving provider to load and generate from the export.
* `grpo` also requires `devworks_sha` and `runtime_sha` as exact public commits.
  Use the same commit for `runtime_sha` and `source_sha`. Every DevWorks
  inference dependency and the draw producer must bind that runtime. The
  original unadapted DW-688 pin cannot serve an updated policy. CUDA draws
  require `gpu0`. Both backends require adapter serving. The procedure
  accepts no saved grant, imported group, or user-selected command.

For the fixed 512-token `numerical` and `supervised` jobs only, select
`mlx-nax-bf16-512-v1` or `mlx-nax-cv-validation-bf16-512-v1` to use the
same respective MLX routes with a 56 GiB process cap for both compilation
and execution. Both phases require 64 GiB free at launch including the
unchanged 8 GiB reserve. A live GRPO draw still requires the original policy.

The plan records estimates for two separate phases. Training costs
15,057,157,120 bytes plus two largest shard mappings and 4 GiB of process
overhead. The supervised proof releases the trainer before serving the
export with one staged layer, a staged vision tower, 1 GiB prefix cache and
four generated tokens. The 32 GiB staged proof bound includes process and
mapping allowances. Adding PEFT load and workspace (1,677,283,328 bytes)
and post-release slack (4,299,161,600 bytes) gives 40,336,183,296 bytes
for serving. The controller checks the larger estimate against the cap.
The supervisor measures actual usage and enforces the cap independently.

The live receiver derives each group ID from the run attempt and the staged
training RNG. It reads only a successful direct child's approval pipe,
regrades the two episodes and validates the current policy before training.
A flat group consumes a draw and changes no parameters. The receiver stops
without acceptance after eight consecutive flat groups for either step.
It releases the draw model before opening the trainer. It commits the first
updated policy, releases that trainer, then requires the next child to load
that exact PEFT export and checkpoint. Step two also tests serving.

The local receiver retains raw child logs, numerical arrays, comparisons,
rollouts and optimizer state under the run-specific
`DEV_HOST_ROOT/campaigns/inference/sw-f411/glimmer-native-training-<run>-<attempt>`
directory. Only a verified status and digest receipt may leave that scope.
A failed run produces no accepted artifact. A successful qualification
does not promote an adapter or authorize external use of training data.
