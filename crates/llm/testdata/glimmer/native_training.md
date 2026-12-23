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
unchanged 8 GiB reserve. These short policies reject live GRPO requests.

The MLX trainer uses the same stateless grouped 128-query attention tiles in
its forward boundaries and reverse recomputation. Scores, probabilities and
value products stay FP32, including the FP32 LoRA projections and adjoints.
Its GEMV products avoid TF32 without changing ordinary inference settings.
The native estimate charges twelve FP32 score planes across retained global
tiles, including mask, probability, gradient and layout-copy storage.

The plan records estimates for two separate phases. Training costs
15,107,488,768 bytes plus two largest shard mappings and 4 GiB of process
overhead. The supervised proof releases the trainer before serving the
export with one staged layer, a staged vision tower, 1 GiB prefix cache and
four generated tokens. The 32 GiB staged proof bound includes process and
mapping allowances. Adding PEFT load and workspace (1,677,283,328 bytes)
and post-release slack (4,299,161,600 bytes) gives 40,336,183,296 bytes
for serving. The controller checks the larger estimate against the cap.
The supervisor measures actual usage and enforces the cap independently.

For MLX live GRPO only, `mlx-nax-grpo-staged-v1` and
`mlx-nax-cv-validation-grpo-staged-v1` require committed base and standalone
adapter qualification, a matching DevWorks pin and the `draw-staged-mlx`
driver. The 64 GiB cap and unchanged 8 GiB reserve require 72 GiB free at
admission for each guarded build and the training process tree. Ordinary
`mlx-nax` and `mlx-nax-cv-validation` retain their original 96 GiB cap.

At 4,096 tokens the native trainer estimate is 45,957,858,304 bytes. The
controller adds two source mappings and 4 GiB process allowance. Including
post-release slack, this phase costs at most 65,103,416,512 estimated
bytes. The synchronous child allowance is 36,037,021,696 bytes for staged
BF16 and the adapter. Before every child, including retries, and again
after child exit before each training update, the parent synchronizes
Metal, clears the cache and records its physical footprint, active MLX
bytes and available host memory. Baseline must fit 4 GiB. The parent must
stay within baseline plus post-release slack, with at most 128 MiB active.
Each phase must fit the remaining process cap and leave the host reserve.
The receiver and controller check the child's actual device and staged
layer counters, vision placement and settled prefix budget for both base
and resumed groups. The raw observations remain on the receiver.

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

After the exact backend's training and adapted-serving receipts are recorded
in the release inventory, native callers use `mlx_llm::glimmer_training` or
`candle_llm::glimmer_training`. The normal `supervised_job` accepts the
independently authorized dataset and job. The normal `grpo_update` accepts a
finite draw cap and a trusted callback, stages the current-policy authorized
rollouts before opening a trainer, and commits at most one update. Its report
contains the exact serving PEFT and resume receipts, policy, RNG and frozen
identity. Give each update a fresh output pair and pass the prior committed
pair to the next update. A flat-only or canceled stage produces no new commit;
a cancellation after an atomic commit preserves that commit. Missing native
qualification fails before model load or a draw callback, including in proof
builds. The existing ignored proof reaches the same internal training engine.
