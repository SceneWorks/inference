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
`mlx-nax-cv-validation` for `mlx`. A qualification dispatch selects one of the
following three modes. Each requires the exact, independently verified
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

For a nonqualifying comparison, set `mode` to `rms-diagnostic` and use
the exact original training reference
[51250600832/1](https://github.com/SceneWorks/inference/actions/runs/51250600832)
pinned in `scripts/ci/glimmer_training_rms.py`. Use `gpu1` for CUDA or
`mlx-nax-cv-validation-bf16-512-v1` for MLX. The ignored numerical test
compares the current implementation and the reference reduction on the
same native activations and cotangents. It first uses the reference forward
with the current backward. If cotangents differ, it releases the trainer
and repeats with the saved-scale derivative. Both passes must produce
identical forward logits. The receiver publishes only `diagnostic.json`
with `accepted=false`, counts, digests and 145 row ratios for each pass.
No tensors or prompts leave the host.

The manual `fp32-diagnostic` mode runs the numerical case with BF16
weights and FP32 activations, like the reference's sealed `fp32` arrays,
and compares all 145 rows and 30 scalars with them. It takes the same
reference and policies as `rms-diagnostic`; MLX also accepts
`mlx-nax-bf16-512-v1`. The controller prices the widened weights and
boundaries under the existing caps. On MLX it disables TF32, which the
BF16 path never reaches. `diagnostic.json` always has `accepted=false`.

For each unit it reports the native error, the unit's own BF16 reference
error (`bf16`), a `scale`, a `floor` of 32 FP32 ulp, and `ratio`, which
is native / scale. The scale of a matrix row is its own BF16 error. The
scale of a scalar is the RMS BF16 error of its field. `decided_by` says
whether the floor or the ratio limit set the verdict. We fixed this criterion before any native FP32 run. A
rigorous bound through 52 layers is too large to be useful, so the BF16
reference error serves as a measurement of how the decoder amplifies
rounding. An error up to 0.0153 of the scale (or the floor) is rounding. An
error of 0.124 or more is evidence of a defect. Anything between needs
FP32 runs of the reference in other summation orders before we conclude.
`scripts/ci/glimmer_training_fp32.py` holds the derivation.

The check has these limits. The ratios are estimates, not measurements:

- One hidden BF16 rounding gives a ratio of about 0.02 to 0.05, and TF32
  matrix products up to about 0.12. Both normally grade `unexplained`,
  not `defect`. A BF16 step in every layer gives about 0.2, a `defect`.
- The dtype check reads layer boundaries only, so it misses a step inside
  a layer. Investigate any cluster of `unexplained` units.
- A difference at or below about 1% of the BF16 error passes by design.
- The floor decides all four `grpo.kl` units. `rounding` there only
  excludes defects above about 3.8e-6.
- The mode cannot test where BF16 rounds or the BF16 matrix kernels.

The manual CUDA `forward-diagnostic` mode accepts only `gpu1` and the
same original training reference. The native process must reproduce
the exact stock numerical bytes, first scalar failure and all 25 matrix
rejections from [51353110466/1](https://github.com/SceneWorks/inference/actions/runs/51353110466).
It records 350,691,968 private bytes of BF16 residual and head operands
for the supervised history and both GRPO histories. The controller
reserves an additional 1 GiB of free disk plus the native numerical packet.

Only after native process completion, device release and input verification
does the controller acquire a separate GPU lease under the same 80 GiB
device and 96 GiB host limits. A pinned PyTorch child must reproduce every
original logit bit for all 17 rows. It compares the native values against
the full teacher, then against the teacher operating on the corresponding
native input. Each pair counts differing elements in those two comparisons.
Keys 0 through 52 denote embedding and decoder outputs. The final three
keys denote normalization, BF16 projection and soft-capped logits.
Only bounded counts, status, digests and 145 matrix ratios appear in
`diagnostic.json`. It always carries `accepted=false`. After the last
owned process tree exits, the controller removes its private boundary
files even if verification fails. Missing process completion evidence
prevents cleanup while a child could still be reading those files.

MLX records changed BF16 outputs and input derivatives separately for
the 32-lane block and head reductions and the 64- and 512-lane predictor
reductions (15 supervised rows and one GRPO row). The controller charges
3 GiB of extra workspace for up to six sites of 32 FP32 arrays at
512 by 6,656, including reduction and allocation slack. It adds the full
previous pass release allowance. Both passes share the same 56 GiB child
cap, 8 GiB reserve, Metal lease and independent oracle.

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

## Release verification

The release coordinator authenticates a complete training row before adding
it to `release/glimmer-evidence.json`. Its `training_qualifications` array
holds one row per backend. Each row has `backend` (`mlx` or `candle-cuda`),
the exact official BF16 training `base`, `reference_receipt_sha256` and
`proofs`. Each of `numerical`, `supervised` and `grpo` in `proofs` identifies
a separate successful Actions artifact by `source_sha`, `run_id`,
`run_attempt`, `artifact_id`, `artifact_sha256` and `receipt_sha256`.

The three runs may use different sources. Since 2026-12-28 the release check
no longer repeats what the rest of this paragraph describes
([note](../../../../docs/evidence/glimmer/release_check_2026-12-28.md)). The producing checkout
already contains the authenticated standalone BF16 base and adapted
serving evidence. The release verifier reconstructs plans using that
commit's inventory and exact public DevWorks checkout. Only data may
change after the proof within the sealed source closure. The v2 status
receipt binds the checked device claim, admission policy and the original
reference. Live GRPO adds the job and local permission digests, distinct
bundle digests and both committed policy transitions. The native receiver
checks all raw data in place. The release verifier rechecks the independent
arithmetic archive, then authenticates each native status through the
successful pinned workflow, job, archive and receipt.

Run the candidate check on a clean checkout with Actions read access.

```sh
python3 -I scripts/release/glimmer_qualification.py --expected-sha "$(git rev-parse HEAD)" --candidate-evidence "$PROPOSED_EVIDENCE"
```

Commit only the bytes matching the returned SHA-256. Serving-only
candidates can omit training rows. The release and promotion checks read
only the committed file and report a missing trainer row. The clean tag consumer checks trainer eligibility and
calls both public APIs with zero steps before loading its serving model.
It requires the expected invalid-job response without invoking either
permission lookup or sampling. This check does not authorize a pilot.

## Native job interfaces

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

## The v3 pass rules

[pass_rules_v3.md](pass_rules_v3.md) defines new limits for the numerical case. They apply only when the
request has a `pass_rules` field, as described in [native_qualification.md](native_qualification.md), with the
component name `training`. The job then runs the same binary twice, with BF16 and with FP32 activations. Both halves
record the dtypes of their math and their RoPE tables. Without the field the current limits decide.

The second training input needs the owner's permission for exactly that input, recorded in
`second_training_input_permission.json`. The owner granted it on 2026-12-25 for one confirmation run, only after
training narrowly misses a limit, and the reference campaign that sets its limits. It covers no other data, no
other training and no second confirmation run on the other backend.
