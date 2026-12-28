# Glimmer BF16 and INT4 with LoRA: check of every layer on its own inputs, v1

Status: in force only once `lora_layers_v1.lock.json` holds the hashes of this document and its code. The controller refuses to grade without that file, or after a listed file changed.
Until then no native result may be graded with it.

The owner approved the exception in section 4 ("A kind that only the other adapter had to refuse") on 2026-12-27, after run 52125771618 and before any run was graded with it.

The code is `scripts/ci/glimmer_lora_layers.py` (tables, adapter files, lock, verdict), `glimmer_lora_layers_steps.py` (arithmetic) and `glimmer_lora_layers_native.py` (controller).
It reuses two locked checks: `nvfp4_lora_layers_v1.md` for the adapter, and `quant_native.md` ("Candle W4A8 step check on identical inputs") for every other step. `pass_rules_v3.md` does not change.

## 1. Scope, decision and disclosure

**Decision of the owner, 2026-12-27 ("Approve all four"):** "LoRA on BF16, W4A16 and W4A8: the layer-by-layer check decides where the older whole-model limits refuse a build."

It covers four components. Each one covers the adapter alone and the adapter with drafting ("combined").

| Build | Mode | Backend | Whole-model limits replaced | v3 adapter limits |
| --- | --- | --- | --- | --- |
| `bf16` | `native-bf16kv` | Candle CUDA | v1, v2 | must pass |
| `bf16` | `native-bf16kv` | MLX | v1, v2 | must pass |
| `int4` | `w4a16-q4kv` | Candle CUDA | v1, v2 | must pass |
| `int4` | `w4a8-q4kv` | MLX | v1 (no v2 exists) | none: the campaign was invalid, so this check decides |

Every other mode keeps its rules. The decoder must be resident.

**This rule was chosen after its author saw these native results.** In each run every bound v3 adapter and draft score passed, and only older limits missed:

| Component | Adapter run | Combined run | Miss |
| --- | --- | --- | --- |
| BF16, CUDA | 52010906059 | 52010908272 | `schema.logits` RMSE 0.2795 against 0.2536 |
| BF16, MLX | 52010945517 | 52019045745 | one value, `long.tap25` row 0 cell 4521: error 2.0 against 1.892. One BF16 step there is 0.5. Exact -121.57, reference -121, MLX -123 |
| W4A16 with Q4 K/V, CUDA | 52022978193 | 52024426173 | `tool.tap37` 8.0 against 5.21 |
| W4A8 with Q4 K/V, MLX | 52016515444 | 52027437176 | v1 `window.tap25` 11.0 against 8.23, `tap37` 8.5 against 7.91. The combined run also missed old fixed draft limits |

The adapter campaign of the last component (51682063651) was invalid, so it has no v3 adapter limits.

- **None of these numbers enters a formula, threshold, tolerance or choice of rows below.** Every bound counts roundings. Every row, layer and case is that of the two locked checks, which are older than these runs.
- The old misses stay published: in every receipt of the four components, in the job log, and in the final table.
- A pass of this check does not say that a build meets the old limits.

**What still refuses an adapter or combined run of these components:**

- the limits of the vision tower output (`projection` rows), because this check does not see the tower. Only the newest version in the table above refuses, v2 or v1. A miss of v1 where v2 decides is recorded, as before,
- the top-token check: where the reference's lead over the second token is more than twice the largest permitted logit difference, native code must choose the same token,
- greedy, sampling, cache, rollback and cancellation checks,
- the exact adapter arithmetic check (`verify_witnesses`),
- the v3 adapter score and the v3 draft score wherever v3 limits exist. A request of the first three components that does not name its v2 and v3 limits keeps the old rule in full,
- **drafting on MLX W4A8:** this check does not see the draft model. So the draft keeps its own rule: the v3 draft score if the request names v3 limits, and the old fixed draft limits if it does not.
  With v3 it names the `draft` limits only, as section B of [lora_q8_draft_rules_v1.md](lora_q8_draft_rules_v1.md) says. A request that names the invalid adapter campaign is refused. This check decides for the adapter.
  The release check accepts such a run only with the v3 draft limits.

Their receipts say `accepted: false`, `target_parity: false` and `whole_model_limits: {verdict: replaced, requires: glimmer-lora-layers-v1}`.
The release check accepts such a receipt only beside an accepted layer check of the same backend, build, mode and source, whose logits for all seven cases have the same bytes.

## 2. Method

One job loads the real product with an adapter and runs the ordinary frozen cases. It runs each case twice, without and with capture, and all logits, taps and vision rows of the two must be equal byte for byte.
The capture copies the operands and the result of each decoder step. A separate PyTorch process then evaluates each step in FP64 **on these native operands** and compares.
So an error in one step cannot hide behind scatter from earlier layers, and that scatter cannot refuse a correct step.

The inputs are identical by construction: the exact step and the native step read the same bytes. There is no separate reference run and no measured limit.
In the same process, the sealed PyTorch step and every broken version of section 6 run on the same operands. **If the sealed step is refused, or a broken version is accepted, the check fails.**

Notation: `U = 2^-24`, `g(n) = nU/(1-nU)`, `TINY = 2^-126`. `bf16()` rounds once with ties to even. `y` is the FP64 result, `B` the bound on the FP32 error, `p` the exact products, `norm(p)` the root of the sum of their squares, `K` the inputs of a projection.
A native BF16 value `a` passes only if `bf16(y-B) <= a <= bf16(y+B)`.

**Row groups.** Prompt rows and one-token rows use different kernels. A span that holds both is split where the forced tokens begin, and each part is graded alone. A *place* is one adapter, case, layer (or embedding, head, K/V packing) and row group.

These steps and bounds are those of the locked W4A8 step check, without change:

- RMSNorm, query scale, RoPE, sigmoid gate, SiLU gate, residual sums, layer output, final norm, logits, first decoder input,
- attention, with the K/V cache of the mode: the global layers read K and V from their packed Q4 bytes in the Q4 modes, and from BF16 otherwise. Local layers read BF16 and a window of 2,048 keys,
- the packed Q4 codes, scales and offsets of every global row, byte for byte,
- W4A8 activation codes and scales, byte for byte.

Each layer's input must equal the output of the layer before, and image and video rows must equal the vision tower rows, byte for byte.

## 3. Products

The base projection reads its native input before any adapter. `W` is the published weight: BF16, or INT4 decoded to BF16. Each product is exact in FP32, so only additions round.

| Backend | Product | Worst case `B` | Count of values that may differ from `bf16(y)` |
| --- | --- | --- | --- |
| MLX | W4A8: codes by BF16 weights, then the activation scale | `(g(K+2) sum(abs(p)) + K TINY) * scale` | locked W4A8 count |
| MLX | BF16 | `g(K-1) sum(abs(p)) + K TINY` | locked W4A8 count |
| CUDA | BF16 and W4A16 | `g(2(K+4)) sum(abs(p)) + K TINY` | locked NVFP4 count, 16 products per instruction, one running sum |

- **MLX** adds these products in FP32 accumulators and rounds the result once (`quant_native.md`, "How MLX adds these products"). `K-1` additions round to nearest.
- **CUDA** multiplies BF16 by BF16 in tensor cores. NVIDIA leaves order and rounding of the accumulation unspecified, so each addition may miss by `2U`, always one way. `nvfp4_lora_layers_v1.md`, section 3, derives both bounds.
  The kernel of cuBLAS is closed. One running sum over all `K` inputs is the longest chain, and so the largest lean.
- The count: a correct product may exceed it with probability at most `1e-12`, under the assumptions of the locked documents (rounding errors without a common sign on MLX, column order unrelated to the products).

## 4. Rounding defects and where they must be refused

A projection with one extra BF16 rounding changes many values by one step, but stays inside `B`. The count refuses it. Whether the count can see it depends on the operands. So the operands, never the broken result, decide where a refusal is required.

**Predicted share.** For a defect whose error has standard deviation `d`, a value changes with probability of about `min(1, sqrt(2/pi) d / step(y))`, where `step(y)` is one BF16 step at `y`. The mean over the place is the predicted share. `r = 2^-7/sqrt(24)` is the root mean square of one relative BF16 rounding, and `M = K/256`.

| Name | Defect | `d` |
| --- | --- | --- |
| `activation-int8` | W4A16, BF16: the activation is quantized to 8 bits per token | `s/sqrt(12) * norm(W row)`, `s` the 8-bit scale |
| `activation-unquantized` | W4A8: the activation is not quantized | the same |
| `activation-bf16` | W4A8: code times scale rounded to BF16 before the product | `r norm(p)` |
| `weight-fp32` | W4A8, W4A16: decoded weights not rounded to BF16 | `r norm(p)` |
| `scale-bf16` | W4A16: weight scale rounded to BF16 | `r norm(p)` |
| `partial-bf16` | W4A16, BF16: the running sum rounded to BF16 after each 256 inputs | `r sqrt(M (y^2/3 + norm(p)^2/6))` |
| `weights-swapped` | the weights of the same projection one layer later; for the output head, the embedding | `sqrt(2) norm(p)` |
| `extra-adapter` | the factors of layer 51 `down_proj` added at layer 1 `down_proj`, which has no adapter in the fixture | the residual itself |
| `accumulator-bf16` | W4A8: the sum rounded to BF16 before the scale | share from the scale alone, `factor_share` of the NVFP4 check |

**A refusal is required where the predicted share is more than twice the permitted share.** The factor 2 covers the error of the prediction. On random operands of the real widths (CPU, `y` as large as `norm(p)`) `weight-fp32` changed 38% to 44% of the values and the prediction said 41% to 47%;
`partial-bf16` changed 65% to 83% (predicted 78% to 100%), `activation-int8` 90% to 98% (predicted 100%). The permitted share was 3% to 7% on MLX and 6% to 19% on CUDA. Correct products changed at most 0.1%, and a chain that truncates every sum toward zero 1.6%.

Every kind of broken version needs **at least one place where it is required**, for each adapter, projection and row group. If one has none, the check fails, with the one exception below. So the exemption cannot hide a kind. The report lists every exempt place.

**A kind that only the other adapter had to refuse.** A broken version of the table above that has no required place for one adapter, projection and row group also counts as covered if both hold:

1. this broken version was in fact refused at every place of that adapter, projection and row group, and
2. the other adapter has a required place for the same broken version, projection and row group.

Otherwise the check still fails. The output head counts as a projection here. A required place must still refuse, and the factor 2, the bounds, the counts and the predictions do not change.
The verdict (`covered`) and the job summary list each kind that is covered this way. The factor roundings of section 6 (`a-bf16`, `a-tf32`) have no such exception: only the full adapter has them.

**Disclosure.** This exception was written after run 52125771618 (W4A16 with Q4 K/V, CUDA, source `601ac9555`) had failed, and because of it. It is not a blind prediction. No bound was refused there, and no other failure was reported.

- The full adapter has one prompt place of the output head: case `short`, row 0-1. `scale-bf16` and `weight-fp32` had no required place there. The predicted share of both was 0.0538. More than 0.0566 was needed, twice the permitted 0.0283 (5,718 of 202,048 values).
- Both were refused there anyway: `scale-bf16` changed 20,773 values and `weight-fp32` 11,703. The native build differed in 1 of the 202,048 values.
- The fixture adapter has seven such places. Two of them, in the cases `long` and `window`, required both refusals, and all seven refused both.
- Condition 1 uses the result of the broken version, which the rule above does not. It does not use the native output of the graded step. Like the predictions, it uses the captured native operands.
- **Reach.** The exception was written for two kinds at one place of the output head. It applies to all four components, to every rounding kind that both adapters have, to every projection and the output head, and in both directions between the adapters.
  "Every place" in condition 1 can be a single place, as it was there.

## 5. The adapter

For factors `A` and `B` of rank `r`, native code computes

    h        = A x                      FP32, x is the BF16 input before any quantization
    residual = (B h) * alpha/sqrt(r)    FP32
    adapted  = bf16(fl32(base + residual))

Tests, as in the locked NVFP4 check, section 4:

1. `base` passes sections 3 and 4.
2. `h` lies within its bound of the FP64 product of `x` and the published `A`.
3. `residual` lies within its bound of the FP64 product of the published `B`, the **native** `h` and `alpha/sqrt(r)`.
4. `h` and `residual` are really FP32: at most half of the nonzero values may be BF16 values.
5. `adapted` equals `bf16(fl32(base + residual))` bit for bit.
6. The value that enters the next step equals `adapted` bit for bit. A projection without an adapter saves no such planes, and its output itself must pass sections 3 and 4.

| Rows | Bound of `h` | Bound of `residual` |
| --- | --- | --- |
| CUDA, all rows; MLX, one-token rows | `9U sqrt(2K) (abs(y)+norm(p)) + K TINY` | `scale g(r+2) sum(abs(b h)) + TINY` |
| MLX, prompt rows | the same plus `2^-10 abs(y) + 9*2^-11 norm(p)` | the same plus `scale ((1+2^-10)^2 - 1) sum(abs(b h))` |

**Why MLX prompt rows have a wider bound.** On an M5, an FP32 matrix product of more than one row keeps only 10 fraction bits of its operands. The repository states this in `quant_native.md` ("Softmax weights with 10 fraction bits"), `crates/llm/mlx-llm/src/models/dflash2.rs` and `crates/layers/mlx-layers/src/adapters.rs`. It does not follow from the runs of section 1. The one-token kernel keeps FP32.
`x` is BF16, so it loses nothing. Each entry of `A` changes by a factor within `2^-10`. If the entries are cut toward zero, the changes share a mean of at most `2^-10 abs(y)`. The rest lies in an interval of length `2^-10` for each product, so by Hoeffding it exceeds `9*2^-11 norm(p)` with probability at most `2 exp(-40.5)`.
For the residual, both operands lose bits, and the bound is the worst case.

So on MLX prompt rows, `a-bf16`, `a-tf32`, `b-bf16`, `factors-bf16` and `packed-input` are not required. They are computed and listed. The one-token rows of the same layers must refuse them.
Instead, the native proof looks at the factors themselves. At each checked target, the arrays that the prompt product and the one-token product pass to their matrix products must be FP32,
and both must hold the same values. The one-token rows show with tests 2 and 3 that these are the published factors. So a product that casts its factors to BF16 for prompt rows only stops the check.

**Two adapters**, each in its own load of the model:

| | Fixture | Full |
| --- | --- | --- |
| Source | `peft/bf16` or `peft/int4`, already sealed | generated |
| Targets | 8, in layers 0 and 51 | all 416 (8 in each of 52 layers) |
| Rank and alpha | rank 1, but rank 2 at layer 0 `gate_proj` | `(2,3) (2,5) (4,3) (8,5) (16,3)` in turn |
| Cases | all seven | `short`, positions 153-161 |

The full adapter has the targets, ranks and factor values of the NVFP4 check (its section 4). Only the base model name and revision differ. Its digests are
`sha256:ec985f6e847e8e3ad24efca4cd64212bdd2863170c0310d8123f1af7395d0775` for BF16 and `sha256:a4375ef9ad289da0e96b9c7e105254ae658e2823f0a2a64b71fa4f767a54f027` for INT4.
The product refuses it on INT4. Only a guard in the proof build admits these exact bytes.

## 6. Broken versions that must be refused

Each is the sealed step with one defect, on the same operands. Each must have a refused value in **every** place where it applies, except as sections 4 and 5 say.

| Name | Defect | Where |
| --- | --- | --- |
| `scale-alpha-over-r` | `alpha/r` in place of `alpha/sqrt(r)` | every target where they differ |
| `scale-sqrt-r`, `scale-sqrt-alpha` | those values as scale | every target where they differ |
| `left-out` | the target has no adapter | every target |
| `twice`, `negated` | residual doubled, or with the wrong sign | every target |
| `h-bf16`, `residual-bf16` | that plane rounded to BF16 | every target |
| `swapped-gate-up` | the factors of `mlp.gate_proj` and `mlp.up_proj` exchanged | both targets |
| `transposed-down` | the transposed factors of `mlp.down_proj` at `mlp.up_proj` | both adapters |
| `next-layer` | factors and scale of the next layer | full |
| `b-from-other-layer` | `B` of another layer | full |
| `ranks-reversed` | rows of `A` in reverse order | full |
| `factors-bf16`, `a-bf16`, `b-bf16`, `a-tf32` | factors rounded to BF16, or `A` to 11 bits | full. `a-bf16` and `a-tf32` where the rounding moves `h` beyond both bounds, as in the NVFP4 check |
| `packed-input` | the adapter reads the activation after 8-bit quantization | the three MLP targets |
| `projection-skip` | output 0 | layer 26 `mlp.down_proj` |
| the names of section 4 | wrong weights, wrong activation format or an extra rounding | every projection and the output head |
| `codes-truncated`, `scale-128` | activation codes cut toward zero, or scaled by 128 instead of 127 | W4A8, every projection and the output head |
| `rope-bf16` | inverse frequencies rounded to BF16 | query and key of every local layer |
| `kv-unquantized` | the Q4 K/V cache left out | Q4 modes, attention of every global layer |
| `kv-quantized` | a Q4 K/V cache added | BF16 K/V, attention of every global layer |
| `one-head` | the first head's output is 0 | every attention place |
| `gate-silu` | SiLU in place of the sigmoid gate | every attention gate |
| `next-token` | the embedding of token `t+1` | first decoder input |
| `norm-scaled` | final norm times `1+2^-7` | final norm |
| `multiplier-bf16` | output multiplier 0.196289 in place of 0.196116 | logits |

**A missing layer step** is refused in two places. The grader requires exactly the registered files with their exact sizes. The verdict requires every place and every step of the coverage table, with its exact number of values.
A nonfinite operand or broken value stops the check.

## 7. Coverage

| Case | Rows | Positions checked in layers 0, 3, 37, 49, 51 |
| --- | --- | --- |
| short | 161 | 0-32, 129-161 |
| window | 2,367 | 2032-2064, 2335-2367 |
| long | 17,167 | 8192-8224, 16368-16400, 17135-17167 |
| image | 164 | 132-164 |
| video | 181 | 149-181 |
| tool | 729 | 697-729 |
| schema | 215 | 183-215 |

**All 52 layers** are checked with both adapters at positions 153-161 of `short`: three prompt rows and five one-token rows. Layers with `layer % 4 == 3` are global (no RoPE, all keys). The first decoder input, final norm, output head and logits are checked for every case.

## 8. What this check cannot see

- The vision tower, the draft model, batches, padding, a decoder that is not resident, merged adapters, and ranks above 16. The runs of section 1 cover the vision tower and the draft with their own rules.
- Defects in layers other than 0, 3, 37, 49 and 51 that appear only outside positions 153-161 of `short`.
- One extra BF16 rounding inside the attention sum or its scores. The attention bound is the worst case of the locked W4A8 check and grows with the number of keys. At about 17,000 keys it refuses neither BF16 partial sums nor BF16 softmax weights.
  **So the release gate also needs an accepted run of the FP64 attention test of the same backend, from the same source as this check:**
  `glimmer_attention_keeps_fp32_sums_on_cuda` on CUDA and `glimmer_attention_kernels` on MLX. Both run the product's attention on seeded operands of the model's shapes, up to 17,161 keys and more, with flat and with peaked weights,
  and must refuse partial sums and softmax weights in BF16.
  - On CUDA the test covers prompt rows, blocks of drafted rows and single rows, over BF16 K/V, the sliding window and packed Q4 K/V. It names the W4A8 mode, and BF16 and W4A16 take the same attention code.
  - On MLX it covers the prompt and decode kernels of the BF16 and INT4 builds over both K/V formats.
  - The gate needs the CUDA run for the NVFP4 check of `nvfp4_lora_layers_v1.md` too. That document is locked and cannot say so. NVFP4 shares the kernel of single and drafted rows with this test. Its prompt rows take another softmax function, which only the long-context probe of the NVFP4 check covers.
  - The test has neither an adapter nor real operands. BF16 scores before the softmax are not among its refused versions.
- Precision that is lost inside MLX's own matrix product of prompt rows, after it has received the FP32 factors (section 5). It may keep 10 fraction bits there. A kernel that kept only the 7 of BF16 could pass as well.
  The check of the factors covers the targets and cases of section 7 only.
- Projection rounding defects that change fewer values than the permitted count.
- Whether the prediction of section 4 would have required the refusal of a kind that is covered by the exception there. Its refusal was then observed with that adapter, and predicted only with the other.
- `alpha/r` at a rank 1 target. The results are identical. The full adapter covers it.
- How cuBLAS adds packed products. Section 3 assumes errors of at most `2U` per addition.
- How Apple's `matmul2d` adds 16 BF16 products on an M5. Section 3 assumes FP32 sums there, as the approved W4A16 check on MLX does.

## 9. Result, and what happens after a refusal

A component passes only if every step passes with both adapters, every broken version is refused as sections 4 to 6 say, and the captured and the plain run agree. The result names each kind that passes only by the exception of section 4. A completed run publishes its report whether it passes or not.

After a refusal the result stands and is published. Running the same source again does not change it. It closes in one of two ways: a defect in the native code is found, explained by the refused step, fixed and reviewed; or a new version of this document is reviewed and locked.
If the only failure is a broken version that was accepted, native code is not shown to be wrong, but the component does not pass either.
A run that stopped before it graded any value may be repeated, with the cause recorded.

## 10. History

- 2026-12-27: written and first locked in commit `c5e750de8`.
- 2026-12-27: joined with [lora_q8_draft_rules_v1.md](lora_q8_draft_rules_v1.md) and locked again. Only the text about drafting on MLX W4A8 in section 1 and this history changed. The method, bounds, rows and broken versions are the same, and so is every other locked file. No native run was graded with the first lock.
- 2026-12-27: changed after an independent review of the code, and locked again. **No native run was graded with this rule before these changes.**
  - Vision tower: a miss refuses only under the version of the limits that decided before. The code also refused v1 misses where v2 decides.
  - The release gate also needs the FP64 attention run of the same backend and source, for these four components and for the NVFP4 check (section 8).
  - An infinite activation scale of the output head is refused. The code read this FP16 value as BF16, where it looks finite.
  - MLX: the factors that both products multiply must be FP32 and equal (section 5).
  - No bound, count, row, case or broken version changed.
- 2026-12-27: added the exception of section 4 for a kind that only the other adapter had to refuse, and locked again. The owner approved it on this day, after run 52125771618 and before any run was graded with it. No bound, count, prediction, row, case or broken version changed.
  **Every component needs a new run under the new lock.** Run 52125771618 keeps its refusal under the version it ran with. Run 52123308664 (BF16, CUDA) was accepted under the old lock, so it is not evidence for this version either.
