# Muse Glimmer 1.5: Sensitivity Audit of Revised Pass Rules (SW-7710)

This report challenges the 15 replaced Glimmer pass limits (plus the Mac FP64 attention rounding limit) documented in [replaced_limits.md](replaced_limits.md) using saved historical failures, recorded passing runs, known-correct variants, and isolated defects.

- **Locked rules remain untouched:** `crates/llm/testdata/glimmer/pass_rules_v3.md`, `scripts/ci/glimmer_pass_rules.py`, `crates/llm/testdata/glimmer/lora_layers_v1.md`, `scripts/ci/glimmer_lora_layers.py`, and `crates/llm/testdata/glimmer/lora_layers_v1.lock.json` are preserved byte for byte.
- **Original verdicts are preserved:** every historical failure keeps `original_verdict: refused`. Later runs of later code never retroactively turn an old refusal into a pass.
- **Missing old tensors stay explicitly unverified:** whenever a historical run's raw tensors or per-step/per-layer captures are not archived locally, its verdict under the revised rule is recorded as `unverified_missing_tensors`.
- **Machine-checked fixture & tests:** [pass_rules_sensitivity_v1.json](../../../crates/llm/testdata/glimmer/pass_rules_sensitivity_v1.json), [glimmer_pass_rules_sensitivity.py](../../../scripts/ci/glimmer_pass_rules_sensitivity.py), and [test_glimmer_pass_rules_sensitivity.py](../../../scripts/tests/test_glimmer_pass_rules_sensitivity.py).

## 1. Arithmetic Bounds vs. Calibrated Limits

Every revised check falls into one of three limit-basis categories:

| Limit Basis | Revised Checks | What Decides the Threshold |
|---|---|---|
| `arithmetic_bound` | W4A8/W4A16 step checks (`glimmer-w4a8-steps-v2`, `glimmer-w4a16-steps-v1`), NVFP4 & BF16/INT4 LoRA layer checks (`nvfp4_lora_layers_v1`, `lora_layers_v1`), NVFP4 one-sided `2u` lean bound (`lean_limit`), Mac attention `6 * sigma` FP64 rounding (`step_limit.rs`), per-adapter LoRA coverage (`elsewhere()`) | Exact FP64 step arithmetic, IEEE 754 `U = 2^-24` rounding counts, tensor-core instruction shapes `(P, L)`, and operand-determined predicted shares. No measured native score enters the threshold. |
| `calibrated_limit` | Whole-model v1 -> v2 (8 permutation variants), MLX Q8 with LoRA drift Rule A (`0.1` rel RMSE, `0.005` cosine) | Empirical reference scatter across permutation variants or fixed serving-vs-reference fidelity thresholds. |
| `hybrid_calibrated_and_arithmetic` | Training v3 (BF16 calibrated over 199 variants + FP32 arithmetic `FP32_LIMIT = sqrt(19968/2)*10/2^16` + exact RoPE/dtype match), Draft v3 (199-variant calibrated worst-row/level + exact FP32 selector bound) | Both halves must pass; a calibrated pass cannot override an arithmetic refusal (as shown by refused runs `52146748293` and `52008581978`). |

## 2. Historical Replay Summary (Both Grading Rules)

All 7 required areas are replayed programmatically from `pass_rules_sensitivity_v1.json`:

| Area | Run ID | Original Verdict | Limit Basis | Old Rule | New Rule | Notes |
|---|---|---|---|---|---|---|
| `training_bf16_and_fp32` | 51353110466 | refused | hybrid | refused | `unverified_missing_tensors` | 25 v1 matrix rejections; old tensors absent. |
| `training_bf16_and_fp32` | 52146748293 | refused | hybrid | not_graded | refused | All v3 scores passed; RoPE tables differed (4096 B); fixed by `597c6b478`. |
| `training_bf16_and_fp32` | 52024330722 | accepted | hybrid | refused | accepted | MLX BF16 misses v1/v2 at layer 51 `v_proj` `lora_A`; passes v3 BF16 + FP32 (8.2%). |
| `training_bf16_and_fp32` | 52211577505 | accepted | hybrid | refused | accepted | CUDA BF16 misses v1/v2 at `grpo.kl[2]`; passes v3 BF16 + FP32 (5.9%). |
| `whole_models` | 51380485257 | refused | calibrated | refused | `unverified_missing_tensors` | CUDA W4A16 `tool.tap13` 1.0 > 0.693; old tensors absent. |
| `whole_models` | 51380674536 | refused | calibrated | refused | `unverified_missing_tensors` | CUDA W4A16 `short.tap37` 1.5 > 1.49995; old tensors absent. |
| `whole_models` | 51380369443 | refused | calibrated | refused | `unverified_missing_tensors` | CUDA Q8 LoRA `window.tap25` 1.5 > 1.273; cause unknown, old tensors absent. |
| `whole_models` | 52260357059 | accepted | calibrated | refused | accepted | CUDA W4A16 misses v1, passes v2. |
| `whole_models` | 52016278338 | refused | calibrated | refused | accepted (Rule A corrected) | MLX Q8 LoRA native `long.tap49` 0.1200/0.00721 > 0.1/0.005; FP32 ref 0.0805/0.00324 passes; native `image.projection` 0.0801 passes while FP32 ref 0.1223 failed first wording. |
| `layer_and_step_replacements` | 51697350084 | refused | arithmetic | refused | `unverified_missing_tensors` | CUDA W4A8 `window.tap37` 15.75 > 12.88; no per-step capture. |
| `layer_and_step_replacements` | 51770804616 | refused | arithmetic | refused | **refused** | MLX W4A8 attention BF16 rounding defect caught by BOTH v1 and step check. |
| `layer_and_step_replacements` | 51770808387 | refused | arithmetic | refused | **refused** | MLX W4A8 attention BF16 rounding defect caught by BOTH v1 and step check. |
| `layer_and_step_replacements` | 51960364235 | refused | arithmetic | refused | `unverified_missing_tensors` | MLX W4A16 `tool.tap49` 3.125 > 2.515; no per-step capture. |
| `layer_and_step_replacements` | 52010906059 | refused | arithmetic | refused | `unverified_missing_tensors` | CUDA BF16 LoRA `schema.logits` RMSE 0.2795 > 0.2536; no per-layer capture. |
| `layer_and_step_replacements` | 52016515444 | refused | arithmetic | refused | `unverified_missing_tensors` | MLX W4A8 `w4a8-q4kv` LoRA stays refused by runtime. |
| `layer_and_step_replacements` | 52206897637 | accepted | arithmetic | refused | accepted | CUDA NVFP4 `mixed-bf16kv` LoRA misses 16 fixed limits (0.543 > 0.10); passes arithmetic layer check. |
| `drafts` | 51350585999 | refused | hybrid | refused | `unverified_missing_tensors` | NVFP4 draft `block_hidden` 0.187 > 0.08; old tensors absent. |
| `drafts` | 52008581978 | refused | hybrid | not_graded | **refused** | MLX W4A16 draft passed both v3 scores; refused by exact FP32 selector bound (1.2x); fixed by `73b5d348b`. |
| `drafts` | 52219163336 | accepted | hybrid | refused | accepted | MLX BF16 draft misses 350 fixed limits; passes v3 (`3.5560 <= 3.6464`). |
| `drafts` | 52274450168 | accepted | hybrid | refused | accepted | CUDA BF16 draft misses 89 fixed limits; passes v3 (`1.0213 <= 1.0406`). |
| `nvfp4_bias` | 51795728747 | refused | arithmetic | refused | accepted (revised 2u lean) | Two real one-sided lean cases (`-0.164`, `-0.168` vs `0.125`); revised `2u` lean bound passes (`<= 0.26` of new limit); run 51798711932 passed all 45 cases. |
| `attention_rounding` | 51785482814 | accepted | arithmetic | accepted | `unverified_missing_tensors` | Old per-row tensors absent; synthetic FP32 vs BF16-sum tests verify `6 * sigma`. |
| `per_adapter_lora_coverage` | 52125771618 | refused | arithmetic | refused | `unverified_missing_tensors` | CUDA W4A16 predicted share `0.0538` vs `> 0.0566` required; old capture absent; new run `52247980526` passed. |

## 3. Preserved Numerical Boundary Examples

Verified in `test_glimmer_pass_rules_sensitivity.py`:

1. **v3 equality vs exceedance:** `score == limit` passes; `score == limit + 1e-12` refuses; exact unit with `-0.0` (zero numeric distance, changed bytes) refuses with `"infinite"`.
2. **Training FP32 boundary:** `FP32_LIMIT_PRINTED = 0.015245` vs exact `FP32_LIMIT = sqrt(19968/2) * 10 / 2^16 ~= 0.01524505837...`. A distance between the two constants passes and is recorded in `between_constants`; a distance above `FP32_LIMIT` refuses.
3. **NVFP4 one-sided lean boundary (`K = 4096`, `W4A16 = (16, 8)` and `K = 19968`, `W4A4 = (64, 1)`):** a justified `2u` truncation error inside `nvfp4_reach(..., include_lean=True)` passes the revised reach while failing the first-draft unbiased reach; biased accumulation beyond `reach` / `B` (e.g., BF16 partial sum) is rejected by both.
4. **Mac attention `6 * sigma` boundary:** FP32-accumulated attention output stays well below `6 * sigma`; injecting a `6.05 * sigma` bias or rounding partial sums / softmax weights to BF16 exceeds `6 * sigma` and is rejected.
5. **Per-adapter LoRA `required()` boundary (run `52125771618`):** with `permitted / total = 0.0283` (`2 * permitted / total = 0.0566`), `predicted = 0.0538` is NOT required (`2 * permitted >= predicted * total`), whereas `predicted = 0.0567` IS required (`2 * permitted < predicted * total`).
6. **MLX Q8 LoRA Rule A boundary:** `long.tap49` native `0.1200` / `0.00721` vs FP32 reference `0.0805` / `0.00324` (passes Rule A), while `image.projection` native `0.0801` passes and native `0.1001` refuses (restored check).

## 4. Remaining Exemptions: Scope and Actual Rejected Defect

| Exemption | Scope | Actual Rejected Defect | Enforcement |
|---|---|---|---|
| `lora-layers-elsewhere-cross-adapter` | One `(adapter, projection, row_group)` where `2*permitted >= predicted*total` | Any rounding defect accepted at even one place of that adapter, or lacking a required place on the other adapter | `glimmer_lora_layers.verdict` (`UNMET`) |
| `lora-layers-mlx-prompt-hidden` | MLX backend, `prompt rows` only | `a-bf16`, `a-tf32`, `b-bf16`, `factors-bf16`, `packed-input` remain strictly refused on MLX `one-token rows` and on all CUDA rows | `glimmer_lora_layers.loose()` |
| `lora-layers-rare-h-movement` | Individual places where LoRA `h` moves `<= 1.0` of both bounds (`far == 0`) | Rare adapter controls accepted where `far > 0`, or with zero required places across `(adapter, row_group)` | `glimmer_lora_layers.verdict` (`UNMET` + consistency check) |
| `mlx-q8-lora-rule-a-drift` | MLX `mlx_q8` with LoRA, logits/taps rel RMSE & cosine only | FP32 Q8 ref drift `> 0.1 / 0.005` on logits/taps; native vision projection drift `> 0.1 / 0.005`; native rel max `> 0.20`, KL, JS, NLL, and Q8 ref parity | `glimmer_adapted_q8.decisions` |
| `pass-rules-v3-report-only-controls` | Declared `None` controls in `glimmer_pass_rules.CONTROLS` | All required controls + any control caught by a discriminating old rule that v3 misses | `glimmer_pass_rules.validate` (`controls`, `old_rule`) |
| `step-and-layer-check-scope-boundary` | Vision tower (skipped by step/layer checks) and ~17k-key attention in step check | Vision tower errors above v1/v2 limits; BF16-rounded attention sums/weights above `6 * sigma` | Whole-model vision gate + `step_limit.rs` |
