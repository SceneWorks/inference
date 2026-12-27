# Glimmer LoRA: the Q8 drift limit on the Mac, and drafting limits without a v3 adapter campaign, v1

The owner approved both rules on 2026-12-27 ("Approve all four"), in these words. Rule A was corrected on the same day, and its first wording no longer applies:

- **A.** "Q8 with LoRA on the Mac: the 10% drift limit applies to the full-accuracy Q8 calculation (about 8%). The real run must still match its Q8 reference."
- **A, corrected.** "Text: apply the 10% limit to the full-accuracy calculation, where the highest value is 8.05%. Vision: keep the current check of the real run, which passes at 8.0% and 8.6%."
  The owner's answer was "Yes, make the Q8 rule change". The section "Why rule A was corrected" gives the reason.
- **B.** "LoRA with drafting on W4A8 (Q4 cache) and NVFP4 (BF16 cache): use the December 24 drafting limits. On NVFP4, also use the layer check you already approved for its LoRA part."

"December 24 drafting limits" are the locked v3 draft limits of [pass_rules_v3.md](pass_rules_v3.md), section 5.3.

**Both rules were chosen after the failures below.** They are not blind predictions. No measured value enters a formula or a limit, no limit changed its value, and every old miss stays published.
`pass_rules_v3.md` and `nvfp4_lora_layers_v1.md` are locked, and this document does not change them.

## A. Q8 drift with LoRA on MLX

**Scope:** backend `mlx`, build `mlx_q8`, with an adapter, with or without a draft model, and also with the kernels of an older Mac.
CUDA Q8, and Q8 without an adapter, keep their rules.

"Text" means the logits and every tap. "Vision" means the `projection` matrix of the image and of the video case, the output of the vision tower.

| Quantity | Limit | Before | Now |
| --- | --- | --- | --- |
| Logits and taps: native output against the adapted BF16 reference, relative RMSE and cosine distance | 0.1 and 0.005 | refuses | recorded and printed, never refuses |
| Logits and taps: FP32 output of the adapted Q8 reference against the same adapted BF16 reference, the same two metrics | 0.1 and 0.005 | not graded | refuses |
| Projections: native output against the adapted BF16 reference, the same two metrics | 0.1 and 0.005 | refuses | refuses |
| Projections: FP32 output of the adapted Q8 reference, the same two metrics | none | not graded | recorded and printed, never refuses |
| Every matrix: native output against the adapted BF16 reference, relative maximum error, KL, JS and NLL | as in `adapter_reference.md` | refuses | refuses |
| Every matrix: native output against its Q8 reference, with the whole-model limits (v1, or v2 when the request names them), v3 limits, exact adapter arithmetic and stable top tokens | unchanged | refuses | refuses |

- The FP32 output is the `shadow` plane of the sealed adapter reference. The BF16 side is the `primary` plane of the sealed adapted BF16 reference. Both are in every request already.
- All 44 matrices of the seven frozen cases count.
- The receipt field `q8_drift_limit` names the limited output for the logits, the taps and the projections. The release gate requires exactly this value for these rows and refuses it for all others.
  It also refuses the value of the first wording.
- `result.target.adapter_decisions.adapted_bf16_fidelity` of the receipt has both drifts of every matrix. `native_over_limit` lists each native value above 0.1 or 0.005,
  and `reference_over_limit` lists each FP32 value above them.

## B. LoRA with drafting where the adapter has no valid v3 limits

**Scope:** a request with an adapter **and** a draft model, for exactly these modes.

| Mode | Draft part | Adapter part |
| --- | --- | --- |
| `candle-cuda` `int4` `w4a8-q4kv` | v3 | the rules in force without drafting |
| `candle-cuda` `nvfp4` `mixed-bf16kv` | v3 | the layer check of [nvfp4_lora_layers_v1.md](nvfp4_lora_layers_v1.md), as without drafting |
| `mlx` `int4` `w4a8-q4kv` | v3 | the layer check of [lora_layers_v1.md](lora_layers_v1.md), as without drafting |

The v3 adapter campaigns of these two builds failed their own validation (runs 51682063651 and 51682066723), so v3 has no adapter limits for them.
The draft campaigns are valid: run 51682041501 for INT4 and run 51682044793 for NVFP4.

- `pass_rules` names exactly the `draft` limits. Naming adapter limits is refused before the run starts, and so is leaving the adapter out in any other mode.
- A request without `pass_rules` still faces the old fixed draft limits.
- The adapter comparison is not skipped because the draft has v3 limits. Only a layer check replaces it, on NVFP4 and on MLX W4A8.
- On NVFP4 the run is not accepted alone. Its receipt says `accepted: false` and `requires: glimmer-nvfp4-lora-layers-v1`. The release gate needs the accepted layer check from the
  same source, with the same adapter and with byte-identical logits of all seven cases. One layer check can serve the run with drafting and the run without.
  The v2 limits of the vision tower and the top-token check still refuse, as does the exact adapter arithmetic.
- On MLX W4A8 the same holds with the other check: the receipt says `requires: glimmer-lora-layers-v1`, and the release gate needs that check for MLX W4A8 with Q4 K/V. This mode has no v2 limits.
  Neither check can stand in for the other.
- The release gate accepts a run with drafting beside a layer check only if it names the v3 draft limits.
- A v3 draft refusal stands for the draft group of the build, as for every other run.

## Disclosure: what was known before the decision

**A.**

- Native MLX Q8 with LoRA, runs 52016278338 (adapter alone) and 52029214729 (with drafting): at `long.tap49`, row 0, the relative RMSE against BF16 was 0.1200 and the cosine distance 0.00721. Both exceed their limits. The v2 and v3 scores passed.
- The FP32 output of the Q8 reference gives 0.0805 and 0.00324 there.
- 4 of 8 valid rounding variants of the MLX Q8 reference exceed 0.1 too: 0.1013, 0.1428, 0.1135 and 0.1128.
- CUDA Q8 gives 0.0666 and passes its unchanged rule.
- Known before the correction: at `image.projection` the FP32 output of the Q8 reference gives 0.1223 and 0.00748. The native relative RMSE is 0.0801 at `image.projection` and 0.0861 at `video.projection`.
  The largest FP32 value of the logits and taps is the 0.0805 above.

**B.** All three runs had an adapter, a draft model and no v3 limits.

- CUDA W4A8 with Q4 K/V, run 52029249181: 10 misses of the old fixed draft limits.
- CUDA NVFP4 with BF16 K/V, run 52031438272: 88 misses of fixed limits. The first one reported (`selector_hidden`, 0.543) is really the LoRA residual of `layers.51.self_attn.v_proj`. Its bytes equal those of the
  run without drafting, 52029779544, which completed under the layer check rule.
- MLX W4A8 with Q4 K/V, run 52027437176: misses of the v1 whole-model limits, and 269 misses of the old fixed draft limits.

These runs keep their refusals. New runs decide.

## Why rule A was corrected

The first wording applied the limits to the FP32 output at every matrix. That refused every run, whatever the native run did.
A replay of the archived rows of runs 52016278338 and 52029214729 showed it: the FP32 output of the sealed Q8 reference itself exceeds the limits at one of the 44 matrices.
At `image.projection` its relative RMSE is 0.1223 and its cosine distance 0.00748. All 43 others pass.

- The adapter does not touch the vision tower. At `image.projection` the Q8 and BF16 reference planes equal those without an adapter, byte for byte.
- The FP32 output of the BF16 reference is already 0.1121 away from its BF16 output there, so most of this distance is BF16 rounding and not Q8.
- The native output of both projections is within the limits.

The owner corrected the rule on 2026-12-27, after seeing these values. It is not a blind prediction either.
For the projections the correction restores the check that was in force before rule A. For the logits and taps it keeps the first wording.
