# Glimmer pass rules v3: training, draft model, adapter layer witnesses

Status: **locked on 2026-12-24**, before any reference run of section 7 and before
any native result was graded with it. The owner approved writing these rules. An
independent reviewer checked the first draft and this version applies the findings.
Amendment 1 in section 1 changed one condition of section 10.2 on the same day and added a check of the controls.
Nothing here is in force yet. Until a rule below has passed its own validation, the
current limits stay in force and a native result that fails them stays refused.

This document replaces three rules only:

1. native BF16 training against `training_oracle.md`,
2. the DFlash2 draft body against `draft/reference.md`,
3. the adapter layer witnesses (the per-layer planes compared in `glimmer_native.py`).

It does not change the v2 limits for whole-model rows, the exact arithmetic
checks, or the Q8-versus-BF16 fidelity limits (relative RMSE 0.10, relative
maximum 0.20, cosine distance 0.005, KL, JS, NLL).

## 1. Disclosure

- The owner already knows that some native results fail the current limits. That
  is why these rules are being replaced, so this method is not blind to the fact
  of failure.
- The author did not open any native output, receipt, diagnostic or recorded
  finding about native misses. Three statements about native results appear in
  committed files the author had to read:
  - `NAMED` in `scripts/ci/glimmer_training_fp32.py` says which checks native BF16
    training failed: `grpo.kl[2]` and the second moment of the layer 51 `v_proj`
    `lora_A` factor, and names the gradient behind it.
  - `native_training.md` says one CUDA run had "all 25 matrix rejections".
  - The commit subjects of this branch mention draft and long-prompt fixes.
  None of these gave an error value.
- The coordinator who locked this document had already seen native results and their
  error values, also when deciding Amendment 1 below. The coordinator changed the status
  paragraph, this statement, the permission wording and the build condition in section 10.2, and
  added the control flag of Amendment 1 with its consequences. The coordinator changed no formula,
  unit, seed, control or limit.
- Because of the first statement, this method drops no training unit. Dropping
  the derived units (second moments, KL) has a good technical argument, but it would
  remove exactly the units known to fail. They stay graded.
- **The rules widen some current limits.** Section 8 says which and by how much.
- An independent reviewer asked for changes to the first version of this document
  (commit `efb222dd6`). This version contains them. The reviewer used reference data only.
- **Amendment 1, 2026-12-24.** It changes one condition of section 10.2 (b) and adds one published flag with its consequences. The first locked version
  (SHA-256 `0ab83bc3b51f43731158e1e678ce11d5dc24082a2b99220d86def50db7f333da`) said: "The binary is unchanged, proved
  by its hash." Every job builds in its own folder and that path is compiled into the binary, so equal hashes cannot
  be expected from two builds of the same source. The condition now compares what went into the build.
  The flag stands beside each control, for each half and each draft head: did the control change the output that it is
  compared with? That output is V0 for BF16 activations and S for FP32 activations, because S is the same run without the
  control. The flag is true when at least one value differs in every place the control should reach: each training
  objective, each draft case, or the adapter targets. A control with several separate edits has a place for each of them:
  each of the eight targets of `lora-negated` in the adapter witnesses, both planes of `one-channel`, and both factors of
  `gradient-negated`. In training, negating one target also changes the results at the others, so there the flag cannot show a partial `lora-negated`.
  The code instead refuses to build that control unless it edits all eight targets. No condition of section 9 reads the flag. A rehearsal
  publishes the same flag for its own real outputs, without any size, and fails when a required control has a false one.
  A false flag of a required control is repaired in one way only: the code is made to match the table entry of that control, and a
  new review checks it before any campaign of that kind starts. The table entry, the seeds and the limits do not change.
  A campaign starts only after a rehearsal of the same kind, build and mode has passed with the same code and the same version of
  this document. The code enforces that. A passed rehearsal on the first input also admits a campaign on the second input, and the time
  it projects is for the first input only. The review is a duty of the coordinator.
  The coordinator decided this before any limit campaign had run and before any native result had been graded with these
  rules. Only rehearsals had been started, and they compute no score. No formula, unit, seed, control, limit or ceiling
  changed, and neither did the permission for the second training input. A file cannot contain its own hash, so the new
  one is in `scripts/tests/test_glimmer_pass_rules.py` and in the message of the commit that made this change.

## 2. Words used here

- **S**: the reference computed with FP32 activations. **V0**: the sealed BF16
  reference. **Variant**: a correct reference that differs from V0 only in how it
  accumulates in FP32, chosen by a seed. A **permuted** variant changes only the order.
  A **structural** variant also changes how sums and functions are built up (section 3.3).
  V1..V8 are the existing ones, all permuted.
- **Unit**: one thing that is compared, such as one logit row or one gradient factor.
- **Refuse**: the rule says the implementation is not acceptable.
- **False refusal**: a correct implementation is refused.

Why a variant is a fair stand-in for a correct implementation: BF16 rounding is
about 65,000 times coarser than FP32 rounding. Any small FP32 difference, whatever
its cause, changes which values round up and which round down. After that the
error is set by BF16 rounding and not by the size of the first difference.
This is an argument, not a proof (confidence 75%). The structural variants test part of it. Section 9 says what follows if
it is wrong.

## 3. The common statistic

For a unit `u` and an output `x`, measure the error **against S**, not against V0:

    e = x_u - S_u
    d_max   = max |e_i|
    d_rmse  = sqrt(mean(e_i^2))
    c       = (x_u . S_u) / (S_u . S_u)        (c = 0 if S_u is all zero)
    d_dir   = sqrt(mean((x_u - c*S_u)^2))

`d_dir` is the part of the error that no rescaling of S explains. All three have the unit of
the output and grow linearly with a small error. If `S_u` is all zero, `d_dir` equals
`d_rmse`. Scalars use `d_max` only. Compute in FP64 with a compensated or pairwise sum.

`d_dir` is never larger than `d_rmse`, and it is **zero for a pure sign or scale error**. Those
errors are caught by `d_max` and `d_rmse` (section 4.5). `d_dir` replaces the cosine distance because that jumps
when a unit changes sign. The `grpo` gradient of layer 51 `mlp.gate_proj` `lora_B` nearly
cancels, and its `c` runs from 0.59 to 4.48 over V0..V8. A correct variant can therefore have
`c < 0` (about 4% under a normal fit to nine values). Its cosine distance would then be above 1,
although its error is no larger than that of the others.

Why S: v2 measures a native result against V0, so V0's own rounding error is in
every comparison and every limit. Against S, a variant and a native result are
measured in the same way and can be compared directly.

**Scale.** Set A is 32 variants. The natural error size of each unit and metric is

    s(u,m) = max( floor(u,m), sqrt( mean over a in A of d_m(a,u)^2 ) )

**Ratio.** `r(u,m) = d_m(x,u) / s(u,m)`. A correct output has ratios near 1.

**Score.** For a group `g` of units, `W_g(x) = max r(u,m)` over the units and
metrics in the group. One very wrong unit gives a large score. Averaging cannot
hide it.

**Exact units.** Where S, V0 and all of A have identical bytes, there is no error to scale. For such a
unit `r = 0` if `x` has the same bytes, and `r` is infinite if not. In the development data these are
`grpo.clamped[0]`, `grpo.clamped[1]`, `grpo.surrogate[0]` and `grpo.surrogate[1]`.

**Level.** Where a rule uses it, `L(x)` is the plain mean of `r(u,rmse)` over the
named units whose scale is above its floor and which are not exact units. It rises when everything is a little
too noisy, which no single unit would show.

**Limit.** Set B is `n` other variants. `T_g = max over b in B of W_g(b)`, and `T_L` is
the same for `L`. The rule refuses `x` when any score is above its limit
(`W_g(x) > T_g` or `L(x) > T_L`). Equality passes.

Worked example. In set A a gradient has RMSE errors whose root mean square is 0.002,
so `s = 0.002`. A native error of 0.007 gives a ratio of 3.5. If the worst ratio of
the worst variant in B was 5.6, this unit is within the limit. An error of 0.012
gives 6.0 and refuses the result, whatever the other units show.

### 3.1 False refusals

If a correct implementation behaves like one more variant, its score is equally
likely to take any rank among the `n + 1` scores. The chance that it exceeds the
largest of B is therefore at most `1/(n+1)` per score. No assumption about the
shape of the distribution or about independence of the units is needed: the maximum is
taken over all units inside each variant, so their number and correlation are
already counted. For `G` scores the total is at most `G/(n+1)`.

`T` comes from a finite sample, so the true rate could be higher. With 95%
confidence it is below the 95% point of a Beta(G, n+1-G) distribution:

| Rule | n | G | Expected rate, at most | 95% upper bound |
|---|---:|---:|---:|---:|
| Training, BF16 half | 199 | 4 | 2.0% | 3.9% |
| Draft | 199 | 2 | 1.0% | 2.4% |
| Adapter witnesses | 99 | 1 | 1.0% | 3.0% |

The bound holds for a native result that behaves like a draw from the **mixture** of the eight prefill
schedules. A native run uses one schedule. If that schedule is noisier than the average, its own rate can be higher.
The report gives the scores of B separately for each schedule.

The target is **at most 5% for the whole rule, for one build on one backend**.
Grading many builds adds up. There are roughly 2 training results, 7 distinct draft results and 14
adapter results. The sum of the bounds says how likely it is at most that at least one correct result is refused:

- **25%**, if training costs only its BF16 half (2 x 2% + 7 x 1% + 14 x 1%);
- **31%**, at the upper training estimate of 5% (2 x 5% + 7 x 1% + 14 x 1%).

Section 10 says what happens after a refusal.

**The v2 whole-model rule is not fixed here.** With each development variant held out in turn, the
unchanged v2 rule refused 4 of 24 correct adapter variants (17%, 95% interval 5% to 37%, treating the 24 as
independent). That rule still applies to the whole-model rows of every adapter build, so its refusals come on top.

Nine existing variants could not support this. With eight others to compare with,
the rate can only be bounded at 11%, and the 95% bound is 31%. Many more
variants are affordable because each one is cheap (section 7).

### 3.2 Fixed handling of bad values

- A missing file, wrong extent, or any NaN or infinity in a native output refuses it.
- An all-zero native unit whose S is not zero refuses it. If both are zero the
  three distances are zero.
- A missing or nonfinite value in S or V0 invalidates the reference campaign.
- **A variant is refused outright** if its output is incomplete or nonfinite, if it leaves the sampled support
  (training), if it fails `check_math` (training), or if it fails `verify_witnesses` (adapters). It is not skipped or
  replaced. In A this makes the scale undefined and the rule fails. In B its scores are infinite, so `T` is above its
  ceiling and the rule fails. In D it counts as one refusal. In F the rule fails.
- Every unit counts. No unit may be excluded after this document is locked.
- For every scale the report gives the share of `s^2` that comes from the largest single variant in A. An even
  spread would give 3%. The nine development variants give a median of 21% and a largest value of 69% (an even spread would give 11%).
  This is information and not a condition.

### 3.3 Seeds and variant sets

| Set | Seeds | Kind | Use |
|---|---|---|---|
| Development | V0, 1–8, and their controls | permuted | Chose this method. Never used for `s`, `T` or validation |
| A | 1001–1032 | permuted | Scale `s` |
| B | 2001–2199 (adapters: 2001–2099) | permuted | Limit `T` |
| D1 | 3001–3016 | permuted | Validation of false refusals |
| D2 | 3101–3132 | structural | Validation of false refusals |
| F | 4001–4032 | permuted, FP32 activations | Validation of the FP32 half (training only) |
| Confirmation | 5001 and up (section 10.2) | as above | Second input, only after a refusal |

A seed enters the permutation key as today:
`SHA-256("{seed}/{path}/{kind}/{index}")`. Forward runs of the 30B model also vary the prefill
schedule. New seeds reuse the eight existing schedules through
`schedule = (seed - 1) mod 8 + 1`. Training and draft runs have no chunking.

**A structural variant** keeps the permutation of its seed and also does all of the following:

1. It splits every contracted dimension, after permuting it, into `n = 4 * 2^((seed-3101) mod 4)` contiguous tiles, so
   4, 8, 16 or 32. Tile sizes differ by at most one, larger tiles first. A dimension shorter than `n` gets one tile per element. Each
   tile is summed by the usual operation. The tile results are then added one after another in FP32, in tile order. In training
   the same applies to the sums of the backward pass.
2. It computes softmax, sigmoid and SiLU from an explicit FP32 `exp`: `exp(x - max(x))` divided by its sum,
   `1/(1 + exp(-x))`, and `x/(1 + exp(-x))`.
3. It computes the RMS norm as `x / sqrt(mean + eps)`, where the reference multiplies by a reciprocal square root.
4. It uses attention query tiles of 32 rows. The draft has at most 16 query rows, so this changes nothing there.

BF16 rounding points stay where they are. They are part of the specification: an implementation that rounds
somewhere else is not a correct variant. **Fused multiply-add stays untested.** No set varies it.

## 4. Rule 1: training

The rule has two halves. **Both must pass.**

### 4.1 Why two halves

Existing data from the development set, each variant held out in turn:

- The v2 rule refuses 7 of 8 correct variants (0 to 8 of 175 units over the
  limit, worst excess 3.3 times). The true rate is at least 53% with 95% confidence.
- The control `rope-bf16` is about as far from S as a correct variant: its mean
  ratio is 1.00, against 0.90 to 1.07 for correct variants. v2 rejects it through
  6 units, which is also what v2 does to correct variants. In BF16 arithmetic no
  honest rule can separate them.

So a BF16 comparison with a low false-refusal rate cannot reject every control that
v2 rejects. The existing FP32 mode can. It runs the same trainer with FP32
activations. BF16 rounding, the noise that hides the defect, is then absent.

### 4.2 BF16 half

Units are the 175 units of `glimmer_variants_artifact.units`, unchanged. Updates are
compared as `updated - initial`. Four scores:

| Score | Units | Metrics |
|---|---|---|
| `rows` | 17 logit rows (15 `sft.logits`, `grpo.logits`, `grpo.base`) | 3 |
| `factors` | 128 factor units (gradient, m, v, update; 16 factors; 2 objectives) | 3 |
| `scalars` | 30 scalars | `d_max` |
| `level` | 17 logit rows and 32 gradients | mean of `d_rmse` ratios |

Floors, with `f = 32 * 2^-23`: for rows and factors `f * max|S_u|` for all three metrics. For scalars `f * max(1, |S|)`, but `f * |S|` for the fields
`norm` and `clip_scale`.

One scalar error can be near zero by luck, so scalars of one field (for example the
four `grpo.kl`) share a scale: the root mean square of their `s` values. Only
scalars whose own unfloored `s` is above the floor join the pool. The others keep the floor. The
separate limit for scalars exists because KL is quadratic in the logit error and has a long tail.
It must not loosen the limits of the gradients.

The unchanged `check_math` must also pass. It recomputes all 126 derived units (losses,
policy terms, norms, moments, updates) from the result's own logits and gradients.

The BF16 run must also show that it does in FP32 what the specification says is FP32. The native proof records the dtype of:

- the RoPE cosine and sine tables,
- the accumulators of every RMS norm,
- the attention scores, before and after softmax,
- the LoRA branch, from `A.x` to the residual before it is added to the base.

All must be FP32. For a sum inside one fused kernel, the record names the kernel and the dtype it accumulates in. The run also
writes its RoPE cosine and sine tables, and their bytes must equal those of the FP32 run of the same binary on the same
backend. A missing record, another dtype or a different byte refuses the result.

### 4.3 FP32 half

The native trainer runs in the existing `fp32-diagnostic` mode. For every one of the
175 units and each metric:

    d_m(x32, u) <= max( floor(u,m), 0.015245 * s(u,m) )

`s` is the **BF16** scale of section 4.2. `0.015245 = 2^-16 * sqrt(19968/2) * 10` is the
existing constant, derived in `glimmer_training_fp32.py`, unchanged. `2^-16` is the ratio of the two
roundoffs, `sqrt(19968/2)` allows for random accumulation over the widest sum, and **10 is an allowance for kernel differences**.
Nobody measured the 10. An exact unit must have identical bytes here too. `check_math` must pass
on this output too, and so must the mode's dtype witness (FP32 activations, BF16 weights).

There are two changes from the existing diagnostic. The scale uses 32 variants
instead of the single sample V0. And the middle verdict "unexplained" now refuses.
That document said the middle range needs FP32 variants before a conclusion. Sets F
and D supply them.

`T` is not used here on purpose. In FP32 the argument of section 2 fails: the size of the error depends on
the kernel, and a Metal kernel need not behave like a permuted PyTorch kernel. A
limit from PyTorch variants alone would be too tight.

### 4.4 Controls

Each control runs once with BF16 and once with FP32 activations.

| Control | Must be refused by |
|---|---|
| `rope-bf16`: rotary frequencies rounded to BF16 | FP32 half |
| `lora-scale`: `alpha/r` instead of `alpha/sqrt(r)` | FP32 half |
| `gate-detached`: no gradient through the attention gate | both halves |
| `lora-negated`: the LoRA residual is subtracted at all eight targets | both halves |
| `gradient-negated` (localized): the gradients of layer 0 `k_proj` `lora_A` and `lora_B` change sign before the norm and the clip | both halves |
| `position-gap`: every token after the first is one position later | FP32 half |
| `projection-skip`: layer 26 `mlp.down_proj` output set to zero | both halves |
| `one-head` (localized): layer 26, head 7 of 32 set to zero before `o_proj` | FP32 half |
| `split-sum`: each projection sums two halves, each rounded to BF16 | report only, BF16 |
| `split-sum-one`: the same in layer 26 only | report only, BF16 |

`gradient-negated` uses the well-conditioned gradients with the largest spread, so it is the hardest sign error to see
outside the one unit that cancels.

`rope-bf16`, `lora-scale` and `gate-detached` also exist as BF16 development runs. Their FP32 runs are new,
and the other controls are new in both. A uniform shift of all positions is not a useful
control: rotary attention depends only on position differences.

The two `split-sum` controls measure the blind spot in section 4.5. Their result is
published either way.

A control run may stop because it leaves the sampled support. The native proof would also refuse that. The stopped
objective is recorded as missing, and the control must be refused on the units of the other objective.

### 4.5 What it detects

Expected limits, from the development variants. They are estimates, not the
final numbers. T is the median of a lognormal fit to nine values.

| Score | Held-out scores of V0..V8 | Expected T (5%–95%) |
|---|---|---|
| `rows` | 1.2–3.8 | 4.4 (3.7–5.8) |
| `factors` | 2.0–4.2 | 5.7 (4.9–7.1) |
| `scalars` | 0.6–4.4 | 12 (8–22) |
| `level` | 0.90–1.07 | 1.15 (1.11–1.21) |

The development controls score, for `rows` / `factors` / `level`: `gate-detached` 1.8 / 33 / 4.2,
`lora-scale` 1.4 / 7.9 / 1.34, `rope-bf16` 1.7 / 4.3 / 1.00. The BF16 half should therefore refuse the
first two and accept the third.

Smallest relative error in one unit (RMSE of the error over RMS of the unit) that is refused:

| Unit | BF16 half | FP32 half |
|---|---|---|
| Logit row | 1%–5% | 0.004%–0.02% |
| Layer 51 gradient | 7%–43% for 19 of 20 | 0.02%–0.12% for 19 of 20 |
| Layer 0 gradient | 28%–53% | 0.08%–0.14% |
| `grpo` gradient of layer 51 `mlp.gate_proj` `lora_B` | about 920% | 2.5% |

The last unit is nearly zero in S through cancellation. BF16 rounding alone
changes it by more than its own size.

Synthetic edits of single gradients in the development variants, at T = 5 and T = 7:
a sign flip of the largest element is refused in 288 of 288 cases at both values. Changing the sign of a whole
gradient, or setting it to zero, is refused in 279 of 288 at both values. The nine misses are one unit, the one that cancels, in nine variants.
Setting the largest `lora_B` output row to zero is refused in 144 and 135 of 144. Setting the
first 1% of rows to zero is refused in only 68 and 65 of 144, because those rows are often small.

**Sign errors.** Changing the sign of a unit gives a relative error of 2. The BF16 limit is at most 0.53 for every gradient except the one
that cancels, and at most 0.94 at the ceiling of section 9, so `d_rmse` refuses the error although `d_dir` is zero. For the unit that
cancels, the BF16 half accepts a changed sign. The FP32 half refuses it there too, because its limit is 0.025.

It **cannot** detect:

- a defect that exists only in the BF16 path (a wrong rounding point or a BF16
  kernel) and stays below the BF16 column above. The FP32 half never runs that path. **The report must state in its summary that
  BF16-only kernels are covered only to the BF16 column of this table;**
- a defect that changes FP32 results by less than about 1.5% of the BF16 noise;
- a KL error below 3.8e-6 in the FP32 half, where the floor decides. The four KL
  values in S are 6e-7 to 2.5e-6. A wrong KL formula is caught by `check_math` only above that
  same absolute error;
- a sign change of the `grpo` gradient of layer 51 `mlp.gate_proj` `lora_B` that exists only in the BF16 path;
- anything outside one optimizer step, 169 tokens and the 16 trained factors.

### 4.6 False refusals

BF16 half: at most 2.0% expected, 3.9% at 95% confidence. FP32 half: there are no FP32
variants yet, so there is no measured rate. Theory puts correct accumulation orders
at about 0.0002 to 0.002 of the BF16 scale, 10 to 100 times below the limit. If all
32 variants of set F pass, the 95% bound from the count alone is 9%. The margin,
which will be published, is the better evidence. Set D runs in both modes and tests the two halves together. The whole-rule estimate is 2% to 5%.

### 4.7 Candidates compared

| Candidate | False refusal in development data | Verdict |
|---|---|---|
| v2, every unit | 7 of 8 | Current rule. Too many separate tests |
| v2, up to `k` units may fail | needs `k = 8` to pass all eight | Rejected. One very wrong unit would pass, and so would `rope-bf16` with 6 |
| v2 limits times a common factor | needs a factor of 3.3 | Rejected. The factor is set by one KL scalar (`grpo.kl[0]`, V5) and would loosen all gradients |
| Worst ratio to S in four groups | 2% by design | Works, but accepts `rope-bf16` |
| **Worst ratio to S plus FP32 half** | 2% to 5% | **Recommended** |

## 5. Rule 2: draft model

### 5.1 Current state

`LIMITS` in `glimmer_draft_reference_formats.py` holds fixed constants (for example
0.08 relative RMSE for a layer). They were chosen before any run and not derived from
reference spread. **No draft variants exist, and no FP32 shadow of the draft exists.**
`glimmer_variants.py` supports only the kinds `bf16`, `quant`, `adapter` and `training`. So nothing in this section has
been checked against draft data. The false-refusal guarantee does not depend on
that. The detection claims do.

### 5.2 Rule

Units are all 1,991 floating-point rows of the 201 matrices in the three existing cases.
Each row keeps its own scale. Two scores: `worst`, over all rows and three metrics, and
`level`, over all rows. Floors use `2^-9`, half the spacing of BF16 numbers just above 1:
`2^-9 * max|S_u|` for `d_max`, and `2^-9 * rms(S_u)` for `d_rmse` and `d_dir`. The floor matters for
rows that are exact in every variant, such as the raw embeddings of the BF16 build.

Three existing checks stay, with the old logit limits taken out:

- the native candidate IDs are the top 16 of the native logits;
- an ID that differs from the reference lies within twice the largest logit error of that row from the reference cutoff. This follows from the first
  check by arithmetic, so it refuses no correct result;
- `compare_actual_selector` recomputes the selector table for the native IDs from `SelectorCodebooks` and checks the axes. It is called unchanged.

### 5.3 Reference runs

Permute the inner dimension of every projection (`fc`, attention, MLP, convolution kernel
projection, target head), of every RMS norm, of both attention products with
their softmax, and of the selector product. The convolution itself is a sum of two products
and is not permuted.

**Selector scores.** The score table has one entry for each pair of candidate IDs. Two runs with different IDs
would fill the same position with scores of different tokens. IDs change easily: in the sealed references the margin at the candidate cutoff is often exactly zero.
So S, every variant and every control compute `selector_scores` at the sealed `candidate_ids` of V0, both for the previous token (the anchor, then
the row before) and for the next token. The native proof already writes this table beside its own one. The
IDs that a variant would have chosen itself are recorded and not graded.

The FP32 shadow S keeps stored weights as they are, including the BF16 rounding of decoded INT4
weights, which belongs to the weight format. It keeps the BF16 tap inputs, which are exact. It
removes the BF16 rounding of projection outputs, convolution outputs, the attention
output, norms, residual sums and embeddings.

Four draft bodies are needed. The sealed hashes show that the KV mode does not change the draft, and that BF16 and Candle Q8 give
identical bytes. W4A16 and W4A8 have identical bytes in all matrices except `raw_logits`, `candidate_ids` and `selector_scores`, in all
three cases. So one body run serves both, followed by both target heads.

| Body run | Heads | Covers |
|---|---|---|
| `bf16` | 1 | `bf16` on both backends, `candle_q8` |
| `int4` | 2 (W4A16, W4A8) | both W4A16 modes and both W4A8 modes, both backends |
| `nvfp4` | 1 | both NVFP4 modes |
| `mlx_q8` | 1 | `mlx_q8`. Its embedding and head are stored as affine Q8, so it cannot share the BF16 run |

Each head gets its own `s` and `T` over all 1,991 rows, so there are five sets of limits. The
child must first reproduce the sealed V0 bytes through the same code path that produces the variants. If no
sealed `mlx_q8` draft reference exists when the campaign starts, it is produced first by the existing workflow.

### 5.4 Controls

| Control | Required |
|---|---|
| `rope-bf16` | yes |
| `block-position`: block positions one too high, context unchanged | yes |
| `context-row`: context row `p` uses the tap of row `p-1` (row 0 keeps its own) | yes |
| `projection-skip`: layer 2 `mlp.down_proj` output set to zero | yes |
| `no-previous-row`: layer 3 `mlp_conv` drops the previous-row term | yes |
| `one-head` (localized): layer 2, head 7 of 32 set to zero before `o_proj` | yes |
| `conv-group`: layer 4 `attention_conv`, one group of 16 of 6,656 features uses its neighbor's coefficients | report only |
| `window`: context window one row short | report only |

The draft does not quantize its KV cache, so that control does not apply. The two report-only
controls show where detection ends.

### 5.5 Expected result

The nearest existing data are the adapted whole-model rows: 294 rows per build, nine
variants, three builds. With the same statistic the held-out scores are 2.0 to 3.6, and the
expected limit for n = 199 is 3.3 to 3.9 (up to 4.5). The draft has seven times
more rows, so expect T between 3.5 and 5.5 (confidence 65%).

The smallest error that is refused is T times the natural spread of that row. The rule therefore becomes tight
where the reference is precise, such as keys and values of the context, and looser in
late layers and in logits. For a row that only carries one BF16 rounding the limit is
about 1%, against 2.5% to 8% now. The spread in later draft layers is unknown. If it is 1%
the limit is about 4%, half of today's 0.08. If it is above 2% the limit is wider than today's.

It **cannot** detect a defect smaller than T times the spread in every row it touches, or anything
about real target taps, since the taps are synthetic. There is no FP32 half, because no native FP32
draft mode exists. If `one-head` is not refused, the rule fails, and a native FP32
draft mode is the next step to propose.

### 5.6 Candidates compared

| Candidate | Evidence | Verdict |
|---|---|---|
| Fixed constants | No derivation. Same limit for a row with one rounding and a row after five layers | Current rule |
| v2 formula per matrix from V1..V8 | On the 44 matrices of the adapted model, held-out correct variants are refused in 1 of 8, 2 of 8 and 1 of 8 cases for three builds. The draft has 201 matrices | Rejected |
| **Worst ratio to S, plus level** | At most 1.0% by design | **Recommended** |

## 6. Rule 3: adapter layer witnesses

### 6.1 Current state

The proof stores four planes (`input`, `base`, `residual`, `adapted`) for eight projections, for row 0
of the `short` case. It makes two kinds of check:

- `verify_witnesses` recomputes `residual` and `adapted` from the native input and the
  exact factor bytes, with a derived FP32 error bound. **This stays unchanged.** It is the sharp
  test of LoRA arithmetic.
- `compare_native_matrix` compares each plane with the sealed adapter reference. It borrows the draft's fixed
  constants: `layer` for three planes, `selector` (0.10, 0.18, 0.008) for the residual. **This is
  what v3 replaces.** None of these is a Q8-versus-BF16 fidelity limit. The selector value 0.10 only happens to equal one.

No variant exists for the witnesses. The adapter variant runs did not store them, and the sealed
reference has no FP32 shadow of them.

The fixed residual limit has a structural flaw. For the rank-one targets, the residual row is one number (`A.x`) times a fixed
vector. If `A.x` is small through cancellation, its relative error is large even
in a correct run. Using row 0 of the layer 49 tap as a stand-in for the real layer 51 inputs, `A.x` differs
from S by up to 19% for BF16 and by 81% to 390% for INT4 `v_proj` across correct variants. The
limit is 10%. The stand-in is not the real input, so this shows the mechanism and not a count of refusals.

### 6.2 Rule

Units are the 16 `input` and `base` planes: two planes for eight projections. One score, `worst`, over 16 units and three metrics.
Scales are per plane. Floors are those of section 5.2. Set B has 99 variants.

`residual` and `adapted` are decided **only** by `verify_witnesses`, which recomputes both. Their
distances to S are published and decide nothing. A limit on the residual from the spread of variants would be close to useless for the reason
in section 6.1, and an error in either plane that matters is one that `verify_witnesses` sees.

A result passes if `verify_witnesses` passes and `worst` is within its limit. The four W4A8 variant runs made for v2 failed their own checks and
were not used here. W4A8 needs its own new runs like every other mode.

`level` is not used. All layer 51 planes share one upstream row, so their mean carries little more
than one of them.

### 6.3 Reference runs

One run for each of the nine build and mode pairs, only on the `short` case, capturing the
witnesses for S and for every variant. No two can be merged: the layer 0 planes agree
between the KV modes of one build, and between BF16 and Candle Q8, but the sealed layer 51 planes differ between all nine. V0 must reproduce the sealed witness bytes, and the S logits must
reproduce the sealed shadow bytes.

### 6.4 Controls

| Control | Must be refused by |
|---|---|
| `lora-scale`: `alpha/r` for the rank 2 target | `verify_witnesses` |
| `lora-skip`: no residual at `51.mlp.down_proj` | `verify_witnesses` |
| `lora-negated`: the residual is subtracted at all eight targets | `verify_witnesses` |
| `projection-skip`: layer 26 `mlp.down_proj` output set to zero | comparison |
| `wrong-row`: witnesses taken from row 1 | comparison |
| `one-channel` (localized): in `51.mlp.down_proj`, the output channel with the largest `abs(S)` is zero in `base` and is carried into `adapted` | comparison |
| `one-head`: layer 50, head 7 of 32 set to zero before `o_proj` | report only |
| `kv-unquantized` (Q4 KV modes) | either, but only if the old rule's refusal counts (section 9) |

`verify_witnesses` judges a control as if it were a native output, from the control's own input and the exact factor bytes.

`rope-bf16` and position errors are **not** controls here. Row 0 sees only itself, at position 0. No rotary, mask or window
error can change it. The whole-model v2 rows cover those defects and reject `rope-bf16` in all seven
adapter runs that passed their own checks.

### 6.5 Expected result

From the nearest existing rows, T should be 3.1 to 4.4 for n = 99 (confidence 65%).

| Plane | Now (relative RMSE) | Expected under v3 |
|---|---|---|
| Layer 0 input and base | 8% | about 1% |
| Layer 51 input, BF16 and Candle Q8 | 8% | about 7%–8% (spread near 2%) |
| Layer 51 input, INT4 W4A16 | 8% | about 16% (spread near 4%) |
| Residual and adapted | 10% and 8% | not limited. `verify_witnesses` decides |

The current rule measures from V0 and v3 measures from S, so the columns are close
but not identical quantities.

It **cannot** detect an error in the stored `residual` that is smaller than the FP32 error bound of `verify_witnesses`. It cannot detect rotary, mask, window or position errors, errors only in rows after the first, or an upstream defect whose effect on row 0
at layer 51 is below the limit. Those belong to the whole-model rows.

### 6.6 Candidates compared

| Candidate | Verdict |
|---|---|
| Fixed constants from the draft | Current rule. Too wide at layer 0 and unrelated to cancellation at layer 51 |
| Exact check only, drop the comparison | Rejected. A wrong upstream input or base projection would pass |
| v2 formula per plane | Rejected. 32 separate tests from nine samples, the same weakness as in training |
| **Exact check plus worst ratio to S** | **Recommended** |

## 7. New reference runs and GPU time

Past runs on the Windows RTX PRO 6000 cards give the basis. The training variant run did 12 roles in
135 s including the load, about 8 s per role. The sealed draft runs took 24 to 66 s,
mostly load. Adapted variant runs averaged 6 to 27 s per pass over all seven cases, and `short` is
one of the smallest.

| Campaign | Runs and seeds | Outputs | Estimate |
|---|---|---:|---|
| Training | S, V0. BF16: A 1001–1032, B 2001–2199, D1 3001–3016, D2 3101–3132, 10 controls. FP32: D1, D2, F 4001–4032, 8 controls | 379 | 75 min (50–110) |
| Draft, 4 bodies | each S, V0, A 1001–1032, B 2001–2199, D1, D2, 8 controls | 289 each | 1–2.5 h in total |
| Adapter witnesses, 9 builds | each S, V0, A 1001–1032, B 2001–2099, D1, D2, 7 controls (8 in Q4 KV modes) | 188–189 each | 3–8 h in total |

Total: about 5 to 12 GPU hours on one card (confidence 65%). A structural variant takes up to four times as long as a permuted one;
this factor is a guess and is included in the upper ends. Split runs so that each
stays under the 14,400 s deadline. The CPU time of the report comes on top. The current pure Python
report spends about as long per training role as the GPU, so use vectorized FP64.

A confirmation (section 10.2) costs the same again, but only for the build concerned: about 1 to 2 h for training, 15 to 40 min for one draft body, and 20 to 55 min for one adapter build.

Raw rows for all variants would take about 6 GB for training and 18 GB per draft build. Publish raw rows for S,
V0, all controls and the first eight seeds of each of A, B, D1, D2 and F. For the rest publish the per-unit
errors and the SHA-256 of the raw output. This is weaker than v2, where every raw row can be recomputed. An
auditor can rerun any seed and must get the same hash.

Native runs needed: training in both modes on both backends, once each at the graded commit. The draft
and adapter proofs already write every row these rules read.

## 8. How the new limits compare with the current ones

- **Training, BF16 half: wider.** For the rows, the new RMSE limit (from S) is 1.2 to 2.3 times
  the v2 limit (from V0), median 1.9. For factors it is 1.6 to 3.2 times, median 2.5. For scalars it is 2.4
  to 12 times, median 3.7. These use the expected T. At the ceilings of section 9 the rows are up to 5.2 times, the factors
  up to 5.7 times and the scalars up to 30 times. v2 has no counterpart of `d_dir`. The cosine limit is gone.
- **Training, FP32 half: new and far tighter.** It is about 300 times tighter than the BF16
  half for rows and 370 times for factors. A native result has never been required to pass it.
- **Draft: tighter for early planes, unknown for late ones.** The reference report publishes the ratio of
  new to old limit for every matrix before any native result is graded.
- **Adapter witnesses:** tighter at layer 0, about equal at layer 51 for BF16 and Q8, about twice as wide for
  INT4. The limits of `residual` and `adapted` are removed. For them `verify_witnesses` alone decides.

## 9. Validation, and what happens on failure

Compute `s` from A, then `T` from B, then freeze both in a sealed limits artifact. Only then read D, F and the
controls. A rule is **valid** for a build when all of these hold:

1. **False refusals.** V0 is not refused, and at most 3 of the 48 variants of D1 and D2 together are refused. The D2 criterion is part of this: more than 3 refusals among
   the 32 structural variants fail the rule whatever D1 shows, and with `k` refusals in D1 at most `3 - k` are allowed in D2. For training, a seed is
   refused if its BF16 output fails the BF16 half **or** its FP32 output fails the FP32 half.
2. Every required control is refused by the half, halves or check named for it.
3. **The old rule.** The old rule is applied to the raw outputs of D and of all controls, with its own reference and limits. If it accepts at least 46 of the 48
   variants of D, then every control it refuses must also be refused by the new rule, including the report-only
   controls. A refusal by either half, by the comparison or by `verify_witnesses` counts. If it accepts fewer than 46, its refusals say nothing
   about a control. The report then states "old rule not discriminating", lists the controls that only the old rule refused, and condition 3 does not apply.
4. Training only: all 32 variants of set F pass the FP32 half.
5. No limit is above its ceiling. Training: 10 for `rows` and `factors`, 30 for `scalars`. Draft and adapters: 8 for `worst`.
   `level`: 1.5. A larger T means that the variants are too scattered for the rule to mean anything.

For training the v2 rule will very probably be "not discriminating", because it refused 7 of 8 development variants.
The controls that v2 refused in the development data are all required controls here, so condition 2 still covers them.

**Power of condition 1.** The chance that the rule fails, from binomial counts that treat the seeds as independent:

| True refusal rate | 48 variants, same rate in D1 and D2 | D2 at this rate, D1 at 2% | More than 3 in D2 alone |
|---|---:|---:|---:|
| 2% | 1.5% | 1.5% | 0.4% |
| 5% | 22% | 12% | 7% |
| 10% | 72% | 47% | 40% |
| 20% | 99% | 93% | 91% |
| 30% | over 99% | over 99% | over 99% |

So the test finds a structural refusal rate of 20% reliably and one of 10% only about half the time. No refusals in 48 bound the rate at 6%, and 3 in 48
bound it at 15% (95% confidence). For all 15 sets of limits together, a sound rule fails condition 1 somewhere with a chance of about 3%.

**Controls that may not be refused.** If one of these is accepted, the rule fails for that build. These are the author's estimates of the chance that each is refused:

| Rule | Control | Refused |
|---|---|---:|
| Training | `projection-skip` in the BF16 half | 90% |
| Training | `lora-negated` in the BF16 half | 95% |
| Training | `one-head`, `position-gap` in the FP32 half | 97% |
| Draft | `one-head` | 75% |
| Draft | `rope-bf16` | 90% |
| Adapters | `projection-skip` | 75%, lowest for INT4 |
| Adapters | `kv-unquantized`, if the old rule refuses it | 60% |

The other required controls change a graded unit directly and should be refused with a chance above 97%.

If any condition fails, the rule has failed for that build. The report says so in its first line and
publishes all numbers. **Nobody changes a seed, limit, ceiling, control or unit, or
adds variants, to make it pass.** The old rule stays in force for that build. A new
method needs a new version of this document with new seeds and a new review. A
crash or a lost lease before any score is computed may be repeated with the same seeds.

If the argument in section 2 is wrong and native kernels are noisier than PyTorch permutations, correct native
code will be refused more often than stated. The `level` score would show this first. The
remedy is evidence from the reference side, such as variants on another kernel, and not a wider limit.

## 10. Grading native results

### 10.1 Order of work

1. Lock this document, implement it, run the reference campaigns and seal the limits artifacts.
   No native output is read during these steps.
2. Before grading, commit a list of native runs: for every build and backend, the run IDs and
   the output hashes to be graded, and the hash of each binary. The same commit holds the second inputs of section 10.2. All complete runs at the chosen commit are listed.
   One refused run refuses that build, even if another passes.
3. Grade once and publish every score, limit, and unit over a limit, also for passes.
   Publish the verdict of the old rule beside it.
4. Regrade every earlier pass in these three areas under v3. An earlier pass that v3 refuses becomes
   a refusal. An earlier refusal that v3 accepts is reported as "accepted under
   v3, refused under the old rule", with the units concerned.
5. Regrading needs the original raw bytes and must match the recorded hash. Training rows never left
   the host. If they are gone, the run is repeated. An earlier training pass
   also needs the FP32 half, the dtype record and the RoPE tables of section 4.2 before it counts. A binary that cannot
   take the second input cannot use section 10.2 (b).
6. **A refusal stands.** Repeating the run does not change it. Only section 10.2 closes it.

### 10.2 After a refusal

There are two ways to close a refusal:

**(a) Fix.** Someone finds a defect in the code and fixes it. Then every build that uses that code is graded again, including builds that passed.

**(b) One confirmation on the second input.** All of these must hold:

- Every exceeded score is at most `1.5 * T`.
- The refusal comes only from scores that have a `T`. A failed FP32 half, `check_math`, `verify_witnesses`, dtype record, RoPE table, candidate check, selector check or
  exact unit cannot be confirmed, because sampling noise in `T` cannot explain it. Only (a) closes it.
- The build inputs are unchanged, proved by hashes of: every source file that the test binary compiles (crate, vendor and Cargo source trees, build
  scripts, kernels and included data), `Cargo.lock`, the toolchain and compiler versions including CUDA or Metal, features, profile, target, and
  build-relevant environment variables. The binary hashes of both runs are still recorded and published. A run whose build inputs cannot be shown
  equal fails the confirmation. The binary must therefore accept the second input from the start.
  The GPU driver and the CUDA run-time libraries are recorded beside the build inputs and are not compared.
- The second input has its own S, V0, A, B, D and controls, with the same `n`, ceilings and conditions as section 9. Its limits are sealed before the
  native confirmation run starts. The inputs and seeds are committed before any grading, so running this reference campaign only when it is needed leaves nothing to choose.
- **Every** score passes on the second input, not only the one that was exceeded. Training must pass both halves.

This is allowed once for each build and backend. The report publishes both results as **"refused, then confirmed"**, never as a plain pass. A second refusal
is final, and then only (a) closes it. If the second campaign fails its own validation, the refusal also stands.

The cost of (b): a defect that lifts scores to just above `T` gets a second chance. A defect that lifts any score above `1.5 * T` does not.

Seeds of the second campaign, where structural variants use the tile formula of section 3.3 unchanged:

| Set | Seeds |
|---|---|
| A | 5001–5032 |
| B | 5101–5299 (adapters: 5101–5199) |
| D1 | 5301–5316 |
| D2 | 5401–5432 |
| F (training) | 5501–5532 |

The second inputs are fixed here. Hashes are SHA-256 of the token IDs written in decimal and joined by commas.

- **Training.** Let `t` be `input_ids` followed by `forced_ids` of case `schema` in `reference_inputs.json`. The sequence is `[200000] + t[43:212]` (Python slice), 170 tokens, hash
  `e429c24d305a8a2518050989930a34851de4247b67c9a6254f8d8342c93442ab`. Loss mask (155 zeros, 15 ones), GRPO prefix of 159 tokens,
  rewards, ratios, initial factors, optimizer and seed 20260902 stay the same. The existing function `actions` picks the four sampled IDs from the V0 and S policies on this input. If it finds
  fewer than four, (b) is not available for training. The input is synthetic. The existing grant covers only the first input. **Locking
  this document does not extend it.** (b) is available for training only if the owner's permission for this input is
  recorded before the first native result is graded. Without it a training refusal closes only by (a).
- **Draft.** The three cases keep their context lengths, block rows and depths. The anchors become 1133 (`short`), 6304 (`budget`) and 200022 (`window`). The tap formula becomes
  `((19*p + 29*layer + 11*f + (p*f) mod 89) mod 257 - 128) / 128`.
- **Adapter witnesses.** The case is `short` without its first two prompt tokens: `input_ids[2:]` (154 tokens) and the same `forced_ids`, hash of both together
  `49c54e490549bfe12e518477ed5a362febf495acdd65f4c610e5d4d833aaf05d`. Row 0 is then token 15651 instead of the
  beginning-of-text token. Another existing case would not help, because all seven begin with the same tokens and row 0 sees only itself. The witness is again row 0.

### 10.3 Release evidence

Release evidence has a separate rule. `glimmer_source_closure.py` requires the proof's source to equal the current
source under `crates` and `scripts`. Adding this document and its implementation changes both. Regrading gives an early answer, but
the release proofs must still run again at the final commit.

## 11. Implementation without touching sealed files

The sealed references bind their producer files. Editing one retires the artifact. These must not
change: every file in the `CLOSURE` lists of `glimmer_reference.py`, `glimmer_quant_reference.py`,
`glimmer_draft_reference.py`, `glimmer_adapter_reference.py`, `glimmer_training_reference.py` and
`glimmer_variants_artifact.py`, plus `glimmer_quant_native.py`. The lists include the three
`*_reference_formats.py` files, `check_model_inference_policy.py`, `training_oracle.md`,
`adapter_reference.md` and `draft/reference.md`.

- Add new modules only: a grader, a controller, a guarded child and a new
  workflow file. The child imports `Order`, `Variant` and the reference classes and subclasses them.
  `build()` accepts only V1..V8, so the child has its own constructor for new seeds, structural variants and controls.
- The draft class hard-codes `.bfloat16()`. The child wraps it to remove the activation roundings for
  S, and proves the wrapper by reproducing V0 through the same path.
- `real-weights.yml` gets one new profile and job. The text blocks that existing references hash
  (their input field, job, queue lines and `validate-selection`) stay byte-identical. The training route
  reads its queue lines by position, so new queue lines go after them.
- `LIMITS` stays in the draft formats file, because the sealed manifests contain it. The native proof
  calls the new grader instead of `compare_native_matrix`, and calls the old one only for the side-by-side report.
- The new grader has its own candidate membership check (section 5.2). It cannot call `compare_candidates`, because that function applies the old logit limits through
  `compare_native_matrix` before it looks at any ID. It calls `compare_actual_selector` unchanged, because that function uses no old limit.
- The second training input needs its own contract module. `glimmer_training_contract.py` is sealed and accepts only the first input.
- This new file is in no reference closure. `training_oracle.md`, `draft/reference.md` and
  `adapter_reference.md` cannot point to it without retiring their artifacts. `native_training.md` and
  `native_qualification.md` can.

## 12. Evidence used

Development data, reference runs only:

- Training variants: run 51492216748, sealed reference 51250600832.
- Sealed adapter references, for the hashes of the `input` and `base` planes: 51250596694, 51250686365, 51250690306, 51250693924, 51250697618,
  51250701377, 51250705973, 51311637970 and 51333626167.
- Adapter variants: 51492252964 (BF16), 51492229073 (INT4 W4A16 Q4 KV) and 51492244808 (Candle
  Q8) were analyzed row by row, with sealed references 51250596694, 51250690306 and 51311637970.
  Only the published control verdicts were read from 51492233135, 51492236946, 51492240866 and 51492248907.
- Sealed draft references, for geometry and hashes: 51250630527, 51250634437, 51250638279, 51250642177,
  51250649854, 51250654127, 51250658209 and 51310185771.

New runs that validate the rules: none exist yet. They are the campaigns of section 7, with the seeds of section 3.3,
and, only after a refusal, those of section 10.2.
