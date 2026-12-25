# Glimmer NVFP4 with LoRA and BF16 K/V: check of every layer on its own inputs, v1

Status: **draft for independent review**. It is not locked and nothing here is in force.
No native result may be graded with it before an independent review, a lock (commit and SHA-256 of
this file) and a passed reference run (section 9).

It covers one component: LoRA adapters on the NVFP4 build in mode `mixed-bf16kv`, Candle CUDA.
MLX does not run this build. `pass_rules_v3.md` is locked and this document does not change it.

## 1. What it replaces, and disclosure

The v3 campaign for this component (campaign 11, run 51682066723) rejected the sampled limits: the
`projection-skip` control scored 3.13 against a limit of 4.12. The older rule refuses all 48 valid
reference variants. Neither rule can grade this component.

This check replaces that comparison of eight adapter targets with the reference's own output. These stay in force:

- the exact adapter arithmetic check (`verify_witnesses`),
- the v2 whole-model limits for this mode, and the vision tower limits,
- the Q8-versus-BF16 fidelity limits.

What the author knew when writing:

- **No native value for LoRA on NVFP4 `mixed-bf16kv`.** The author has seen none.
- The outcome of the reference campaign above, and its reference operands.
- Two truncated lines in `quant_native.md` about native W4A8 results *without* an adapter: misses at
  `tap37`, with "15.7" in one line and "17.75" in the other. That is another build.
- A comment in `llama.rs`: a GPU probe (run 51650171823) found that the W4A4 product of a row keeps its bits
  at each of 16 row places.

No tolerance below uses any of these. Every tolerance follows from the number of roundings, with the
stated assumptions and refusal probabilities.

## 2. Method

The native test runs its ordinary frozen cases with an adapter and copies the operands of each step. A
separate PyTorch process evaluates each step in FP64 **on the native operands**. So an error in one step
cannot hide behind scatter from earlier layers, and that scatter cannot refuse a correct step.

Notation: `u = 2^-24`, `g(n) = nu/(1-nu)`, `bf16()` rounds once with ties to even, `y` is the FP64 result and `B` the bound
on the FP32 error. A native BF16 value `a` passes only if `bf16(y-B) <= a <= bf16(y+B)`.

The check reuses these steps of the W4A8 step check (`quant_native.md`, "Candle W4A8 step check on identical inputs") with the same bounds:

- RMSNorm, query scale, RoPE, sigmoid gate, SiLU gate, residual sums, layer output,
- final norm and logits,
- the byte equalities: each layer's input equals the previous layer's output, captured taps equal the
  whole-model taps, and image and video rows equal the `projection` rows.

Four things differ: the products (section 3), the adapter (section 4), attention (section 5) and the row groups below.

**Row groups.** Prompt rows and one-token rows use different native kernels. Every span that contains both is split
where the forced tokens begin, and each part is graded alone. Otherwise a defect in five one-token rows could stay under the
rounding count of a 32-row span. A *place* below means one case, layer, step and row group.

## 3. NVFP4 products

| | `q k v gate o`, embedding, head | `mlp.gate`, `mlp.up`, `mlp.down` |
| --- | --- | --- |
| Format | W4A16 | W4A4 |
| Weight | E2M1 code x E4M3 block scale | the same |
| Activation | native BF16 value | E2M1 code x E4M3 block scale, packed at run time |
| Factor after the sum | weight scale | weight scale x input scale |
| Bits of one product | 14 | 12 |

Differences from W4A8:

- The decoded weight is exact and is never rounded to BF16. The W4A8 control "weights not rounded" has no meaning here.
- Every product is exact in FP32. Only the `K-1` additions and at most three roundings for forming and applying the factor remain.
- There is no K/V packing in this mode.

**Exact steps.** These must be equal byte for byte:

- W4A4 activation codes, block scales and the input scale, against the sealed `nvfp4_input` on the native input. Both sides
  use only correctly rounded FP32 operations in the same order, so no tolerance applies.
- The weight operands: the published tensors of that layer and projection.
- The embedding, `bf16(code * fl32(block * global))`. The RMSNorm bound then applies to its norm.

**Worst case.** `B = factor * (g(K+4) * sum(abs(p)) + K*2^-126)`, with `p` the exact products.

**Rounding count.** The worst case is loose (median half-width on random operands: 2.6 BF16 steps at 4,096 inputs, 6.6 at 6,656 and 30 at 19,968). So the check
also counts the values that differ from `bf16(y)`, as the W4A8 check does. The method and assumptions are unchanged:
mean-zero rounding errors, Azuma's inequality, column order unrelated to the products, then Chebyshev and Chernoff to `1e-12` if values round independently. Only the factor changes, from one rounding to three:

    reach = u * (4*sqrt(K-1)*(abs(y)+norm(p)) + 3*abs(y))

The distance to a rounding midpoint is likewise reduced by `3u*abs(y)`.

Offline, random operands, shares of all values:

| Inputs | Permitted | Correct | Sum rounded to BF16 | BF16 partial sums |
| --- | --- | --- | --- | --- |
| 4,096 W4A16 | 3.3% | 0.01% | 25.5% | 64.8% |
| 6,656 W4A16 | 4.4% | 0.02% | 25.6% | 71.1% |
| 6,656 W4A4 | 4.4% | 0.03% | 26.4% | 70.9% |
| 19,968 W4A4 | 6.1% | 0.02% | 25.7% | 81.5% |
| 19,968 W4A4, strong cancellation | 34.8% | 0.24% | 26.1% | 96.8% |

The smallest places hold 768 values (`k_proj` or `v_proj`, three rows). In 200 draws the permitted count was at most 58, correct code
changed at most 2 values and the rounded sum changed at least 174.

## 4. The adapter

For factors `A` (rank x inputs) and `B` (outputs x rank), native code computes

    h        = A x                      FP32, x is the BF16 input before any packing
    residual = (B h) * alpha/sqrt(r)    FP32
    adapted  = bf16(fl32(base + residual))

`base` is the BF16 projection output of section 3. The check needs all of `x`, `h`, `base`, `residual` and `adapted`.

1. **`base`** passes the checks of section 3.
2. **`h`** lies within `9*u*sqrt(2K)*(1+g(2K))*sum(abs(a*x)) + K*2^-126` of the FP64 product with the published `A`.
   At most `2K` roundings occur (products and sums, fused or not), each at most `u*(1+g(2K))*sum(abs(a*x))`. If each has mean zero given the
   earlier ones, Azuma's inequality gives a refusal probability of at most `2*exp(-40.5) = 5e-18` per value, for any summation order.
3. **`h` and `residual` are really FP32.** Among the nonzero values of a place, at most half may be exactly representable in BF16. A correct FP32 value is
   so by chance about once in 65,536. This test is needed: the bound in step 2 alone missed a BF16-rounded `h` in 17 of 40 places.
4. **`residual`** lies within `scale*g(r+2)*sum(abs(b*h)) + 2^-126` of the FP64 product of the published `B`, the **native** `h` and
   `alpha/sqrt(r)`. This is a worst case. It counts `r` product and sum roundings, the rounded scale and the scale product.
5. **`adapted`** equals `bf16(fl32(base+residual))` bit for bit.
6. **Routing.** Every target in the adapter file produces these planes for every row. No other projection produces any. The
   value that enters the next step equals `adapted`, or `base` where there is no adapter, byte for byte.

Steps 2 and 4 use the factors that the file stores for that layer and target. So another layer's factors, or another target's, fail directly.

### Two adapters

| | Fixture | Full |
| --- | --- | --- |
| Source | `peft/nvfp4`, already sealed | new file, generated once |
| Targets | 8, in layers 0 and 51 | all 416 (8 in each of 52 layers) |
| Rank, alpha | rank 1, but rank 2 at layer 0 `gate_proj` | rank 2, alpha 2 everywhere |
| Cases | all seven | `short`, positions 153-161 |

The fixture alone is not enough:

- 50 layers have no adapter, so it can't test their routing.
- `alpha/r` equals `alpha/sqrt(r)` at rank 1. Only one of its eight targets can show that error.
- Its factors are multiples of 1/1024 and exact in BF16. Factors rounded to BF16 would give the same bits.

The full adapter's values come from a SHA-256 counter stream with the seed text `glimmer-nvfp4-lora-layers-v1`, layer, target, factor and block number. Each
24-bit integer `n` gives `(n/2^23 - 1) * 15/1024`, stored as FP32. The amplitude is the fixture's. The file holds about 50 MiB. Its SHA-256 is committed with the code before the reference run. The generator
refuses to write it unless every factor differs from every other and at least 99% of the values are not representable in BF16.

## 5. Attention

**Weakness of the W4A8 bound.** It allows `g(2N+4)` for the two sums over `N` keys. That grows with `N`. On random operands
its median half-width reaches 2.5 BF16 steps at 17,167 keys, where it refuses none of the BF16 weights, BF16 64-key sums or BF16 numerators.

**Bound here.** With exact softmax weights `p`, `m = sum(p*abs(v))` and score error `e = g(131)*sum(abs(q*k))/sqrt(128)` as in W4A8:

    d = expm1(e + 2u*(below + 2e) + 2*(4u+2u) + 4u)      per key; below = largest score - score
    s = sum(p*d)
    z = 9*sqrt(2N)*u*(1+g(2N))
    B = (sum(p*d*abs(v-y)) + (1+s)*z*(m+abs(y))) / (1-s-z) + 4u*abs(y) + N*2^-126

- Score and exponential errors stay worst case. They do not grow with `N`. `d` allows two exponentials per weight, because the one-token kernel
  rescales each 64-key chunk, and the reciprocal multiplication that the prompt path uses.
- `v-y` appears because an error shared by all weights cancels in the division.
- `z` is Azuma's bound for up to `2N` roundings of each sum, for any order. It assumes rounding errors with mean zero given the earlier ones,
  as the approved W4A8 projection rule does. It does not assume that the outputs are independent: the refusal probabilities are simply added.

No checker code exists yet. The author measured these formulas offline with scratch scripts and CPU PyTorch, without a model, and left out the factor `1+g(2N)` (at most 0.2%).
The operands are random and their values share a mean. Shares are of refused values, new bound / W4A8 bound:

| Keys | Half-width, BF16 steps | BF16 weights | BF16 64-key sums | BF16 running sum | BF16 numerator | BF16 sum of weights |
| --- | --- | --- | --- | --- | --- | --- |
| 161 | 0.03 / 0.12 | 16% / 10% | 21% / 14% | 30% / 24% | 21% / 15% | 28% / 22% |
| 2,048 | 0.05 / 0.23 | 14% / 4% | 12% / 3% | 63% / 53% | 18% / 8% | 53% / 42% |
| 8,192 | 0.08 / 0.60 | 9% / 0.1% | 8% / 0.1% | 87% / 74% | 15% / 0.3% | 98% / 93% |
| 17,167 | 0.09 / 1.10 | 7% / 0% | 5% / 0% | 94% / 83% | 16% / 0% | 100% / 98% |

The correct FP32 result and a 64-key chunk kernel were never refused. BF16 scores were refused on 55% to 58% of values at every key count.

**Strong range.** The bound refuses all these defects from 161 to 17,167 keys *when a query spreads its weight over many keys*. When one key takes nearly all
the weight, the output is that key's value whatever the precision. In that test every defect was refused on 0.02% of values or fewer. Real heads can do this, so long
contexts also need the probe.

### Long-context probe

One extra native test calls the production attention code on prescribed operands, with 32 query heads, 2 key heads and no model weights. It covers the prompt path with its
static cache, and the one-token kernel with 1 and 8 rows. Queries are zero, so every key gets the same weight.

- **Exact part**, `N` = 128, 2,048, 8,192 and 16,384 keys. Values are integers from -127 to 127. Every weight and partial sum is exact in FP32, so the output must equal
  `bf16(mean)` **bit for bit**, in any summation order. BF16 64-key sums changed 23% to 49% of values offline, a BF16 running sum 17% to 93%, and one missing key 84% to 98%.
- **Uneven part**, `N` = 2,039 and 17,167. Values lie between 1 and 2, so nothing cancels, and the bound above applies. `1/N` and `N` are not BF16 values. At 17,167 keys this
  refused BF16 weights on 17% of values, a BF16 numerator on 11% and a BF16 sum of weights on 100%.

The local window (2,048 keys) is tested with the cache holding 2,367 rows. The exact part then also tests both window ends.
The probe says nothing about scores, because its queries are zero. The real operands cover them at every length.

## 6. Coverage

| Case | Rows | Positions checked in layers 0, 3, 37, 49, 51 |
| --- | --- | --- |
| short | 161 | 0-32, 129-161 |
| window | 2,367 | 2032-2064, 2335-2367 |
| long | 17,167 | 8192-8224, 16368-16400, 17135-17167 |
| image | 164 | 132-164 |
| video | 181 | 149-181 |
| tool | 729 | 697-729 |
| schema | 215 | 183-215 |

**All 52 layers** are checked with both adapters at positions 153-161 of `short`: three prompt rows and five one-token rows. The full adapter uses only these rows.
Layers with `layer % 4 == 3` are global (no RoPE, all keys). The others use a 2,048-key window and RoPE.

Correct code is refused with probability below `3e-9` over both adapters, under the stated assumptions: 2,312 rounding counts at `1e-12`, and about 10.5 million attention
values with two sums each at `5e-18`. If the values of a rounding count are not independent, the `1e-12` does not hold; the W4A8 check has the same limit.

## 7. Broken versions that must be refused

Each is the sealed step with one defect, run on the same operands in the same process. Each must have at least one refused value in **every** place listed. The run fails if one place refuses none.
A nonfinite value is an error, not a refusal.

**Adapter**

| Broken version | Where it must be refused |
| --- | --- |
| Scale `alpha/r` | full: all 416 targets; fixture: layer 0 `gate_proj` |
| Adapter left out of one target | each target of both adapters, one at a time |
| Adapter left out of one layer | each layer, full |
| Factors of the next layer (51 uses 0) | all 416 targets, full |
| Only `B` from the next layer | all 416 targets, full |
| Swapped factors: `mlp.gate` and `mlp.up` exchanged | both targets, every layer, full |
| Swapped factors: `up` uses `transpose(B)` and `transpose(A)` of `down` | every layer, full |
| Swapped rank rows of `A` | all 416 targets, full |
| Residual added twice, or negated | every target of both |
| Adapter fed the packed activation | the three MLP targets, both |
| `h`, or the residual, rounded to BF16 | every target of both |
| Factors rounded to BF16 | all 416 targets, full |
| Residual added to a target without an adapter | layer 1 `down_proj`, fixture |

A plain exchange of `A` and `B` has the wrong shape and must be refused when the adapter loads. A Rust test covers it. The table holds the versions whose shapes fit.

**Model steps**

| Broken version | Where it must be refused |
| --- | --- |
| RoPE inverse frequencies rounded to BF16 | queries and keys, every local layer |
| Projection output zero (`projection-skip`) | layer 26 `down_proj`, short |
| One attention head zero | every attention place |
| Activation codes truncated; block scale of the next block; input scale doubled | every W4A4 place |
| Weight scale left out | every projection place |
| Sum, or partial sums over 256 inputs, rounded to BF16 | rounding count, every projection place |
| BF16 scores; BF16 running sum | every attention place |
| BF16 weights, 64-key sums, numerator, sum of weights | attention at `short` and `window`; the probe at 17,167 keys, except 64-key sums: exact part |
| Window one key short | probe |
| Next token's embedding; final norm times `1+2^-7`; output multiplier in BF16 | first input; final norm; logits |

Offline results on random operands with rank 2 factors, five draws of each target (40 places of eight rows): scale `alpha/r`, factors of another layer, only `B` of another layer, swapped rank rows, doubled residual, BF16 residual, BF16
factors and a left-out adapter were each refused in 40 of 40. The BF16 RoPE frequencies were refused on 33% of values at 153-161 and 65% at 17135-17167.
On the reference's real operands of the fixture, `alpha/r` changed every residual value of layer 0 `gate_proj` and nothing at the seven rank 1 targets.

## 8. What this check cannot see

- `alpha/r` at a rank 1 target, and BF16 factors when the factors are already BF16 values. The results are identical, so these are not defects there. The full adapter covers both.
- Defects in layers other than 0, 3, 37, 49 and 51 that appear only outside positions 153-161 of `short`.
- Projection rounding defects that change fewer values than the permitted count.
- BF16 attention weights, 64-key sums, numerators or sums of weights on real operands at more than 2,367 keys, if the heads concentrate. The run reports these shares. The probe tests the same code on other operands.
- Rounding errors that all lean one way. The bounds with Azuma's inequality assume that they don't.
- The vision tower, batches, padding, verification blocks, draft models, sequential residency, the packed K/V modes, merged adapters and ranks above 2.
- A capture that takes another code path. Capture splits the joint query and key normalization into separate steps. So the same job also runs each adapter
  **without** capture, and its logits and taps must equal the captured run's byte for byte. A Rust test already compares the two normalizations bit for bit.

## 9. Reference run

One job on the CUDA box, before any native run is graded. It uses the PyTorch reference only.

1. The adapted PyTorch reference runs the seven cases with the fixture and `short` with the full adapter, and exports the operands of section 10.
2. The sealed FP32 steps are graded on those operands. **Nothing may be refused.**
3. Every broken version is graded. **Each must be refused in every place of section 7.**
4. The probe's arithmetic runs in PyTorch: the correct result must pass and its broken versions must be refused.

The run publishes, for each place, the number of values refused, the rounding counts beside the permitted counts, the median bound in BF16 steps, and the ratio of residual to base for each target.

**Time: 10 to 25 minutes of one GPU**, confidence 60%. In campaign 11 one adapted pass over all seven cases took 3 to 49 seconds. Loading, hashing and FP64 grading take the rest. No part of this new job has been timed.

The run happens **once**. If a correct step is refused or a broken version is accepted, the check is rejected as written. No bound, position, seed or control changes. The next step is a new version with a new review.
The run may be repeated only if it stopped before it wrote any graded value, for a cause outside the check. The receipt records that.

## 10. What native code must export

For each selected layer and row, in the native dtype and without changing an operand:

- every step output that the W4A8 step check saves, with all earlier rows of `k_rope` and `v`,
- `base` (BF16), `h` (FP32), `residual` (FP32) and `adapted` (BF16) of each adapted target. Today both native paths return `base`, `residual` and `adapted`. **`h` is new** in both,
- W4A4 codes, block scales and factors of the three MLP projections (`capture_pack` saves them today),
- embedding rows, final norm, logits, whole-model taps and media rows,
- which product path and attention path each row used. Capture must leave the production choice in place, except for the normalization named in section 8,
- SHA-256 of the adapter file, the plan, every captured file, the source commit and the checkpoint files.

Computed sizes:

| Capture | Size |
| --- | --- |
| Fixture, seven cases | 864 MiB |
| Full adapter, `short` | 278 MiB |

These are two tests in one job, because one test may save at most 1 GiB. The probe should save less than 100 MiB.

The job needs the locked SHA-256 of this file and the passed receipt of section 9 with the same checker code. It refuses to start without them.
**Time: 20 to 45 minutes**, confidence 50%, including the build. This is not measured.

## 11. Result, and what happens after a refusal

The component passes only if every step passes with both adapters, the probe passes, every broken version is refused in its places **on the native operands**, and all exact equalities hold. The rules of section 1 that stay in force must pass too.

After a refusal:

1. The result stands and is published with its place, the native value, the bound and the count. Running it again does not change it.
2. It closes in one of two ways: a defect in the native code is found, explained by the refused step, fixed and reviewed; or a new version of this document is reviewed and locked.
3. After a fix, the whole check runs again on the new source, with both adapters and the probe. Results of the old source do not carry over.
4. If the only failure is a broken version that was accepted, native code is not shown to be wrong, but the component does not pass either.
5. There is no second-input confirmation, because no limit here comes from a sample.

A run that stopped before it graded any value may be repeated, with the cause recorded.
