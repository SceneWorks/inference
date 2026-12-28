# Glimmer NVFP4 with LoRA and BF16 K/V: check of every layer on its own inputs, v1

Status: **second draft**, never locked. The first draft (last commit `14c50622f`) was revised after independent reviews of commits `14aef3c59` and `5a1dec61e` and after the owner's decision in section 1.
The second draft follows a failed measurement: see "What changed after the first accumulation test" in section 3.
An independent review of its commit `42332418d` asked for five changes before the lock. They are in this text: see "What changed after the second accumulation test" in section 8.
It is in force only once `nvfp4_lora_layers_v1.lock.json` holds the hashes of this document and its code, and the reference run of section 9 has passed.
Until then no native result may be graded with it.

It covers one component: LoRA adapters on the NVFP4 build in mode `mixed-bf16kv`, Candle CUDA.
MLX does not run this build. `pass_rules_v3.md` is locked and this document does not change it.

The code is `scripts/ci/glimmer_nvfp4_lora.py` (tables, adapter file, verdict), `glimmer_nvfp4_lora_steps.py` (arithmetic),
`glimmer_nvfp4_lora_model.py` (reference child) and `glimmer_nvfp4_lora_reference.py` (controller).

## 1. What it replaces, and disclosure

The v3 campaign for this component (campaign 11, run 51682066723) rejected the sampled limits: the
`projection-skip` control scored 3.13 against a limit of 4.12. The older rule refuses all 48 valid
reference variants. Neither rule can grade this component.

This check replaces that comparison of eight adapter targets with the reference's own output. The exact adapter
arithmetic check (`verify_witnesses`) stays in force.

**Decision of the owner, 2026-12-25: "Use the layer check".** For LoRA on NVFP4 with BF16 K/V, this check decides instead of the v2 whole-model limits.

- The decision covers this one mode only: build `nvfp4`, mode `mixed-bf16kv`, with an adapter. Every other mode, and this mode without an adapter, keeps its limits.
- Misses against the v2 whole-model limits (taps and logits) are still computed and reported. They no longer refuse the component.
- The generation checks and the top-token check still have to pass. The top-token check: where the reference's lead over the second token is more than twice the v2 limit
  of the largest logit difference, native code must choose the same token.
- The v2 limits of the vision tower output (`projection` rows) still decide, because this check does not see the tower.
- The decision was made before this document was locked and before the reference run. No native value of this mode had been seen by the author.

The independent reviewer points out that the v2 limits refused 4 of 24 correct adapter variants, so they can refuse correct code.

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

Notation: `u = 2^-24`, so one FP32 rounding to nearest has a relative error of at most `u` and one truncation less than `2u`. `g(n) = nu/(1-nu)`, `bf16()` rounds once with ties to even, `fl32()` rounds once to FP32, `y` is the FP64
result and `B` the bound on the FP32 error. A native BF16 value `a` passes only if `bf16(y-B) <= a <= bf16(y+B)`.

The check reuses these steps of the W4A8 step check (`quant_native.md`, "Candle W4A8 step check on identical inputs") with the same bounds:

- RMSNorm, query scale, RoPE, sigmoid gate, SiLU gate, residual sums, layer output,
- final norm and logits,
- each layer's input equals the previous layer's output, and image and video rows equal the `projection` rows, byte for byte.

Four things differ: the products (section 3), the adapter (section 4), attention (section 5) and the row groups below.

**Row groups.** Prompt rows and one-token rows use different native kernels. Every span that contains both is split
where the forced tokens begin, and each part is graded alone. The final norm and the output head are split in the same way: the last
prompt row, then the one-token rows. Otherwise a defect in five one-token rows could stay under the
rounding count of a 32-row span. A *place* below means one adapter, case, layer (or embedding, or head) and row group.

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

- W4A4 activation codes and block scales, against the sealed `nvfp4_input` on the native input. Both sides
  use only correctly rounded FP32 operations in the same order, so no tolerance applies.
- The weight scale and the input scale that each W4A4 product used, against the checkpoint.

The published weights enter through the FP64 product, so a wrong weight tensor fails there.

**Embedding.** `bf16(fl32(code * fl32(block * global)))`. The RMSNorm bound then applies to its norm.

**Worst case.** `B = factor * (g(2(K+4)) * sum(abs(p)) + K*2^-126) + 2^-126`, with `p` the exact products. Each of the `K-1` additions and three factor roundings may miss by `2u`.

**Rounding count.** The worst case is loose (median half-width on random operands: 2.6 BF16 steps at 4,096 inputs, 6.6 at 6,656 and 30 at 19,968). So the check
also counts the values that differ from `bf16(y)`, as the W4A8 check does:

1. **Each rounding error is split in two**: its mean given the earlier errors, and the rest. An error lies in an interval of length `2u*abs(s)`, where `s` is the partial sum: `[-u, u]*s` for round to nearest,
   between 0 and `-2u*s` for truncation. So the rest has mean zero and the same interval length in both cases, and Azuma's inequality holds for it unchanged: it exceeds `4*u*sqrt(sum(s^2))` with probability at most `2*exp(-8)`.
2. **The means can add up.** Each is at most `2u*abs(s)`, always one way. Their sum is at most `2u*sum(abs(s))`, taken over the instructions that round. The lean, defined below, is the root mean square of that sum over random column orders. Round to nearest has none.
3. Column order is taken as unrelated to the products. Then the mean of `s^2` is at most `y^2 + norm(p)^2*K/(4*(K-1))` for any order or tree.
4. A value may differ if `y +- reach` round to different BF16 values. The count of such values is raised by Chebyshev's and Chernoff's bounds until a correct
   projection exceeds it with probability at most `1e-12`, if values round independently. Chebyshev uses the square of the sum of both root mean squares (Minkowski), so it needs no independence between the two parts.
   The count stops at the number of values: such a place cannot refuse a rounding defect, and section 7 lists it as exempt.

    reach = u * (4*sqrt(K-1)*(abs(y)+norm(p)) + 6*abs(y)) + K*2^-126 + lean(abs(y), norm(p))

The distance to a rounding midpoint is likewise reduced by `6u*abs(y)`.

**The lean.** It depends on how many instructions follow each other in one running sum. A tensor-core instruction `mma` adds `P` products to its accumulator. `L` running sums work side by side and are added at the end.
Each has `M = ceil(K/(P*L))` instructions, `N = L*M` in all. After instruction `m` a running sum holds the share `t = m/N` of the products. In random column order its mean square is `t^2*y^2 + t*(1-t)*norm(p)^2*K/(K-1)`. So by Cauchy-Schwarz

    lean(y, n) = 2u*N * sqrt(mean(t^2)*y^2 + mean(t*(1-t))*K/(K-1)*n^2)      means over m = 1..M

This is a root mean square, not a maximum. A single order can exceed it: with `y = 0` and one running sum, the reviewer found that `2u*sum(abs(s))` does so in 20% of random orders. The count holds anyway, because Chebyshev's bound needs only the root mean square.
All outputs of a projection share one column order, so their leans are not independent draws. Step 4 treats the values as independent, and section 6 says what that assumption covers.

| Product | `P` | `L` | Where it comes from |
| --- | --- | --- | --- |
| W4A16 | 16 | 8 | Our own kernel, `nvfp4_gemv.cu`: eight warps, each with `mma.m16n8k16` on BF16. Their results are then added by ordinary FP32 additions, which round to nearest. One-token and prompt rows use the same code |
| W4A4 | 64 | 1 | cuBLASLt is closed. NVIDIA's PTX manual (section `mma`) has `m16n8k64` for E2M1 with E4M3 block scales. One running sum is the worst case for the lean |

**Assumptions of this model.**

- One instruction makes one error, at most `2u` times the partial sum. The PTX manual says for BF16 and FP4: accumulation is "performed with at least single precision", and order and rounding are "unspecified". So it does not promise this.
- cuBLASLt uses the 64-product instruction. If it used one with 16 or 32 products, the lean could be 2 to 4 times larger.
- Neither has to be believed: the test in section 8 measures the lean on operands where it cannot cancel and compares it with this limit.

**What changes and by how much** against the first draft:

| Limit | Factor |
| --- | --- |
| Worst case `B` | 2 |
| Reach, 4,096 W4A16 | 1.15 for the part with `abs(y)`, 1.49 for the part with `norm(p)` |
| Reach, 6,656 W4A16 | 1.19 and 1.62 |
| Reach, 6,656 W4A4 | 1.37 and 1.26 |
| Reach, 19,968 W4A4 | 1.64 and 1.45 |

**What stays:** the exact steps, the embedding, all steps reused from the W4A8 check, `h`, `residual` and `adapted` (section 4) and attention (section 5). They use ordinary FP32 instructions, not packed products. NVIDIA documents round to nearest for those, and our kernels
use explicit `fmaf`. The FP32 products that cuBLAS computes (`h` for prompt rows, prompt attention) are closed code, and Glimmer forbids reduced precision there. The test in section 8 measures this for `h`.

Offline, random operands with `y` as large as `norm(p)` (first four rows), shares of all values. The first permitted share is the first draft's. The last three columns come from the first draft and do not depend on the limit:

| Inputs | Permitted before | Permitted now | Correct, to nearest | Sum rounded to BF16 | BF16 partial sums |
| --- | --- | --- | --- | --- | --- |
| 4,096 W4A16 | 3.3% | 4.4% | 0.01% | 25.5% | 64.8% |
| 6,656 W4A16 | 4.4% | 5.9% | 0.02% | 25.6% | 71.1% |
| 6,656 W4A4 | 4.4% | 4.9% | 0.03% | 26.4% | 70.9% |
| 19,968 W4A4 | 6.1% | 8.8% | 0.02% | 25.7% | 81.5% |
| 19,968 W4A4, `y` a tenth of `norm(p)` | 32% | 41% | 0.24% | 26.1% | 96.8% |

**The broken versions.** `partial-bf16` changes 65% or more, so it stays refused. `sum-bf16` changes about 25% and stays refused where the sums do not cancel strongly. Where they do, more places become exempt under section 7 than before:
a place is required only while the permitted share is below about 12%. On random operands that holds down to `y` of about 0.25 to 0.6 of `norm(p)`, against 0.2 to 0.4 before.
The smallest places of `k_proj` and `v_proj` lose most: with 768 values they need `y` about as large as `norm(p)`, and with 1,280 values about 0.7 of it. If a projection has no required place left, the run fails; the exemption cannot hide that. `factor-missing` and `projection-skip`
rest on `B`. An output of 0 is still refused wherever `abs(y)` exceeds `B`, about 0.24 of `norm(p)` at 19,968 inputs.

### What changed after the first accumulation test

The first draft assumed that rounding errors do not lean one way. Its test ran on commit `14c50622f` (run 51795728747, RTX PRO 6000) and failed in 11 of 45 cases.

- **Nine cases were a fault of the test.** It rounded the activations of `Ordinary sums` to BF16 but took the exact result from the unrounded ones. The test now multiplies what it grades.
- **Two cases showed that the assumption is false.** For `mlp.down_proj` with 1 and 8 rising and falling rows the mean error was -0.164 and -0.168 of the reach, against a limit of 0.125. In every such case, W4A16 included, the mean error was 0.81 to 1.00 of the root mean square error.
  Every single error stayed inside the reach (at most 0.21 of it) and inside `B`.

The author wrote this draft **after** seeing those numbers and before any native result of this component. The new terms come from the instruction shapes and from `2u`, the largest truncation error, not from the measured sizes. The measured lean is 0.05 to 0.26 of the new limit.
No bound became tighter.

The rounded sum changes about a quarter of the values for most factors, but almost none when the factor is close to a power of two. Section 7 allows for that.

The smallest places hold 768 values (`k_proj` or `v_proj`, three rows). In 200 draws with `y` as large as `norm(p)` the permitted count was at most 112 (58 in the first draft). Correct code
changed at most 2 values and the rounded sum changed at least 174 there.

## 4. The adapter

For factors `A` (rank x inputs) and `B` (outputs x rank), native code computes

    h        = A x                      FP32, x is the BF16 input before any packing
    residual = (B h) * alpha/sqrt(r)    FP32
    adapted  = bf16(fl32(base + residual))

`base` is the BF16 projection output of section 3. The check needs `x`, `h`, `base`, `residual` and `adapted`.

1. **`base`** passes the checks of section 3.
2. **`h`** lies within `9*u*sqrt(2K)*(abs(y)+norm(p)) + K*2^-126` of the FP64 product `y` with the published `A`, where `p` are the products `a*x`.
   At most `2K` roundings occur (products and sums, fused or not). These are FP32 instructions that round to nearest, so their errors have mean zero and the lean of section 3 does not apply; section 8 tests that. With the random column order of section 3, Azuma's inequality gives a refusal probability of at most
   `2*exp(-40.5) = 5e-18` per value. For the full adapter, the random order holds by construction: its factors are random numbers that do not depend on `x`.
   For the fixture it is an assumption.
3. **`h` and `residual` are really FP32.** Among the nonzero values of a place, at most half may be exactly representable in BF16. A correct FP32 value is
   so by chance about once in 65,536.
4. **`residual`** lies within `scale*g(r+2)*sum(abs(b*h)) + 2^-126` of the FP64 product of the published `B`, the **native** `h` and
   `alpha/sqrt(r)`. This is a worst case. It counts `r` product and sum roundings, the rounded scale and the scale product.
5. **`adapted`** equals `bf16(fl32(base+residual))` bit for bit.
6. **Routing.** Every target in the adapter file produces these planes for every row. No other projection produces any. The
   value that enters the next step equals `adapted` byte for byte. Without an adapter, that value must itself pass section 3.

Steps 2 and 4 use the factors that the file stores for that layer and target. So another layer's factors, or another target's, fail directly.

An earlier draft bounded `h` by `sum(abs(p))`, for any order. That missed `A` rounded to BF16 at 19,968 inputs and `A` in TF32 (11 bits) at almost every size. The
bound above refused both in every draw of 8 rows when the factor values had mean zero, as in the full adapter. For shifted factors at 19,968 inputs it refused `A` in BF16 in 2 of 4 draws and `A` in TF32
in none, so the fixture is not required to show them. The error of correct sums stayed below 7% of the bound on random, shifted and sparse operands. When the author sorted the columns by
their products, one of 4 correct results at 19,968 inputs exceeded it, by a factor of 1.75. Random factors make such an order practically impossible.

A place of three rows has only six values of `h` at rank 2. In the author's 14,400 simulated places (ranks 2 to 16, three widths, normal and heavy-tailed inputs, and inputs with one dominant column) `A` in BF16 was
refused every time, but the reviewer found 3 of 5,400 rank 2 places that missed it. `A` in TF32 was missed in up to 23% of the places at rank 2, and in none at ranks 8 and 16. So section 7 does not require either in every place.

### Two adapters

| | Fixture | Full |
| --- | --- | --- |
| Source | `peft/nvfp4`, already sealed | generated by `glimmer_nvfp4_lora.generate` |
| Targets | 8, in layers 0 and 51 | all 416 (8 in each of 52 layers) |
| Rank and alpha | rank 1, but rank 2 at layer 0 `gate_proj` | five pairs, see below |
| Cases | all seven | `short`, positions 153-161 |

The fixture alone is not enough: 50 layers have no adapter, `alpha/r` equals `alpha/sqrt(r)` at rank 1, and its factors are multiples of 1/1024, which are exact in BF16.

**Rank and alpha of the full adapter.** Target number `i` in layer `l` uses pair `(l+i) mod 5` of `(2,3) (2,5) (4,3) (8,5) (16,3)`. `i` is 0 to 4 for `q k v gate o` and 0 for
each MLP projection, so the MLP targets of one layer share a rank. Each projection has rank 16 in 10 or 11 layers. In every pair, `alpha/sqrt(r)`, `alpha/r`, `sqrt(r)`,
`sqrt(alpha)`, `alpha` and 1 differ by more than 3%.

**The file.** It is a function of the code only, and the run refuses it unless its digest matches.

- `adapter_config.json`: the fixture's fields, with `use_rslora: true`, `r: 2`, `lora_alpha: 3`, and other `target_modules`, `rank_pattern` and `alpha_pattern`. The target pattern is
  `model\.language_model\.layers\.(?:[0-9]|[1-4][0-9]|5[01])\.(?:self_attn\.(?:q|k|v|gate|o)|mlp\.(?:gate|up|down))_proj`. Each pattern table has one regular expression for each pair, which lists its layers and projections.
  The JSON has sorted keys, an indent of 2 and a final newline.
- `adapter_model.safetensors`: 832 FP32 tensors named `base_model.model.model.language_model.layers.{l}.{module}.lora_A.weight` and `.lora_B.weight`, in sorted order, 157 MiB.
- Values: SHAKE-256 of the UTF-8 bytes of `glimmer-nvfp4-lora-layers-v1/{tensor name}`. Each three bytes, little-endian, give an integer `n` and the value `(n/2^23 - 1) * 15/1024`, rounded once to FP32.
- Digest over both files, as for the fixture: `sha256:e8b3aecc0ea8f9db57f7528bbe842eb041574c968c930e302f81b4b41408490f`.
- The run also checks that no two factors are equal and that at most 1% of the values are BF16 values.

## 5. Attention

**Weakness of the W4A8 bound.** It allows `g(2N+4)` for the two sums over `N` keys. That grows with `N`. On random operands
its median half-width reaches 2.5 BF16 steps at 17,167 keys, where it refuses none of the BF16 weights, BF16 64-key sums or BF16 numerators.

**Bound here.** `p` are the exact softmax weights, `m = sum(p*abs(v))`, `below` is the largest score minus the score, and
`e = g(131)*sum(abs(q*k))/sqrt(128)` is the score error **of each key**. (The W4A8 check uses the row maximum of `e`.)

    d = expm1(e + 2u*(below + 2e) + 2*(4u+2u) + 4u)      per key
    s = sum(p*d)
    z = 9*sqrt(2N)*u*(1+g(2N))
    B = (sum(p*d*abs(v-y)) + (1+s)*z*(m+abs(y))) / (1-s-z) + 4u*abs(y) + 4N*2^-126*max(1, max(abs(v)))

- A score error per key is enough. Native code subtracts one common computed maximum, and a factor shared by all weights cancels in the division. That is also why `v-y` appears.
- Score and exponential errors stay worst case. They do not grow with `N`. `d` allows two exponentials per weight, because the one-token kernel
  rescales each 64-key chunk, and the reciprocal multiplication that the prompt path uses.
- `z` is Azuma's bound for up to `2N` roundings of each sum, for any order. It assumes rounding errors with mean zero given the earlier ones.
  This holds for round to nearest, which the FP32 instructions of these kernels use. It does not assume that the outputs are independent: the refusal probabilities are simply added.
- The last term covers flushed weights, normalized weights, products and their share of the mass, each below `2^-126` and multiplied by at most the largest value of that column.

The next table comes from the author's scratch scripts, on random operands whose values share a mean. Shares are of refused values, new bound / W4A8 bound:

| Keys | Half-width, BF16 steps | BF16 weights | BF16 64-key sums | BF16 running sum | BF16 numerator | BF16 sum of weights |
| --- | --- | --- | --- | --- | --- | --- |
| 161 | 0.03 / 0.12 | 16% / 10% | 21% / 14% | 30% / 24% | 21% / 15% | 28% / 22% |
| 2,048 | 0.05 / 0.23 | 14% / 4% | 12% / 3% | 63% / 53% | 18% / 8% | 53% / 42% |
| 8,192 | 0.08 / 0.60 | 9% / 0.1% | 8% / 0.1% | 87% / 74% | 15% / 0.3% | 98% / 93% |
| 17,167 | 0.09 / 1.10 | 7% / 0% | 5% / 0% | 94% / 83% | 16% / 0% | 100% / 98% |

BF16 scores were refused on 55% to 58% of values at every key count.

**Strong range.** The bound refuses these defects from 161 to 17,167 keys when a query spreads its weight. When one key takes nearly all
the weight, the output is that key's value whatever the precision. The number of effective keys, `1/sum(p^2)`, measures this. In a sweep at 161 and 2,048 keys, queries with two or more effective
keys showed each defect on 7% to 86% of their values on average, and queries below 1.02 on at most 3%. Section 7 uses this. Real heads can concentrate, so long contexts also need the probe.

**Upper limit for three versions.** `weights-bf16`, `tiles-bf16` and `numerator-bf16` round each weight, each 64-key sum or the numerator only once. If the values of a column have mean zero and spread `sigma`, that
gives an error with standard deviation `r*sigma/sqrt(n)` for `n` effective keys. `r = 1.7e-3` is the root mean square of one relative BF16 rounding. The bound does not shrink with `n`: its score part is about `0.8*sigma*e`, and by Cauchy-Schwarz
`e <= g(131)*3.87*sqrt(128) = 3.4e-4`, because normalized queries and keys have fixed lengths. So these versions vanish when `n` is large.

- At 64 effective keys the error's standard deviation is 0.75 of the bound. The defect must also move the value across a BF16 rounding boundary. That gives about 2.5% refused values, or 25 of the 1,024 values of 8 queries.
- At 500 it is 0.27 of the bound, which gives about 0.02 of those 1,024 values.

On random operands with mean-zero values, the shares of refused values were:

| Effective keys | `weights-bf16` | `tiles-bf16` | `numerator-bf16` |
| --- | --- | --- | --- |
| 32 to 64 | 9.4% | 6.8% | 3.6% |
| 64 to 128 | 3.6% | 3.1% | 1.8% |
| 128 to 256 | 1.4% | 1.5% | 0.8% |
| 256 to 512 | 0.06% | 0.06% | 0.12% |
| above 1,024 | 0 | 0 | 0 |

Section 7 therefore uses 64. The other three versions build up over many keys or round the scores, and stayed visible at every count measured (4.8% or more above 1,024 keys).

### Long-context probe

One extra native test calls the production attention code on prescribed operands, with 32 query heads, 2 key heads and no model weights. It covers the prompt path with its
static cache (32 rows), and the one-token kernel with 1 and 8 rows. Queries are zero, so every visible key gets the same weight. Keys and values come from a SHAKE-256 stream.

- **Exact part**, `N` = 128, 2,048, 8,192 and 16,384 keys, and 2,048 keys of a window over 2,367 cached rows. Values are integers from -127 to 127. For the last row every weight and partial sum is exact in FP32, so the output must equal
  `bf16(mean)` **bit for bit**, in any summation order.
- **Uneven part**, `N` = 2,039 and 17,167. Values lie between 1 and 2, so nothing cancels. `1/N` and `N` are not BF16 values.
- The bound above applies to every row of both parts.

The operands are fixed, so the result of each broken version is known. On a CPU, of the 4,096 values of the last row:

| Keys | 64-key sums | Running sum | One key short | Weights | Numerator | Sum of weights |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 1,200 | 832 | 4,064 | | | |
| 2,048 | 1,696 | 3,168 | 3,824 | | | |
| 8,192 | 1,376 | 3,424 | 3,488 | | | |
| 16,384 | 1,392 | 3,488 | 3,360 | | | |
| 2,048 in a window | 1,488 to 1,568 | 2,976 to 3,088 | 3,904 | | | |
| 17,167 | | | | 1,120 | 592 | 4,096 |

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
Layers with `layer % 4 == 3` are global (no RoPE, all keys). The others use a 2,048-key window and RoPE. The embedding, final norm, head and logits are checked for every case.

Correct code is refused with probability below `3e-9` over both adapters, under the stated assumptions: 2,320 rounding counts at `1e-12`, with the output head split into two
row groups, and about 10.5 million attention values with two sums each at `5e-18`. If the values of a rounding count are not independent, the `1e-12` does not hold; the W4A8 check has the same limit.

## 7. Broken versions that must be refused

Each is the sealed step with one defect, run on the same operands in the same process. Each must have at least one refused value in **every** place where it applies, except as stated under "Exempt places".
A nonfinite value of a broken version counts as refused. A nonfinite captured operand stops the run before anything is graded. "Full" and "fixture" name the adapters. `s = alpha/sqrt(r)`, and `short(t)` is `t` rounded to BF16.

**Adapter.** Refused by the tests on `h` and `residual`. In each formula, `h = A x` and `residual = (B h) s` unless changed.

| Name | Defect | Applies to |
| --- | --- | --- |
| `scale-alpha-over-r` | `residual = (B h) alpha/r` | every target where `alpha/r != s`: all of full, and fixture layer 0 `gate_proj` |
| `scale-sqrt-r` | `residual = (B h) sqrt(r)` | every target where that differs |
| `scale-sqrt-alpha` | `residual = (B h) sqrt(alpha)` | every target where that differs |
| `left-out` | `h = 0`, `residual = 0` | every target |
| `twice` | `residual = 2 (B h) s` | every target |
| `negated` | `residual = -(B h) s` | every target |
| `h-bf16` | `residual = (B short(h)) s`, with `short(h)` as `h` | every target |
| `residual-bf16` | `short((B h) s)` | every target |
| `swapped-gate-up` | `A` and `B` of `mlp.up_proj` at `mlp.gate_proj`, and the reverse; own `s` | both targets, both adapters |
| `transposed-down` | at `mlp.up_proj`: `A = transpose(B of down)`, `B = transpose(A of down)`; own `s` | both adapters |
| `packed-input` | `x` replaced by its W4A4 packed value | the three MLP targets, both adapters |
| `next-layer` | `A`, `B` and `s` of layer `(l+1) mod 52` | full |
| `b-from-other-layer` | `B` of layer `l+5`, or `l-5` where `l+5 > 51` | full |
| `ranks-reversed` | rows of `A` in reverse order | full |
| `factors-bf16` | `short(A)`, `short(B)` | full |
| `a-bf16` | `short(A)` | full, see below |
| `b-bf16` | `short(B)` | full |
| `a-tf32` | `A` rounded to 11 significant bits | full, see below |

An adapter left out of one whole layer is `left-out` at every target of that layer. An `h` of another rank is judged by its residual only.
A plain exchange of `A` and `B` has the wrong shape and must be refused when the adapter loads. A Rust test covers it.

**Model steps.** Refused by the bound of the named step, by the exact comparison, or by the rounding count.

| Name | Defect | Applies to |
| --- | --- | --- |
| `rope-bf16` | inverse frequencies `short(1/theta^(2i/128))` | `q_rope`, `k_rope`, every local layer |
| `projection-skip` | output 0 | layer 26 `mlp.down_proj` |
| `factor-missing` | `short(sum(p))`, no factor | every projection and the head |
| `codes-truncated` | E2M1 magnitude rounded toward zero | codes of every W4A4 projection |
| `scale-of-next-block` | block scales moved by one block | scales of every W4A4 projection |
| `input-scale-doubled` | packing with twice the input scale | codes and scales of every W4A4 projection |
| `sum-bf16` | `short(short(sum(p)) factor)` | rounding count, every projection and the head |
| `partial-bf16` | the running sum over blocks of 256 inputs is rounded to BF16 after each block | rounding count, every projection and the head |
| `extra-adapter` | `short(base + residual)` with the factors of layer 51 `down_proj` | rounding count, fixture layer 1 `down_proj` |
| `one-head` | the first head's output is 0 | every attention place |
| `scores-bf16` | `softmax(short(scores)) v` | every attention place |
| `weights-bf16` | `short(weights) v`, normalized weights | every attention place; probe at 17,167 keys |
| `tiles-bf16` | sums over 64 keys rounded to BF16, then added in FP32 | every attention place; exact part of the probe |
| `running-bf16` | running sum rounded to BF16 after each 64 keys | every attention place; exact part of the probe |
| `numerator-bf16` | the whole numerator rounded to BF16 before the division | every attention place; probe at 17,167 keys |
| `mass-bf16` | running sum of the weights rounded to BF16 after each 64 keys | every attention place; probe at 17,167 keys |
| `window-short` | the oldest key is left out | exact part of the probe |
| `next-token` | the embedding of token `t+1` | first decoder input |
| `norm-scaled` | final norm times `1+2^-7` | final norm |
| `multiplier-bf16` | output multiplier 0.196289 instead of 0.196116 | logits |

**Exempt places.** Some defects can leave a correct-looking result for a reason that lies in the operands. The exemption is computed from `y`, `p`, the queries and the keys, never from the
result of the broken version. The same conditions apply to native operands. The receipt lists every exempt place with its counts. The receipt and the job summary also give, for each adapter and each
broken version below, three numbers: the places that must refuse it, the exempt places that refused it anyway, and the exempt places that accepted it.

- `sum-bf16` is required where the permitted share is below 20% **and** below half of the share that the factor alone predicts. For the predicted share, take each of the 128 BF16 mantissas, spread the sums evenly over the values
  that round to it, multiply by the factor, and count how often rounding first gives another BF16 result. It is 24% or more for 96% of all factors, 5.8% at 1.0003, 4.9% at 1.9995, and 0 at a power of two. Random sums matched the formula within 2 percentage points.
  The rule was fixed from these numbers. Nobody read the scales of the checkpoint for it.
- `partial-bf16` and `extra-adapter` are required where the permitted share is below 50%. Partial sums changed 69% of the values without cancellation and 99% with strong cancellation.
- `scores-bf16`, `running-bf16` and `mass-bf16` are required where at least 8 queries weigh two or more effective keys.
- `weights-bf16`, `tiles-bf16` and `numerator-bf16` are required where at least 8 queries weigh 2 to 64 effective keys.
- `a-bf16` and `a-tf32` are required in every place where the rounded factor `A'` moves at least one value of `h` far enough: `abs(x*A' - x*A) > L(A) + L(A')`. Both products are FP64, and `L` is the bound of `h` in section 4 for each factor,
  so the right side is twice the bound for practical purposes. The receipt gives the largest movement as a share of the right side, which is the reason for each exemption. **Assumption:** FP32 arithmetic adds at most one bound, as section 4 assumes for every correct `h`. The broken `h` then lies more than `L(A)` from `x*A`, and the check must refuse it.
  With three rows and rank 2 every movement can be smaller by chance. On random operands of the real shapes this exempted 252 of 2,400 places for `a-tf32` and none of 2,400 for `a-bf16`; 238 of the 252 refused it anyway, and no place that had to refuse
  accepted. `factors-bf16` stays required everywhere.

For each of these versions, **at least one place must be required** in each adapter, for each row group, and for each projection or attention kind (local or global) where it applies.
If not, the run fails. This depends on the operands alone, so the job finds it out before it grades anything (section 9). No other broken version has an exemption: the reviewer's question whether others need one was checked for each row of the tables.

Offline results on random operands of the real widths and rank 2: scale `alpha/r`, factors of another layer, only `B` of another layer, reversed rank rows, doubled residual, BF16 residual, BF16
factors and a left-out adapter were each refused in 40 of 40 draws of eight rows. The BF16 RoPE frequencies were refused on 33% of values at 153-161 and 65% at 17135-17167.

## 8. What this check cannot see

- `alpha/r` at a rank 1 target, and BF16 factors when the factors are already BF16 values. The results are identical, so these are not defects there. The full adapter covers both.
- Defects in layers other than 0, 3, 37, 49 and 51 that appear only outside positions 153-161 of `short`.
- Adapter defects outside layers 0 and 51 that appear only outside those positions.
- Projection rounding defects that change fewer values than the permitted count, and BF16 sums in exempt places.
- A BF16 sum in **one layer only**, where the sums cancel strongly. For `k_proj` and `v_proj` prompt rows (768 values) and for `down_proj` it can pass where the root mean square of `y` is below about 0.2 of `norm(p)`. In the first draft that was 0.1 to 0.15.
  A BF16 sum in every layer would have to pass in all 52. The reviewer computed these numbers.
- How well the thresholds of `partial-bf16` and `extra-adapter` fit. They come from the author's random operands, not from a derivation.
- BF16 attention steps in places where the heads concentrate. The probe tests the same code on other operands.
- Rounding errors of FP32 instructions that lean one way. The bounds of `h` and of attention assume that they don't. The test below measures it for `h` only.
- How the GPU accumulates packed products. NVIDIA leaves it unspecified. Section 3 allows errors of `2u` that all lean one way, for the instruction shapes named there.
  The reference run uses PyTorch FP32 products, so it does not test this. The test
  `gemv_and_cublaslt_errors_stay_inside_the_glimmer_bound` in `crates/llm/candle-llm/tests/nvfp4_gemv.rs` measures it (see below).
- Whether cuBLASLt adds 64 products per instruction. With 32 or 16 the real lean would be larger than section 3 assumes, and the test below would not notice: the reviewer computed 0.47 and 0.65 of its limit 3. Such errors still lie inside the limits used for grading.
- The vision tower, batches, padding, verification blocks, draft models, sequential residency, the packed K/V modes, merged adapters and ranks above 16.
- A capture that takes another code path. Capture splits the joint query and key normalization into separate steps. So the same job also runs each adapter
  **without** capture, and its logits and taps must equal the captured run's byte for byte. A Rust test already compares the two normalizations bit for bit.

### Test of the GPU's accumulation

It multiplies generated weights of the real widths (4,096, 6,656 and 19,968 inputs) and grades the first and last eight activation rows: W4A16 through the kernel for one-token and prompt rows, W4A4 through cuBLASLt.

W4A16 runs with 1, 8 and 256 rows. **W4A4 also runs with the row counts of the registered prompts**, because cuBLASLt may choose another kernel for another size. The test derives them from `reference_inputs.json`:

- the decoder's blocks: at most 256 rows, cut at each image and video. That gives 2, 7, 8, 9, 57, 150, 156, 157, 206, 212 and 256 rows,
- whole prompts in tiles of 1,024 rows, the most the loader accepts: 156, 159, 176, 206, 313, 724, 777 and 1,024 rows. The decoder never sends more than 256, so the counts above that only add margin.

The native code pads each product to a multiple of 16 rows. FP64 gives the exact products. There are three kinds of operands:

- **Random signs, exact sum 0:** the second half of the columns repeats the first with a negated activation. The BF16 output is then the accumulation error itself.
- **Rising and falling sums, exact sum 0:** the same with positive products in the first half, so that rounding toward zero cannot cancel.
- **Ordinary sums:** the output must lie in the BF16 cells allowed by each limit.

The test checks that rounding the activations to BF16 changes none of them. It also computes `h = A x` for rank 16 at the three widths in FP32, through cuBLAS and through the fixed-order kernel, with the first two kinds of operands.

Limits 1 to 4 were fixed before the run on `42332418d`, limit 5 before the next one. `peak` is 0, half the sum of the magnitudes, or `abs(y)`, in that order:

1. every error is at most the new `B`,
2. every error is at most the new reach, with `peak` in place of `abs(y)`,
3. for the first two kinds, the mean signed error is at most the mean of `lean(peak, norm(p))`. This replaces the limit of one eighth of the reach, which stated the assumption that failed,
4. for `h`, every error is at most the bound of section 4 with `peak` in place of `abs(y)`, and the mean signed error is at most one eighth of `4*u*sqrt(K-1)*(peak + norm(p))`. That is 4% of the bound of `h`, so a lean that passes cannot matter there,
5. for the first two kinds, the root mean square error is at most the root mean square of `factor * (u*sqrt((K-1)*peak^2 + K*norm(p)^2/4) + lean(peak, norm(p)))`. This is the value that the rounding count passes to Chebyshev's bound.
   With random signs, truncation toward zero cancels in the mean, so limit 3 tests nothing there. Limit 5 does.

Limit 3 can fail. In a CPU simulation, chains with the shapes of section 3 that truncate reached 0.11 to 0.28 of it. One truncating sum of single products exceeded it 6 to 17 times. An accumulator rounded to BF16 failed limit 2 on ordinary sums. For `h`, rounding to nearest gave a mean below 0.001 of its limit's reach.
A pass of limit 3 supports the grading directly, whatever cuBLASLt does inside: on rising and falling sums nothing cancels, so the lean is largest there.

The test must pass before the native run of section 10. If it fails, nothing native is graded, and the next step is a new version of this document.

### What changed after the second accumulation test

The test of commit `42332418d` passed in every case (run 51798711932): the mean error was at most 0.28 of limit 3 and the largest error 0.33 of the reach. For `down_proj` it leaned less with 256 rows than with 1 or 8 (0.022 against 0.10 of the reach).
The review of the same commit then led to these changes:

- the row counts of the registered prompts and limit 5 in this test. The author wrote both before reading the results of that run. No earlier limit changed,
- the stop before the marker if a kind of broken version has no required place (section 9),
- this test file in the lock (section 9),
- the wording of the lean in section 3, and three entries in the list above.

No tolerance, exemption or threshold of the check changed.

## 9. Reference run

**Rehearsal first.** The same job runs the same code on the CUDA box with random weights of the real shapes. It shows that the code, the memory and the files work. Its numbers say nothing about the model.
It passes when the report is complete and no correct step is refused. Broken versions that it accepts are published but do not fail it, because random weights may hide them. A rehearsal may be repeated. It needs no lock.
Every layer has its own storage, the rest of the checkpoint's memory is reserved, and the job creates and checks a throwaway marker.

A rehearsal does **not** cover:

- downloading, checking and loading the checkpoint,
- the vision tower: `projection` rows are random numbers,
- the lock check and the persistent marker,
- the sizes of real activations, so neither exemptions nor refusals of the real run can be predicted from it. If a kind of broken version has no required place, a rehearsal records its name and goes on.

**What the lock covers.** The lock file holds the hash of this document, its code and tests, every repository module that this code or the sealed reference models import directly, every data file they read,
the pinned Python requirements, the workflow and its caller block. It does not hold modules that are imported only by other modules. These are:

- code of other Glimmer checks and references, which shared helpers import,
- proof code of other models (FLUX, Wan, SCAIL, LTX, H3, Krea, YuE2, SenseNova), which the shared proof registry imports,
- host helpers: locks, GPU and process memory readers, SDK and asset staging tools.

In the synthetic run of the tests, the child executed no function of these modules except those that build their constants on import. The controller does use host helpers to guard memory and time. They can stop a run, but no
graded value passes through them. The receipt records the source commit, so every one of these files can still be compared.

The lock holds the file of the accumulation test (`nvfp4_gemv.rs`), because its limits belong to this method. It does **not** hold what that test measures: the kernel source `nvfp4_gemv.cu`, the cuBLASLt calls and the crate that decodes the weights.
They are native code like the decoder. If the test or the native grading finds a defect there, it is fixed under section 11 without a new version of this document. The test runs again in the native job, on the source commit that is graded.

**Then one reference run**, before any native run is graded. It needs the lock file with the hashes of this document and its code, and a passed rehearsal of the same files. It uses the PyTorch reference only.

1. The adapted PyTorch reference runs the seven cases with the fixture and `short` with the full adapter. Every pass runs twice, with and without capture, and all logits, taps and media rows must be equal byte for byte.
2. The captured steps and the sealed FP32 steps on the same operands are graded. **Nothing may be refused.**
3. Every broken version is graded. **Each must be refused as section 7 says.**
4. The probe's arithmetic runs in PyTorch under the same two conditions.

**Order.** First both captures, their comparison without capture, and the file, finiteness and chain checks. Next the required places, see below. Then the probe, whose operands are fixed. Then the marker. Then the captured steps, place by place. Each finished place is written to `places.jsonl` at once.

**Required places first.** Before the probe and the marker, the job computes for every place only what section 7 uses to decide who must refuse: the permitted counts, the factors, the movement of `h` and the numbers of effective keys. It computes no broken version, compares no result and counts no refusal.
If a kind of broken version has no required place, the run stops without the marker. It publishes the names of the missing kinds and no other number. **This version of the document may then not be run again**: the same operands would give the same answer. Any change needs a new version and a new review.
The reviewer put the risk of such a stop at about 5% (2% to 15%). The verdict later derives the same list from the graded places, and the two must agree.

The run publishes, for each place, the number of values refused, the rounding counts beside the permitted counts, the number of queries with two effective keys, the exempt places, the digest of every captured file and the ratio
of residual to base for each target.

**Time: 10 to 25 minutes of one GPU** for each of the two runs, confidence 60%. In campaign 11 one adapted pass over all seven cases took 3 to 49 seconds. The rehearsal of commit `14c50622f` took 9 minutes 44 seconds, without download and checkpoint checks. The deadline is 7,200 s.

The reference run happens **once** for each version of this document. The child creates a marker on the runner before it grades the first model value. Only one process can create it: a second job that started at the same time stops there. No job starts while the marker exists. If a correct step is refused or a broken version is accepted, the check is rejected as written. No bound, position, seed or control changes. The next step is a new version with a new review.

**A crash.** A run that stopped before it created the marker may be repeated, unless it stopped for a missing kind or the marker of another run exists; `repeat.json` says which case holds. A crash after the marker uses up the run, whatever its cause. The check is then not accepted, the finished places are published, and the next step is a new version of this document
with a review, even if nothing in the method needs to change. That review sees the published places.

## 10. What native code must export

One file for each case, layer and step, named `{case}.{layer}.{step}`, with the rows of all spans in order, little-endian and in the native dtype. `glimmer_nvfp4_lora.sizes` lists every file and its size.

- Every step output that the W4A8 step check saves, without its codes and scales. `k_rope` and `v` hold all rows of the case.
- For each adapted target `{step}.base` (BF16), `{step}.h` (FP32), `{step}.residual` (FP32) and `{step}.adapted` (BF16). Today both native paths return `base`, `residual` and `adapted`. **`h` is new** in both.
  It must be **the buffer that production used** to compute the residual, in the prompt path and in the fixed-order kernel, never a value computed again for the capture.
- For the three MLP projections `{step}.codes` (two codes per byte, low half first), `{step}.scales` (E4M3 bytes) and `{step}.globals` (weight scale, then input scale, FP32).
- `{case}.head.norm`, `{case}.logits` (FP32) and `{case}.projection` for the predictor rows and media rows.
- In the receipt: which product path and attention path each row used, and the SHA-256 of the adapter file, the plan, every captured file, the source commit and the checkpoint files. Capture must leave the production choice in place, except for the normalization named in section 8.

Computed sizes:

| Capture | Size |
| --- | --- |
| Fixture, seven cases | 942 MiB |
| Full adapter, `short` | 332 MiB |

These are two tests in one job, because one test may save at most 1 GiB. The probe saves its outputs only.

**Two native changes are needed besides the export:**

- `probe_adapter` in `core-llm` accepts only the registered fixture digest for an NVFP4 base. The proof test needs its own way to load the full adapter. The product must keep refusing it.
- No native test was found that runs the prompt path above rank 2. The full adapter does, up to rank 16.

The job needs the locked document and code and the passed receipt of section 9. It refuses to start without them. It runs the accumulation test of section 8 first.
**Time: 20 to 45 minutes**, confidence 50%, including the build. This is not measured.

## 11. Result, and what happens after a refusal

The component passes only if every step passes with both adapters, the probe passes, every broken version is refused as section 7 says **on the native operands**, and all exact equalities hold.
By the decision in section 1 it also needs an ordinary native adapter run of the same source commit, with its generation checks, its top-token check, the exact adapter arithmetic check and the vision tower limits passed.
That run reports every miss against the v2 whole-model limits, and those misses do not refuse the component.

After a refusal:

1. The result stands and is published with its place, the native value, the bound and the count. Running it again does not change it.
2. It closes in one of two ways: a defect in the native code is found, explained by the refused step, fixed and reviewed; or a new version of this document is reviewed and locked.
3. After a fix, the whole check runs again on the new source, with both adapters and the probe. Results of the old source do not carry over.
4. If the only failure is a broken version that was accepted, native code is not shown to be wrong, but the component does not pass either.
5. There is no second-input confirmation, because no limit here comes from a sample.

The native job checks the required places in the same way before it grades. If a kind has none there, nothing is graded and the component does not pass. Wrong native activations can cause this, because their sums may cancel strongly.
So step 2 applies here too: either a defect in the native code is found, shown to cause it, fixed and reviewed, or a new version of this document is reviewed and locked.

Any other run that stopped before it graded any value may be repeated, with the cause recorded.
