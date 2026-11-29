# SenseNova-Loop-9B on Candle

The provider reads the 11 indexed target shards of Hugging Face revision
`3e1ba6e8ac98090f9f7c03a55f26269eb3850fb6`. Preparation verifies the original
shard and index SHA-256 values. Admission and loading use those same 11 shards
and check every tensor name, dtype and shape against the 857-tensor release
schema. Loading also verifies the tokenizer, template, generation settings and image
processor sidecars. The upstream conditional-generation wrapper ignores the
separate MTP companion and its inert training gate. Preparation retains the
gate in its original precision.

## Resident weights and load lifetime

Candle prepares one shard at a time on the CPU. Each of the 201 selected text
projections, including the untied LM head, replaces its original BF16 matrix
under the same key. Q8 uses GGML Q8_0 blocks of 34 bytes per 32 values. Q4
uses Q4_K blocks of 144 bytes per 256 values. All selected input widths are
divisible by 256. Both tiers retain BF16 embeddings and vision weights and the
original FP32 mHC weights, biases and DeltaNet decay parameters on disk. At
load, the decoder casts the decay parameters to BF16 as Transformers does,
then promotes them to FP32 for the gate calculation. The loader reconstructs
each packed projection on the requested device from its host blocks. Source
blocks stay in host memory during construction and the device holds one packed
copy. The decoder holds one set of weights for each of its 32 physical layers.

| Tier | Tensor payload bytes from the release geometry |
| --- | ---: |
| BF16 | 18,832,231,392 |
| Q8_0 | 11,398,482,912 |
| Q4_K | 7,433,817,056 |

These counts exclude file headers, device allocator reservations, temporary
casts and request state. The runtime widens the zero-centered normalization
multipliers before adding one, retains router weights in FP32 and executes
the vision tower in the GPU compute dtype.

## Request lifetime

The 56 visits allocate 14 independent full attention K/V pairs and 42
independent DeltaNet conv/SSM states. At batch one on CUDA, the former cost
57,344 bytes per position. Each linear slot holds a BF16 convolution tail of
shape `[1,3,8192]` and an FP32 SSM of shape `[1,32,128,128]`, totaling
90,144,768 bytes across all 42 slots for one retained state. Rewindable caches
charge the checkpoint ring depth. The model shares physical weights across
the two passes and retains separate state for each visit.

Within a routed block, attention and FFN each normalize two residual streams
in FP32. The branch consumes a single hidden vector after applying pre-gates
in activation precision. The mix matrix occupies four FP32 values per token.
The depthwise convolution accumulates BF16 tap products in FP32 and rounds the
sum to BF16 before applying SiLU in both prefill and decode. Each branch
releases its row/column-normalization temporaries after 20 Sinkhorn iterations
and casts the mix and post-gates for the residual update. Request admission
charges two residual widths in its activation and graph workspace estimates.
Vision admission also charges decoded pixels, patch rows, encoder workspace
and decoder splice inputs. These estimates do not constitute a measured device
peak.

## Production-shape proof

The ignored CUDA test `sensenova_loop_release_proof` accepts the three
`SENSENOVA_LOOP_{BF16,Q8,Q4}_SNAPSHOT` directories and a frozen upstream
oracle JSON at `SENSENOVA_LOOP_ORACLE`. The test loads one tier at a time. It
renders a text question, red and blue 256×256 images, and a 353×249 four-color
image with the production tokenizer, processor, vision tower and 4096-wide
decoder. It compares expanded prompt IDs, release EOS, tokenizer thinking
modes, selected raw logits after prefill and two teacher-forced continuations,
cold versus cached continuation logits, distinct live cache addresses,
generated answers, strict JSON and streaming cancellation. The BF16 parity
bound comes from the upstream oracle. Every tier must rank the expected
arithmetic and color tokens above the specified alternatives during cold
prefill and cached decoding. The test checks patch grid, resize, normalization
and packing against the oracle. For each packed tier it independently decodes
32 rows of the physical layer 4 value-gate projection, checks their encoding
and rounding bounds against the source BF16 rows, then compares the packed
CUDA projection to FP32 arithmetic for four basis vectors. Device proof
receipts and measured memory belong to the dedicated workflow.

The BF16 and Q4 CUDA legs also make a 1536×1024 RGB request as the first
request after a fresh provider load. Both use the same red image, prompt,
greedy settings and one-token budget. Their `SENSENOVA_LOOP_MEMORY_ENDPOINT`
receipts contain the expanded prompt count, sampled ID, generated count,
synchronized device-wide usage, and CUDA primary-context pool used/reserved
high watermarks reset separately before loading and before the request.

## Optional MTP companion

`LoadSpec::mtp_head_source` accepts the official SenseNova snapshot at the same
pinned revision. The head loader and admission read only `mtp.safetensors`
(486,582,880 bytes, SHA-256
`3b84d5143ad5c97cbeffb4ffe9d2db9f620e3cbbfa334f987a04a3cb902d08a6`),
never the neighboring target shards. Target-only loading and prepared Q4/Q8
artifacts keep the existing schema and payload unchanged. The BF16 companion
shares the loaded target's embedding and output head for every target tier.

Both native backends validate model family, geometry and the complete predictor
tensor set through the existing companion-head contract. The predictor uses
Qwen's offset RMSNorm weights and the target's YaRN/M-RoPE, with final-normalized
target hidden states as in the upstream training implementation. Drafts pass
through the shared linear verifier and per-visit cache rollback. Tree verification
remains unsupported for Loop. Missing, incompatible or unadmitted heads fall back
to the target with the existing load report; `auto` can demote a slow proposer.

The explicit `sensenova_mtp_correctness_and_benchmark` proof compares identical
greedy text and image requests with MTP off and at depths 1, 3 and 5, checks JSON
and cancellation reentry, and prints `SENSENOVA_MTP_BENCH` rows from three warmed,
alternating on/off pairs at depth 3. It requires accepted and rejected proposals.
Text and JSON tokens must match exactly. Image streams must reproduce within each
fixed decode route; a differing stream is accepted only when both cached and fresh
teacher-forced target logits put both first differing choices within the shared
engine's documented 0.25-logit BF16 bound, and their centered cache drift stays
within that bound. Every emitted token of each differing image stream is also
teacher-forced under its own history and must stay within the same target-argmax
bound. The proof logs these comparisons instead of assuming every
batched greedy stream is bit-identical to single-token decoding.
The registry selects an optimized `release` build and binds the target tier and
official head to immutable Hub snapshots;
the workflow records the exact source SHA, actual compute device, native timings,
acceptance, target forwards and CUDA graph/fallback reports. Timing rows are
measurements, not a required speedup threshold.

The shared CUDA proof supervisor reports non-isolated device admission. Paired
throughput rows are diagnostics on that recorded shared device, with no claim of
an isolated card or a guaranteed production speedup. Preserve the claim receipt,
source revision and native build profile with any timing comparison.
