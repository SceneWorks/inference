# MOSS-Image native contract (sc-26322)

This foundation prepares native MLX and Candle providers; it does not register an executor.
`gen_core_moss_image::moss_image` is the backend-neutral authority for model identity, request resolution,
precision policy, advanced inputs, tensor coverage and author sampling. Python is not a
production dependency. Backend providers must call `MossImageResolved::resolve` before
allocation and implement `MossImageAdvancedGenerator` beside the ordinary `Generator` API.

## Frozen authority and assets

| Model | Repository | Revision | License authority |
| --- | --- | --- | --- |
| Base | OpenMOSS-Team/MOSS-Image-Base | 1ceede80badddd6a7812069619edaa5633587192 | bundled LICENSE, Apache-2.0 |
| SFT | OpenMOSS-Team/MOSS-Image-SFT | fc5de0d56fc910cbca6f6625a70f5f582b26deb1 | bundled LICENSE, Apache-2.0 |
| Optional 8-step distillation | lodestones/MOSS-Image-SFT-8-steps-dmd | 5ff314b4c1470876b114b810146085db8a181a6e | README metadata, Apache-2.0; package has no separate LICENSE file |

Primary sources: [frozen pipeline](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/fc5de0d56fc910cbca6f6625a70f5f582b26deb1/pipeline_moss_image.py),
[frozen tokenizer template](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/fc5de0d56fc910cbca6f6625a70f5f582b26deb1/tokenizer/chat_template.jinja),
[frozen distillation instructions](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd/blob/5ff314b4c1470876b114b810146085db8a181a6e/README.md).
Pipeline SHA256: `1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31`.
Small frozen config bytes and their source hashes live in
`crates/contracts/gen-core/tests/fixtures/moss_image/`. The golden fixture records its provenance.
They contain no weights or generated images. Its 50-step schedule is retained from an existing
successful author-pipeline receipt; that historical run supplies scalar expected values, not
native acceptance or a quality claim.

`SNAPSHOT_FILES` enumerates all required Base/SFT files: three transformer shards/index/config,
four encoder shards/index/config, tokenizer/config/chat template, scheduler config, VAE
weights/config and LICENSE. This is a complete role inventory, not a requirement to duplicate
shared weights in the Base directory: a Base transformer-only snapshot uses the exact SFT
shared snapshot passed as `LoadSpec.components["moss-shared-snapshot"]`. SFT may likewise pass
that component explicitly. Never discover it from a user cache or environment variable.
Provision by exact revision and bind actual file contents through
existing prepared source pins and shard-index validation. Repository/revision strings alone
are not file-content verification. Never execute the package's Python code at runtime.

The Qwen3.5 encoder has 32 hybrid blocks, hidden width4096, and a `language_model` decoder
root. Its checkpoint has no language-model head: use `from_weights_headless` and
`forward_hidden`, with fresh per-prompt state and no padding during the encoder forward.
`ChatTemplate::MossImageQwen35` matches the single-user template: trim outer user whitespace,
preserve the content inside it, add the assistant generation prefix and `<think>\n`.
Right truncation includes template tokens and is limited to1–4096 tokens. No generated
reasoning is sampled. Encoder hidden rows are final-normalized, not vocabulary logits.

The VAE is AutoencoderKLFlux2 with 32 raw /128 packed channels, FP32 BN statistics and decode,
epsilon1e-4. Encoder widths are `[128,256,512,512]`; decoder widths are
`MOSS_VAE_DECODER_CHANNELS=[96,192,384,384]`. Pass the latter explicitly to the reusable
config-driven FLUX2 decoder. Packed channels split `(c,ph,pw)` with `c*4+ph*2+pw` order.
Do not load an ordinary large-decoder VAE or substitute a Qwen3 encoder.

## Requests and complete native surface

Provider IDs are `moss_image_base` and `moss_image_sft`. A fresh
`GenerationRequest::default()` has `moss_image=None`; `MossImageOptions::default()` has
acceleration `Off`. Supplying optional components does not turn acceleration on.
Ordinary defaults are50 requested steps, CFG3, shift5, training shift1, negative prompt empty,
unconditioned skipped block22, SLG off, context4096. An explicit empty skip list disables
unconditioned skipping. Indices0–41, nonnegative finite scales and
`0 <= start <= stop <= 1` are checked. The interval is measured in actual deduplicated
sampling steps; it controls both unconditioned skipping and the extra positive SLG branch.
CFG is used whenever scale differs from1, including0. CFG=1 plus SLG uses the author's
`skipped + scale*(conditional-skipped)` formula.

Preserve text, multilingual content, tag sequences and compact JSON/layout strings as prompt
content. Layout is text conditioning (`summary.caption`, `items`, `bbox_format:"yxyx"`,
`bbox_coord_space:"abs_centralized"`), with generation dimensions matching its canvas.
The ordinary frozen model API exposes no reference-image editing or control tensors.
The separate native MLX edit surface uses the pinned chinoll adapter through
`Generator::generate_moss_image_edit`; see the MLX provider README for its typed inputs,
package identity, admission and numerical validation. Edit+DMD remains rejected.

The generic request carries prompt/prompt_batch, count, dimensions (positive multiples16),
seed, steps, guidance/negative prompt and optional typed MOSS controls. The native advanced
trait additionally accepts positive/negative FP32 embedding buffers `[B,S,4096]`, optional
binary masks `[B,S]`, per-prompt negative text batches, supplied FP32 NCHW noise `[B*count,128,H/16,W/16]` and latent output.
Each mask row must retain a token. Embeddings and text are mutually exclusive; an empty
prompt is a valid actual text prompt when no embeddings are supplied. Upload embeddings in
the intended encoder dtype and compact masked tokens per sample, preserving order.
`validate` returns total output count after prompt-batch × image-count expansion. Native
providers preserve per-image seed/provenance and cancellation/progress through normal runtime
contracts. The backend owns device buffers; these advanced inputs provide a portable CPU
interchange without introducing tensor types into gen-core.

## Author sampling and precision

`moss_image_schedule` implements V2 nearest-training-grid Euler: construct the shifted
inference grid, snap to the1000-point training grid, choose the lower sigma on exact ties,
remove consecutive duplicates, append zero. Feed `sigma*1000` to the transformer. Use
requested steps for schedule construction and actual step count for progress/SLG. The fixed
noise, CFG/SLG and Euler updates are FP32, as is VAE decoding. Official DiT and text encoding
are BF16. RoPE frequencies/phase/sin/cos are FP32 before casting to activation dtype;
`moss_time_features` computes the time sinusoid in FP64 then casts once to FP32.

Acceleration is SFT-only. With `Dmd(UnmergedBf16)`, require exact SFT parent plus
`moss-dmd-lora`, `moss-dmd-time`, `moss-dmd-dataspace` named `LoadSpec.components`.
The matching files are `lora.safetensors`, `time_embedding.safetensors`,
`dataspace.safetensors`. `validate_dmd_package` requires exact tensor coverage, shapes,
finite FP32 values, rank128/alpha128 on all six projections in all42 blocks, all four
time-MLP tensors and both shared/head modulation biases. The low-rank output remains FP32
and is added to the backbone output after promoting that output to FP32. Keep the time MLP
and both full modulation modules FP32. Do not BF16-merge, narrow the residual before adding,
or apply only the time tensors without their companion biases.

`Dmd(FullFp32)` selects the author-published full FP32 distilled transformer (four
shards/index/config), plus dataspace. It must load AND execute FP32, without autocast.
The named components are `moss-dmd-transformer` and `moss-dmd-dataspace`. This is a precision
option, not another model variant. The package also includes `generator.safetensors`, a
redundant combined representation; the native canonical unmerged route uses the separate
files for exact key validation. Neither published precision route asserts equality to the
other: the historical mixed-vs-full precision threshold result is not an adoption gate.

For either DMD precision, validate FP32 finite `latent_mix.Q [128,128]` and `step_codes [8]`.
Accept trained prefixes1–8, default8. There is no CFG, Euler, negative prompt, scheduler,
SLG, layer skipping or selectable shift in this mode. Start `x0=0`, retain the same noise z,
then for each selected code compute `x=z+Q*x0`, predict v, and replace `x0=z-v`.
`moss_dmd_input` / `moss_dmd_update` specify that recurrence and matrix orientation;
backends implement equivalent device operations. Never blend fresh noise or Euler sigma
deltas into it. Decode final x0 through the same VAE.

Every cache/load identity includes the selected variant, acceleration/precision policy and
all exact content pins. OFF→ON→OFF requires separate immutable loaded state or a full reload;
no ordinary request may inherit DMD LoRA/time replacements from cached accelerated state.
Reject absent components and incompatible parent/mode/control combinations before execution.

## Canonical JSON and execution receipts

`MossImageOptions`, `MossImageResolved` and validated `MossImageExecutionReport` implement
serde serialization/deserialization. Use these types directly at product transport boundaries;
do not implement another boolean/string parser in each route. Acceleration is exactly one of
`"off"`, `"unmerged_bf16"`, `"full_fp32"`; unknown fields/variants, invalid controls and nonfinite
numbers are refused. Missing options fields use the ordinary defaults. Null or omitted
`uncond_skip_layers` uses the author default; an explicit empty list disables ordinary skipping.
Examples:

```json
{"acceleration":"off","max_sequence_length":4096,"uncond_skip_layers":null,"slg":null,"training_shift":null}
```

```json
{"acceleration":"unmerged_bf16","max_sequence_length":4096,"uncond_skip_layers":null,"slg":null,"training_shift":null}
```

The advanced native trait carries the same `&mut dyn FnMut(Progress)` callback as
`Generator::generate`, alongside the request's cancellation flag. Embeddings/masks/noise/latent
output belong to that native advanced interface; this contract does not introduce a REST tensor
upload route or authorize a product to advertise one.

`Generator::moss_image_execution_report()` defaults to None for compatibility. MOSS providers
clear their receipt under the lifecycle lock **before validation or work on every attempt** and
publish only after every output succeeds and the final cancellation check passes. Load or mode
replacement creates fresh state. Failure/cancel leaves None. The worker must serialize generation
and receipt retrieval as one operation; this getter is last-completed state, not a concurrent job
lookup. No receipt may be reconstructed from settings after an execution failure.

Construct `MossImageExecutionData` from actual consumed inputs, then
`MossImageExecutionReport::new(data)`. `report.data()` returns immutable facts; deserialization
passes the same validator. It checks effective resolved controls, exact consumed config/shard/
tokenizer/auxiliary file set and identities, sigma schedule or DMD prefix/matrix digest, expanded
batch/output geometry, actual noise/seed and conditioning digests/valid lengths, published dtype
islands and complete adapter installation. Digests are lowercase64-character SHA256 hex strings.
Use `MossImageAssetReceipt::from_pin` with retained verified `PinnedWeightsFile` tokens;
consistency validation is not independent proof that an arbitrary claimed digest is genuine.
No raw prompt text is copied into these receipts. The execution-device kind is explicit
`cpu`/`mlx`/`cuda`/`metal`: the reused Candle text tower computes FP32 on CPU and BF16 on GPU.
These facts describe actual execution, not a new checkpoint or quantization variant.

Full-FP32 DMD is the author's **already distilled** FP32 `transformer/` plus dataspace. It does
not load a second LoRA or apply the delta again. The unmerged policy uses the official SFT BF16
transformer plus the separate FP32 adapters/replacements. An FP32 cast of the official SFT
backbone with another unmerged addition is not silently substituted for the published full
checkpoint's arithmetic.

The sc-26322 review fix pins CPU FP32 linspace's step and two endpoint anchors before nearest
grid snapping. In the seven-step shift1 case the lower neighbor at the sixth inference point is
training index166 (sigma0.16700001060962677), not167. Nondefault fixtures generated with
CPU torch2.9.1 cover inference/training shifts and exact endpoints without model execution.

### External LoRA alpha

External PEFT MOSS LoRAs use a per-target alpha tensor first, then file metadata
`alpha` or `ss_network_alpha`. When neither is present, alpha defaults to that
target's tensor rank, so the residual uses unit scaling before the requested
adapter strength. Ranks may differ between targets. Present malformed or non-finite
alpha still fails validation; native SceneWorks adapters retain their required stamps.

## Ordinary SFT sampling and four-step turbo

Ordinary SFT accepts Euler and the shared ER-SDE solver with the native training grid,
Simple, Beta, Normal, or SGM Uniform. The published Euler/training-grid pair remains the
implicit default. Base and editing retain the published pair; DMD retains its fixed codes.
Curated schedules use the shared shifted flow schedule builders, with sigma times scaled
by 1000 at the MOSS transformer boundary. Reports bind the selected solver, schedule and
seeded step-noise policy. Old reports without the new optional selectors still deserialize.

`Turbo4Fp32` selects the merged FP32 transformer from
`akhaliq/MOSS-Image-SFT-4-steps@2ded95c37a029360245926fe72e475e30039bbfb`.
The source authority is its pinned model card and five transformer files, whose exact
sizes and SHA-256 identities are in `gen-core/src/moss_image_assets.rs`. Its license is the
model-card Apache-2.0 declaration; no standalone LICENSE is present. No author Python code
is added to production. Shared SFT encoder/tokenizer/VAE/scheduler assets retain their pins.
The model defaults to the release Euler schedule, guidance 1 and four steps (4-8 supported
for the author's high-resolution recommendations), with no CFG, SLG, PAG or data-space
recurrence. Its optional transformer component has independent source/cache identity;
OFF never loads or inherits it.

`Turbo4Bf16` (wire `turbo4_bf16`) runs the same distillation from its published LoRA instead:
the stock BF16 SFT transformer plus `moss_image_sft_4step_v2.0.safetensors` at the same pinned
revision (component `moss-turbo4-lora`, FP32, rank 128/alpha 128, the shapes of
`dmd_lora_shapes`). That frozen name and the repository's moving `lora.safetensors` hold the same
bytes at this revision, and the merged transformer above equals the SFT weights plus this LoRA,
computed in FP32. Defaults and sampler choices match `Turbo4Fp32`. As in the author's
`apply_lora.py`, the FP32 residual is rounded to BF16 and added to the BF16 projection
output; time embedding and modulation stay BF16, and no time replacement or data-space file is
used. Do not merge this LoRA into BF16 weights: over 80% of its delta is below their rounding
step. For every mode, the distillation LoRA to apply comes from
`MossImageAcceleration::unmerged_lora`.

The selected weights and largest owned shard are
charged through the existing provider memory-estimation paths. Users may select Euler or
ER-SDE with any supported SFT scheduler for four-step turbo; release recommendations
remain defaults, not mandatory sampler choices. This does not change the custom
recurrence used by the legacy eight-step data-space DMD package.

## Candle inference memory admission

Text-to-image admission uses the same score-element budget and query-row planner as
MOSS's shared materialized attention fallback. It reserves FP32 scores and probabilities
for one planned chunk, plus the existing linear activation, conditioning, decoder,
selected-weight, source-shard and fixed-overhead allowances. This applies to ordinary,
eight-step DMD and four-step turbo generation; it does not change sampling or precision.
At 2048 square with 4096 conditioning tokens, the dense transformer attention allowance
was 75 GiB; the chunked allowance is below 8 GB. For single-image DMD, the unchanged
18 GiB decoder workspace is then the largest phase workspace. These are structural
estimates, not measured device peaks or calibrated optimized-fit claims.

Edit generation retains its dense body allowance: its BF16-rounded eager attention is
not query-chunked, and the additional reference estimate subtracts that dense body
allowance. Both cold edit admission and in-generator edit admission use this policy.
Automatic attention chunking is distinct from request-selected chunk sizes, VAE tiling
and transformer block streaming, which this provider still rejects. Sequential phase
residency and worker batch splitting remain available through their existing paths.


## Warm models and adapter composition

The shared generator-cache interface permits a provider to replace a prepared adapter
stack while retaining immutable base components. Reconfiguration runs exclusively on
the cache owner, validates the base identity and incoming file seals, and bounds the
coexisting replacement factors and source staging against the live backend budget.
Unsupported or nonfitting updates retain the ordinary cold-load path. A rejected adapter
update leaves the previous cache entry intact; changing actual base weights or precision
still invalidates it. Candle and MLX MOSS implement this interface by sharing frozen
weight handles and replacing only custom residual factors and their execution receipts.

An acceleration mode or an imported transformer is a different load, but most of it is the same
files. `try_reconfigure_sources` lets the cache owner move a warm generator to such a load
instead of dropping it. Candle MOSS runs the checks of a cold construction, then keeps the text
encoder and the decoder when both loads seal the same content. It keeps the transformer when the
new mode runs the same sealed shards at the same dtype, as Off, `turbo4_bf16` and `turbo8_bf16`
do: the published LoRA is never merged, so it is dropped before conditioning and the next one is
attached to the same base tensors. `unmerged_bf16` replaces base tensors, so it never shares its
transformer. Everything kept is reported by `retained_weight_bytes` and stays part of the one
cache entry. Staged loads, unsealed loads and edit requests keep nothing, and MLX MOSS does not
implement this.

Resolution, seed, prompt and sampler changes remain request state, outside load identity.
Candle MOSS retains prepared per-mode metadata with the warm generator; cancellation and
source mutation checks remain active. Metadata preparation reads only bounded safetensors
headers inside the existing approved file-seal bracket, rather than hashing every weight
payload again. Initial file acquisition uses the shared proven-digest memo/store; actual
new weight materialization retains its owned-byte authentication. Candle hashes each chunk of a
shard while it reads the next one. Shards are still read one at a time, because a second shard in
flight would have to be charged as a second owned shard.
