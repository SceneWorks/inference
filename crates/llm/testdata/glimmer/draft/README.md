# Muse Glimmer 1.5 official DFlash2 metadata fixtures

These are tensor-neutral metadata snapshots checked independently from the three publisher
repositories and exact revisions listed in `release/glimmer-draft-manifest.json`.
The config JSON files live with `core-llm/src/glimmer/draft/`. The index and packed quantization
sidecars here preserve their publisher bytes. Each `.header.json` contains the actual
safetensors header JSON, with only the end-of-header space padding replaced by a newline.
The contract tests restore the padding and check the header SHA-256, every tensor entry,
and the complete byte-range layout. They never materialize any learned tensor.

Acquisition used the Hugging Face tree API at each exact revision. The API's LFS object IDs
supply complete SHA-256 identities for `model.safetensors`. The small files were fetched at those
same revisions, validated against the API's Git blob SHA-1 and size, then hashed with SHA-256.
Two bounded HTTP Range requests per header read bytes `0–7` and `8–(7 + header length)`;
all returned HTTP 206 with exact content-range and body length. A second independent header
read confirmed the raw header SHA-256 and final padding. No full weight file was downloaded.
The revision-specific model-info endpoint independently reported the requested commit and
`apache-2.0` for each source. License and usage-policy source file sizes and SHA-256 values are
preserved in the manifest. The pinned target tokenizer (`c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`)
defines all 202,048 embedding rows, including mask ID 201818 as `<|reserved_special_token_1818|>`.

| Draft | Tensor keys | Payload bytes | Header bytes |
| --- | ---: | ---: | ---: |
| BF16 | 81 | 5,544,319,488 | 8,928 |
| INT4 | 153 | 1,750,399,488 | 17,008 |
| NVFP4 | 153 | 1,870,207,632 | 16,200 |

The two packed checkpoints each replace 36 logical matrices with three stored tensors each,
keeping 45 BF16 tensors. INT4 is fractional group-256 W4A16 with BF16 activations and sliding KV,
raw U8 codes in low-nibble-even-column order and F16 scale/offset. NVFP4 is group-16 W4A16 with
U8 packed E2M1 codes, F8_E4M3 block scales and scalar F32 global scale for each matrix. Both retain
all convolution and candidate-selector arrays. The five draft layers use noncausal block attention
and a window of 2,048, block size 16, and zero-based target-output taps 1, 13, 25, 37 and 49.
The target embedding and LM head are reused raw (no added input scaling or target logit multiplier
or softcapping). Both native Q8 target variants have an explicit BF16-draft pairing; the BF16 target
and the official QAD variants require their own matching pinned assistant.

These files are metadata/format evidence. Actual draft execution, sampled target-distribution
parity, cache rollback, device fit, and measured speculative speed belong to SW-7600.

## Native draft body qualification plan (SW-7600)

The native constructors use the sealed draft manifest and physical load groups. They bind the
36 packed projections using the existing fractional-INT4 W4A16 or ModelOpt NVFP4 W4A16
operators. All retained BF16 tensors keep their publisher precision, including convolution and
candidate-selector projections. The generic affine draft conversion and shadow-head path are
not used. Native source identity includes the complete weight digest and exact target build;
provider cache namespace must additionally identify the active target adapter.
Candle uses its existing eager static ring for the official draft. Both append and block CUDA graph
captures are explicitly refused because their retained per-shape graph pools are not yet included
in the draft memory estimate. The provider can report the named refusal with its target graph
telemetry. SW-7600 must qualify and price the pools before enabling draft graph capture.

Device verification belongs in the dedicated model-inference workflow. The independent eager
reference should bind the exact assistant revision, target revision/variant, inputs, frozen
numeric limits and backend settings. Use the pinned upstream DFlash2 equations from vLLM
`db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9` (`qwen3_dflash.py`, `qwen3_dflash2.py`)
and SGLang `fe4a794aaf700b3800eaa78a699262dc09740e81` (`models/dflash.py`,
`model_runner_components/spec_aux_hidden_state.py`). The latter maps Glimmer's configured
zero-based output layer IDs to the following layer's input capture. The reference must preserve
both packed source layouts and their independent W4A16 arithmetic, including raw target
embeddings and LM head. The native constructor routes are build-tested without execution.

The learned proof must compare context FC and normalization, Q/K normalization and RoPE,
attention/MLP dynamic convolutions, block hidden rows, unary logits, candidates and rank-256
selector scores for all seven backend/target pairs. Include full trained 16-row noncausal
blocks at short proposed depths, final-budget short blocks, absolute position rotation past
2,048, rejected proposals, committed-only context append, and prefix snapshot restoration.
The end-to-end proof must additionally cover the live target's text/image/video/tool prefix
capture, plain versus speculative greedy and sampled equivalence, cancellation/fallback,
measured speed/memory, and adapter isolation. Neither normal CI nor local metadata checks
execute this work.
