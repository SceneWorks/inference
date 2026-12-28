# Muse Glimmer 1.5 reference data

Meta Platforms, Inc. and affiliates publish the tokenizer, serving template and
checkpoint metadata under Apache-2.0. The repository root includes the license.
The template under `crates/contracts/core-llm/src/glimmer` is unchanged.
The adjacent JSON files collapse identical layer names using `{}`, after
checking every occurrence against all indexed safetensors headers.

| Publisher repository | Revision | Header entries |
| --- | --- | ---: |
| meta-models/Muse-Glimmer-1.5-30B | 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa | 1,436 |
| meta-models/Muse-Glimmer-1.5-30B-INT4 | a40eef960bfbb0afd41ced4ba1fc168f46d968bf | 2,772 |
| meta-models/Muse-Glimmer-1.5-30B-NVFP4 | 10be8b0abc62ea899ac715f7d9ad29517b203604 | 2,778 |

## Prompt parity

The reference is `meta-models/muse-inference` revision
`2593f4f4ffe11e0786decd688aa620b3f4abf5c8`, under `tokenizers/glimmer_1_5`.
The BF16 checkpoint contains the same template and tokenizer bytes.
`chat_oracle.json` records every input, exact rendered UTF-8 text and the complete
one-dimensional sequence of token IDs before media expansion. Each case pins
the date to 2026-09-02. Both comparisons require exact equality.

`check_chat.py` checks the expected results against the pinned original files.
It uses immutable sandboxed Jinja2 with the publisher's whitespace and JSON
settings. The offline `tokenizer_subset.json` retains only the tested vocabulary,
its merge dependencies, byte tokens and needed special tokens. It preserves the
publisher's IDs, pre-tokenizer and merge order. Production requires the full
tokenizer. To repeat the independent check with a local publisher snapshot, run

```sh
uv run --no-project --with tokenizers==0.21.4 --with jinja2==3.1.6 python crates/llm/testdata/glimmer/check_chat.py "$SNAPSHOT"
```

## Geometry and numerical checks

The reference sources are vLLM `db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9`
and SGLang `fe4a794aaf700b3800eaa78a699262dc09740e81`. The geometry generator
documents input files and versions. The geometry fixture records dimensions,
checksums, expected outputs, sampling and tolerance values. Exact comparisons
cover tensor names, dtypes, shapes, window permutation, cache capacity, media
order, timestamps, RGB resampling and BF16-rounded normalized video. Image
normalization allows absolute error 2e-7. FP32 position interpolation allows
absolute error 5e-5 with zero relative error, following vLLM's
`tests/models/multimodal/generation/test_muse_vision_encoders.py`. Check the
2,048-position window both before and after eviction. Accept the last absolute
position 1,048,575 and reject 1,048,576, including a chunk that crosses it.

These fixtures execute no learned layers. The explicit model-proof workflow owns
learned numerical parity and device evidence. The pinned vLLM FP32 vision
batching-invariance test uses absolute and relative tolerances of 1e-4. That
threshold applies only to that comparison.
