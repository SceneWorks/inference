# Native Glimmer packed reference proof

Dispatch `real-weights.yml` with `profile=glimmer-quant-native` and the exact
`glimmer_quant_native_request` JSON. This route calls the separately registered
native proof for one target, numerical mode, residency composition and device
policy. It is excluded from generic proof selection and ordinary CI.

```json
{"selection":"glimmer-quant-native","source_sha":"<full git SHA>","backend":"mlx","policy":"glimmer-quant-native-mlx-nax-staged-v1","build":"mlx_q8","mode":"native-bf16kv","layer_residency":"sequential","offload_policy":"sequential","download_missing":true,"quant_reference":{"source_sha":"<quant reference SHA>","run_id":123,"run_attempt":1,"artifact_id":456,"artifact_sha256":"<bare SHA-256>"},"bf16_reference":{"source_sha":"<BF16 reference SHA>","run_id":321,"run_attempt":1,"artifact_id":654,"artifact_sha256":"<bare SHA-256>"}}
```

Select `mlx_q8` on MLX or `candle_q8` on Candle CUDA with `native-bf16kv`.
Both providers accept the exact official `int4` package with `w4a8-q4kv`,
`w4a8-bf16kv`, `w4a16-q4kv` or `w4a16-bf16kv`. Candle CUDA alone accepts
`nvfp4` with `mixed-bf16kv` or `mixed-nvfp4kv`. Each run selects exactly one
mode. Candle sequential decoder residency stages vision, so its request must
also select sequential component offload when decoder residency is sequential.

| Policy | Runner selection | Guard |
| --- | --- | --- |
| `glimmer-quant-native-gpu0-v1` | Registered CUDA physical GPU0 | 80 GiB GPU cap, 6 GiB GPU reserve, 96 GiB host cap, 8 GiB host reserve, 7,200 s |
| `glimmer-quant-native-gpu1-v1` | Registered CUDA physical GPU1 | Same fixed guard on GPU1 |
| `glimmer-quant-native-mlx-nax-v1` | Existing NAX real-weight MLX route | 96 GiB host cap, 8 GiB reserve, 7,200 s |
| `glimmer-quant-native-mlx-nax-cv-validation-v1` | Existing NAX CV-validation real-weight MLX route | Same fixed MLX guard |
| `glimmer-quant-native-mlx-nax-staged-v1` | Existing NAX real-weight MLX route | 32 GiB host cap, 8 GiB reserve, 18,000 s |
| `glimmer-quant-native-mlx-nax-cv-validation-staged-v1` | Existing NAX CV-validation real-weight MLX route | Same fixed staged MLX guard |

The staged policy requires both sequential decoder and vision residency.
The policy is explicit. A short-of-memory or busy selected device waits or
refuses under the existing guard. The controller does not change the selected
policy or fall back to a different CUDA UUID. The selected MLX route uses
the existing host Metal lease. The loaded model's estimates and observed
peak memory must fit the selected guard; runner labels alone establish no
memory capacity or qualification.

The metadata plan binds the exact native Git tree, source files, backend,
test FQN and feature set, model row, numerical mode, residency and reference
coordinates. The producer authenticates both completed reference artifacts,
including their shared BF16 receipt, selected source bytes and ancestor
closure. It discovers one ignored native test executable under a metadata
supervisor, hashes it, and runs that exact test with the selected physical
lease. The test records actual consumed base shard, config and tokenizer
reader receipts. The child writes every frozen case's observed token IDs,
absolute positions and media ranges, actual native f32le logits, media
projection rows and post-layer taps 1, 13, 25, 37 and 49, plus the actual
runtime mode, cache, source, load estimates and ordinary short generation
result. The parent recomputes each comparison from the independent stored
primary/shadow rows with the frozen limits and checks Q8's BF16 fidelity gate.
QAD fidelity remains report-only against the separately optimized BF16 source.

The uploaded `glimmer-quant-native-<sha>-<run>-<attempt>` archive includes the
plan, exact child receipt, native rows, discovery and body supervision logs
and accepted parent receipt. The parent verifier checks actual device/body
completion, release and resource evidence, all output digests, frozen cases,
source binding and comparisons. Unaccepted runs publish a separate diagnostic
artifact. Neither the native base proof nor the reference artifacts qualify
adapter, draft or training behavior; those require their separately registered
device proofs. Native generation across task types, lifecycle, memory and
performance evidence remain part of the tier qualification.
