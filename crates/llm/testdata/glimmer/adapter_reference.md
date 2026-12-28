# Independent Glimmer PEFT serving reference

This manual oracle uses the three existing pinned adapter fixtures under
`peft/`. Each has 16 F32 A/B tensors across eight logical projections, rank 1
by default, rank 2 for the attention gate, alpha 2 by default and alpha 3 for
the MLP gate. Scaling is `alpha / sqrt(rank)`. The exact raw config and
safetensors hashes bind the canonical adapter digest. BF16 and both
source-derived Q8 packages use the same BF16 fixture. The independent INT4
and NVFP4 QAD packages each use their own exact fixture. A BF16-origin adapter
for a QAD package is refused until that separate transfer is qualified.

Dispatch `real-weights.yml` with `profile=glimmer-adapter-reference` and the
shared input `glimmer_qualification_request`. For example, the first reference
uses the fixed CUDA GPU1 policy on the exact BF16 source:

```json
{"selection":"glimmer-adapter-reference","source_sha":"<full git SHA>","policy":"glimmer-adapter-reference-gpu1-v1","build":"bf16","mode":"native-bf16kv","adapter_origin":"bf16","adapter_digest":"sha256:502883fbd922181f4c334a5e6fbb4c9993eea576f7ef16d3768ba0a36479ff57","download_missing":true,"bf16_reference":{"source_sha":"<BF16 reference SHA>","run_id":123,"run_attempt":1,"artifact_id":456,"artifact_sha256":"<bare SHA-256>"},"base_reference":{"source_sha":"<BF16 reference SHA>","run_id":123,"run_attempt":1,"artifact_id":456,"artifact_sha256":"<bare SHA-256>"},"adapted_bf16_reference":null}
```

- Select exactly one of BF16, MLX Q8, Candle Q8, four INT4 modes or two NVFP4
  modes with its existing source-pinned numerical mode identifier.
- `base_reference` identifies the accepted unadapted independent reference
  for that exact stored build and mode. BF16 uses its original standalone
  reference coordinate. All quantized builds use the exact accepted quantized
  reference coordinate and its paired original BF16 artifact.
- Both Q8 packages require the accepted independent adapted BF16 artifact
  using the same adapter digest and original BF16 reference. Supply its
  coordinate as `adapted_bf16_reference`. Other builds specify `null`.
- Explicitly select `glimmer-adapter-reference-gpu0-v1` or
  `glimmer-adapter-reference-gpu1-v1`. Both use the existing 80 GiB CUDA cap,
  6 GiB device reserve, 96 GiB host cap, 8 GiB host reserve and 7,200 s
  deadline. No alternative GPU is selected after refusal.

The independent PyTorch calculation reuses the frozen architecture and stored
weight equations. For every adapted logical projection it computes the
original-input residual `B(A(x.float())) * alpha / sqrt(rank)` in FP32 after
the base projection's own primary or shadow rounding. It adds the rounded
base in FP32 and casts once to that base dtype. Packed activations and weight
scales are never substituted for the adapter's original input.

The primary BF16 and shadow FP32 passes run every frozen reference case and
capture logits, media projection rows and configured post-layer taps. Native
format parity uses the existing calibration rule (two times each observed
primary-versus-shadow maximum absolute and RMSE error, four times cosine
distance), plus stable top-token IDs for sufficient margins. The oracle also
requires a nonzero adapted logit change against its own unadapted checkpoint
reference. All eight actual module witnesses retain an original BF16 input
row, rounded base, FP32 residual and rounded adapted output. Independent
host arithmetic recomputes each two-stage dot product from the exact raw F32
factor bytes and checks the propagated per-dot FP32 roundoff bound and exact
single-rounded BF16 sum. It requires a nonzero residual at every target,
without assuming the small deterministic fixture flips a greedy top token.

Q8 fidelity compares corresponding independently adapted BF16 logits,
projection and tap rows at the same adapter digest. It applies the existing
frozen Q8 thresholds (relative RMSE 0.10, relative maximum absolute 0.20,
cosine distance 0.005, logits mean KL 0.02 nats, JS 0.01 nats and mean NLL
increase 0.10 nats). QAD fidelity to BF16 is not asserted. The stored same-mode
unadapted delta and exact residuals establish separate QAD adapter arithmetic.

The controller authenticates successful ancestor reference run/attempt/artifact
digests, exact checkpoint and adapter manifests, pre/post source hashes and
actual owned CUDA process, card UUID/index, allocation and release evidence.
The accepted archive is `glimmer-adapter-reference-<sha>-<run>-<attempt>`.
Its verifier recomputes all row and residual records from bounded exact files.
Failed or refused jobs publish separate unaccepted diagnostics. The independent
reference is a prerequisite for actual native adapter qualification. It does
not establish provider adapter capability, draft behavior, performance or
BF16-origin transfer to independent QAD weights.
