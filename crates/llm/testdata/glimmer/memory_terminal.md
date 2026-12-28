# Native Glimmer memory and latency terminal capture

`SW-7636` prepares the producer. `SW-7607` owns actual terminal measurement, verification and publication. No measurement is claimed here. Normal CI only exercises metadata and synthetic receipt refusal checks.

`python3.12 scripts/release/glimmer_memory.py matrix` lists each distinct loaded weight set: BF16, backend-specific Q8 and official INT4 for MLX and CUDA, plus official NVFP4 for Blackwell CUDA. Each can load the matched assistant, the pinned PEFT fixture, or both, or load the base alone. Distinct weight sets are separate model quants for the evidence rule. The published BF16 source pairs with the BF16 assistant; both prepared Q8 builds use that same pinned BF16 assistant and BF16-origin adapter. INT4 and NVFP4 each use their own publisher assistant and exact QAD adapter. Missing pins and unsupported native combinations fail rather than silently choosing other weights.

Each weight set has exactly two captures of the same long-context image request (96 generated tokens, fixed greedy sampling and the same draft depth if the assistant is loaded). Both anchors preserve the weight set and the representative request. Plain runs request explicit Off; the paired run requires advertised and observed depth 8, the dedicated block-draft report, no fallback or adaptive demotion. They exercise the vision tower and cross the 2,048-token window. The capture rejects early termination, different observed prompt lengths or generated counts, unqualified graph pools, draft fallback, wrong adapter identity, unexpected prefix budget and an incorrect settled residency mode.

| Control | Resident | Optimized |
| --- | --- | --- |
| Decoder layers, vision components | Resident after use | Sequential, release after use |
| Prefix cache | 1 GiB | Disabled |
| CUDA graphs | Disabled (unqualified for Glimmer) | Disabled |
| BF16 and prepared Q8 | Native BF16 KV | Native BF16 KV |
| INT4 | W4A16, BF16 KV | W4A8, Q4 global KV |
| NVFP4 | Native mixed, BF16 KV | Native mixed, NVFP4 global KV |

Local KV always stays BF16. The native stream observation verifies layer materialization and release, including exact equality of the two counts to 52 times the completed passes. The receipt separates native allocator observations and process guard scope. On CUDA it also has the most that the allocation pool held from the driver during the request (`conversation_pool_reserved_peak_bytes`), freed memory that the pool kept included. The resident anchor has no supported memory optimization engaged, with the ordinary load's mandatory placement rules. A lower memory estimate, unused vision tower or two independently chosen devices cannot supply an anchor.

After source and provider APIs settle, queue the existing `real-weights.yml` explicit `glimmer-memory-terminal` profile at the exact feature SHA. Example request for one CUDA INT4 base pair, with illustrative operational caps that must fit the selected physical card and host:

```json
{"source_sha":"<exact commit>","backend":"candle-cuda","build":"int4","adapter":false,"draft":false,"device_index":0,"host_gib":96,"device_gib":80,"download_missing":true}
```

```sh
gh workflow run real-weights.yml --ref <feature-branch> -f profile=glimmer-memory-terminal -F glimmer_qualification_request=@request.json
```

For MLX, use `backend: "mlx"`, `device_index: null`, `device_gib: null`, and a host footprint cap appropriate to the physical Mac. `download_missing` must be true. The workflow takes a registered CUDA UUID lease or the existing Metal execution lock, uses the managed build slot and stages only pinned files through the shared native snapshot allowlist, including the separately sealed publisher sidecars omitted by the older independent oracle manifest. Both endpoints run sequentially on the same physical host under the guard. No automated Cartesian sweep is registered.

The two guarded runs require the original supervised process admission/lease/watchdog evidence and the actual device identity. The native capture reads the CUDA UUID and ordinal from the loaded provider context, and its allocator readings must fit the same cap. The Metal capture requires the actual stream and host post-census. Prefill and decode use actual backend timings.

Retain `plan.json`, both `resident` and `optimized` directories, and `glimmer-memory-receipt.json`. Run `python3.12 scripts/release/glimmer_memory.py verify <artifact-directory>` to reconstruct the receipt from the raw request, scenario, native record, guard and run files. The native artifact also captures source/build/mode identity, adapter and draft bindings, exact hardware, settled stream and vision state, load and request memory observations, admission scope, and prefill/decode/first-token/wall latency.

Use both measured endpoints with the established memory estimator and the recorded request geometry to price intermediate supported controls and other requests. The raw receipt keeps their digest, estimator source content identities and actual estimator load inputs, tagged estimated separately from allocator observations. No other cell is measured by this producer. State measured versus estimated evidence, estimation uncertainty and applicable geometry separately. Any additional measurement needs the documented estimator-invalidating reason. The architecture's context limit and the separate long-context/quality/correctness proofs are not inferred from either anchor.
