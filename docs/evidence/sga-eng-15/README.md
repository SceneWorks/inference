# SGA ENG-15 · DEC-1 (c) Pilots — Evidence & Gate Decision (`SW-F347` / `SW-7026`)

## Decision

**Decision: GO (pilot gate passed).**

All DEC-1 (c) pilot gate requirements in `SW-F347` (`E1`–`E4`, tracked under `SW-7023`, `SW-7024`, `SW-7025`, and `SW-7026`) passed against the exact pre-feature baseline `89c06f33a51d72ae7104db7cf2eacd80273e93a4` on both shipped backends (MLX Metal and Candle CUDA) and on the iOS `aarch64-apple-ios` binary-size contract (`XL-3`).

**Scope boundary:** This GO decision records pilot validation only. No additional model-family rollout wave is executed in ENG-15, and no numerical, speed, memory, or binary-size tolerance waiver is inferred from these pilots. Subsequent rollout waves remain separately planned and gated.

## Architectural Summary

- **Zero-tensor contract crate (`crates/contracts/gen-backend`, package `sceneworks-gen-backend`)**: Defines `TensorBackend`, `LayerBackend`, `AutodiffBackend`, `ParameterSet`, `OpMode`, `DType`, `NormDtype`, `RopeStyle`, `RotationAxes`, and delegation macros (`delegate_tensor_backend!`, `delegate_layer_backend!`, `delegate_autodiff_backend!`).
- **Feature-gated backend adapters**:
  - `MlxLayerBackend` (`crates/media/mlx-gen/src/backend.rs`, gated behind `mlx-gen/backend`).
  - `CandleLayerBackend` (`crates/media/candle-gen/candle-gen/src/backend.rs`, gated behind `candle-gen/backend`).
  - `runtime-ios` never enables `mlx-gen/backend`, pulling zero bytes of `gen-backend` or `gen-model-*` into iOS targets (`XL-3`).
- **Pilot A — Small Family (`supra2`, `SW-7023`)**: `crates/media/gen-model-supra2` (`sceneworks-gen-model-supra2`) owns the shared layer-level `Supra2Dit<B>` graph. Both `mlx-gen-supra2` and `candle-gen-supra2` retain thin loaders, backend-specific fused/quantized seams (including Candle CUDA BF16 fused AdaLN), and catalog registration (`supra2_img`).
- **Pilot B — Large Family Generation + Differentiable Training (`flux3`, `SW-7024`, `SW-7025`)**: `crates/media/gen-model-flux3` (`sceneworks-gen-model-flux3`) owns the single shared `Flux3Dit<B>` graph, flow-map and base CFG `FamilyDriver` / pipeline loops, and LoRA training forward/loss path under `OpMode::Composable` (`WGT-4`, `M4`). Legacy Candle `training: bool` branches were removed; both twins preserve packed quantized/affine seams, PAG, references, and LoRA checkpoint resume.

## Paired A/B Speed, Memory, and Bit-Exact Fidelity (`PERF-1` / `PERF-2`)

Harness: `scripts/ci/sga_dec1_pilot_comparison.py` via dispatch-only `.github/workflows/model-inference-proofs.yml` (`selection = "sga-dec1-pilots"`).

Protocol:
- Exact baseline revision: `89c06f33a51d72ae7104db7cf2eacd80273e93a4`
- 2 warmups (`base`, `head`) + 6 alternating fresh-process pairs (`BH, HB, BH, HB, BH, HB`)
- Speed gate (`PERF-1`): exact 96.875% sign-test median interval upper bound `<= 1.02` on both `seconds_per_step` and `end_to_end_seconds`
- Memory gate (`PERF-2`): peak memory ratio `<= 1.02` on `host_process_bytes` (and `cuda_pool_used_bytes`, `cuda_pool_reserved_bytes`, `cuda_process_bytes` on CUDA)
- Numerical fidelity: bit-exact raw `f32`-cast little-endian SHA-256 identity across all warmups and all 6 pairs

| Pilot | Backend | Hardware | Head SHA | Fidelity (SHA-256) | `seconds_per_step` median (96.875% CI) | `end_to_end` median (96.875% CI) | Peak Memory Ratio | Verdict | Run |
|---|---|---|---|---|---|---|---|---|---|
| **A (`supra2`)** | MLX Metal | Apple M5 Max (`nax-macos-2`, macOS `26B131`, 137 GB) | `24e830077` | Bit-exact (`782011bb2805…`) | `0.9997×` (`[0.9994, 1.0025]`) | `0.9997×` (`[0.9994, 1.0025]`) | `0.99998×` host (`4.61 GB`) | **PASS** | [47287576929](https://github.com/SceneWorks/inference/actions/runs/47287576929) |
| **A (`supra2`)** | Candle CUDA | RTX PRO 6000 Blackwell (`sm_120`, 96 GB) | `24e830077` | Bit-exact (`14d88c869b1e…`) | `0.9985×` (`[0.9925, 1.0016]`) | `0.9987×` (`[0.9925, 1.0017]`) | `1.00000×` CUDA pool (+0 B, `3.23/3.39 GB`); `0.99998×` host | **PASS** | [47287584258](https://github.com/SceneWorks/inference/actions/runs/47287584258) |
| **B (`flux3`, 5.55B BF16)** | MLX Metal | Apple M5 Max (`nax-macos-2`, macOS `26B131`, 137 GB, 30s cooldown) | `a4d10c679` | Bit-exact all 4 hashes (`denoise`, `forward`, `pag`, `output`) | `1.0004×` (`[0.9998, 1.0016]`) | `0.9955×` (`[0.9837, 1.0184]`) | `0.99998×` host (`14.42 GB`) | **PASS** | [47298045866](https://github.com/SceneWorks/inference/actions/runs/47298045866) |
| **B (`flux3`, 5.55B BF16)** | Candle CUDA | RTX PRO 6000 Blackwell (`sm_120`, 96 GB) | `24e830077` | Bit-exact all 4 hashes (`denoise`, `forward`, `pag`, `output`) | `0.9983×` (`[0.9895, 1.0010]`) | `1.0008×` (`[0.9904, 1.0044]`) | `1.00000×` CUDA pool (+0 B, `15.00/16.68 GB`); `1.0000007×` host | **PASS** | [47287587783](https://github.com/SceneWorks/inference/actions/runs/47287587783) |

### Thermal-Settling Provenance for `flux3` / MLX

Back-to-back execution of 14 consecutive 6-second 5.55B BF16 bursts on the Apple M5 Max laptop (`nax-macos-2`) exhibited a chassis thermal-throttle knee (`47289201075`, 0s cooldown: bit-exact + `0.99996×` peak memory, timing `inconclusive` `[0.9809, 1.0762]`; `47294827038`, 15s cooldown: bit-exact + `0.99999×` peak memory, `seconds_per_step` PASS `[1.0000, 1.0023]`, residual 6th-pass knee `1.02009` on `end_to_end_seconds`). Setting `INTER_SAMPLE_COOLDOWN_SECONDS[("mlx", "flux3")] = 30.0` (with zero changes to Rust model code or probe workload) yielded a clean PASS in `47298045866`.

## Exhaustive Parity, Capability & Differentiable Training (`E1`, `E2`, `E3`, `WGT-4`, `M4`)

- **Workflow**: `.github/workflows/model-test-suites.yml` (`exhaustive`, all 296 registered cases in `scripts/ci/test_suites.json`, up from 273 pre-feature).
- **Run**: [47278796790](https://github.com/SceneWorks/inference/actions/runs/47278796790) on head `361f3e0ffbcf37840006a7d5341cb89c75a3c34f` — **4/4 jobs PASS**:
  - `mlx-metal` (`macos-15`, 40m25s)
  - `candle-cpu (gen)` (`ubuntu-latest`, 29m26s)
  - `candle-cuda` (`windows, cuda`, 22m15s)
  - `candle-cpu (base)` (`ubuntu-latest`, 24m11s)
- **Verified coverage**:
  - Pilot A (`supra2`): PyTorch parity suites on MLX Metal and Candle CPU/CUDA, plus Candle CUDA BF16 fused AdaLN witness (`cuda_bf16_adaln_route_is_fused_and_bit_identical`).
  - Pilot B (`flux3`): `dit_parity`, `e2e_parity` (distilled flow-map, base CFG, PAG, reference conditioning), `cuda_packed_ggml_path_stays_packed_and_matches_the_dequantized_reference`, `training_parity` (optimizer updates, loss parity, and frozen base-weight bit-identity on both MLX and Candle under `OpMode::Composable`), `training_checkpoint` (save/resume bit-exact continuation), `ae_training_precision`, `text_training`, and workflow reachability.
- **Normal-CI model-free policy**: Verified via `scripts/check-workspace.py` (135 path members OK), `scripts/tests/test_ci_workflow_policy.py` + `scripts/tests/test_sga_dec1_pilot_comparison.py` (102/102 tests OK), and `scripts/ci/check_compiled_model_ignores.py` (`model_bodies_executed: 0`).

## Real-Weight Validation

| Profile | Backend | Run | Head SHA | Result | Notes |
|---|---|---|---|---|---|
| `supra2` | MLX Metal + Candle CUDA | [47278801069](https://github.com/SceneWorks/inference/actions/runs/47278801069) | `361f3e0ff` | **PASS** | Both MLX Metal and Candle CUDA matched `supra2_real_golden.safetensors`. |
| `flux3-klein-cuda` | Candle CUDA | [47278809220](https://github.com/SceneWorks/inference/actions/runs/47278809220) | `361f3e0ff` | **PASS** | All 6 real-weight checks + 1024² render passed (5m46s). |
| `flux3-klein-mlx` | MLX Metal (Apple M5 Max) | [47281068145](https://github.com/SceneWorks/inference/actions/runs/47281068145) vs `main` [47297008467](https://github.com/SceneWorks/inference/actions/runs/47297008467) | `361f3e0ff` vs `main` `3f95b242e` | **Matches `main` to all 4 digits** | Pre-existing M5 Max / 137 GB baseline behavior confirmed identically on `main` (`real_dit_forward`: `max\|d\|=3.267e-1 mean\|d\|=4.880e-2 peak=7.970e0`; `real_e2e_64` tokens `max\|Δ\|=8.811e-2`, image `max\|Δ\|=2.977e-1`; `real_distilled_text_to_image_renders`: 64 GB guard kill at `65.0 GB` vs `64.9 GB` on `main`). Zero DEC-1c regression. |

## Paired iOS Binary Size (`XL-3` / `PERF-2`)

Workflow: `.github/workflows/ios-simulator-sana.yml` (`mode = catalog-size`, `aarch64-apple-ios`, `release`, `rustc 1.96.0`, `Xcode 16.4`, `iPhoneOS 18.5`, `macos-15`).

| Partition | Base (`89c06f33a`, run [47234634697](https://github.com/SceneWorks/inference/actions/runs/47234634697)) | Head (`361f3e0ff`, run [47278793239](https://github.com/SceneWorks/inference/actions/runs/47278793239)) | Delta | Ratio (`<= 1.02` gate) | SHA-256 |
|---|---|---|---|---|---|
| `llm-only` (`--no-default-features`) | `30,250,464 B` | `30,250,464 B` | `+0 B` | `1.0000×` (**PASS**) | `9e09d9c40da0870f…` (bit-identical) |
| `media` (`--no-default-features --features media`) | `60,713,672 B` | `60,713,672 B` | `+0 B` | `1.0000×` (**PASS**) | `8211db6ad74f33ef…` (bit-identical) |

## Feature-End LOC Census (`89c06f33a` -> `a4d10c679`)

Measured across tracked Rust files (`*.rs`), showing both total physical lines (including co-located unit tests) and production lines (excluding trailing `#[cfg(test)]` modules):

| Crate / Path | Base Total LOC | Head Total LOC | Total Delta | Base Prod LOC | Head Prod LOC | Prod Delta |
|---|---:|---:|---:|---:|---:|---:|
| `mlx-gen-supra2/src` | 1,938 | 1,602 | -336 | 1,621 | 1,282 | -339 |
| `candle-gen-supra2/src` | 2,094 | 1,777 | -317 | 1,697 | 1,368 | -329 |
| `gen-model-supra2/src` *(new shared)* | 0 | 1,292 | +1,292 | 0 | 641 | +641 |
| `mlx-gen-flux3/src` | 9,397 | 8,628 | -769 | 6,236 | 5,456 | -780 |
| `candle-gen-flux3/src` | 12,841 | 12,032 | -809 | 7,686 | 6,878 | -808 |
| `gen-model-flux3/src` *(new shared)* | 0 | 3,146 | +3,146 | 0 | 1,889 | +1,889 |
| `gen-backend/src` *(one-time shared contract)* | 0 | 1,768 | +1,768 | 0 | 1,205 | +1,205 |
| `mlx-gen/src/backend.rs` *(one-time adapter)* | 0 | 579 | +579 | 0 | 535 | +535 |
| `candle-gen/src/backend.rs` *(one-time adapter)* | 0 | 665 | +665 | 0 | 535 | +535 |

Workspace census via `scripts/sga_loc_census.py` (`89c06f33a` -> `24e830077`):
- `crates/media/mlx-gen` source: `760,253` -> `759,730` (`-523` net even after adding `+579` in `mlx-gen/src/backend.rs`)
- `crates/media/candle-gen` source: `625,486` -> `625,028` (`-458` net even after adding `+665` in `candle-gen/src/backend.rs`)
- `crates/media/gen-model-supra2`: `+1,292` total (`+641` prod replacing `-668` twin prod lines = `-27` net prod LOC on Pilot A alone)
- `crates/media/gen-model-flux3`: `+3,146` total (`+1,889` prod covering `dit` + `pipeline` + `training`, replacing `-1,588` twin prod lines plus unifying training under `OpMode::Composable`)
- `crates/contracts`: `350,754` -> `352,522` (`+1,768` one-time `gen-backend` contract crate, amortized across any future rollout waves)
