# Production environment overrides

Inference takes model inputs and execution choices from its typed request and load specification. The enforced `PRODUCTION_ENV_READS` registry in `scripts/check-workspace.py` lists every literal environment read in production source, including platform plumbing, diagnostics, and manual proof harnesses. The workspace check rejects unregistered reads and stale entries.

The following overrides can affect a real render or its memory admission. Boolean opt-ins accept `1`, `true`, `yes`, or `on` (case-insensitive). Accepted boolean and numeric overrides are emitted once per effective value in the process log. Request-level controls take precedence wherever documented below.

| Setting | Effect when accepted |
| --- | --- |
| `FLUX2_IMG_GUIDANCE` | MLX FLUX.2 non-KV reference-edit debug guidance, used only when the request omits image guidance and the value is finite and greater than one. |
| `PID_PIXEL_POS_ABS` | MLX and Candle PiD use raw absolute pixel positions instead of clamping each axis to the trained extent. Changes numerics beyond that extent. |
| `SCAIL2_COMPUTE_BF16` | Experimental MLX SCAIL-2 bf16 denoiser compute. Default is f32. |
| `SDXL_LORA_VENDORED` | MLX SDXL and InstantID select the vendored, narrower adapter coverage for parity experiments. |
| `WAN_ATTN_SOFTMAX_BF16` | Candle Wan computes attention softmax in bf16 instead of the default f32 upcast. |
| `LTX_MAX_LATENT_TOKENS` | Candle LTX admission cap, positive integer. |
| `SEEDVR2_BUDGET_GIB` | Candle SeedVR2 temporal chunk planner memory budget in GiB. The fallback uses a trusted GPU probe or the provider default. |
| `WAN_ATTN_SCORES_BUDGET` | Candle Wan positive attention score-element budget. An explicit request budget wins. |
| `MLX_GEN_SANA_DECODE_TILE` | MLX SANA default decode tiling, used when the request does not set tiling. Zero disables it. A supported tile edge selects tiling. |
| `MLX_SDPA_BLOCKS` | Underlying MLX attention override. Source-bound native pricing certificates reject an unqualified ambient override. |

`CANDLE_LLM_DEVICE` (`auto` or `cpu`) and `CUDA_VISIBLE_DEVICES` select devices rather than sampler numerics. `CUDA_PATH`, `SystemRoot`, and platform roots supply system/device discovery. Calibration-only input paths, proof identities, process-child markers, and debug output controls are catalogued in the enforced registry as diagnostic and setup inputs. Retired model-cache and worker-policy environment variables are prohibited by the same workspace check.
