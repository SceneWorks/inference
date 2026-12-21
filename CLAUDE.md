# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

SceneWorks Inference is a history-preserving Cargo **workspace** (one lockfile; its member count is
enforced by `scripts/check-workspace.py`)
assembled from five former repositories: `core-llm`, `mlx-llm`, `candle-llm`, `mlx-gen`, and
`candle-gen`. It holds backend-neutral inference contracts, the MLX and Candle engines, media/LLM
provider families, weights-free conformance suites, and named platform runtime bundles. Rust
toolchain is pinned to **1.96.0** via `rust-toolchain.toml`.

## Build & test

There is **no universal `--workspace --all-features` build** — MLX, CUDA, and CPU are mutually
exclusive platform targets, not additive features. Build/test per platform lane instead:

```sh
# Contracts + conformance testkits (any platform)
cargo test --locked -p core-llm -p core-llm-testkit -p 'sceneworks-gen-core*'

# Candle CPU lane (Linux/any)
cargo clippy --locked -p candle-llm -p candle-quant-kernels -p 'candle-gen*' -p 'candle-audio*' -p runtime-cpu --all-targets -- -D warnings
cargo test --locked --lib -j 1 -p candle-llm -p candle-quant-kernels -p 'candle-gen*' -p 'candle-audio*' -p runtime-cpu   # -j 1 avoids lld OOM
cargo test --locked -j 1 -p candle-llm --test conformance

# MLX + Candle Metal lane (macOS only)
cargo test --locked --lib --tests -p mlx-llm -p mlx-llm-server -p mlx-gen -p 'mlx-gen-*' -p runtime-macos

# Candle CUDA lane (Windows self-hosted; needs vcvars64 + CUDA_COMPUTE_CAP)
# CUDA 12.9's nvcc rejects MSVC 14.51+ — use the VS2022 BuildTools vcvars64, not a VS18 one.
cargo clippy --locked -p candle-llm -p candle-quant-kernels -p 'candle-gen*' -p 'candle-audio*' -p runtime-cuda --all-targets --features cuda -- -D warnings
cargo test --locked --lib --tests -p candle-llm -p candle-quant-kernels -p 'candle-gen*' -p 'candle-audio*' -p runtime-cuda --features cuda

# LLM-only composition profile of any bundle (no media provider graph compiled)
cargo test --locked --no-default-features --lib -p runtime-cpu   # or runtime-macos / runtime-cuda
# LLM + Candle audio lane, no media graph (the sc-12835 additive `audio` feature)
cargo test --locked --no-default-features --features audio --lib -p runtime-cpu
```

### Strict Rust documentation

Run the rustdoc gate in `.github/workflows/ci.yml` whose package selection covers the crates you
changed. Documenting only a shared contract crate cannot detect a provider's broken intra-doc links.
Each lane denies rustdoc warnings and documents its own buildable packages without dependencies.

```sh
# Rustdoc Linux CPU packages
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps \
  -p core-llm -p core-llm-testkit \
  -p sceneworks-gen-backend -p sceneworks-gen-model-flux3 -p sceneworks-gen-model-supra2 \
  -p sceneworks-gen-core -p sceneworks-gen-core-testkit \
  -p sceneworks-gen-core-dist -p sceneworks-gen-core-telemetry \
  -p sceneworks-gen-core-checkpoint -p sceneworks-gen-core-supra2-policy -p sceneworks-gen-core-family \
  -p sceneworks-gen-core-flux3 -p sceneworks-gen-core-h3 -p sceneworks-gen-core-image \
  -p sceneworks-gen-core-iris -p sceneworks-gen-core-kandinsky-imagesr -p sceneworks-gen-core-ltx \
  -p sceneworks-gen-core-memory-wan -p sceneworks-gen-core-moss-image -p sceneworks-gen-core-moss-image-policy \
  -p sceneworks-gen-core-nag-policy -p sceneworks-gen-core-pag-policy -p sceneworks-gen-core-tokenizer \
  -p sceneworks-gen-core-train -p candle-llm -p candle-quant-kernels -p candle-checkpoint -p candle-layers \
  -p 'candle-gen*' -p 'candle-audio*' -p runtime-cpu -p runtime-catalog

# Rustdoc mlx-llm campaign harness (macOS)
RUSTDOCFLAGS="-D warnings" cargo doc --locked --keep-going --no-deps -p mlx-llm --features campaign

# Rustdoc macOS MLX packages
RUSTDOCFLAGS="-D warnings" cargo doc --locked --keep-going --no-deps \
  -p mlx-llm -p mlx-llm-server -p mlx-layers -p mlx-gen -p 'mlx-gen-*' \
  -p runtime-macos -p runtime-ios -p sceneworks-gen-cv -p sceneworks-gen-backend \
  -p sceneworks-gen-model-flux3 -p sceneworks-gen-model-supra2 --features runtime-macos/cv
```

On the Windows CUDA lane, initialize the same VS2022 BuildTools environment and `CUDA_COMPUTE_CAP`
as the compile lane. The `Rustdoc Candle CUDA packages` step uses `cmd.exe` syntax:

```cmd
set RUSTDOCFLAGS=-D warnings
cargo doc --locked --no-deps -p candle-llm -p candle-quant-kernels -p candle-checkpoint -p candle-layers -p "candle-gen*" -p "candle-audio*" -p runtime-cuda --features cuda,runtime-cuda/cv
```

On Windows, `cargo fmt --all --check` can exceed the OS command-line length limit (error 206)
before formatting. Run `cargo fmt -p <crate> --check` for each changed package. Dependency-only
vendored crates are outside the repository's ordinary formatting gate.

Run a **single test**: `cargo test --locked -p <crate> <test_name>`
(e.g. `cargo test --locked -p mlx-llm --test integration conformance::real_model_passes_core_llm_conformance -- --ignored`).
Real-weight tests are `#[ignore]`d and gated behind snapshot env vars — see `.github/workflows/real-weights.yml`.

**Parity goldens are single-host, deliberately.** The rows reading `crates/media/mlx-gen/tools/golden/`
(its README is the single source for the current artifact/test-file/crate counts) fail in 0.00 s on
any machine that did not dump them, and a fresh clone has none of them. That is the intended state,
not a gap: the reference environment is named by location (a private `mflux` fork plus a
source-built-MLX venv with no lockfile), so a second party cannot regenerate one. **Anyone gating on real-weight conformance must count these rows as
contributing nothing off-host** — a 0.00 s failure still looks like coverage in the run output. Full
statement and the routes that would change it: `crates/media/mlx-gen/tools/golden/README.md`.

`cargo test` runs **single-threaded** by default here (`.cargo/config.toml` forces
`RUST_TEST_THREADS=1` with `force = true`): MLX's shared Metal device is not thread-safe and
parallel tests SIGSEGV. Do not remove or override this.

### Repository gates (Python 3)

```sh
./scripts/check-workspace.py                          # graph invariants (see below)
python3 -m unittest discover -s scripts/tests -v      # tooling unit tests
python3 scripts/check_docs.py                         # local doc-link check
cargo deny --locked check advisories bans licenses sources   # supply-chain policy (deny.toml)
```

Everything above is stdlib-only **except the tooling tests**: `test_mmaudio_reference.py` needs
`numpy` and `safetensors`, which CI installs in the `workspace` job before the discover step. It
imports them at module scope, so a machine without them does not report a skip — the module fails
to import and its **tests silently vanish from the run**, leaving a plausible-looking
`FAILED (errors=1)` summary that is easy to dismiss as unrelated. Install the CI pins
once, matching `.github/workflows/ci.yml`:

```sh
python3 -m pip install --user --break-system-packages numpy==2.4.3 safetensors==0.8.0
```

`--break-system-packages` is required on a Homebrew Python (PEP 668) and `--user` keeps the
install in your user site rather than Homebrew's, which is Homebrew's own recommended form when
overriding. User site is version-scoped, so this needs redoing when Homebrew bumps the Python
minor. A full local run reports `OK` with only genuine declared skips (for example the frozen
Stable Audio 3 checkout), never an import error from a missing dependency.

`check-workspace.py` is the enforcement point for the architecture: it asserts the
`EXPECTED_MEMBER_COUNT` of path members, one root `Cargo.lock`, one `[workspace]` manifest, that all internal deps are path edges
(not SHA pins), that pinned MLX/Candle backend revisions are unchanged, that `inventory` is absent
from the resolved graph, and that the intentional `tokenizers` 0.21/0.22 split is preserved. It also
requires member manifests to inherit `[workspace.dependencies]` entries (`{ workspace = true }`)
rather than re-declaring them, and lateral provider→provider edges to stay on one backend and never
reach a catalog or bundle. If you add or remove a crate, update `EXPECTED_MEMBER_COUNT`.

It also enforces the **epic-13657 self-fetch boundary**: no network/HTTP client
(`hf-hub`, `reqwest`, `ureq`, `curl`, `git2`, `hyper`, …) may resolve in the graph, and no Rust of
any member — src, tests, examples, testkits — may reference an HF download cache (`HF_HOME`,
`HF_HUB_CACHE`, `.cache/huggingface`, `hf_hub`, `Api::new`) or re-introduce a deleted production
env side channel (`PERTH_SNAPSHOT`, `MOSS_XY_TOKENIZER_SNAPSHOT`, `LTX_GEMMA_DIR`, …). Inference
**receives every model component as a caller-provisioned local path** (`WeightsSource::Dir`/`File`);
fetching and cache placement are the consumer's job, and user-supplied models at arbitrary paths
must load. `deny.toml` bans the same network clients for defense in depth. Explicit passed-in-path
test env vars (`MLX_LLM_TEST_MODEL`, per-crate `*_SNAPSHOT`/`*_SNAPSHOT_DIR`) stay allowed — the
lint targets cache-location *derivation*, not passed-in paths.

`check_snapshot_path_derivation` extends that boundary into **test harnesses**, where the same defect
survived unlinted: a resolver that reads `$HOME` with no override anywhere in its chain means
pointing a variable at a real store reads somewhere else, so the row skips or mis-resolves *while
still reporting green*. It fails a `$HOME` read in a function that also joins a store-shaped literal
and reads no other env var — all three conditions, because dropping any one re-flags the legitimate
`env::var(NAME).unwrap_or_else(|_| home.join(…))` fallback the passing harnesses use. The fix shape
is **adding the override, not deleting the path**: keep `$HOME` as the default for a *derived cache*
the tests build themselves (`MLX_GEN_CONVERTED_ROOT`, `LTX_GOLDEN_ROOT`), and hard-fail with the
epic-13657 message for a *provided input* (`BOOGU_VISION_TEST_IMAGE`).

## Architecture — explicit composition (the core invariant)

Read `docs/architecture/inference-rearchitecture.md` before changing composition. Dependency
direction is strictly one-way:

```
backend-neutral contracts  →  MLX/Candle engines  →  provider-family crates
  →  platform catalog crates  →  application composition root (one immutable ProviderRegistry)
```

- `crates/contracts/` — `core-llm` (LLM contracts) and `sceneworks-gen-core` (media contracts),
  plus their `*-testkit` conformance suites and gen-core's siblings (sc-27316): the host-side
  `sceneworks-gen-core-dist` (Iris TCP collective transport) and `sceneworks-gen-core-telemetry`
  (opt-in H3 host RSS telemetry), and the family/feature crates `gen-core-{train,tokenizer,iris,
  flux3,moss-image,memory-wan,h3,ltx,checkpoint,image,family}`, grouped by consumer so a family's
  change does not rebuild gen-core. Siblings depend on gen-core, never the reverse; gen-core keeps
  only the types the contract names (and the sibling re-exports them). **These stay
  tensor-neutral** — never depend on MLX or Candle tensor types here.
- `crates/llm/` — `mlx-llm` (+ `server`) and `candle-llm` engines.
- `crates/kernels/` — shared low-precision Candle kernels (`candle-quant-kernels`: the NVFP4 /
  FP8 / INT8 cuBLASLt paths and codecs) used by both `candle-gen` and `candle-llm`, plus the fused
  decode primitives (`fused_decode`: RMSNorm(+residual), SwiGLU, QK-norm+RoPE, bit-identical to
  candle's op chains) and the fused NVFP4 decode GEMV (`nvfp4_gemv`: 1..=8 bf16 rows against a
  resident NVFP4 weight, the decode-sized alternative to cuBLASLt W4A4). **Every runtime-compiled
  CUDA kernel goes through the nvrtc compile-once seam** (`nvrtc::KernelSource::compiled`:
  per-device, per-source, failures cached) — never a private `compile_ptx` + `load_module` (epic
  sc-24128 E3).
- `crates/media/` — `mlx-gen` / `candle-gen` engines and provider families, plus the
  `mlx-gen-catalog` / `candle-gen-catalog` composition roots.
- `crates/audio/` — the Candle-native audio family (`candle-audio` commons + the
  `candle-audio-catalog` composition root). Candle on **every** platform — on `runtime-macos` it
  rides the catalog's dedicated audio lane beside the mlx media graph, the one sanctioned
  cross-backend seam (`docs/architecture/audio-backend-strategy.md`).
- `crates/bundles/` — `runtime-macos`, `runtime-cuda`, `runtime-cpu` (each assembles one media +
  one LLM + one snapshot-preparer registry, plus the candle audio lane) validated by
  `runtime-catalog`.

**Provider registration is explicit, not linker-discovered.** There is deliberately no
process-global provider state. Provider crates publish named registration constants; family crates
expose `register_providers(builder) -> builder` functions; catalog crates call those in stable order
and expose `provider_registry()`. A provider crate existing in the repo does **not** mean it ships —
catalog inclusion is a deliberate edit. `check-workspace.py` forbids the `inventory` crate; **never
reintroduce `inventory` submissions or `force_link` anchors** as a shortcut. Adding a provider means:
export its registration → add its family to the right platform catalog → update that catalog's
ordered surface test.

Bundles carry a `default = ["media", "audio"]` feature set. SceneWorks consumes the full bundle;
LLM-only products (ChatWorks) build with `--no-default-features` to get the same explicit
LLM/preparer catalog without the media graph, optionally adding `--features audio` for the Candle
audio lane without the image/video graph. Both consume a **named `runtime-*` bundle**, never
assembled backend crates.

## Compatibility boundaries (treat as breaking changes)

Per `CONTRIBUTING.md`: do not rename public crates, provider IDs, serialized fields, or weight keys
as incidental cleanup. MLX and Candle catalog surfaces are allowed to differ when that reflects a
real implementation difference — pin the difference explicitly in the catalog surface tests rather
than papering over it.

## Platform build notes

`.cargo/config.toml` sets `MACOSX_DEPLOYMENT_TARGET = "26.2"` (unforced) so MLX compiles the correct
Apple matrix-unit "NAX" Metal kernels; hosted macOS CI overrides it lower (SDK 15 can't build 26.2)
and therefore cannot exercise the NAX fast path — a self-hosted macOS 26.2 runner is required for
that. The extensive comments there are load-bearing; read them before touching deployment target or
`RUST_TEST_THREADS`.

## CI & releases

CI (`.github/workflows/ci.yml`) selects lanes from changed paths via `scripts/ci/select_lanes.py` —
new/unclassified top-level paths fail safe to all lanes. Releases are immutable calendar-versioned
`runtime-YYYY.MM.patch[-rc.N]` tags built by `scripts/release/build_release.py` (source archive +
`runtime-manifest.json` + SPDX SBOM + `SHA256SUMS`), verified by `verify_release.py`. Tags are never
moved or reused. Record migration/compatibility evidence and release-boundary decisions under
`docs/migration/`.
