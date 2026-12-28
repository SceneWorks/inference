# Repository Guidelines

## Host scratch and build folders

<!-- dev-host -->
- Each self-hosted host keeps disposable state under one root, `DEV_HOST_ROOT`:
  `/Volumes/DevHost/dev-host` on each Mac (its own internal volume with a quota)
  and `D:\dev-host` on the Windows CUDA host. Models stay on Tower at
  `/Volumes/Models/huggingface/hub` (Windows: `E:\huggingface`).
- Layout: this host's own state sits under `hosts/<host>/`: `build/` (sticky Cargo
  build slots), `t/` (scratch and `TMPDIR`), `cache/` (Xcode DerivedData, cargo and
  Playwright caches) and `locks/`. Shared at the root: `weights/` and `campaigns/`.
  The daily `dev-host cleanup` deletes idle entries older than 7 days and trims
  `build/` and `t/` to the budgets in `dev-host.conf`.
- On a Mac, agent sessions get their build folder automatically. Claude Code runs the
  `.claude/settings.json` SessionStart hook; Codex runs the `~/.zshenv` block below.
  Both call `scripts/dev-host/session-env.sh`, which runs `dev-host check` and then
  exports `CARGO_TARGET_DIR` (this worktree's build slot) and `TMPDIR` from
  `dev-host env`. Don't build into `<worktree>/target/`. Anywhere else on a Mac, run
  `eval "$(dev-host env --format sh --project inference --worktree "$PWD")"` before
  cargo; in Windows PowerShell, `dev-host env --format powershell --project inference
  --worktree $PWD | Out-String | Invoke-Expression`.
- The Codex block in `~/.zshenv` (host setup, once per Mac; the same block serves the
  SceneWorks checkouts):

  ```sh
  if [[ -n ${CODEX_THREAD_ID:-} && ( -z ${CARGO_TARGET_DIR:-} ||
        ( $CARGO_TARGET_DIR == $DEV_HOST_ROOT/* && $TMPDIR != $DEV_HOST_ROOT/* ) ) ]]; then
    _dh_top=$(git rev-parse --show-toplevel 2>/dev/null)
    [[ -x $_dh_top/scripts/dev-host/session-env.sh ]] &&
      eval "$(CARGO_TARGET_DIR= "$_dh_top"/scripts/dev-host/session-env.sh sh "$CODEX_THREAD_ID")"
    unset _dh_top
  fi
  ```

- Put scratch work in a task-owned directory under
  `$DEV_HOST_ROOT/hosts/<host>/t/`, never in a `t/` at the root: cleanup does not
  empty that one. Cleanup deletes entries idle for 7 days, so move results worth
  keeping to `campaigns/<project>/<id>/evidence`. Don't create other
  drive-root temp, cache or campaign folders. A script line that must keep a
  machine path outside the root carries a `dev-host: allow-path <reason>` comment.
- Generated proof/runtime files go in task-owned work storage. Clean owned
  disposable files after evidence publication, preserve active work, and report
  intentionally retained paths. Use the existing dev-host cleanup tooling for
  legacy migration and abandoned work; never sweep the shared model cache as task
  cleanup.
- Never search from `/` or `$HOME` (`find /`, `find ~`): the walk reaches iCloud
  Drive and downloads gigabytes. Name the folders to search.
<!-- /dev-host -->

## Project Structure & Module Organization

This is the unified SceneWorks inference workspace. `crates/contracts/` holds
backend-neutral APIs and conformance testkits; `crates/llm/` contains MLX and
Candle LLM engines; `crates/kernels/` holds shared low-precision Candle kernels
(`candle-quant-kernels`: NVFP4 / FP8 / INT8 cuBLASLt paths, plus the fused decode
primitives in `fused_decode` and the NVFP4 decode GEMV in `nvfp4_gemv`) used by
candle-gen and candle-llm — new runtime-compiled
CUDA kernels go through the nvrtc compile-once seam (`nvrtc::KernelSource::compiled`),
never a private `compile_ptx` + `load_module`; `crates/media/` contains MLX and Candle media-provider families;
and `crates/bundles/` defines supported CPU, macOS, CUDA, and catalog
compositions. Keep implementation in a crate's `src/`, integration tests in
`tests/`, examples in `examples/`, and model/tokenizer assets beside the owning
provider. Architecture and migration evidence live under `docs/`; release
fixtures and tooling live in `release/` and `scripts/release/`.

## Build, Test, and Development Commands

- `./scripts/check-workspace.py` validates workspace membership and dependency
  boundaries; run it after manifest or crate-layout changes.
- `python3 scripts/check_clock_assertions.py --check-baseline .` must pass
  before every push: it is the ratchet on wall-clock-dependent test assertions
  (baseline `scripts/clock_assertions_baseline.txt`; `--write-baseline` only
  with a recorded justification), and CI's `workspace` job runs the same check.
- `scripts/git-hooks/pre-push` runs both checks automatically before each push
  (seconds-fast; no builds, no tests). Install it once per clone with
  `git config core.hooksPath scripts/git-hooks`; skip a single push with
  `git push --no-verify`.
- `python3 -m unittest discover -s scripts/tests -v` runs repository tooling
  tests.
- `SCENEWORKS_TEST_MLX_CPU=1 cargo test --locked -p mlx-layers -p mlx-llm --lib`
  keeps these unit tests off the GPU of a Mac in use. Without the variable they
  run on Metal, as in CI, where the variable is refused. With it, some tests of
  Metal kernels say so and stop, others still fail, and tests that select a GPU
  stream themselves still use it; `tests/` is not covered.
- `cargo test --locked -p core-llm -p core-llm-testkit` runs a focused contract
  suite. Use `-p <crate>` for the smallest relevant package set.
- `cargo fmt -p sceneworks-gen-core -p sceneworks-gen-core-testkit --check` and
  `cargo clippy --locked -p <crate>` provide the baseline formatting and lint
  checks.

Do not rely on `cargo test --workspace --all-features`: it is not a supported
configuration. Validate the named platform bundle affected by the change and
follow the matching CI lane for feature flags such as `--features cuda`.

## Coding Style & Naming Conventions

Write idiomatic Rust, using `rustfmt` formatting (four-space indentation) and
`snake_case` modules/functions, `UpperCamelCase` types, and `SCREAMING_SNAKE_CASE`
constants. Preserve existing public crate names, provider IDs, serialized fields,
and weight keys unless making an explicit compatibility change. Keep contract
crates tensor-neutral. Compose media providers through family/platform catalogs;
do not introduce `inventory` registrations, global loaders, or force-link anchors.
Add Normalized Attention Guidance (NAG) to a model by following the module docs of
`crates/contracts/gen-core/src/nag.rs`; `scripts/check_attention_op.py` rejects private copies.
Perturbed-Attention Guidance (PAG) rows are declared with `AttnPerturbation::PagPrefix` /
`PagSpan` on `AttentionOp` (`attend_with_kernel` for a family kernel); the same guard rejects
hand-assembled PAG row splits.
Review authors and remediation work must also follow the repository-wide
[code-review finding reference convention](CONTRIBUTING.md#code-review-finding-references).

## Code Review Rules

- Trace changed behavior from its normal entry points through affected callers
  and contracts. Check existing inputs, saved data, and failure and retry paths.
  If an important regression lacks coverage, name the specific case a test
  should exercise.
- Check for an existing shared implementation before accepting a new code path.
  Flag copied logic, parallel implementations, and fixes applied to only one
  caller when the shared implementation can handle the same behavior. Cite the
  existing path and explain what could diverge if both paths remain.
- For model changes, check that the model uses the shared paths for request
  validation, routing, weight downloads and loading, job lifecycle, and error
  handling wherever those paths apply. Put model-specific behavior behind the
  existing interfaces. If a shared path lacks required behavior, prefer extending
  it. A separate path needs a concrete model or backend constraint and should
  keep the common parts in shared code.
- Check that changes respect module boundaries and keep a single owner for
  shared state. Flag obsolete branches or fallbacks left by the change when
  they can send callers through stale behavior or obscure the active path.
- Check affected trust boundaries. Flag missing authorization, unchecked paths
  or URLs used for file or network access, secrets written to logs, and invalid
  inputs that bypass shared validation.
- Check the cost of changed hot paths and resource use. Flag repeated weight
  reads, hashes, or downloads, blocking I/O in async code, unnecessary copies
  of large buffers, and unbounded concurrency when they have a concrete impact.
- Tie each finding to a changed line. Explain the concrete failure or maintenance
  risk and suggest the smallest practical fix. Match severity to impact and
  state what would verify any material uncertainty.

## Testing Guidelines

Add focused unit tests near behavior and integration/conformance tests under the
crate's `tests/` directory. Name Rust test files after the capability (for
example, `tests/conformance.rs`) and Python tests `test_*.py`.

### Model execution is manual-only (PR and main policy)

Normal pull-request and `main` CI **never executes model inference or training**.
This includes learned NN module/block/layer forward or backward, generation, and
training on tiny or synthetic fixtures: small weights do not make model execution
a kernel or metadata test. Model implementations and tests may land on `main`,
but their execution belongs to the explicit `model-inference-proofs.yml` workflow,
not to ordinary CI and not to an automatic campaign at each pin change.

- Keep all applicable test targets compiled and linted. Newly moved model tests
  use unconditional `#[ignore = "model inference; explicit model-proof workflow"]`.
  Existing unconditional ignores may retain their original prerequisite reasons
  verbatim; registration and exact late BODY/device protocols are still required.
  Do not replace model work with an early-return PASS or drop assertions/cases.
- Raw matmul/conv/SDPA/norm/allocator operations, schema/math/tokenizer/header
  checks, mocks, and cheap constructor/load-only checks remain ordinary tests.
  A learned module's `.forward` is not exempt merely because its implementation
  eventually calls one of those raw kernels. Heavy whole-model pack proofs are
  explicit manual workloads too.
- New or changed tests must be classified and registered in
  `scripts/ci/model-inference-proofs.json` when model work is reachable. Ordinary
  workflows must not override those ignores. The ordinary structural policy
  check (`scripts/check_model_inference_policy.py`) enforces bidirectional source BODY/
  registry coverage (plus new canonical tags) and rejects automatic model execution
  paths, including runnable learned-model Rustdoc seams.
- Manual proofs select exact registered cases/backends and explicit external
  resource guards. Evidence records the exact source/fixture-model identity,
  configuration, actual selected compute-device SET inside each work scope
  (separate from host/default metadata), nonzero completed bodies/pass counts,
  existing outputs/metrics/logs and duration. Missing assets, skipped bodies,
  absent device observations, failed or partial children are **not proof**.
- Preserve every test, assertion and supported model/tier/control surface.
  Source inspection, compilation, test discovery, or ordinary CI success is not
  a model-runtime PASS and does not waive epic/device acceptance criteria.
  Proofs run only on explicit dispatch with queue-preserving physical resource
  coordination; never cancel running inference to admit another dispatch.
- The source-guarded Candle Iris rank entry is a **parent-only NN helper**: retain
  its original unconditional ignore and exact same-executable child guard, register
  its exact nested-rank parent bindings, and never fabricate a standalone helper
  BODY. It is checked by compiled-ignore discovery but cannot be selected or accepted
  as its own proof. Nested-rank successful-libtest-summary counts describe normal
  test-process completion, not successful training: preserve original parent JSON,
  `RankLost`/`SplitWorld`, and intentional rank-loss assertions. Failed libtest
  summaries still reject the complete case; a pre-NN early return is not NN proof.

See `docs/ios-device-runbook.md` for the explicit proof and evidence commands.

## Commit & Pull Request Guidelines

Use concise, imperative Conventional Commit-style subjects, such as `ci: select
Git Bash on the Windows runner` or `docs: record completed inference release`.
Keep changes scoped by crate or platform. PRs should explain the affected
contracts/providers/bundles, link the issue when available, list validation run,
and include compatibility or migration evidence in `docs/migration/` when a
release boundary changes. Report security issues through the process in
`SECURITY.md`, not in public issues.
