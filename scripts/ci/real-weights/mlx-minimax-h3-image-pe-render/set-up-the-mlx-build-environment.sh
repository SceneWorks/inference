# SW-7104: the `mlx-minimax-h3-image` job's build environment (SW-7089), for the PE-expansion
# renders — the one the other per-run-building MLX lanes use (`mlx-supra2`,
# `mlx-minimax-h3-image-pe`): a run-scoped Cargo target with the release profile unstripped
# (rust-lang/rust#157750 — the box's shared target served E0463 for mis-stripped macOS proc-macro
# dylibs), and the fork's prebuilt libmlx (sc-21382), exported through GITHUB_ENV for the gates step
# (the test binary has no compiled-in metallib). Exit 1 from the fetch = nothing published for the
# pinned mlx-rs rev: libmlx then builds from source, which needs the Xcode Metal Toolchain.
# With DEV_HOST_ROOT the workflow's "Use the dev-host build slot" step already set CARGO_TARGET_DIR.
if [[ -z "${DEV_HOST_ROOT:-}" ]]; then
  target="$RUNNER_TEMP/minimax-h3-image-pe-render-cargo-target-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
  mkdir -p "$target"
  echo "CARGO_TARGET_DIR=$target" >> "$GITHUB_ENV" # dev-host: allow-path fallback without DEV_HOST_ROOT (hosted runners, developer machines)
fi
{
  echo "CARGO_PROFILE_RELEASE_STRIP=none"
  echo "CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_STRIP=none"
} >> "$GITHUB_ENV"
rc=0
prebuilt="$(scripts/fetch-prebuilt-mlx.sh --build-type Release --github-env)" || rc=$?
if (( rc == 0 )); then
  echo "$prebuilt"
elif (( rc == 1 )); then
  echo "::warning title=prebuilt MLX unavailable::no prebuilt for the pinned mlx-rs rev; building libmlx from source"
  if ! xcrun -sdk macosx metal --version; then
    echo "::error::$RUNNER_NAME has no Metal Toolchain and no prebuilt libmlx is published for the pinned mlx-rs rev"
    exit 1
  fi
else
  exit "$rc"
fi
