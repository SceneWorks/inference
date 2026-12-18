# With DEV_HOST_ROOT the workflow's "Use the dev-host build slot" step already set CARGO_TARGET_DIR.
if [[ -z "${DEV_HOST_ROOT:-}" ]]; then
  target="$RUNNER_TEMP/minimax-h3-image-train-load-cargo-target-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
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
  xcrun -sdk macosx metal --version
else
  exit "$rc"
fi
