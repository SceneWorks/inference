test -n "$DEV_HOST_ROOT"
dev_host="${DEV_HOST_BIN:-$HOME/.local/bin/dev-host}" # dev-host: allow-path documented installed CLI
# dev-host samples the exact pinned DevWorks compiler from this worktree.
env -u CARGO_TARGET_DIR "$dev_host" env --format github --project devworks --worktree "$GITHUB_WORKSPACE/bridge-devworks" \
  --session "actions-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT-$GITHUB_JOB" >> "$GITHUB_ENV"
