test -n "$DEV_HOST_ROOT"
dev_host="${DEV_HOST_BIN:-$HOME/.local/bin/dev-host}" # dev-host: allow-path documented installed CLI
env -u CARGO_TARGET_DIR "$dev_host" env --format github --project inference --worktree "$GITHUB_WORKSPACE" \
  --session "actions-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT-$GITHUB_JOB" >> "$GITHUB_ENV"
