#!/bin/bash
# waits for a free GPU (max 45 min), then runs with an RSS cap of 60 GB and a 12 min limit
cd "$(git rev-parse --show-toplevel)"
eval "$(dev-host env --format sh --project inference --worktree "$PWD")"
S=$(ls -d /Volumes/Models/huggingface/hub/models--SceneWorks--scail2-mlx/snapshots/*/$1 | head -1); shift
util(){ ioreg -r -d1 -c IOAccelerator | grep -oE '"Device Utilization %"=[0-9]+' | grep -oE '[0-9]+$' | sort -rn | head -1; }
end=$((SECONDS+2700)); ok=0
while [ $ok -lt 6 ]; do
  [ $SECONDS -gt $end ] && { echo "GPU never free"; exit 3; }
  if [ "$(util)" -lt 40 ] && ! pgrep -f 'krea_edit_region_check' >/dev/null; then ok=$((ok+1)); else ok=0; fi; sleep 5
done
echo "start $(date)"
$CARGO_TARGET_DIR/release/examples/attention_budget_bench "$S" "$@" & p=$!
t=$((SECONDS+720))
while kill -0 $p 2>/dev/null; do
  r=$(ps -o rss= -p $p | tr -d ' '); [ "${r:-0}" -gt 60000000 ] && { echo "RSS cap"; kill -INT $p; }
  [ $SECONDS -gt $t ] && { echo "time cap"; kill -INT $p; sleep 60; break; }
  sleep 1
done; wait $p; echo "exit $? $(date)"
