# SW-6062 AT2 — the RefMod file exchange with the frozen upstream implementation, CPU only. torch
# and safetensors go into a private, hash-locked venv (TEST TOOLING ONLY, never a product
# dependency) from the official PyTorch CPU index; upstream core.py and the pinned community files
# are fetched and SHA-256 verified by the harness. The SceneWorks phases are the two `#[ignore]`d
# gen-core tests, name-selected with `--exact` and a run-count assertion. REFMOD_EXCHANGE_SCENEWORKS_INPUT
# (optional) names a directory of real extracted RefMods (the real-weight lanes' artifacts or the
# SceneWorks app campaign's exports) that are exchanged too. Everything lands in $RUNNER_TEMP/refmod-exchange.
set -euo pipefail
work="$RUNNER_TEMP/refmod-exchange"
venv="$RUNNER_TEMP/refmod-exchange-venv"
mkdir -p "$work"
python3.12 -I -m venv "$venv"
"$RUNNER_TEMP/refmod-exchange-venv/bin/python" -I -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes -r .github/requirements/refmod-upstream-exchange-linux-x64-py312.txt
"$venv/bin/python" -I -c "import json, importlib.metadata as m, torch; assert not torch.cuda.is_available(); print(json.dumps(sorted((d.metadata['Name'], d.version) for d in m.distributions())))" > "$work/venv-distributions.json"
run_phase() {
  local name="$1" out
  out="$(REFMOD_EXCHANGE_DIR="$work" cargo test --locked -p sceneworks-gen-core --test refmod_upstream_exchange \
    "$name" -- --exact --ignored --nocapture 2>&1 | tee /dev/stderr)"
  if ! grep -qE "test result: ok\. 1 passed" <<<"$out"; then
    echo "::error::'$name' did not run exactly one passing test — a rename would make this step vacuously green" >&2
    return 1
  fi
}
python3.12 -I scripts/ci/refmod_upstream_exchange.py fetch --work "$work"
run_phase refmod_exchange_writes_sceneworks_exports
"$venv/bin/python" -I scripts/ci/refmod_upstream_exchange.py upstream-roundtrip --work "$work"
run_phase refmod_exchange_reads_upstream_files
"$venv/bin/python" -I scripts/ci/refmod_upstream_exchange.py upstream-verify --work "$work"
python3.12 -I scripts/ci/refmod_upstream_exchange.py compare --work "$work"
