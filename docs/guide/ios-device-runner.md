# Operating the iOS device harness

The current per-change automated protection is the `ios_build` selection in
[ci.yml](../../.github/workflows/ci.yml): hosted macOS cross-builds the device and
simulator targets and checks the metallib's platform triple. A pull request that
cannot break the simulator alone builds only the device. It is not a phone run.
This feature does **not** install an `ios-device` CI lane or a six-hour heartbeat
workflow; do not register a dedicated runner on the assumption those workflows
exist.

For the actual connected-phone procedure, use the
[device runbook](../ios-device-runbook.md). It contains checkout prerequisites,
automatic signing, snapshot transfer, entitlement A/B, admitted SANA refusal,
explicit UNADMITTED capture and failed-run evidence retrieval. The
[project specification](../architecture/ios-project-spec.md) defines the bundle
and diagnostic host boundaries.

## Operator checklist

1. Use a paired iPhone 16 Pro Max (8 GB, current evidence OS iOS 26.6.2), enable
   Developer Mode, and keep it unlocked through launch. Do not treat a simulator
   as the target phone. The phone need not be dedicated to CI.
2. Confirm Xcode is signed in to the selected developer team. The current local
   automatic-signing settings are `DEVELOPMENT_TEAM=R2526H7YN9` and
   `SMOKE_BUNDLE_ID=com.michaeltrefry.SceneWorksSmoke`; other developers use their
   own values. XcodeGen 2.46 is installed locally; projects are generated.
3. Record the source SHA, target, OS and entitlement before running. Do not
   rewrite platform deployment settings to match a stale guide.
4. Install the app before pushing a snapshot. Use `push_model.sh`, not a manual
   directory copy that can flatten paths or leave dangling symlinks. Bundle-ID
   changes and uninstalling require re-provisioning the app container.
5. Keep one evidence directory per session and copy fresh `/tmp` reports before
   the next run overwrites them. Inspect named checks for skipped/refused cases:
   PASS without an admitted image is not a demonstrated model fit.
6. Keep diagnostics separate from admitted operation. `--unadmitted` and
   `IOS_SMOKE_SANA_CAPTURE` are explicit evidence collection, not production
   access. Do not accidentally inherit image-only, soak or old tile overrides.
7. A missing report plus a progress breadcrumb is not a termination diagnosis.
   Match the device crash/jetsam record before assigning a cause.

Michael's standing phone permission does not authorize a host GPU campaign.
State a bounded loan and obtain approval each session before Mac real-weight
measurements; use an external RSS/physical-footprint guard, and return the GPU
at the agreed deadline. This documentation change runs neither devices nor GPUs.

## Separately dispatched SANA simulator runtime boundary

The iOS simulator cannot run MLX Metal inference: its Metal device does not
provide the GPU family MLX requires. The approved simulator acceptance is a
verified build, install, launch and explicit `UNSUPPORTED_RUNTIME` response,
with no model execution. The SANA image remains required on the target phone.
This manual `real-weights.yml` profile selects an available iPhone simulator
on the claiming Mac, creates and later deletes only its own device, and never
touches the template's apps or data. For a feature ref whose dedicated workflow
is not yet registered on the default branch, dispatch through this registered
bridge at the exact feature ref:

```sh
gh workflow run real-weights.yml --ref <feature-ref> \
  -f profile=ios-simulator-sana \
  -f ios_pricing_compile_binding='{"source_sha":"<40-hex-feature-head>","simulator":"iPhone 17 Pro Max"}'
```

The route builds a simulator metallib and installs without launching. The
controller claims the exact app PID and process start before releasing its gate,
samples physical footprint and host reserve, and accepts only a fresh, exact
nonce/source-bound `SMOKE: UNSUPPORTED_RUNTIME` report emitted before MLX device
initialization. The artifact binds the compiled source, bundle, executable and
metallib hashes, simulator UUID, PID and runtime. Its
`packaging_runtime_boundary_accepted` field can be true while
`model_execution`, `model_acceptance`, `image_acceptance` and
`phone_fit_acceptance` are all false. No SANA weights are fetched or copied.
The accepted simulator-boundary run at source
`bf377487dd53e13749c584a92cef66bbf7c246bf` is Actions run `40589777766`:
its nonce `5b9b1fe27ffadb2ce8cffcee22368706` and exact unsupported report
SHA-256 `d5a446edc34f3d6f3aeb1f06e357755d1f20503bb56dd145c2d80372e3e65ae7`
bind that source. The installed executable and simulator metallib
hashes, owned PID/start/UUID, resource samples and owned-device cleanup were
reviewed in the local retained receipt
`/Users/michael/.codex/epic-runs/sc-16774-20261026/simulator-bf377-artifact-review.md`.
It reports `packaging_runtime_boundary_accepted=true` and `accepted=false`;
no simulator image or physical-phone fit is claimed.

## Optional tooling is not campaign evidence

`scripts/ios/soak.sh --secs 300 --device <identifier>` exists for sustained LLM
diagnostics, but loads unadmitted. It is not an image campaign or a source of
measured battery-energy claims. Its Instruments trace is best-effort and does
not establish mWh per token. Do not run it automatically during S3 reproduction.
There is no device scheduler or heartbeat to recover here; the terminal epic
story owns the deliberate phone campaign and its recorded results.
