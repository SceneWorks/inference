# Give a self-hosted Windows job its Rust build folder and temp folder from dev-host (SW-F409 E4).
#
# `dev-host env` answers CARGO_TARGET_DIR, a sticky build slot under DEV_HOST_ROOT that the host's
# daily `dev-host cleanup` manages, and TMPDIR/TEMP/TMP, a per-job folder there. This script writes
# them to GITHUB_ENV, where they replace any workflow or job value for the later steps. Run it after
# the toolchain step: dev-host keys the slot by toolchain. A runner without dev-host fails here; it
# never falls back to a build folder in the workspace.
#
#   -Project NAME          dev-host project (default inference; the SceneWorks app is sceneworks)
#   -Worktree PATH         the checkout cargo builds (default GITHUB_WORKSPACE)
#   -TargetVariable NAME   export only the slot, under NAME (a second checkout's build folder)
#   -SlotOnly              export only CARGO_TARGET_DIR (another step already owns the temp folder)
param(
    [string]$Project = 'inference',
    [string]$Worktree = $env:GITHUB_WORKSPACE,
    [string]$TargetVariable = 'CARGO_TARGET_DIR',
    [switch]$SlotOnly
)
$ErrorActionPreference = 'Stop'
if (-not $env:DEV_HOST_ROOT) { throw 'DEV_HOST_ROOT is not set on this runner, so it has no dev-host build slot.' }
# Use the CLI the job-started hook and cleanup-runner-storage use: DEV_HOST_BIN, then the installed
# copy, then PATH. Another dev-host on PATH can keep a different slot registry and folder layout.
$devHost = $null
foreach ($candidate in @($env:DEV_HOST_BIN, 'C:\dev-host-tools\dev-host.exe')) { # dev-host: allow-path the Windows CUDA hosts' installed CLI
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { $devHost = $candidate; break }
}
if (-not $devHost) {
    $cli = Get-Command dev-host -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cli) { $devHost = $cli.Source }
}
if (-not $devHost) { throw 'dev-host is not at DEV_HOST_BIN, at the installed copy or on PATH; install it on this runner.' }
# Ask without an inherited CARGO_TARGET_DIR: dev-host refuses one outside DEV_HOST_ROOT.
Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
# The session names only the temp folder; the slot follows the worktree and build key. Matrix legs
# share GITHUB_JOB, so a per-call suffix keeps sequential legs on one runner out of each other's temp.
$session = "actions-$env:GITHUB_RUN_ID-$env:GITHUB_RUN_ATTEMPT-$env:GITHUB_JOB-$env:RUNNER_NAME-$([guid]::NewGuid().ToString('N').Substring(0,8))"
$lines = @(& $devHost env --format github --project $Project --worktree $Worktree --session $session)
if ($LASTEXITCODE -ne 0) { throw "dev-host env exited with $LASTEXITCODE" }
$slot = $null
foreach ($line in $lines) {
    $name, $value = "$line" -split '=', 2
    if ($name -eq 'CARGO_TARGET_DIR') { $slot = $value }
}
if (-not $slot) { throw "dev-host env printed no build slot: $($lines -join ' | ')" }
$exports = $lines
if ($SlotOnly -or $TargetVariable -ne 'CARGO_TARGET_DIR') { $exports = @("$TargetVariable=$slot") }
$exports | ForEach-Object { Write-Host $_ }
$exports | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding ascii
