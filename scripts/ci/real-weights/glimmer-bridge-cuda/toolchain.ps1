$ErrorActionPreference = 'Stop'
Push-Location bridge-devworks
try {
    rustup toolchain install $env:RUSTUP_TOOLCHAIN --profile minimal
    if ($LASTEXITCODE -ne 0) { throw 'DevWorks pinned Rust toolchain installation failed' }
    $proofRustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE '.rustup' } # dev-host: allow-path rustup default
    $bin = Join-Path $proofRustupHome "toolchains\$env:RUSTUP_TOOLCHAIN-x86_64-pc-windows-msvc\bin"
    foreach ($tool in @('cargo', 'rustc')) {
        if (-not (Test-Path -LiteralPath (Join-Path $bin "$tool.exe") -PathType Leaf)) { throw 'Pinned Rust binary is missing' }
    }
    Add-Content -Path $env:GITHUB_ENV -Value "MODEL_PROOF_RUST_BIN=$bin"
    Add-Content -Path $env:GITHUB_PATH -Value $bin
    & (Join-Path $bin 'rustc.exe') -vV
    if ($LASTEXITCODE -ne 0) { throw 'DevWorks pinned rustc version check failed' }
} finally { Pop-Location }
