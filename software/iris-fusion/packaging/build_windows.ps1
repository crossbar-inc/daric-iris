<#
.SYNOPSIS
  Build the IRIS Fusion one-folder bundle and per-user offline installer (r3 §18; IRIS-002/026/031).
.DESCRIPTION
  1. uv sync --frozen (exact lock; builds the native kernels in native/ with Rust, IRIS-039)
                                       2. unit/synthetic tests (unless -SkipTests)
  3. PyInstaller one-folder build       4. release checks (licence/DLL scan, inventory, notices)
  5. Inno Setup compile                 6. SHA-256 checksum file next to the installer
  The installer is unsigned unless a signing identity is configured (audit E-05).
#>
param(
    [string]$Version = "0.1.11",
    [switch]$SkipTests,
    [string]$InnoCompiler = (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (git status --porcelain) { throw "Build requires a clean committed tree" }
$buildTag = git describe --exact-match --tags HEAD
if ($LASTEXITCODE) { throw "Installer builds require a clean tagged checkpoint" }
$buildCommit = git rev-parse --short HEAD
$releaseRoot = Join-Path $root "dist\release-$Version-$buildCommit"
if (Test-Path -LiteralPath $releaseRoot) { throw "Release directory already exists; preserve it and use a new checkpoint" }
New-Item -ItemType Directory -Path $releaseRoot | Out-Null

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust (cargo) not found: the native kernels in native/ are built from source (IRIS-039). Install Rust " +
          "from https://rustup.rs with the MSVC toolchain and the Microsoft C++ Build Tools."
}
uv sync --frozen
if ($LASTEXITCODE) { throw "uv sync failed" }
uv run python tools\native_licenses.py --check  # the notices of the Rust crates match native/Cargo.lock
if ($LASTEXITCODE) { throw "packaging\licenses\iris-native-crates.txt is out of date: run tools\native_licenses.py" }

if (-not $SkipTests) {
    uv run python -m pytest -q -m "not packaged and not slow"
    if ($LASTEXITCODE) { throw "tests failed; refusing to build" }
}

$uvProgram = (Get-Command uv).Source
$gitProgramRoot = Split-Path -Parent (Get-Command git).Source
$buildPythonRoot = uv run python -c "import sys; print(sys.base_prefix)"
$savedBuildPath = $env:PATH
$savedPythonPath = $env:PYTHONPATH
try {
    # PyInstaller DLL analysis must not search unrelated application/tool runtimes.
    $env:PATH = "$root\.venv\Scripts;$buildPythonRoot;$env:WINDIR\System32;$env:WINDIR;$gitProgramRoot"
    $env:PYTHONPATH = ""
    & $uvProgram run python -m PyInstaller packaging\iris.spec --noconfirm --clean --distpath "$releaseRoot" --workpath "build\pyinstaller-$buildCommit"
    if ($LASTEXITCODE) { throw "PyInstaller failed" }
} finally {
    $env:PATH = $savedBuildPath
    $env:PYTHONPATH = $savedPythonPath
}

uv run python packaging\release_checks.py --bundle "$releaseRoot\IRIS Fusion" --licenses-out "$releaseRoot\licenses" --report "$releaseRoot\release_check_report.json"
if ($LASTEXITCODE) { throw "release checks failed" }

$iscc = $InnoCompiler
if (-not (Test-Path $iscc)) { throw "Inno Setup 6 not found at $iscc (install per-user: winget install JRSoftware.InnoSetup --scope user)" }
& $iscc "/DAppVersion=$Version" "/DBuildRoot=$releaseRoot" packaging\installer.iss
if ($LASTEXITCODE) { throw "Inno Setup compile failed" }

$setup = "$releaseRoot\installer\IRIS-Fusion-Setup-$Version-x64.exe"
$hash = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLower()
"$hash  IRIS-Fusion-Setup-$Version-x64.exe" | Set-Content -Encoding ascii "$setup.sha256"
Write-Host "Built $setup"
Write-Host "SHA-256 $hash"
