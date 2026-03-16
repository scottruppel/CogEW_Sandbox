# CogEW Sandbox — Environment Setup Script (PowerShell)
# Creates a virtual environment and installs all dependencies including
# the EW Experiments research codebase as an editable package.
#
# Usage:
#   .\setup_env.ps1                # Full install (creates venv, installs everything)
#   .\setup_env.ps1 -SkipVenv      # Skip venv creation (install into current environment)
#   .\setup_env.ps1 -GpuCuda       # Install PyTorch with CUDA 12.6 support
#
# Requirements: Python 3.10+

param(
    [switch]$SkipVenv,
    [switch]$GpuCuda
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$EwExpDir = Join-Path (Split-Path -Parent $ScriptDir) "EW Experiments"
$VenvDir = Join-Path $ScriptDir ".venv"

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  CogEW Sandbox - Environment Setup" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# ------------------------------------------------------------------
# 1. Verify Python version
# ------------------------------------------------------------------
Write-Host "[1/6] Checking Python version..." -ForegroundColor Yellow
$pyVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found. Install Python 3.10+ and add to PATH." -ForegroundColor Red
    exit 1
}
Write-Host "  Found: $pyVersion" -ForegroundColor Green

$versionMatch = [regex]::Match($pyVersion, "(\d+)\.(\d+)")
$major = [int]$versionMatch.Groups[1].Value
$minor = [int]$versionMatch.Groups[2].Value
if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 10)) {
    Write-Host ("ERROR: Python 3.10+ required, found {0}.{1}" -f $major, $minor) -ForegroundColor Red
    exit 1
}

# ------------------------------------------------------------------
# 2. Verify EW Experiments directory exists
# ------------------------------------------------------------------
Write-Host "[2/6] Locating EW Experiments codebase..." -ForegroundColor Yellow
if (-not (Test-Path $EwExpDir)) {
    Write-Host "ERROR: EW Experiments not found at: $EwExpDir" -ForegroundColor Red
    Write-Host "  Ensure the research codebase is at this path." -ForegroundColor Red
    exit 1
}
Write-Host "  Found: $EwExpDir" -ForegroundColor Green

# ------------------------------------------------------------------
# 3. Create virtual environment
# ------------------------------------------------------------------
if (-not $SkipVenv) {
    Write-Host "[3/6] Creating virtual environment..." -ForegroundColor Yellow
    if (Test-Path $VenvDir) {
        Write-Host "  Existing .venv found - removing and recreating..." -ForegroundColor DarkYellow
        Remove-Item -Recurse -Force $VenvDir
    }
    python -m venv $VenvDir
    Write-Host "  Created: $VenvDir" -ForegroundColor Green

    # Activate
    $activateScript = Join-Path $VenvDir "Scripts\Activate.ps1"
    . $activateScript
    Write-Host "  Activated virtual environment" -ForegroundColor Green
}
else {
    Write-Host "[3/6] Skipping venv creation (--SkipVenv)" -ForegroundColor DarkYellow
}

# ------------------------------------------------------------------
# 4. Upgrade pip and install build tools
# ------------------------------------------------------------------
Write-Host "[4/6] Upgrading pip and build tools..." -ForegroundColor Yellow
python -m pip install --upgrade pip setuptools wheel --quiet
Write-Host "  pip, setuptools, wheel upgraded" -ForegroundColor Green

# ------------------------------------------------------------------
# 5. Install PyTorch (CPU or CUDA)
# ------------------------------------------------------------------
Write-Host "[5/6] Installing PyTorch..." -ForegroundColor Yellow
if ($GpuCuda) {
    Write-Host "  Installing PyTorch with CUDA 12.6 support..." -ForegroundColor DarkYellow
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 --quiet
}
else {
    Write-Host "  Installing PyTorch (CPU). Use -GpuCuda flag for GPU support." -ForegroundColor DarkYellow
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
}
Write-Host "  PyTorch installed" -ForegroundColor Green

# ------------------------------------------------------------------
# 6. Install all dependencies, then editable packages
# ------------------------------------------------------------------
Write-Host "[6/6] Installing packages..." -ForegroundColor Yellow

# Install all direct dependencies from requirements.txt first
$reqFile = Join-Path $ScriptDir "requirements.txt"
Write-Host "  Installing dependencies from requirements.txt..." -ForegroundColor DarkYellow
pip install -r $reqFile
Write-Host "  Dependencies installed" -ForegroundColor Green

Write-Host "  Installing EW Experiments (editable)..." -ForegroundColor DarkYellow
pip install -e "$EwExpDir"
Write-Host "  EW Experiments installed" -ForegroundColor Green

Write-Host "  Installing CogEW Sandbox (editable + dev extras)..." -ForegroundColor DarkYellow
pip install -e "${ScriptDir}[dev]"
Write-Host "  CogEW Sandbox installed" -ForegroundColor Green

# ------------------------------------------------------------------
# Done - verification
# ------------------------------------------------------------------
Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  Verifying installation..." -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Write the verification script to a temp file to avoid PowerShell
# string quoting conflicts with Python f-strings.
$verifyScript = Join-Path $env:TEMP "cogew_verify_install.py"
@'
import sys
errors = []
for mod, name in [
    ("numpy", "NumPy"),
    ("scipy", "SciPy"),
    ("torch", "PyTorch"),
    ("gymnasium", "Gymnasium"),
    ("stable_baselines3", "Stable-Baselines3"),
    ("zmq", "PyZMQ"),
    ("msgpack", "msgpack"),
    ("plotly", "Plotly"),
    ("dash", "Dash"),
    ("hydra", "Hydra"),
    ("yaml", "PyYAML"),
    ("omegaconf", "OmegaConf"),
    ("filterpy", "FilterPy"),
    ("pingouin", "Pingouin"),
    ("matplotlib", "Matplotlib"),
    ("pytest", "Pytest"),
]:
    try:
        __import__(mod)
        print("  [OK] " + name)
    except ImportError:
        errors.append(name)
        print("  [FAIL] " + name)
try:
    from src.fusion_interface import FusionLayer
    print("  [OK] EW Experiments (FusionLayer)")
except ImportError:
    errors.append("EW Experiments")
    print("  [FAIL] EW Experiments")
try:
    import cogew_sandbox
    print("  [OK] CogEW Sandbox v" + cogew_sandbox.__version__)
except ImportError:
    errors.append("CogEW Sandbox")
    print("  [FAIL] CogEW Sandbox")
import torch
if torch.cuda.is_available():
    print("  [GPU] CUDA " + torch.version.cuda + " - " + torch.cuda.get_device_name(0))
else:
    print("  [CPU] No CUDA GPU detected (use -GpuCuda to install CUDA support)")
print("")
if errors:
    print("FAILED: " + str(len(errors)) + " package(s) missing: " + str(errors))
    sys.exit(1)
else:
    print("All packages installed successfully.")
'@ | Set-Content -Path $verifyScript -Encoding UTF8

python $verifyScript
$verifyExitCode = $LASTEXITCODE
Remove-Item $verifyScript -ErrorAction SilentlyContinue

if ($verifyExitCode -ne 0) {
    Write-Host ""
    Write-Host "Some packages failed to install. See errors above." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host "  Setup complete!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Activate the environment:" -ForegroundColor White
Write-Host "    .\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Run Phase 1 demo:" -ForegroundColor White
Write-Host "    python scripts\run_phase1.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Run tests:" -ForegroundColor White
Write-Host "    pytest tests\ -v" -ForegroundColor Cyan
Write-Host ""
