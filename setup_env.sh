#!/usr/bin/env bash
# CogEW Sandbox — Environment Setup Script (Bash)
# Creates a virtual environment and installs all dependencies including
# the EW Experiments research codebase as an editable package.
#
# Usage:
#   ./setup_env.sh              # Full install (creates venv, installs everything)
#   ./setup_env.sh --skip-venv  # Skip venv creation
#   ./setup_env.sh --gpu-cuda   # Install PyTorch with CUDA 12.6 support
#
# Requirements: Python 3.10+

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EW_EXP_DIR="$(dirname "$SCRIPT_DIR")/EW Experiments"
VENV_DIR="$SCRIPT_DIR/.venv"
SKIP_VENV=false
GPU_CUDA=false

for arg in "$@"; do
    case $arg in
        --skip-venv) SKIP_VENV=true ;;
        --gpu-cuda)  GPU_CUDA=true ;;
    esac
done

echo "============================================"
echo "  CogEW Sandbox — Environment Setup"
echo "============================================"
echo ""

# 1. Verify Python
echo "[1/6] Checking Python version..."
PY_VERSION=$(python3 --version 2>&1 || python --version 2>&1)
echo "  Found: $PY_VERSION"

# 2. Verify EW Experiments
echo "[2/6] Locating EW Experiments codebase..."
if [ ! -d "$EW_EXP_DIR" ]; then
    echo "ERROR: EW Experiments not found at: $EW_EXP_DIR"
    exit 1
fi
echo "  Found: $EW_EXP_DIR"

# 3. Create venv
if [ "$SKIP_VENV" = false ]; then
    echo "[3/6] Creating virtual environment..."
    if [ -d "$VENV_DIR" ]; then
        echo "  Removing existing .venv..."
        rm -rf "$VENV_DIR"
    fi
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    echo "  Created and activated: $VENV_DIR"
else
    echo "[3/6] Skipping venv creation (--skip-venv)"
fi

# 4. Upgrade pip
echo "[4/6] Upgrading pip and build tools..."
pip install --upgrade pip setuptools wheel --quiet

# 5. Install PyTorch
echo "[5/6] Installing PyTorch..."
if [ "$GPU_CUDA" = true ]; then
    echo "  Installing with CUDA 12.6 support..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 --quiet
else
    echo "  Installing CPU-only. Use --gpu-cuda for GPU support."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
fi

# 6. Install packages
echo "[6/6] Installing packages..."
echo "  Installing EW Experiments (editable)..."
pip install -e "$EW_EXP_DIR" --quiet
echo "  Installing CogEW Sandbox (editable + dev)..."
pip install -e "$SCRIPT_DIR[dev]" --quiet

# Verification
echo ""
echo "============================================"
echo "  Verifying installation..."
echo "============================================"
echo ""

python3 -c "
import sys
errors = []
for mod, name in [
    ('numpy', 'NumPy'), ('scipy', 'SciPy'), ('torch', 'PyTorch'),
    ('gymnasium', 'Gymnasium'), ('stable_baselines3', 'Stable-Baselines3'),
    ('zmq', 'PyZMQ'), ('msgpack', 'msgpack'), ('plotly', 'Plotly'),
    ('dash', 'Dash'), ('hydra', 'Hydra'), ('yaml', 'PyYAML'),
    ('omegaconf', 'OmegaConf'), ('filterpy', 'FilterPy'),
    ('pingouin', 'Pingouin'), ('matplotlib', 'Matplotlib'),
    ('pytest', 'Pytest'),
]:
    try:
        __import__(mod)
        print(f'  [OK] {name}')
    except ImportError:
        errors.append(name)
        print(f'  [FAIL] {name}')

try:
    from src.fusion_interface import FusionLayer
    print(f'  [OK] EW Experiments (FusionLayer)')
except ImportError:
    errors.append('EW Experiments')
    print(f'  [FAIL] EW Experiments')

try:
    import cogew_sandbox
    print(f'  [OK] CogEW Sandbox v{cogew_sandbox.__version__}')
except ImportError:
    errors.append('CogEW Sandbox')
    print(f'  [FAIL] CogEW Sandbox')

import torch
if torch.cuda.is_available():
    print(f'  [GPU] CUDA {torch.version.cuda} -- {torch.cuda.get_device_name(0)}')
else:
    print(f'  [CPU] No CUDA GPU detected')

print()
if errors:
    print(f'FAILED: {len(errors)} packages missing: {errors}')
    sys.exit(1)
else:
    print('All packages installed successfully.')
"

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "  Activate:  source .venv/bin/activate"
echo "  Demo:      python scripts/run_phase1.py"
echo "  Tests:     pytest tests/ -v"
echo ""
