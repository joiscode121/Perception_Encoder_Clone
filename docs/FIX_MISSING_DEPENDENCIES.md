# Fix: ModuleNotFoundError - Missing Dependencies

## The Problem

You're getting:
```
ModuleNotFoundError: No module named 'numpy'
```

**What's happening:**
- Your venv is activated, BUT
- The dependencies haven't been installed in the venv yet
- Python is finding numpy in the system Python, but not in the venv

## The Solution

You need to install all the project dependencies in your venv:

```powershell
# Make sure you're in the perception_models directory
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"

# Make sure venv is activated (you should see (perception_models) in prompt)
# If not, activate it:
.\Scripts\Activate.ps1

# Install all dependencies
pip install -e .
```

This will:
1. Install all packages from `requirements.txt`
2. Install the project itself in editable mode (`-e`)
3. Make all imports work

## Step-by-Step Fix

```powershell
# 1. Navigate to project
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"

# 2. Activate venv (if not already active)
.\Scripts\Activate.ps1

# 3. Verify you're using venv Python
python -c "import sys; print(sys.executable)"
# Should show: ...\perception_models\Scripts\python.exe
# NOT: ...\Python313\python.exe

# 4. Install dependencies
pip install -e .

# 5. Test import
python -c "from core.vision_encoder.pe import CLIP; print('✓ Import successful!')"
```

## If You Get Errors During Installation

### Error: "No module named 'torch'"
Install PyTorch first:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Error: Build failures
Some packages might fail to build. See `PYTHON_313_ISSUES.md` for solutions.

### Error: Network issues
See `NETWORK_ISSUES_FIX.md` for solutions.

## Verify Installation

After installing, verify everything works:

```powershell
# Check Python location (should be in venv)
python -c "import sys; print('Python:', sys.executable)"

# Check key packages
python -c "import numpy, torch; print('✓ numpy:', numpy.__version__); print('✓ torch:', torch.__version__)"

# Test CLIP import
python -c "from core.vision_encoder.pe import CLIP; print('✓ CLIP imported successfully!')"
```

## Quick Fix Command

Run this all at once:

```powershell
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"
.\Scripts\Activate.ps1
pip install -e .
python -c "from core.vision_encoder.pe import CLIP; print('✓ Success!')"
```
