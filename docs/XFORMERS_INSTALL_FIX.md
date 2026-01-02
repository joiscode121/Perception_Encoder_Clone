# xformers Installation Fix

## Error: "Could not find a version that satisfies the requirement xformers"

**What happened:**
xformers is not available from the PyTorch CUDA 12.4 index for your Python version (3.13) or platform.

## Solutions (Try in Order)

### Solution 1: Install from PyPI (Main Python Package Index)

```powershell
# Try installing from PyPI instead
pip install xformers
```

This usually works because PyPI has more builds available.

### Solution 2: Check if xformers Supports Python 3.13

Python 3.13 is very new, and xformers might not have wheels for it yet.

**Check available versions:**
```powershell
pip index versions xformers
```

**If no versions available:**
- xformers might not support Python 3.13 yet
- You can skip it (it's optional)
- Or use Python 3.12 instead

### Solution 3: Skip xformers (Recommended for Now)

**xformers is OPTIONAL!** It's used for:
- Memory-efficient attention (saves GPU memory)
- Faster attention computation
- But the code works fine without it

**You can skip it and continue:**
```powershell
# Just continue with the rest of installation
pip install torchcodec --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

The code will use PyTorch's built-in attention instead, which works perfectly fine.

### Solution 4: Use Python 3.12 Instead

If you really need xformers:

```powershell
# Create new environment with Python 3.12
conda create --name perception_models python=3.12
conda activate perception_models

# Then reinstall everything
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install xformers
```

### Solution 5: Build from Source (Advanced)

Only if you really need xformers:

```powershell
# Install build dependencies
pip install ninja packaging wheel

# Build from source (takes a while)
pip install xformers --no-build-isolation
```

**Warning:** This can take 30+ minutes and requires Visual Studio Build Tools on Windows.

## Recommended Action

**Just skip xformers for now!**

```powershell
# Continue with installation
pip install torchcodec --index-url https://download.pytorch.org/whl/cu124
pip install -e .

# Verify everything works
python -c "from core.vision_encoder.pe import CLIP; print('Success!')"
```

You can always install xformers later when:
- Python 3.13 support is added
- You need the memory savings
- You're doing large-scale training

## What xformers Does

xformers provides:
- **Flash Attention**: Memory-efficient attention (saves 50%+ GPU memory)
- **Faster computation**: Optimized attention kernels
- **Better for large models**: Essential for very large models

**But:**
- PyTorch's built-in attention works fine
- Only needed for very large models or limited GPU memory
- Not required for most use cases

## Check if You Need It

You probably **don't need xformers** if:
- You're just learning/experimenting
- You have enough GPU memory (16GB+)
- You're using smaller models
- You're doing inference (not training)

You **might need xformers** if:
- You're training very large models
- You're running out of GPU memory
- You need maximum performance
- You're doing research/development

## Next Steps

**Continue without xformers:**

```powershell
# 1. Install torchcodec
pip install torchcodec --index-url https://download.pytorch.org/whl/cu124

# 2. Install ffmpeg (optional)
conda install ffmpeg -c conda-forge

# 3. Install the project
pip install -e .

# 4. Test it works
python -c "from core.vision_encoder.pe import CLIP; print('✓ Installation successful!')"
```

Everything will work fine without xformers!
