# Python 3.13 Compatibility Issues

## The Problem

Python 3.13 was released in October 2024 and is **very new**. Many packages don't have prebuilt wheels (binary packages) for it yet, so they try to build from source, which requires:

- **Microsoft Visual C++ Build Tools** (6GB+ download)
- **C++ compiler**
- **Build dependencies**

## Packages Failing on Python 3.13

So far you've hit:
1. ✅ **sentencepiece** - Fixed by installing newer version
2. ❌ **pyahocorasick** - Needs C++ build tools
3. Potentially more packages will fail...

## Solutions

### Solution 1: Switch to Python 3.12 (STRONGLY RECOMMENDED)

**This is the best solution.** Python 3.12 has been out for a year and has excellent package support.

```powershell
# Create new environment with Python 3.12
conda create --name perception_models python=3.12
conda activate perception_models

# Reinstall everything
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

**This will save you hours of troubleshooting!**

### Solution 2: Install C++ Build Tools (If You Must Use 3.13)

If you really want to use Python 3.13:

1. **Download:** https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. **Install:** "Build Tools for Visual Studio"
3. **Select:** "C++ build tools" workload
4. **Restart** PowerShell
5. **Try installation again**

**Warning:** This is a 6GB+ download and takes 30+ minutes to install.

### Solution 3: Install Problematic Packages Separately

Try installing packages that fail one by one:

```powershell
# Try installing pyahocorasick separately (might have newer version with wheels)
pip install pyahocorasick

# If that works, continue
pip install -e .
```

### Solution 4: Skip Optional Packages

Install core dependencies only:

```powershell
# Install without dependencies
pip install -e . --no-deps

# Install core packages manually
pip install numpy omegaconf msgspec einops pillow transformers torch torchvision torchaudio

# Test if it works
python -c "from core.vision_encoder.pe import CLIP; print('Works!')"
```

## Why This Keeps Happening

**Python 3.13 is too new:**
- Released: October 2024
- Package ecosystem needs time to catch up
- Many packages don't have wheels yet
- Building from source requires C++ tools

**Python 3.12 is stable:**
- Released: October 2023
- Full package ecosystem support
- Prebuilt wheels for everything
- No build tools needed

## My Strong Recommendation

**Switch to Python 3.12 now!**

You'll save yourself:
- Hours of troubleshooting
- Installing 6GB+ of build tools
- Multiple package build failures
- Frustration

Python 3.12 works perfectly for this project and has all the packages you need.

## Quick Commands to Switch

```powershell
# 1. Create new environment
conda create --name perception_models python=3.12
conda activate perception_models

# 2. Install PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. Install project (should work smoothly now!)
pip install -e .
```

That's it! Everything should install without issues.
