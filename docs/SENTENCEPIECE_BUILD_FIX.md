# sentencepiece Build Error Fix

## Error: "FileNotFoundError: [WinError 2] The system cannot find the file specified"

**What happened:**
- `sentencepiece==0.2.0` is trying to build from source
- Building requires C++ compiler (Visual Studio Build Tools)
- You don't have the build tools installed
- Python 3.13 is very new, so no prebuilt wheels available

## Solutions (Try in Order)

### Solution 1: Install Visual Studio Build Tools (If You Need sentencepiece)

**sentencepiece is only needed for tokenization.** If you're just using pretrained models, you might not need it.

**To install build tools:**
1. Download: https://visualstudio.microsoft.com/downloads/
2. Install "Build Tools for Visual Studio"
3. Select "C++ build tools" workload
4. Restart PowerShell
5. Try installation again

**This is a large download (~6GB) and takes time!**

### Solution 2: Use Newer sentencepiece Version (Recommended)

Try installing a newer version that might have wheels:

```powershell
# First, let's see what's available
pip index versions sentencepiece

# Try installing latest version (might have wheels)
pip install sentencepiece

# Then continue with project installation
pip install -e .
```

### Solution 3: Skip sentencepiece (If Not Needed)

**sentencepiece is only needed if:**
- You're training new models
- You're using custom tokenizers
- You're working with the PLM (Perception Language Model) training

**If you're just using pretrained models, skip it:**

```powershell
# Install project without sentencepiece
# Edit requirements.txt or install manually

# Install other dependencies first
pip install numpy==2.1.2 omegaconf==2.3.0 msgspec==0.19.0 rouge-score==0.1.2 sacrebleu==2.5.1

# Then install project (it might work without sentencepiece for basic usage)
pip install -e . --no-deps
pip install numpy omegaconf msgspec rouge-score sacrebleu
```

### Solution 4: Use Python 3.12 Instead (Best Long-term Solution)

Python 3.13 is very new (released Oct 2024). Many packages don't have wheels yet.

**Create new environment with Python 3.12:**

```powershell
# Create new environment
conda create --name perception_models python=3.12
conda activate perception_models

# Reinstall everything
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

Python 3.12 has much better package support.

### Solution 5: Install Pre-built sentencepiece Wheel

Sometimes you can find pre-built wheels:

```powershell
# Try installing from a different source
pip install sentencepiece --no-build-isolation

# Or try conda
conda install -c conda-forge sentencepiece
```

## Recommended Quick Fix

**Try this first (easiest):**

```powershell
# 1. Try installing latest sentencepiece (might have wheels)
pip install sentencepiece

# 2. If that works, continue
pip install -e .
```

**If that fails, use Python 3.12:**

```powershell
# Create new environment with Python 3.12
conda create --name perception_models python=3.12
conda activate perception_models

# Reinstall PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install project
pip install -e .
```

## What sentencepiece Does

sentencepiece is used for:
- Tokenization (splitting text into tokens)
- Used in language model training
- Used in some text processing

**You DON'T need it if:**
- You're just using pretrained models
- You're doing image-only tasks
- You're using CLIP (it has its own tokenizer)

## Check If You Need It

**You need sentencepiece if:**
- Training PLM (Perception Language Model)
- Creating custom tokenizers
- Working with text generation

**You DON'T need it if:**
- Just using pretrained CLIP models
- Doing image classification
- Doing image-text similarity
- Learning/experimenting

## Quick Test Without sentencepiece

Try this to see if the core functionality works:

```powershell
# Install core dependencies manually
pip install numpy omegaconf msgspec

# Try importing (might work without sentencepiece)
python -c "from core.vision_encoder.pe import CLIP; print('Works!')"
```

If this works, you can use the code without sentencepiece for most tasks!
