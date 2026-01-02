# Requirements.txt Fixes for Python 3.13

## Packages I've Updated

I've updated the following packages in `requirements.txt` to allow newer versions (which might have Python 3.13 wheels):

1. ✅ **sentencepiece**: `==0.2.0` → `>=0.2.0` (already fixed)
2. ✅ **pyahocorasick**: `==2.1.0` → `>=2.1.0` (already fixed)
3. ✅ **decord**: `==0.6.0` → `>=0.6.0` (just fixed)
4. ✅ **orjson**: `==3.10.15` → `>=3.10.15` (just fixed)
5. ✅ **tokenizers**: `==0.21.1` → `>=0.21.1` (just fixed)

## Packages That Might Still Fail

These packages might still need C++ compilation on Python 3.13:

### High Risk (Need C++):
- **decord** - Video processing library (often needs C++)
- **orjson** - Fast JSON library (might need C++)
- **tokenizers** - Text tokenization (might need C++)

### Medium Risk:
- **scipy** - Usually has wheels, but might not for 3.13
- **opencv-python** - Usually has wheels, but version might not

### Low Risk (Usually have wheels):
- numpy, omegaconf, msgspec, einops, pillow, transformers, etc.

## Pre-Installation Strategy

**Before running `pip install -e .`, try installing problematic packages first:**

```powershell
# Try installing potentially problematic packages first
pip install decord
pip install orjson
pip install tokenizers
pip install scipy
pip install opencv-python

# If any fail, note which ones, then continue
pip install -e .
```

## If Packages Still Fail

### Option 1: Install Without Failed Packages

```powershell
# Install project
pip install -e . --no-deps

# Install core dependencies manually (skip failed ones)
pip install numpy omegaconf msgspec einops pillow transformers torch torchvision torchaudio wandb

# Test if core functionality works
python -c "from core.vision_encoder.pe import CLIP; print('Core works!')"
```

### Option 2: Use Python 3.12 (Still Best Solution)

```powershell
conda create --name perception_models python=3.12
conda activate perception_models
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

## What Each Package Does

- **decord**: Video decoding (only needed for video processing)
- **orjson**: Fast JSON parsing (nice to have, not critical)
- **tokenizers**: Text tokenization (needed for language models)
- **pyahocorasick**: String matching (used in some text processing)
- **sentencepiece**: Tokenization (needed for PLM training)

**You can skip most of these if you're just:**
- Using pretrained CLIP models
- Doing image classification
- Learning/experimenting

## Recommended Approach

**Try this sequence:**

```powershell
# 1. Try installing potentially problematic packages first
pip install decord orjson tokenizers scipy opencv-python

# 2. If all succeed, install project
pip install -e .

# 3. If some fail, install project without deps, then install what you can
pip install -e . --no-deps
pip install numpy omegaconf msgspec einops pillow transformers torch torchvision torchaudio

# 4. Test core functionality
python -c "from core.vision_encoder.pe import CLIP; print('✓ Works!')"
```

## Still Having Issues?

**Just switch to Python 3.12.** It's not worth the hassle:

```powershell
conda create --name perception_models python=3.12
conda activate perception_models
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

This will work smoothly without any build issues.
