# Final Installation Guide - Zero Failures Strategy

## The Problem

`pyahocorasick` doesn't have Python 3.13 wheels and needs C++ compilation. I've made it optional in requirements.txt.

## Solution: Install Without pyahocorasick

### Quick Fix - Run This:

```powershell
# Install project without dependencies first
pip install -e . --no-deps

# Install all dependencies manually (skip pyahocorasick)
pip install numpy omegaconf msgspec einops pillow transformers fsspec ftfy sentencepiece tiktoken tokenizers rouge-score sacrebleu pycocoevalcap scipy scikit-learn blobfile iopath webdataset wandb viztracer pynvml lm-eval orjson datatrove opencv-python timm torchdata

# Test it works
python -c "from core.vision_encoder.pe import CLIP; print('✓ Success!')"
```

### Or Use the Script:

```powershell
.\INSTALL_WITHOUT_PYAHOCORASICK.ps1
```

## What is pyahocorasick?

**pyahocorasick** is used for:
- Fast string matching
- Text processing
- Some tokenization tasks

**You DON'T need it for:**
- Using pretrained CLIP models ✅
- Image classification ✅
- Image-text similarity ✅
- Most experiments ✅

**You might need it for:**
- Advanced text processing
- Custom tokenization
- Some training scenarios

## Verification

After installation, test:

```powershell
# Test core functionality
python -c "from core.vision_encoder.pe import CLIP; print('✓ Core works!')"

# List models
python -c "from core.vision_encoder.pe import CLIP; print(CLIP.available_configs())"

# Test PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

## If You Really Need pyahocorasick

**Option 1: Install C++ Build Tools**
1. Download: https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. Install "C++ build tools" workload
3. Restart PowerShell
4. `pip install pyahocorasick`

**Option 2: Use Python 3.12**
```powershell
conda create --name perception_models python=3.12
conda activate perception_models
# Then reinstall everything
```

## Summary

✅ **I've made pyahocorasick optional** in requirements.txt
✅ **Core functionality works without it**
✅ **You can install everything else**

Run the commands above and you should have zero failures (except the optional pyahocorasick which we're skipping)!
