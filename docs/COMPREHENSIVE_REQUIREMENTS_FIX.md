# Comprehensive Requirements.txt Fix for Python 3.13

## What I Changed

I've completely rewritten `requirements.txt` to be Python 3.13 compatible:

### Key Changes:
1. **All version pins made flexible** - Changed `==` to `>=` for packages that might need newer versions
2. **Removed duplicates** - `scipy` and `sentencepiece` appeared twice
3. **Organized by category** - Easier to understand what each package does
4. **Added comments** - Explains what needs special installation

### Packages Updated:

**Core (usually have wheels):**
- numpy, omegaconf, msgspec, einops, pillow, transformers → `>=` versions

**Text Processing (might need C++):**
- sentencepiece, tiktoken, tokenizers → `>=` versions

**Scientific (usually have wheels):**
- scipy, scikit-learn → `>=` versions

**System/IO:**
- blobfile, fsspec, iopath, webdataset → `>=` versions

**Computer Vision (might need C++):**
- opencv-python, timm, decord → `>=` versions

**Data Processing (might need C++):**
- orjson, pyahocorasick → `>=` versions

## Installation Strategy

### Option 1: Use the Installation Script (Recommended)

I've created `INSTALL_SCRIPT_PYTHON313.ps1` that:
- Installs packages in the right order
- Tests problematic packages individually
- Continues even if some fail
- Verifies installation at the end

**Run it:**
```powershell
.\INSTALL_SCRIPT_PYTHON313.ps1
```

### Option 2: Manual Installation (Step by Step)

```powershell
# 1. Upgrade pip
python -m pip install --upgrade pip

# 2. Install PyTorch (do this first, it's large)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. Install core dependencies (usually work)
pip install numpy omegaconf msgspec einops pillow transformers fsspec ftfy

# 4. Test problematic packages one by one
pip install sentencepiece
pip install orjson
pip install tokenizers
pip install pyahocorasick
pip install decord
pip install scipy
pip install opencv-python

# 5. Install remaining packages
pip install tiktoken blobfile wandb viztracer pynvml lm-eval scikit-learn iopath torchdata timm webdataset datatrove rouge-score sacrebleu pycocoevalcap

# 6. Install project
pip install -e . --no-deps

# 7. Verify
python -c "from core.vision_encoder.pe import CLIP; print('✓ Success!')"
```

### Option 3: Install Project Directly (Simplest)

```powershell
# Just try it - the updated requirements should work better now
pip install -e .
```

## What Might Still Fail

Even with flexible versions, these packages might still need C++ compilation:

1. **decord** - Video processing (high risk)
2. **pyahocorasick** - String matching (high risk)  
3. **orjson** - Fast JSON (medium risk)
4. **tokenizers** - Text tokenization (medium risk)
5. **sentencepiece** - Tokenization (low risk - you already have 0.2.1)

**But:** The flexible versions (`>=`) allow pip to use newer versions that might have wheels.

## If Packages Still Fail

The installation script will:
- Continue even if some packages fail
- Install what it can
- Test core functionality

**Core functionality (CLIP models) should work even if some optional packages fail.**

## Verification

After installation, test:

```powershell
# Test PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# Test core imports
python -c "from core.vision_encoder.pe import CLIP; print('✓ Core works!')"

# List available models
python -c "from core.vision_encoder.pe import CLIP; print(CLIP.available_configs())"
```

## Expected Outcome

**Best case:** Everything installs successfully ✅

**Realistic case:** Some optional packages fail, but core works ✅
- You can use CLIP models
- You can do image classification
- You can experiment

**Worst case:** Switch to Python 3.12 (still recommended for stability)

## Next Steps

1. **Run the installation script** or manual steps above
2. **If it works:** You're done! Start using the code
3. **If some packages fail:** Core functionality should still work
4. **If core fails:** Consider Python 3.12

The updated requirements.txt should work much better now!
