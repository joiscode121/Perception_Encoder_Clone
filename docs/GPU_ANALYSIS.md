# GPU Analysis: NVIDIA GeForce MX550

## Your GPU Specifications

From your `nvidia-smi` output:

- **GPU Model**: NVIDIA GeForce MX550
- **VRAM**: 2 GB (2048 MiB)
- **CUDA Driver Version**: 13.0
- **Current Usage**: 10 MiB / 2048 MiB
- **Temperature**: 51°C
- **Power**: 3W / 17W

## What This Means for Perception Encoder

### ⚠️ **Limited VRAM Warning**

**2 GB VRAM is quite limited** for running large vision models. Here's what you can expect:

### ✅ **What WILL Work:**

1. **Small Models (Inference Only)**
   - `PE-Core-T16-384` (Tiny model)
   - `PE-Core-B16-224` (Base model)
   - Batch size: **1** (single image at a time)
   - Use CPU fallback if GPU runs out of memory

2. **Image Encoding (Single Images)**
   - Encoding one image at a time should work
   - Text encoding will work fine
   - Similarity computation will work

### ❌ **What WON'T Work:**

1. **Large Models**
   - `PE-Core-L14-336` (Large) - **Too big for 2GB**
   - `PE-Core-G14-448` (Giant) - **Definitely too big**
   - `PE-Core-S16-384` (Small) - **Might be too big**

2. **Training**
   - Training requires much more VRAM
   - You'll need at least 8-16GB for training
   - Your 2GB is insufficient

3. **Video Processing**
   - Video models require even more memory
   - Multiple frames need to be processed simultaneously

4. **Batch Processing**
   - Can't process multiple images at once
   - Must process one image at a time

## Recommendations

### Option 1: Use CPU (Slower but Works)

```python
import torch
from core.vision_encoder.pe import CLIP

# Load model on CPU
model = CLIP.from_config("PE-Core-T16-384", pretrained=False)
model = model.cpu()  # Explicitly use CPU
model.eval()

# Process images on CPU (slower but no VRAM limits)
# ... your code here
```

**Pros:**
- No VRAM limitations
- Can use any model size
- More stable

**Cons:**
- Much slower (10-100x slower than GPU)
- Still limited by system RAM

### Option 2: Use Smallest Model on GPU

```python
import torch
from core.vision_encoder.pe import CLIP

# Use the smallest model
model = CLIP.from_config("PE-Core-T16-384", pretrained=False)
model = model.cuda()
model.eval()

# Process ONE image at a time
# Batch size MUST be 1
with torch.no_grad():
    # Single image only!
    image_features = model.encode_image(single_image, normalize=True)
```

**Pros:**
- Faster than CPU
- Uses your GPU

**Cons:**
- Very limited model selection
- Must use batch_size=1
- May still run out of memory

### Option 3: Use Mixed Precision

```python
import torch
from core.vision_encoder.pe import CLIP

model = CLIP.from_config("PE-Core-T16-384", pretrained=False)
model = model.cuda()
model.eval()

# Use half precision to save memory
model = model.half()  # Uses FP16 instead of FP32

# Also use autocast
with torch.no_grad(), torch.autocast("cuda"):
    image_features = model.encode_image(image, normalize=True)
```

**Pros:**
- Uses half the memory
- Still runs on GPU

**Cons:**
- Slight accuracy loss (usually negligible)
- Still limited to small models

### Option 4: Use Gradient Checkpointing (For Training)

If you ever try training (though not recommended with 2GB):

```python
# This saves memory by recomputing activations
# Only useful for training, not inference
```

## Testing Your Setup

### Step 1: Check PyTorch CUDA Support

```powershell
# Activate environment first!
conda activate perception_models
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"

python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

### Step 2: Test Smallest Model

```python
import torch
from core.vision_encoder.pe import CLIP

# Try smallest model
print("Testing PE-Core-T16-384...")
try:
    model = CLIP.from_config("PE-Core-T16-384", pretrained=False)
    model = model.cuda()
    model.eval()
    
    # Test with dummy image
    dummy = torch.randn(1, 3, 384, 384).cuda()
    with torch.no_grad():
        feat = model.encode_image(dummy)
    print(f"✓ Success! Feature shape: {feat.shape}")
except RuntimeError as e:
    if "out of memory" in str(e):
        print("✗ Out of memory! Use CPU instead.")
    else:
        print(f"✗ Error: {e}")
```

### Step 3: Monitor GPU Memory

```python
import torch

# Before operation
print(f"Before: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")

# Your model operation here
# ...

# After operation
print(f"After: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
print(f"Peak: {torch.cuda.max_memory_allocated(0) / 1024**2:.2f} MB")

# Clear cache
torch.cuda.empty_cache()
```

## Memory Estimates

Approximate VRAM usage for different models:

| Model | VRAM (FP32) | VRAM (FP16) | Works on 2GB? |
|-------|-------------|-------------|---------------|
| PE-Core-T16-384 | ~1.5 GB | ~0.75 GB | ✅ Yes (FP16) |
| PE-Core-B16-224 | ~2.5 GB | ~1.25 GB | ⚠️ Maybe (FP16) |
| PE-Core-S16-384 | ~4 GB | ~2 GB | ❌ No |
| PE-Core-L14-336 | ~8 GB | ~4 GB | ❌ No |
| PE-Core-G14-448 | ~16 GB | ~8 GB | ❌ No |

**Note:** These are rough estimates. Actual usage depends on batch size and input size.

## Best Practices for 2GB GPU

1. **Always use batch_size=1**
2. **Use FP16 (half precision)** when possible
3. **Clear cache frequently**: `torch.cuda.empty_cache()`
4. **Process one image at a time**
5. **Use CPU for larger models**
6. **Monitor memory**: Check `nvidia-smi` or `torch.cuda.memory_allocated()`

## Summary

- **Your GPU**: 2GB VRAM (NVIDIA GeForce MX550)
- **Best for**: Small models, single image inference
- **Not suitable for**: Large models, training, batch processing
- **Recommendation**: Start with `PE-Core-T16-384` on GPU with FP16, or use CPU for larger models

Your GPU will work for learning and experimenting with small models, but you'll be limited in what you can run. For serious work, consider using a cloud GPU service (Google Colab, AWS, etc.) or upgrading to a GPU with more VRAM.
