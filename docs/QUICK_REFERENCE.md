# Quick Reference: Perception Encoder Codebase

A cheat sheet for quickly finding and understanding key code sections.

## File Locations

### Core Architecture
- **Vision Transformer**: `core/vision_encoder/pe.py` lines 293-542
- **Text Transformer**: `core/vision_encoder/pe.py` lines 552-695
- **CLIP Model**: `core/vision_encoder/pe.py` lines 700-761
- **Self-Attention**: `core/vision_encoder/pe.py` lines 90-151
- **Transformer Block**: `core/vision_encoder/pe.py` lines 153-226
- **2D RoPE**: `core/vision_encoder/rope.py` lines 303-347

### Training & Infrastructure
- **SLURM Job Submission**: `core/stool.py` (see `ANNOTATED_STOOL.py` for detailed explanation)
- **Training Scripts**: `apps/plm/train.py`, `apps/pe/` (various training scripts)

### Language Model Components
- **Base Transformer**: `core/transformer.py` lines 597-646
- **Attention (LLM)**: `core/transformer.py` lines 350-452
- **Feed-Forward**: `core/transformer.py` lines 475-537

### Configuration
- **Model Configs**: `core/vision_encoder/config.py`
- **All PE Configs**: Lines 72-261

## Key Classes & Functions

### Vision Encoder
```python
# Load a model
from core.vision_encoder.pe import CLIP
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)

# Encode image
image_features = model.encode_image(image, normalize=True)

# Encode text
text_features = model.encode_text(text, normalize=True)
```

### Self-Attention
```python
# Location: core/vision_encoder/pe.py:90
class SelfAttention(nn.Module):
    # Key method: forward() - lines 123-150
    # Computes: Attention(Q, K, V) = softmax(QK^T / sqrt(d)) @ V
```

### Transformer Block
```python
# Location: core/vision_encoder/pe.py:153
class ResidualAttentionBlock(nn.Module):
    # Architecture: Pre-norm with residual connections
    # Components: Attention + MLP + LayerNorm + LayerScale
```

## Tensor Shape Reference

### Vision Transformer Flow
```
Input Image:     (B, 3, H, W)
    ↓ conv1 (patch embedding)
Patches:          (B, num_patches, embed_dim)
    ↓ + position embedding
With Position:    (B, num_patches, embed_dim)
    ↓ transformer blocks
After Transformer: (B, num_patches, embed_dim)
    ↓ pooling
Final Embedding:  (B, embed_dim)
```

### Attention Shapes
```
Input:           (B, S, E)
    ↓ QKV projection
Q, K, V:         (B, S, E) each
    ↓ reshape for multi-head
Q, K, V:         (B, H, S, D) where D = E // H
    ↓ attention
Output:          (B, H, S, D)
    ↓ combine heads
Output:          (B, S, E)
```

## Key Concepts

### 1. Attention Scaling
```python
scale = 1 / sqrt(head_dim)  # Prevents softmax saturation
scores = (Q @ K.T) * scale
```

### 2. Residual Connections
```python
x = x + f(x)  # Allows gradient flow
```

### 3. Pre-Norm Architecture
```python
x = x + attention(layer_norm(x))  # Normalize before transformation
```

### 4. Layer Scale
```python
x = x + gamma * f(x)  # Small learnable scaling factor
```

### 5. Drop Path
```python
# Randomly set output to zero during training
output = drop_path(transformation(x)) if training else transformation(x)
```

## Common Operations

### Reshaping with einops
```python
from einops import rearrange

# Split embedding dimension across heads
x = rearrange(x, "b s (h d) -> b h s d", h=num_heads)

# Combine heads back
x = rearrange(x, "b h s d -> b s (h d)")
```

### Normalization
```python
# L2 normalization (for CLIP embeddings)
x = F.normalize(x, dim=-1, p=2)

# Layer normalization
x = F.layer_norm(x, normalized_shape=(embed_dim,))
```

### Matrix Operations
```python
# Efficient linear layer
output = F.linear(x, weight, bias)  # Equivalent to x @ weight.T + bias

# Scaled dot-product attention
attn = F.scaled_dot_product_attention(q, k, v, scale=scale)
```

## Configuration Reference

### PE-Core Models
- `PE-Core-G14-448`: Giant model, 448px images, 14x14 patches
- `PE-Core-L14-336`: Large model, 336px images
- `PE-Core-B16-224`: Base model, 224px images, 16x16 patches
- `PE-Core-S16-384`: Small model
- `PE-Core-T16-384`: Tiny model

### PE-Lang Models
- `PE-Lang-G14-448`: For language model alignment
- `PE-Lang-L14-448`: Smaller lang variant

### PE-Spatial Models
- `PE-Spatial-G14-448`: For dense prediction tasks
- `PE-Spatial-L14-448`: Smaller spatial variant

## Training Tips

### Gradient Checkpointing
```python
model.set_grad_checkpointing(True)  # Saves memory, costs compute
```

### Mixed Precision
```python
with torch.autocast(device_type='cuda', dtype=torch.float16):
    output = model(input)
```

### Position Embedding Interpolation
```python
# Automatically handles different image sizes
# See: core/vision_encoder/pe.py:463-485
```

## Debugging Checklist

1. **Check tensor shapes** at each step
2. **Verify dimensions** match expected values
3. **Print intermediate values** to understand flow
4. **Use assert statements** to catch errors early
5. **Visualize attention weights** to understand model behavior

## Common Issues & Solutions

### Issue: Dimension mismatch
```python
# Check: embed_dim must be divisible by num_heads
assert embed_dim % num_heads == 0
```

### Issue: Position embedding size
```python
# Position embedding grid size = image_size // patch_size
grid_size = image_size // patch_size
```

### Issue: Sequence length mismatch
```python
# Ensure sequence length matches position embedding
assert seq_len <= max_position_embeddings
```

## Performance Tips

1. **Use torch.compile()** for PyTorch 2.0+
2. **Enable gradient checkpointing** when memory constrained
3. **Use mixed precision** for faster training
4. **Batch operations** efficiently
5. **Pre-allocate tensors** when possible

## Key Papers

- **Transformer**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- **ViT**: [Vision Transformer](https://arxiv.org/abs/2010.11929)
- **CLIP**: [Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020)
- **RoPE**: [RoFormer](https://arxiv.org/abs/2104.09864)

## Learning Resources

- **Deep Guide**: `DEEP_LEARNING_GUIDE.md`
- **Annotated Code**: `ANNOTATED_CODE_EXAMPLES.py`
- **Learning Path**: `LEARNING_PATH.md`
- **Code Improvements**: `CODE_IMPROVEMENTS.md`

## Quick Commands

```bash
# Load and test a model
python -c "
from core.vision_encoder.pe import CLIP
import torch
model = CLIP.from_config('PE-Core-L14-336', pretrained=True)
img = torch.randn(1, 3, 336, 336)
feat = model.encode_image(img)
print(f'Embedding shape: {feat.shape}')
"
```

## Shape Debugging Template

```python
def debug_shapes(func):
    """Decorator to print tensor shapes"""
    def wrapper(*args, **kwargs):
        print(f"\n=== {func.__name__} ===")
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                print(f"  arg[{i}]: {arg.shape}")
        result = func(*args, **kwargs)
        if isinstance(result, torch.Tensor):
            print(f"  output: {result.shape}")
        return result
    return wrapper

# Usage:
@debug_shapes
def my_function(x):
    return x @ weight
```

---

**Last Updated**: Based on codebase as of creation date
**For detailed explanations**, see `DEEP_LEARNING_GUIDE.md`
