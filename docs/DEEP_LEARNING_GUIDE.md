# Deep Learning Guide: Perception Encoder Codebase Walkthrough

## Table of Contents
1. [Introduction](#introduction)
2. [PyTorch Fundamentals](#pytorch-fundamentals)
3. [Transformer Architecture Deep Dive](#transformer-architecture-deep-dive)
4. [CLIP Architecture Explained](#clip-architecture-explained)
5. [Vision Transformer (ViT) Implementation](#vision-transformer-vit-implementation)
6. [Position Encoding (RoPE)](#position-encoding-rope)
7. [Training Pipeline](#training-pipeline)
8. [Code Improvements & Learning Opportunities](#code-improvements--learning-opportunities)
9. [Experiments to Try](#experiments-to-try)

---

## Introduction

This guide will walk you through the Perception Encoder codebase, explaining every major component with code references. By the end, you'll understand:
- How transformers work at a code level
- How CLIP models are built
- PyTorch best practices
- Deep learning architecture design

**Key Files to Study:**
- `core/vision_encoder/pe.py` - Main CLIP/ViT implementation
- `core/transformer.py` - Transformer blocks for language models
- `core/vision_encoder/rope.py` - 2D Rotary Position Embeddings
- `core/vision_encoder/config.py` - Model configurations

---

## PyTorch Fundamentals

### Understanding Tensors
Tensors are multi-dimensional arrays. In PyTorch:
```python
# Shape notation: (batch, sequence, features)
x = torch.randn(2, 10, 768)  # 2 samples, 10 tokens, 768 features each
```

### Key PyTorch Operations Used

**1. `nn.Module` - Base class for all neural network components**
```python
class MyLayer(nn.Module):
    def __init__(self):
        super().__init__()  # Always call parent init
        self.weight = nn.Parameter(torch.randn(10, 10))
    
    def forward(self, x):
        return x @ self.weight  # Matrix multiplication
```

**2. `nn.Parameter` - Learnable weights**
- Automatically registered for optimization
- Requires gradients by default

**3. `F.linear` - Efficient matrix multiplication**
```python
# Equivalent to: x @ weight.T + bias
output = F.linear(x, weight, bias)
```

**4. `einops.rearrange` - Tensor reshaping made readable**
```python
# Instead of: x.view(b, s, h, d).transpose(1, 2)
x = rearrange(x, "b s (h d) -> b h s d", h=num_heads)
```

---

## Transformer Architecture Deep Dive

### Location: `core/vision_encoder/pe.py` (lines 90-226)

The transformer is built from these components:

#### 1. Self-Attention (`SelfAttention` class, lines 90-151)

**What it does:** Allows each token to "look at" all other tokens and decide which are important.

**Key Concepts:**
- **Query (Q)**: "What am I looking for?"
- **Key (K)**: "What do I represent?"
- **Value (V)**: "What information do I contain?"

**Code Breakdown:**
```python
# Line 111-112: Combined Q, K, V projection (more efficient)
self.in_proj_weight = Parameter(torch.empty(3 * embed_dim, embed_dim))
self.in_proj_bias = Parameter(torch.empty(3 * embed_dim))

# Line 125: Project input to Q, K, V
proj = F.linear(x, self.in_proj_weight, self.in_proj_bias)

# Line 128-135: Split into Q, K, V
# This reshaping is optimized for memory access patterns
proj = proj.unflatten(-1, (3, embed_dim))  # Split into 3 parts
q, k, v = proj[0], proj[1], proj[2]

# Line 138-140: Reshape for multi-head attention
# Split each head's dimension
q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)

# Line 145-147: Scaled dot-product attention
# This is the core attention mechanism
attn = F.scaled_dot_product_attention(
    q, k, v, 
    scale=self.scale,  # 1/sqrt(head_dim) prevents large values
    dropout_p=0.0,
    is_causal=False
)
```

**Why scaled?** Without scaling, dot products can become very large, causing softmax to saturate (all values become 0 or 1).

**Learning Exercise:** Try implementing attention manually:
```python
# Manual attention (for learning)
scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, S, S)
attn_weights = F.softmax(scores, dim=-1)
output = attn_weights @ v  # (B, H, S, D)
```

#### 2. Residual Attention Block (`ResidualAttentionBlock`, lines 153-226)

**Architecture:**
```
Input
  ↓
LayerNorm → Attention → LayerScale → + (residual)
  ↓
LayerNorm → MLP → LayerScale → + (residual)
  ↓
Output
```

**Why residuals?** They allow gradients to flow directly, enabling deeper networks.

**Code Analysis:**
```python
# Line 221-224: Pre-norm architecture (LayerNorm before attention)
x = x + self.drop_path1(
    self.ls_1(self._call_attn(self.ln_1(x), attn_mask=attn_mask))
)
# Line 224: Feed-forward with residual
x = x + self.drop_path2(self.ls_2(self.mlp(self.ln_2(x))))
```

**Key Components:**
- **LayerNorm** (`ln_1`, `ln_2`): Normalizes activations
- **DropPath**: Randomly drops entire paths during training (regularization)
- **LayerScale** (`ls_1`, `ls_2`): Small learnable scaling factor

#### 3. MLP (Multi-Layer Perceptron, lines 189-198)

```python
self.mlp = nn.Sequential(
    OrderedDict([
        ("c_fc", nn.Linear(d_model, mlp_width)),      # Expand
        ("gelu", act_layer()),                         # Non-linearity
        ("c_proj", nn.Linear(mlp_width, d_model)),    # Contract
    ])
)
```

**Why expand then contract?** This creates a bottleneck that forces the model to learn compressed representations.

---

## CLIP Architecture Explained

### Location: `core/vision_encoder/pe.py` (lines 700-761)

CLIP = Contrastive Language-Image Pre-training

**Core Idea:** Train image and text encoders so that matching pairs are close in embedding space.

### Architecture Flow:

```
Image → VisionTransformer → Image Embedding (normalized)
Text  → TextTransformer    → Text Embedding (normalized)
                                    ↓
                          Compute Similarity (cosine)
```

### Key Code Sections:

**1. CLIP Class Definition (line 700-710)**
```python
class CLIP(TextTransformer):
    def __init__(self, vision_cfg, text_cfg, init_logit_scale=np.log(1/0.07)):
        super(CLIP, self).__init__(**asdict(text_cfg))
        self.visual = VisionTransformer(**asdict(vision_cfg))
        self.logit_scale = nn.Parameter(torch.ones([]) * init_logit_scale)
```

**Why logit_scale?** It's a learnable temperature parameter that controls how "sharp" the similarity distribution is.

**2. Encoding Functions (lines 713-727)**
```python
def encode_image(self, image, normalize=False):
    x = self.visual(image)  # Pass through vision transformer
    return F.normalize(x, dim=-1) if normalize else x

def encode_text(self, text, normalize=False):
    x = super().forward(text)  # Pass through text transformer
    return F.normalize(x, dim=-1) if normalize else x
```

**Why normalize?** Cosine similarity = dot product of normalized vectors. This ensures embeddings lie on a unit sphere.

**3. Forward Pass (lines 729-740)**
```python
def forward(self, image=None, text=None):
    image_features = (
        self.encode_image(image, normalize=True) if image is not None else None
    )
    text_features = (
        self.encode_text(text, normalize=True) if text is not None else None
    )
    return image_features, text_features, self.logit_scale.exp()
```

**Training Loss (not in this file, but important):**
```python
# Contrastive loss
logits_per_image = logit_scale * image_features @ text_features.T
logits_per_text = logits_per_image.T

# Labels are diagonal (i-th image matches i-th text)
labels = torch.arange(batch_size)
loss = (F.cross_entropy(logits_per_image, labels) + 
        F.cross_entropy(logits_per_text, labels)) / 2
```

---

## Vision Transformer (ViT) Implementation

### Location: `core/vision_encoder/pe.py` (lines 293-542)

### Step-by-Step Breakdown:

#### 1. Patch Embedding (lines 331-337)
```python
self.conv1 = nn.Conv2d(
    in_channels=3,           # RGB
    out_channels=width,       # Embedding dimension
    kernel_size=patch_size,  # e.g., 14x14
    stride=patch_size,       # Non-overlapping patches
    bias=False,
)
```

**What happens:** Converts image into patches
- Input: `(B, 3, 448, 448)` 
- Output: `(B, width, 32, 32)` → reshape to `(B, 1024, width)`

**Why patches?** Treats image like a sequence of tokens, similar to text.

#### 2. Position Embeddings (lines 392-399)
```python
if self.use_abs_posemb:
    self.posemb_grid_size = self.image_size // self.patch_size
    self.positional_embedding = nn.Parameter(
        init_scale * torch.randn(
            int(self.use_cls_token) + self.posemb_grid_size**2, 
            self.width
        )
    )
```

**Absolute vs Relative:** 
- Absolute: Each position has a fixed embedding
- Relative: Uses RoPE (Rotary Position Embedding) - see next section

#### 3. Forward Pass (lines 499-542)

```python
def forward_features(self, x, norm=False, layer_idx=-1):
    batch, _, h, w = x.shape
    grid_h, grid_w = h // self.patch_size, w // self.patch_size
    
    # 1. Patch embedding
    x = self.conv1(x)  # (B, 3, H, W) -> (B, width, H', W')
    x = x.permute(0, 2, 3, 1).reshape(batch, -1, self.width)
    
    # 2. Add CLS token (optional)
    if self.use_cls_token:
        x = torch.cat([cls_token, x], dim=1)
    
    # 3. Add position embeddings
    if self.use_abs_posemb:
        x = x + self._sample_abs_posemb(grid_h, grid_w)
    
    # 4. Apply RoPE if using (updates based on grid size)
    if self.use_rope2d:
        self.rope.update_grid(x.device, grid_h, grid_w)
    
    # 5. Pre-norm and transformer
    x = self.ln_pre(x)
    x = self.transformer(x, layer_idx=layer_idx)
    
    # 6. Post-norm (optional)
    if norm:
        x = self.ln_post(x)
    
    return x
```

#### 4. Pooling (lines 487-497)

Different ways to aggregate sequence into single vector:

```python
def _pool(self, x):
    if self.pool_type == "tok":      # Use CLS token
        return x[:, 0]
    elif self.pool_type == "avg":    # Average all tokens
        return x.mean(dim=1)
    elif self.pool_type == "attn":   # Attention pooling (learned)
        return self.attn_pool(x).squeeze(1)
```

**Attention Pooling** (lines 44-87): Learns which tokens are most important.

---

## Position Encoding (RoPE)

### Location: `core/vision_encoder/rope.py`

### Why RoPE?

Traditional position embeddings are absolute. RoPE encodes relative positions using rotations, which:
1. Generalizes better to longer sequences
2. Captures relative distances naturally
3. Works well for 2D images

### 2D RoPE Implementation (`Rope2D` class, lines 303-347)

**Key Idea:** Apply separate rotations for X and Y coordinates.

```python
def update_grid(self, device, grid_h, grid_w):
    # Create position indices
    grid_y_range = torch.arange(grid_h, device=device)
    grid_x_range = torch.arange(grid_w, device=device)
    
    # Get frequencies for each axis
    freqs_y = self.rope(grid_y_range)[:, None].expand(grid_h, grid_w, -1)
    freqs_x = self.rope(grid_x_range)[None, :].expand(grid_h, grid_w, -1)
    
    # Concatenate X and Y frequencies
    freq = torch.cat([freqs_x, freqs_y], dim=-1)
```

**How it works:**
1. Each position (i, j) gets rotation frequencies for both X and Y
2. These frequencies are applied to query and key vectors
3. The rotation encodes the position information

**Mathematical Intuition:**
- Instead of adding position embeddings, we rotate the vectors
- Rotation angle depends on position
- Dot products between rotated vectors encode relative positions

---

## Training Pipeline

### Key Concepts:

#### 1. Gradient Checkpointing (line 263-264)
```python
def set_grad_checkpointing(self, enable=True):
    self.grad_checkpointing = enable
```

**What it does:** Trades compute for memory. Recomputes activations during backward pass instead of storing them.

**When to use:** When you run out of GPU memory.

#### 2. Drop Path (Stochastic Depth)
```python
self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
```

**What it does:** Randomly skips entire blocks during training.

**Why:** Regularization technique that forces each block to be useful independently.

#### 3. Layer Scale (lines 30-41)
```python
class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        self.gamma = nn.Parameter(init_values * torch.ones(dim))
    
    def forward(self, x):
        return x * self.gamma
```

**What it does:** Small learnable scaling factor for each feature dimension.

**Why:** Helps with training stability, especially in deeper networks.

---

## Code Improvements & Learning Opportunities

### 1. **Type Hints Could Be More Specific**

**Current (line 123):**
```python
def forward(self, x, attn_mask=None):
```

**Better:**
```python
def forward(
    self, 
    x: torch.Tensor, 
    attn_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
```

**Why:** Better IDE support, catches errors early, self-documenting.

### 2. **Magic Numbers Should Be Constants**

**Current (line 116):**
```python
self.scale = self.head_dim ** (-0.5)
```

**Better:**
```python
ATTENTION_SCALE_FACTOR = -0.5
self.scale = self.head_dim ** ATTENTION_SCALE_FACTOR
```

**Why:** Makes the code more maintainable and testable.

### 3. **Error Messages Could Be More Helpful**

**Current (line 59-61):**
```python
assert (
    self.embed_dim % num_heads == 0
), "embed_dim must be divisible by num_heads"
```

**Better:**
```python
assert (
    self.embed_dim % num_heads == 0
), f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({num_heads})"
```

### 4. **Add Docstrings with Examples**

**Current:**
```python
class SelfAttention(nn.Module):
    r"""
    Implements sequence packed attention and RoPe
    """
```

**Better:**
```python
class SelfAttention(nn.Module):
    r"""
    Implements self-attention with optional RoPE (Rotary Position Embedding).
    
    Args:
        embed_dim: Total embedding dimension
        num_heads: Number of attention heads
        rope: Optional RoPE module for position encoding
    
    Example:
        >>> attn = SelfAttention(embed_dim=768, num_heads=12)
        >>> x = torch.randn(2, 10, 768)  # (batch, seq, dim)
        >>> out = attn(x)  # (batch, seq, dim)
    """
```

### 5. **Consider Using `torch.compile` for Performance**

**Opportunity:** PyTorch 2.0+ `torch.compile` can speed up models significantly.

```python
# In training script
model = torch.compile(model, mode="reduce-overhead")
```

### 6. **Memory-Efficient Attention**

**Current (line 145):**
```python
attn = F.scaled_dot_product_attention(q, k, v, ...)
```

**Already good!** But could add flash attention for even better memory efficiency:
```python
# Use xformers for memory-efficient attention
from xformers.ops import memory_efficient_attention
attn = memory_efficient_attention(q, k, v)
```

### 7. **Better Initialization Strategy**

**Current (line 119-121):**
```python
xavier_uniform_(self.in_proj_weight)
constant_(self.in_proj_bias, 0.0)
```

**Consider:** Different initialization for different components:
```python
# He initialization for ReLU/GELU activations
nn.init.kaiming_normal_(self.in_proj_weight, mode='fan_in', nonlinearity='gelu')
```

---

## Experiments to Try

### 1. **Modify Attention Mechanism**

**Experiment:** Try different attention patterns
```python
# Add local attention window
def forward(self, x, window_size=7):
    # Only attend to nearby tokens
    # Implement sliding window attention
    pass
```

### 2. **Experiment with Different Pooling**

**Current:** Uses attention pooling
**Try:**
- Max pooling
- Learnable weighted average
- Multiple pooling strategies combined

### 3. **Visualize Attention Maps**

```python
# Modify SelfAttention to return attention weights
def forward(self, x, return_attn=False):
    # ... existing code ...
    if return_attn:
        return output, attn_weights
    return output
```

### 4. **Progressive Training**

**Experiment:** Start with smaller images, gradually increase:
```python
# Curriculum learning
for epoch in range(num_epochs):
    image_size = 224 + (epoch // 10) * 32  # Gradually increase
    # Resize images to image_size
```

### 5. **Ablation Studies**

Test the importance of each component:
- Remove LayerScale → How does it affect training?
- Remove DropPath → Does it overfit?
- Change RoPE to absolute pos emb → Does accuracy drop?

### 6. **Implement Your Own Variant**

**Challenge:** Create "Perception Encoder Lite"
- Reduce model size by 50%
- Maintain >90% of original accuracy
- Document your design choices

---

## Key PyTorch Patterns to Learn

### 1. **Module Registration**
```python
# Parameters are automatically registered
self.weight = nn.Parameter(...)  # Will be optimized

# Buffers are not optimized (like running stats)
self.register_buffer('running_mean', torch.zeros(...))
```

### 2. **Gradient Checkpointing**
```python
from torch.utils.checkpoint import checkpoint

# Saves memory, costs compute
x = checkpoint(layer, x)
```

### 3. **Mixed Precision Training**
```python
with torch.autocast(device_type='cuda', dtype=torch.float16):
    output = model(input)
```

### 4. **Efficient Reshaping**
```python
# Good: Uses view when possible (no copy)
x = x.view(batch, -1, dim)

# Better: Use einops for clarity
x = rearrange(x, "b c h w -> b (h w) c")
```

---

## Next Steps

1. **Read the code** with this guide open
2. **Add print statements** to see tensor shapes at each step
3. **Modify small parts** and see what breaks
4. **Implement from scratch** a simplified version
5. **Read the papers** referenced in the README
6. **Experiment** with the suggestions above

---

## Resources

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original transformer paper
- [CLIP Paper](https://arxiv.org/abs/2103.00020) - CLIP architecture
- [Vision Transformer](https://arxiv.org/abs/2010.11929) - ViT paper
- [RoPE Paper](https://arxiv.org/abs/2104.09864) - Rotary embeddings

---

## Questions to Test Understanding

1. Why do we normalize embeddings in CLIP?
2. What's the difference between absolute and relative position embeddings?
3. Why use LayerScale instead of just residual connections?
4. How does gradient checkpointing save memory?
5. What happens if you remove the scaling factor in attention?

Try to answer these, then check your understanding by reading the code!
