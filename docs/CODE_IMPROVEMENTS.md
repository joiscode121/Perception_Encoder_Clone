# Code Improvements & Refactoring Opportunities

This document identifies areas where the codebase could be improved for better maintainability, readability, and learning value.

## 1. Type Hints & Documentation

### Current State
Many functions lack comprehensive type hints and docstrings.

### Improvements Needed

#### Example 1: SelfAttention.forward()
**Current:**
```python
def forward(self, x, attn_mask=None):
```

**Improved:**
```python
def forward(
    self, 
    x: torch.Tensor, 
    attn_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Apply self-attention to input sequence.
    
    Args:
        x: Input tensor of shape (batch, sequence_length, embed_dim)
        attn_mask: Optional attention mask of shape (sequence_length, sequence_length)
                  or (batch, sequence_length, sequence_length). 
                  True/1.0 means attend, False/0.0 means mask out.
    
    Returns:
        Output tensor of shape (batch, sequence_length, embed_dim)
    
    Example:
        >>> attn = SelfAttention(embed_dim=768, num_heads=12)
        >>> x = torch.randn(2, 100, 768)
        >>> out = attn(x)  # Shape: (2, 100, 768)
    """
```

#### Example 2: Add shape annotations
**Current:**
```python
def forward(self, x: torch.Tensor):
    batch, seq, embed_dim = x.shape
```

**Improved:**
```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: Shape (B, S, E) where:
           B = batch size
           S = sequence length  
           E = embedding dimension
    Returns:
        Shape (B, S, E)
    """
    assert x.ndim == 3, f"Expected 3D tensor, got {x.ndim}D"
    batch, seq, embed_dim = x.shape
    assert embed_dim == self.embed_dim, \
        f"Expected embed_dim={self.embed_dim}, got {embed_dim}"
```

## 2. Magic Numbers & Constants

### Current Issues
Magic numbers scattered throughout code make it harder to understand and modify.

### Improvements

#### Extract Constants
**File: `core/vision_encoder/pe.py`**

**Current:**
```python
self.scale = self.head_dim ** (-0.5)  # Line 116
```

**Improved:**
```python
# At top of file or in config
ATTENTION_SCALE_EXPONENT = -0.5  # Standard scaling factor for attention

# In class
self.scale = self.head_dim ** ATTENTION_SCALE_EXPONENT
```

**Current:**
```python
init_logit_scale: float = np.log(1 / 0.07)  # Line 705
```

**Improved:**
```python
# Standard CLIP logit scale initialization
DEFAULT_CLIP_LOGIT_SCALE = np.log(1 / 0.07)

init_logit_scale: float = DEFAULT_CLIP_LOGIT_SCALE
```

## 3. Error Messages

### Current State
Error messages are often generic and don't provide enough context.

### Improvements

#### Better Assertions
**Current:**
```python
assert (
    self.embed_dim % num_heads == 0
), "embed_dim must be divisible by num_heads"
```

**Improved:**
```python
assert (
    self.embed_dim % num_heads == 0
), (
    f"embed_dim ({self.embed_dim}) must be divisible by "
    f"num_heads ({num_heads}). Consider using embed_dim={self.embed_dim} "
    f"or num_heads={self.embed_dim // num_heads}"
)
```

#### Shape Validation
**Current:**
```python
def forward(self, x: torch.Tensor):
    batch, seq, embed_dim = x.shape
```

**Improved:**
```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(
            f"Expected 3D tensor (batch, seq, embed_dim), "
            f"got {x.ndim}D tensor with shape {x.shape}"
        )
    batch, seq, embed_dim = x.shape
    if embed_dim != self.embed_dim:
        raise ValueError(
            f"Expected embed_dim={self.embed_dim}, "
            f"got {embed_dim} in input tensor"
        )
```

## 4. Code Organization

### Current Issues
Some classes are very long and could be split into smaller, focused modules.

### Suggested Refactoring

#### Split VisionTransformer
**Current:** `VisionTransformer` class is ~250 lines

**Improved Structure:**
```python
# core/vision_encoder/patch_embedding.py
class PatchEmbedding(nn.Module):
    """Handles image to patch conversion"""
    pass

# core/vision_encoder/position_encoding.py  
class PositionEncoding(nn.Module):
    """Handles absolute and relative position encodings"""
    pass

# core/vision_encoder/pooling.py
class AttentionPooling(nn.Module):
    """Attention-based pooling"""
    pass

# core/vision_encoder/vision_transformer.py
class VisionTransformer(nn.Module):
    """Composes patch embedding, transformer, and pooling"""
    def __init__(self, ...):
        self.patch_embed = PatchEmbedding(...)
        self.pos_encoding = PositionEncoding(...)
        self.transformer = Transformer(...)
        self.pooling = AttentionPooling(...)
```

## 5. Performance Optimizations

### Opportunities

#### 1. Use torch.compile() (PyTorch 2.0+)
**Location:** Training scripts

**Current:**
```python
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
```

**Improved:**
```python
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
if torch.__version__ >= "2.0.0":
    model = torch.compile(model, mode="reduce-overhead")
```

#### 2. Memory-Efficient Attention
**Current:**
```python
attn = F.scaled_dot_product_attention(q, k, v, ...)
```

**Improved:**
```python
try:
    from xformers.ops import memory_efficient_attention
    # More memory efficient, especially for long sequences
    attn = memory_efficient_attention(q, k, v)
except ImportError:
    # Fallback to PyTorch implementation
    attn = F.scaled_dot_product_attention(q, k, v, ...)
```

#### 3. Optimize Reshaping Operations
**Current (line 128-134):**
```python
proj = (
    proj.unflatten(-1, (3, embed_dim))
    .unsqueeze(0)
    .transpose(0, -2)
    .squeeze(-2)
    .contiguous()
)
```

**Improved:**
```python
# More direct reshaping
proj = proj.view(batch, seq, 3, embed_dim)
proj = proj.permute(2, 0, 1, 3).contiguous()  # (3, B, S, E)
q, k, v = proj[0], proj[1], proj[2]
```

## 6. Testing & Validation

### Missing Tests
The codebase lacks comprehensive unit tests.

### Suggested Test Structure

```python
# tests/test_attention.py
class TestSelfAttention:
    def test_attention_shapes(self):
        """Test that attention preserves input shape"""
        attn = SelfAttention(embed_dim=768, num_heads=12)
        x = torch.randn(2, 100, 768)
        out = attn(x)
        assert out.shape == x.shape
    
    def test_attention_scaling(self):
        """Test that scaling factor is correct"""
        attn = SelfAttention(embed_dim=768, num_heads=12)
        expected_scale = (768 // 12) ** (-0.5)
        assert abs(attn.scale - expected_scale) < 1e-6
    
    def test_rope_integration(self):
        """Test that RoPE is applied correctly"""
        rope = Rope2D(dim=64)
        attn = SelfAttention(embed_dim=768, num_heads=12, rope=rope)
        # Test forward pass with RoPE
        pass

# tests/test_vision_transformer.py
class TestVisionTransformer:
    def test_patch_embedding(self):
        """Test patch embedding dimensions"""
        pass
    
    def test_position_embedding_interpolation(self):
        """Test position embedding for different image sizes"""
        pass

# tests/test_clip.py
class TestCLIP:
    def test_image_text_alignment(self):
        """Test that matching pairs have high similarity"""
        pass
```

## 7. Configuration Management

### Current State
Configurations are in a single file with dataclasses.

### Improvements

#### Add Validation
**Current:**
```python
@dataclass
class PEConfig:
    patch_size: int
    width: int
    # ...
```

**Improved:**
```python
@dataclass
class PEConfig:
    patch_size: int
    width: int
    # ...
    
    def __post_init__(self):
        """Validate configuration"""
        assert self.patch_size > 0, "patch_size must be positive"
        assert self.width > 0, "width must be positive"
        assert self.width % self.heads == 0, \
            f"width ({self.width}) must be divisible by heads ({self.heads})"
```

#### Add Configuration Documentation
```python
@dataclass
class PEConfig:
    """
    Vision Transformer Configuration.
    
    Attributes:
        patch_size: Size of each image patch (e.g., 14 for 14x14 patches)
        width: Embedding dimension (e.g., 768, 1024, 1536)
        layers: Number of transformer layers
        heads: Number of attention heads (must divide width evenly)
        mlp_ratio: Ratio of MLP hidden dimension to width (typically 4.0)
        image_size: Training image size (affects position embedding grid)
    
    Example:
        >>> config = PEConfig(
        ...     patch_size=14,
        ...     width=768,
        ...     layers=12,
        ...     heads=12,
        ...     mlp_ratio=4.0,
        ...     image_size=224
        ... )
    """
    patch_size: int
    width: int
    # ...
```

## 8. Logging & Debugging

### Current State
Limited logging makes debugging difficult.

### Improvements

#### Add Debug Mode
```python
class VisionTransformer(nn.Module):
    def __init__(self, ..., debug: bool = False):
        self.debug = debug
        # ...
    
    def forward(self, x: torch.Tensor, **kwargs):
        if self.debug:
            logger.debug(f"Input shape: {x.shape}")
        
        x = self.conv1(x)
        if self.debug:
            logger.debug(f"After patch embedding: {x.shape}")
        
        # ... rest of forward pass
```

#### Add Shape Checking Mode
```python
class SelfAttention(nn.Module):
    def __init__(self, ..., validate_shapes: bool = False):
        self.validate_shapes = validate_shapes
        # ...
    
    def forward(self, x: torch.Tensor):
        if self.validate_shapes:
            self._validate_input_shape(x)
        # ...
    
    def _validate_input_shape(self, x: torch.Tensor):
        """Validate input tensor shape and provide helpful errors"""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor, got {x.ndim}D")
        # ... more validation
```

## 9. Code Clarity

### Improvements

#### Extract Complex Operations
**Current (line 128-134):**
```python
proj = (
    proj.unflatten(-1, (3, embed_dim))
    .unsqueeze(0)
    .transpose(0, -2)
    .squeeze(-2)
    .contiguous()
)
q, k, v = proj[0], proj[1], proj[2]
```

**Improved:**
```python
def _split_qkv(self, proj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split combined QKV projection into separate Q, K, V tensors.
    
    Args:
        proj: Combined projection of shape (B, S, 3*E)
    
    Returns:
        Tuple of (Q, K, V) each of shape (B, S, E)
    """
    batch, seq, _ = proj.shape
    # Reshape to separate Q, K, V
    proj = proj.view(batch, seq, 3, self.embed_dim)
    proj = proj.permute(2, 0, 1, 3).contiguous()  # (3, B, S, E)
    return proj[0], proj[1], proj[2]

# In forward():
q, k, v = self._split_qkv(proj)
```

#### Add Intermediate Variable Names
**Current:**
```python
x = x + self.drop_path1(self.ls_1(self._call_attn(self.ln_1(x), attn_mask=attn_mask)))
```

**Improved:**
```python
# Attention sub-block
normalized_x = self.ln_1(x)
attn_output = self._call_attn(normalized_x, attn_mask=attn_mask)
scaled_attn = self.ls_1(attn_output)
dropped_attn = self.drop_path1(scaled_attn)
x = x + dropped_attn  # Residual connection
```

## 10. Learning-Friendly Additions

### Add Visualization Utilities
```python
# core/utils/visualization.py
def visualize_attention_weights(
    attention_weights: torch.Tensor,
    tokens: List[str],
    save_path: Optional[str] = None
):
    """
    Visualize attention weights as a heatmap.
    
    Args:
        attention_weights: Shape (num_heads, seq_len, seq_len)
        tokens: List of token strings for labeling
        save_path: Optional path to save visualization
    """
    # Implementation for visualizing attention
    pass

def plot_tensor_shapes(module: nn.Module, input_shape: Tuple[int, ...]):
    """
    Plot the shape transformations through a module.
    Useful for understanding data flow.
    """
    # Implementation
    pass
```

### Add Educational Comments
Add comments explaining "why" not just "what":
```python
# Why we use 1/sqrt(head_dim) scaling:
# Without scaling, dot products can become very large (especially for
# large head_dim), causing softmax to saturate (all values become 0 or 1).
# This makes gradients vanish. Scaling by 1/sqrt(head_dim) keeps values
# in a reasonable range, typically [-1, 1] for normalized inputs.
self.scale = self.head_dim ** (-0.5)
```

## Implementation Priority

1. **High Priority:**
   - Add type hints to all public methods
   - Improve error messages
   - Extract magic numbers to constants
   - Add basic unit tests

2. **Medium Priority:**
   - Split large classes into smaller modules
   - Add comprehensive docstrings
   - Add shape validation
   - Improve code organization

3. **Low Priority:**
   - Performance optimizations (torch.compile, etc.)
   - Advanced visualization utilities
   - Configuration validation

## How to Contribute

1. Pick an improvement from this list
2. Create a branch: `git checkout -b improve/type-hints`
3. Make your changes
4. Add tests if applicable
5. Update documentation
6. Submit a pull request

## Questions to Consider

When making improvements, ask:
- Does this make the code easier to understand?
- Does this help someone learning the codebase?
- Does this improve maintainability?
- Does this break existing functionality?
- Is the performance impact acceptable?
