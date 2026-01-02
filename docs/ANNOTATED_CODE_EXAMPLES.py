"""
ANNOTATED CODE EXAMPLES FROM PERCEPTION ENCODER
===============================================

This file contains heavily annotated versions of key code sections
from the Perception Encoder codebase. Use this to understand how
each component works at a deep level.

Each section corresponds to a class/function in the actual codebase.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from einops import rearrange


# ============================================================================
# SECTION 1: SELF-ATTENTION MECHANISM
# ============================================================================
# Location: core/vision_encoder/pe.py, lines 90-151
# This is the CORE of transformer architecture - understand this deeply!

class SelfAttentionAnnotated(nn.Module):
    """
    SELF-ATTENTION EXPLAINED:
    -------------------------
    Attention allows each token to "look at" all other tokens and decide
    which ones are important. Think of it like reading a sentence - you
    pay more attention to some words than others.
    
    The formula: Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
    
    Where:
    - Q (Query): "What am I looking for?"
    - K (Key): "What do I represent?"
    - V (Value): "What information do I contain?"
    """
    
    def __init__(self, embed_dim: int, num_heads: int, rope: Optional[nn.Module] = None):
        super().__init__()
        
        # ====================================================================
        # UNDERSTANDING DIMENSIONS:
        # ====================================================================
        # embed_dim: Total embedding dimension (e.g., 768)
        # num_heads: Number of parallel attention heads (e.g., 12)
        # head_dim: Dimension per head = embed_dim // num_heads (e.g., 64)
        #
        # Why multiple heads? Each head can learn to attend to different
        # types of relationships (syntax, semantics, etc.)
        # ====================================================================
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Safety check: ensure dimensions divide evenly
        assert self.head_dim * num_heads == embed_dim, \
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        
        # ====================================================================
        # COMBINED Q, K, V PROJECTION (EFFICIENCY TRICK):
        # ====================================================================
        # Instead of 3 separate linear layers, we use ONE that outputs
        # 3x the size, then split it. This is more efficient because:
        # 1. Single matrix multiplication instead of 3
        # 2. Better memory access patterns
        # 3. Can be fused by compilers
        #
        # Shape: (3 * embed_dim, embed_dim) = (2304, 768) for embed_dim=768
        # ====================================================================
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        
        # Output projection: combines all heads back together
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        
        # RoPE: Rotary Position Embedding (optional, for position encoding)
        self.rope = rope
        
        # ====================================================================
        # SCALING FACTOR (CRITICAL!):
        # ====================================================================
        # We divide by sqrt(head_dim) to prevent dot products from becoming
        # too large. Without this, softmax would saturate (all values become
        # 0 or 1), making gradients vanish.
        #
        # Example: If head_dim=64, scale = 1/sqrt(64) = 1/8 = 0.125
        # ====================================================================
        self.scale = self.head_dim ** (-0.5)  # Same as 1/sqrt(head_dim)
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        """
        FORWARD PASS STEP-BY-STEP:
        --------------------------
        Input shape: (batch, sequence_length, embed_dim)
        Example: (2, 100, 768) = 2 samples, 100 tokens, 768 features each
        
        Output shape: (batch, sequence_length, embed_dim)
        """
        batch, seq, embed_dim = x.shape
        
        # ====================================================================
        # STEP 1: PROJECT TO Q, K, V
        # ====================================================================
        # Input: (B, S, E) where E = embed_dim
        # Output: (B, S, 3*E) - contains Q, K, V concatenated
        #
        # F.linear is equivalent to: x @ weight.T + bias
        # But it's optimized for efficiency
        # ====================================================================
        proj = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        # Shape: (batch, seq, 3 * embed_dim)
        
        # ====================================================================
        # STEP 2: SPLIT INTO Q, K, V
        # ====================================================================
        # This reshaping is optimized for memory access patterns.
        # The comment says "deliberate for better memory coalescing"
        # which means it's arranged so GPU can read memory efficiently.
        #
        # unflatten(-1, (3, embed_dim)): Split last dim into (3, embed_dim)
        # Example: (2, 100, 2304) -> (2, 100, 3, 768)
        # ====================================================================
        proj = (
            proj.unflatten(-1, (3, embed_dim))  # (B, S, 3, E)
            .unsqueeze(0)                       # (1, B, S, 3, E)
            .transpose(0, -2)                   # (3, B, S, 1, E)
            .squeeze(-2)                        # (3, B, S, E)
            .contiguous()                        # Ensure memory is contiguous
        )
        
        # Now split into Q, K, V
        q, k, v = proj[0], proj[1], proj[2]
        # Each shape: (batch, seq, embed_dim)
        
        # ====================================================================
        # STEP 3: RESHAPE FOR MULTI-HEAD ATTENTION
        # ====================================================================
        # We need to split the embedding dimension across heads.
        # 
        # Before: (B, S, E) where E = embed_dim
        # After:  (B, H, S, D) where H = num_heads, D = head_dim
        #
        # einops makes this readable:
        # "b s (h d)" means: batch, sequence, (heads * head_dim)
        # "b h s d" means: batch, heads, sequence, head_dim
        # ====================================================================
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)
        # Shape: (batch, num_heads, seq, head_dim)
        
        # ====================================================================
        # STEP 4: APPLY ROTARY POSITION EMBEDDING (if using RoPE)
        # ====================================================================
        # RoPE encodes position information by rotating Q and K vectors.
        # This is better than adding position embeddings because it preserves
        # relative position information in a rotation-invariant way.
        # ====================================================================
        if self.rope:
            q, k = self.rope(q, k)  # Rotates Q and K based on position
        
        # ====================================================================
        # STEP 5: SCALED DOT-PRODUCT ATTENTION
        # ====================================================================
        # This is the HEART of attention mechanism!
        #
        # What happens inside (simplified):
        # 1. scores = (q @ k.transpose(-2, -1)) * scale
        #    Shape: (B, H, S, S) - attention scores for each pair of tokens
        # 2. attn_weights = softmax(scores, dim=-1)
        #    Normalize so each row sums to 1 (probability distribution)
        # 3. output = attn_weights @ v
        #    Weighted sum of values based on attention weights
        #
        # PyTorch's implementation is highly optimized (uses Flash Attention
        # under the hood if available).
        # ====================================================================
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,           # Can mask out certain positions
            dropout_p=0.0,            # Dropout for regularization (0 = disabled)
            is_causal=False,         # Causal = can't see future tokens
            scale=self.scale         # Scaling factor (1/sqrt(head_dim))
        )
        # Shape: (batch, num_heads, seq, head_dim)
        
        # ====================================================================
        # STEP 6: COMBINE HEADS BACK TOGETHER
        # ====================================================================
        # We need to merge all heads back into single embedding dimension
        # (B, H, S, D) -> (B, S, H*D) = (B, S, E)
        # ====================================================================
        attn = rearrange(attn, "b h s d -> b s (h d)")
        # Shape: (batch, seq, embed_dim)
        
        # ====================================================================
        # STEP 7: OUTPUT PROJECTION
        # ====================================================================
        # Final linear layer to transform the output. This allows the model
        # to learn how to combine information from all heads.
        # ====================================================================
        return F.linear(attn, self.out_proj.weight, self.out_proj.bias)


# ============================================================================
# SECTION 2: RESIDUAL ATTENTION BLOCK
# ============================================================================
# Location: core/vision_encoder/pe.py, lines 153-226
# This combines attention with feed-forward network and residual connections

class ResidualAttentionBlockAnnotated(nn.Module):
    """
    RESIDUAL BLOCK ARCHITECTURE:
    ----------------------------
    This is a complete transformer block with:
    1. Self-attention
    2. Feed-forward network (MLP)
    3. Residual connections (skip connections)
    4. Layer normalization
    5. Layer scaling (optional)
    6. Drop path (stochastic depth, optional)
    
    Architecture:
    Input
      ↓
    LayerNorm → Attention → LayerScale → + (residual connection)
      ↓
    LayerNorm → MLP → LayerScale → + (residual connection)
      ↓
    Output
    """
    
    def __init__(
        self,
        d_model: int,              # Embedding dimension
        n_head: int,               # Number of attention heads
        mlp_ratio: float = 4.0,    # MLP hidden size = d_model * mlp_ratio
        ls_init_value: float = None,  # Layer scale initial value
        drop_path: float = 0.0,    # Drop path probability
        rope: Optional[nn.Module] = None,
    ):
        super().__init__()
        
        # ====================================================================
        # ATTENTION LAYER
        # ====================================================================
        # Use custom SelfAttention if RoPE is provided, otherwise use
        # PyTorch's built-in MultiheadAttention
        # ====================================================================
        if rope:
            self.attn = SelfAttentionAnnotated(d_model, n_head, rope=rope)
        else:
            self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        
        # ====================================================================
        # LAYER SCALE (OPTIONAL)
        # ====================================================================
        # Small learnable scaling factor. Helps with training stability.
        # If ls_init_value is None, use Identity (no scaling).
        #
        # Why use it? In very deep networks, activations can become very
        # small or very large. Layer scale helps keep them in a good range.
        # ====================================================================
        self.ls_1 = (
            LayerScale(d_model, ls_init_value)
            if ls_init_value is not None
            else nn.Identity()  # Do nothing if not using layer scale
        )
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value else nn.Identity()
        
        # ====================================================================
        # LAYER NORMALIZATION
        # ====================================================================
        # Normalizes activations across the feature dimension.
        # Formula: (x - mean) / sqrt(var + eps) * gamma + beta
        #
        # Why normalize? Helps with training stability and convergence.
        # ====================================================================
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)
        
        # ====================================================================
        # DROP PATH (STOCHASTIC DEPTH)
        # ====================================================================
        # Randomly drops entire blocks during training.
        # This is a regularization technique that forces each block to
        # be useful independently.
        #
        # Example: If drop_path=0.1, 10% of the time this block's output
        # is set to zero during training.
        # ====================================================================
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        # ====================================================================
        # FEED-FORWARD NETWORK (MLP)
        # ====================================================================
        # Two-layer MLP with expansion:
        # 1. Expand: d_model -> d_model * mlp_ratio (usually 4x)
        # 2. Activate: GELU (Gaussian Error Linear Unit)
        # 3. Contract: d_model * mlp_ratio -> d_model
        #
        # Why expand then contract? Creates a bottleneck that forces the
        # model to learn compressed, useful representations.
        # ====================================================================
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_width),    # Expand
            nn.GELU(),                         # Non-linearity
            nn.Linear(mlp_width, d_model),     # Contract
        )
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        """
        FORWARD PASS WITH RESIDUAL CONNECTIONS:
        ---------------------------------------
        The key insight: x = x + f(x)
        This allows gradients to flow directly through the residual,
        enabling training of very deep networks.
        """
        # ====================================================================
        # ATTENTION SUB-BLOCK
        # ====================================================================
        # Pre-norm architecture: normalize BEFORE attention
        # This is different from post-norm (normalize after).
        # Pre-norm is generally more stable for deep networks.
        # ====================================================================
        x = x + self.drop_path1(
            self.ls_1(
                self.attn(self.ln_1(x), attn_mask=attn_mask)
            )
        )
        # Breaking it down:
        # 1. self.ln_1(x) - normalize input
        # 2. self.attn(...) - apply attention
        # 3. self.ls_1(...) - scale (if enabled)
        # 4. self.drop_path1(...) - randomly drop (during training)
        # 5. x + ... - residual connection
        
        # ====================================================================
        # FEED-FORWARD SUB-BLOCK
        # ====================================================================
        # Same pattern: normalize, transform, scale, drop, residual
        # ====================================================================
        x = x + self.drop_path2(
            self.ls_2(
                self.mlp(self.ln_2(x))
            )
        )
        
        return x


# ============================================================================
# SECTION 3: LAYER SCALE (HELPER CLASS)
# ============================================================================
# Location: core/vision_encoder/pe.py, lines 30-41

class LayerScale(nn.Module):
    """
    LAYER SCALE EXPLAINED:
    ------------------------
    A simple but effective technique for training very deep networks.
    
    Instead of: output = input + transformation(input)
    We do:      output = input + gamma * transformation(input)
    
    Where gamma is a small learnable parameter (initialized to ~1e-5).
    
    Why it works:
    - At initialization, gamma is tiny, so the transformation contributes
      almost nothing. This prevents early training instability.
    - As training progresses, gamma can grow, allowing the transformation
      to contribute more.
    - Acts as a form of adaptive learning rate per layer.
    """
    
    def __init__(self, dim: int, init_values: float = 1e-5, inplace: bool = False):
        super().__init__()
        self.dim = dim
        self.init_values = init_values
        self.inplace = inplace
        
        # Initialize gamma as a learnable parameter
        # Shape: (dim,) - one scale factor per feature dimension
        self.gamma = nn.Parameter(init_values * torch.ones(dim))
    
    def forward(self, x: torch.Tensor):
        """
        Apply scaling: x * gamma
        
        If inplace=True, modifies x in-place (saves memory).
        Otherwise, creates new tensor.
        """
        if self.inplace:
            return x.mul_(self.gamma)  # In-place multiplication
        else:
            return x * self.gamma      # Creates new tensor


# ============================================================================
# SECTION 4: VISION TRANSFORMER PATCH EMBEDDING
# ============================================================================
# Location: core/vision_encoder/pe.py, lines 331-337, 509-510

def patch_embedding_explained():
    """
    HOW IMAGES BECOME TOKENS:
    -------------------------
    Vision Transformers treat images like sequences of tokens, similar to
    how language models treat text.
    
    Process:
    1. Split image into patches (e.g., 14x14 pixel patches)
    2. Flatten each patch into a vector
    3. Project to embedding dimension
    4. Now you have a sequence of tokens!
    
    Example:
    Input image: (1, 3, 448, 448)  # 1 batch, 3 channels, 448x448 pixels
    Patch size: 14x14
    Number of patches: (448/14) * (448/14) = 32 * 32 = 1024 patches
    
    After conv1:
    Output: (1, 768, 32, 32)  # 768 = embedding dimension
    Reshape: (1, 1024, 768)  # 1024 patches, each with 768 features
    
    Now it's a sequence just like text tokens!
    """
    
    # This is how it's implemented:
    conv1 = nn.Conv2d(
        in_channels=3,        # RGB channels
        out_channels=768,     # Embedding dimension
        kernel_size=14,       # Patch size
        stride=14,            # Non-overlapping patches
        bias=False,           # No bias (common in modern architectures)
    )
    
    # Example forward pass:
    image = torch.randn(1, 3, 448, 448)  # Example image
    patches = conv1(image)                # (1, 768, 32, 32)
    
    # Reshape to sequence format
    batch, channels, height, width = patches.shape
    patches = patches.permute(0, 2, 3, 1)  # (1, 32, 32, 768)
    patches = patches.reshape(batch, height * width, channels)  # (1, 1024, 768)
    
    # Now patches is a sequence of 1024 tokens, each with 768 features!
    return patches


# ============================================================================
# SECTION 5: CLIP FORWARD PASS
# ============================================================================
# Location: core/vision_encoder/pe.py, lines 729-740

def clip_forward_explained():
    """
    CLIP CONTRASTIVE LEARNING:
    --------------------------
    CLIP learns to align images and text in a shared embedding space.
    
    The key idea: matching image-text pairs should be close together,
    non-matching pairs should be far apart.
    
    Training process:
    1. Encode batch of images: (B, D)
    2. Encode batch of texts: (B, D)
    3. Compute similarity matrix: (B, B)
    4. Loss: diagonal should be high, off-diagonal should be low
    
    Example with batch_size=4:
    Similarity matrix:
        img0  img1  img2  img3
    txt0 [0.9   0.1   0.1   0.1]  ← txt0 matches img0
    txt1 [0.1   0.9   0.1   0.1]  ← txt1 matches img1
    txt2 [0.1   0.1   0.9   0.1]  ← txt2 matches img2
    txt3 [0.1   0.1   0.1   0.9]  ← txt3 matches img3
    
    The diagonal should be high (matching pairs).
    """
    
    class CLIPExample(nn.Module):
        def __init__(self):
            super().__init__()
            # In real code, these would be VisionTransformer and TextTransformer
            self.visual = nn.Linear(768, 512)  # Simplified
            self.text = nn.Linear(768, 512)     # Simplified
            self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)  # log(1/0.07)
        
        def encode_image(self, image, normalize=True):
            """Encode image to embedding"""
            x = self.visual(image)
            if normalize:
                # L2 normalize: divide by magnitude
                # This projects embeddings onto unit sphere
                x = F.normalize(x, dim=-1, p=2)
            return x
        
        def encode_text(self, text, normalize=True):
            """Encode text to embedding"""
            x = self.text(text)
            if normalize:
                x = F.normalize(x, dim=-1, p=2)
            return x
        
        def forward(self, image=None, text=None):
            """
            CLIP forward pass
            
            Returns:
            - image_features: (B, D) normalized embeddings
            - text_features: (B, D) normalized embeddings
            - logit_scale: temperature parameter
            """
            image_features = None
            text_features = None
            
            if image is not None:
                image_features = self.encode_image(image, normalize=True)
            
            if text is not None:
                text_features = self.encode_text(text, normalize=True)
            
            # logit_scale.exp() is the temperature
            # Higher temperature = softer distribution
            # Lower temperature = sharper distribution
            return image_features, text_features, self.logit_scale.exp()
    
    # Example usage:
    model = CLIPExample()
    
    # Simulate batch of 4 image-text pairs
    images = torch.randn(4, 768)  # 4 images, 768 features each
    texts = torch.randn(4, 768)   # 4 texts, 768 features each
    
    img_feat, txt_feat, scale = model(images, texts)
    
    # Compute similarity matrix
    # Shape: (4, 4) - similarity between each image and each text
    similarity = scale * (img_feat @ txt_feat.T)
    
    # For training, you'd compute cross-entropy loss
    # where the labels are the diagonal (i-th image matches i-th text)
    labels = torch.arange(4)  # [0, 1, 2, 3]
    loss = F.cross_entropy(similarity, labels)
    
    return model, similarity, loss


# ============================================================================
# SECTION 6: UNDERSTANDING TENSOR SHAPES
# ============================================================================

def tensor_shape_guide():
    """
    COMMON TENSOR SHAPES IN THIS CODEBASE:
    --------------------------------------
    
    Vision Transformer:
    - Input image: (B, 3, H, W)
      Example: (2, 3, 448, 448) = 2 images, RGB, 448x448 pixels
    
    - After patch embedding: (B, num_patches, embed_dim)
      Example: (2, 1024, 768) = 2 images, 1024 patches, 768 features
    
    - After transformer: (B, num_patches, embed_dim)
      Example: (2, 1024, 768) = same shape (transformer preserves shape)
    
    - After pooling: (B, embed_dim)
      Example: (2, 768) = 2 image embeddings
    
    Attention:
    - Q, K, V before reshape: (B, S, E)
      Example: (2, 100, 768)
    
    - Q, K, V after reshape: (B, H, S, D)
      Example: (2, 12, 100, 64) = 2 batches, 12 heads, 100 tokens, 64 dims/head
    
    - Attention scores: (B, H, S, S)
      Example: (2, 12, 100, 100) = attention from each token to each token
    
    Text Transformer:
    - Input tokens: (B, seq_len)
      Example: (2, 72) = 2 texts, 72 tokens each
    
    - After embedding: (B, seq_len, embed_dim)
      Example: (2, 72, 512)
    
    - After transformer: (B, seq_len, embed_dim)
      Example: (2, 72, 512)
    
    - After pooling: (B, embed_dim)
      Example: (2, 512) = 2 text embeddings
    """
    pass


# ============================================================================
# SECTION 7: KEY PYTORCH CONCEPTS
# ============================================================================

def pytorch_concepts():
    """
    ESSENTIAL PYTORCH CONCEPTS USED IN THIS CODEBASE:
    -------------------------------------------------
    
    1. nn.Parameter vs nn.Module.register_buffer()
       - Parameter: Learnable weight (requires_grad=True by default)
       - Buffer: Non-learnable (like running statistics in BatchNorm)
    
    2. F.linear() vs @ operator
       - F.linear(x, weight, bias) is optimized
       - x @ weight.T + bias is equivalent but slower
    
    3. contiguous() vs non-contiguous
       - Some operations create non-contiguous tensors
       - contiguous() ensures memory is laid out sequentially
       - Needed before some operations (like view())
    
    4. einops.rearrange()
       - Makes tensor reshaping readable
       - "b s (h d) -> b h s d" means:
         batch, sequence, (heads * dim) -> batch, heads, sequence, dim
    
    5. torch.autocast()
       - Automatic mixed precision training
       - Uses float16 for speed, float32 for precision
       - Wraps forward pass: with autocast(): output = model(input)
    
    6. Gradient checkpointing
       - Trades compute for memory
       - Recomputes activations during backward pass
       - Use when running out of GPU memory
    """
    pass


if __name__ == "__main__":
    print("This file contains annotated code examples.")
    print("Read through each section to understand the implementation details.")
    print("\nKey sections:")
    print("1. SelfAttention - Core attention mechanism")
    print("2. ResidualAttentionBlock - Complete transformer block")
    print("3. LayerScale - Training stability technique")
    print("4. Patch Embedding - How images become tokens")
    print("5. CLIP Forward - Contrastive learning")
    print("6. Tensor Shapes - Common dimensions")
    print("7. PyTorch Concepts - Essential knowledge")
