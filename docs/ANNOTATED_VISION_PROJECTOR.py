"""
HEAVILY ANNOTATED VERSION OF: core/vision_projector/
===================================================

PURPOSE:
--------
The vision projector is a component that projects vision encoder outputs
to match the dimension expected by language models. It's used in
multimodal models where vision and language need to be in the same space.

ARCHITECTURE:
-------------
Vision Encoder → Vision Projector → Language Model
     (768)           (1024)            (1024)

The projector:
1. Takes vision features (from PE encoder)
2. Projects them to language model dimension
3. Optionally pools/reduces sequence length
4. Outputs features compatible with language model

FILES:
------
- base.py: Abstract base class
- mlp.py: MLP-based projector implementation
"""

# ============================================================================
# BASE PROJECTOR (Abstract Interface)
# ============================================================================
# File: core/vision_projector/base.py

from abc import ABC, abstractmethod
from torch import nn


class BaseProjector(nn.Module, ABC):
    """
    ABSTRACT BASE CLASS FOR VISION PROJECTORS
    =========================================
    
    This defines the interface that all vision projectors must implement.
    It's an abstract class, meaning you can't instantiate it directly.
    You must create a subclass (like MLPProjector) that implements
    the abstract methods.
    
    Why abstract?
    - Ensures all projectors have the same interface
    - Makes it easy to swap different projector types
    - Documents what methods are required
    
    Architecture:
    -------------
    Input: Vision features from encoder
           Shape: (batch, num_tokens, vision_dim)
           Example: (2, 1024, 768) = 2 images, 1024 patches, 768 features
    
    Output: Projected features for language model
            Shape: (batch, num_tokens, lm_dim)
            Example: (2, 1024, 1024) = same tokens, different dimension
    """
    
    def __init__(self):
        super().__init__()
        # Optional adaptive average pooling
        # Used to reduce sequence length if needed
        self.adaptive_avg_pool = None
    
    @abstractmethod
    def setup_projector(self):
        """
        ABSTRACT METHOD: SETUP PROJECTOR
        ================================
        
        This method must be implemented by subclasses.
        It should create the actual projection layers.
        
        Why abstract?
        - Different projectors have different architectures
        - Forces subclasses to define their structure
        - Makes the interface clear
        """
        pass
    
    def forward(self, x):
        """
        FORWARD PASS
        ============
        
        Standard forward pass for all projectors:
        1. Permute dimensions (NLD -> LND)
        2. Apply projection
        3. Permute back (LND -> NLD)
        4. Optionally pool to reduce sequence length
        
        Dimension notation:
        - N = batch size
        - L = sequence length (number of tokens)
        - D = feature dimension
        
        Why permute?
        - Some operations expect (L, N, D) format
        - Language models often use this format
        - Makes it compatible with transformer inputs
        """
        # Permute: (N, L, D) -> (L, N, D)
        # Example: (2, 1024, 768) -> (1024, 2, 768)
        x = x.permute(1, 0, 2)  # NLD -> LND
        
        # Apply projection (implemented by subclass)
        # This is where the actual transformation happens
        x = self.projector(x)
        
        # Permute back: (L, N, D) -> (N, L, D)
        # Example: (1024, 2, 1024) -> (2, 1024, 1024)
        x = x.permute(1, 0, 2)  # LND -> NLD
        
        # Optional pooling to reduce sequence length
        # Example: (2, 1024, 1024) -> (2, 512, 1024)
        if self.adaptive_avg_pool is not None:
            x = self.adaptive_avg_pool(x)
        
        return x


# ============================================================================
# ADAPTIVE AVERAGE POOLING
# ============================================================================
# File: core/vision_projector/mlp.py (lines 12-27)

import math
import torch
import torch.nn.functional as F
from torch import nn


class AdaptiveAvgPooling(nn.Module):
    """
    ADAPTIVE AVERAGE POOLING FOR VISION TOKENS
    ==========================================
    
    Reduces the number of vision tokens by pooling.
    Useful when you have too many tokens for the language model.
    
    How it works:
    -------------
    1. Assumes tokens are arranged in a square grid (h x h)
    2. Reshapes to 2D spatial format
    3. Applies 2D average pooling
    4. Flattens back to sequence
    
    Example:
    --------
    Input:  (2, 1024, 768)  # 1024 tokens = 32x32 grid
    Reshape: (2, 768, 32, 32)  # Spatial format
    Pool:    (2, 768, 16, 16)  # pooling_ratio=2, so 32->16
    Output:  (2, 256, 768)     # 256 tokens = 16x16 grid
    
    Why reduce tokens?
    - Language models have limited context length
    - Fewer tokens = faster processing
    - Often doesn't hurt performance much
    """
    
    def __init__(self, pooling_ratio=2):
        """
        Initialize pooling.
        
        Args:
        -----
        pooling_ratio: How much to reduce each dimension
                      pooling_ratio=2 means 32x32 -> 16x16
                      pooling_ratio=4 means 32x32 -> 8x8
        """
        super().__init__()
        self.pooling_ratio = pooling_ratio
    
    def forward(self, x):
        """
        Apply adaptive average pooling.
        
        Args:
        -----
        x: Input tensor of shape (batch, num_tokens, channels)
        
        Returns:
        --------
        Pooled tensor of shape (batch, num_tokens // pooling_ratio^2, channels)
        """
        batch, num_tokens, channels = x.shape
        
        # Assume tokens form a square grid
        # num_tokens = h * h, so h = sqrt(num_tokens)
        h = int(math.sqrt(num_tokens))
        assert h * h == num_tokens, \
            f"num_tokens ({num_tokens}) must be a perfect square"
        
        # Calculate output size after pooling
        # Example: h=32, pooling_ratio=2 -> output_h=16
        shape = (h // self.pooling_ratio, h // self.pooling_ratio)
        
        # Reshape to spatial format: (B, C, H, W)
        # Permute: (B, L, C) -> (B, C, L)
        # Reshape: (B, C, L) -> (B, C, H, H)
        x = x.permute(0, 2, 1).reshape(batch, -1, h, h)
        
        # Apply 2D adaptive average pooling
        # This averages over spatial regions
        x = F.adaptive_avg_pool2d(x, shape)
        # Output: (B, C, H', W') where H'=W'=h//pooling_ratio
        
        # Flatten back to sequence format
        # Flatten spatial dimensions: (B, C, H', W') -> (B, C, H'*W')
        # Transpose: (B, C, L') -> (B, L', C)
        x = x.flatten(2).transpose(1, 2)
        # Output: (B, L', C) where L' = (h//pooling_ratio)^2
        
        return x


# ============================================================================
# MLP PROJECTOR
# ============================================================================
# File: core/vision_projector/mlp.py (lines 30-63)

from core.utils import get_init_fn
from core.vision_projector.base import BaseProjector


class MLPProjector(BaseProjector):
    """
    MLP-BASED VISION PROJECTOR
    ==========================
    
    Projects vision features using a simple 2-layer MLP:
    
    Architecture:
    -------------
    Input (vision_dim) 
      ↓
    Linear(vision_dim -> lm_dim)  # Expand/contract to target dimension
      ↓
    GELU activation
      ↓
    Linear(lm_dim -> lm_dim)      # Final projection
      ↓
    Optional: AdaptiveAvgPooling  # Reduce sequence length
      ↓
    Output (lm_dim)
    
    Why MLP?
    - Simple and effective
    - Fast to compute
    - Easy to train
    - Works well in practice
    
    Example dimensions:
    -------------------
    vision_dim = 768  (from PE encoder)
    lm_dim = 1024    (language model dimension)
    
    Input:  (2, 1024, 768)   # 2 images, 1024 patches, 768 features
    After Linear1: (2, 1024, 1024)  # Projected to LM dimension
    After Linear2: (2, 1024, 1024)  # Final projection
    After Pooling: (2, 256, 1024)    # Reduced tokens (if pooling_ratio=2)
    """
    
    def __init__(self, args):
        """
        Initialize MLP projector.
        
        Args:
        -----
        args: Configuration object containing:
              - vision_model.width: Input dimension (from vision encoder)
              - dim: Output dimension (language model dimension)
              - pooling_ratio: How much to reduce sequence length
              - mlp_init: Initialization method
              - remove_vision_class_token: Whether to remove CLS token
        """
        super().__init__()
        
        # Setup the actual projection layers
        self.setup_projector(args)
        
        # Configure pooling
        self.pooling_ratio = args.pooling_ratio
        if args.pooling_ratio > 1:
            # Only create pooling if ratio > 1
            self.adaptive_avg_pool = AdaptiveAvgPooling(
                pooling_ratio=args.pooling_ratio
            )
        else:
            self.adaptive_avg_pool = None
        
        # Whether to remove CLS token (if vision encoder uses one)
        self.remove_vision_class_token = args.remove_vision_class_token
    
    def init_tensors(self):
        """
        INITIALIZE WEIGHTS
        ==================
        
        Applies custom initialization to projection layers.
        This is called after model creation, before training.
        
        Why custom init?
        - Proper initialization is crucial for training
        - Vision and language features are in different spaces
        - Need careful initialization to bridge the gap
        """
        # Initialize first linear layer
        self.init_method(self.projector[0].weight)
        self.init_method(self.projector[0].bias)
        
        # Initialize second linear layer
        self.init_method(self.projector[2].weight)
        self.init_method(self.projector[2].bias)
    
    def setup_projector(self, args):
        """
        CREATE THE MLP PROJECTION LAYERS
        ================================
        
        This implements the abstract method from BaseProjector.
        It creates the actual neural network layers.
        """
        # Get initialization function
        # This determines how weights are initialized
        self.init_method = get_init_fn(args.mlp_init, args.dim, init_depth=None)
        
        # Get dimensions
        input_size = args.vision_model["width"]  # Vision encoder output dim
        output_size = args.dim                    # Language model input dim
        
        # Create 2-layer MLP
        self.projector = nn.Sequential(
            # Layer 1: Project from vision to language dimension
            nn.Linear(
                in_features=input_size,   # e.g., 768
                out_features=output_size,  # e.g., 1024
                bias=True,                 # Include bias terms
                dtype=torch.get_default_dtype(),  # Use default dtype (float32/float16)
            ),
            
            # Activation: GELU (Gaussian Error Linear Unit)
            # Similar to ReLU but smoother
            nn.GELU(),
            
            # Layer 2: Final projection (same dimension)
            # This allows the model to refine the projection
            nn.Linear(
                in_features=output_size,  # e.g., 1024
                out_features=output_size,  # e.g., 1024
                bias=True,
                dtype=torch.get_default_dtype(),
            ),
        )
        
        # Note: No activation after second layer
        # This is common - let the language model handle activations


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def example_usage():
    """
    EXAMPLE: HOW TO USE VISION PROJECTOR
    ====================================
    """
    import torch
    from dataclasses import dataclass
    
    # Create dummy config
    @dataclass
    class Args:
        vision_model = {"width": 768}  # PE encoder output
        dim = 1024                      # Language model dimension
        pooling_ratio = 2               # Reduce tokens by 4x (2^2)
        mlp_init = "default"
        remove_vision_class_token = False
    
    args = Args()
    
    # Create projector
    projector = MLPProjector(args)
    projector.init_tensors()  # Initialize weights
    
    # Create dummy vision features
    # Shape: (batch=2, num_tokens=1024, vision_dim=768)
    vision_features = torch.randn(2, 1024, 768)
    
    # Project to language model dimension
    with torch.no_grad():
        projected = projector(vision_features)
    
    # Output shape: (2, 256, 1024)
    # - Batch: 2 (unchanged)
    # - Tokens: 256 (1024 / 4, because pooling_ratio=2)
    # - Dimension: 1024 (language model dimension)
    print(f"Input shape: {vision_features.shape}")
    print(f"Output shape: {projected.shape}")


# ============================================================================
# SUMMARY
# ============================================================================
"""
KEY CONCEPTS:
------------
1. BaseProjector: Abstract interface for all projectors
2. MLPProjector: Simple 2-layer MLP implementation
3. AdaptiveAvgPooling: Reduces sequence length by pooling
4. Dimension transformation: vision_dim -> lm_dim

WHY IT EXISTS:
-------------
- Vision encoders and language models have different dimensions
- Need to bridge the gap between vision and language spaces
- Allows combining vision and language in multimodal models

TYPICAL FLOW:
------------
Vision Encoder (PE) → Vision Projector → Language Model
    (768 dim)            (768→1024)        (1024 dim)

EXPERIMENTS TO TRY:
------------------
1. Change pooling_ratio: See how it affects performance
2. Try different activation functions
3. Add more layers to the MLP
4. Try different initialization methods
5. Remove pooling entirely (set pooling_ratio=1)
"""
