"""
HEAVILY ANNOTATED VERSION OF: core/utils.py
===========================================

PURPOSE:
--------
Utility functions for model initialization. Provides different weight
initialization strategies for neural network layers.

WHY INITIALIZATION MATTERS:
--------------------------
Proper weight initialization is crucial for:
- Training stability (prevents vanishing/exploding gradients)
- Convergence speed (good init = faster training)
- Final performance (bad init can limit model capacity)

This module provides initialization functions that are commonly used
in transformer architectures.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

import torch


# ============================================================================
# INITIALIZATION CONFIGURATION
# ============================================================================

@dataclass
class InitArgs:
    """
    INITIALIZATION ARGUMENTS
    ========================
    
    Configuration for weight initialization.
    """
    
    use_gaussian: bool = True
    """
    Whether to use Gaussian (normal) or uniform distribution.
    
    - True: Gaussian/Normal distribution (most common)
    - False: Uniform distribution
    
    Gaussian is typically preferred for transformers.
    """
    
    coeff_std: Optional[float] = None
    """
    Multiplier for standard deviation.
    
    If None: Uses default std = 1/sqrt(input_dim)
    If set: Uses std = coeff_std * 1/sqrt(input_dim)
    
    Example:
    - coeff_std=0.5: Smaller weights (more conservative)
    - coeff_std=2.0: Larger weights (more aggressive)
    """
    
    no_init: bool = False
    """
    Skip initialization (use PyTorch default).
    
    If True: Returns identity function (does nothing)
    Useful for debugging or when you want default init
    """


# ============================================================================
# INITIALIZATION FUNCTION
# ============================================================================

def get_init_fn(
    args: InitArgs, input_dim: int, init_depth: Optional[int]
) -> Callable[[torch.Tensor], None]:
    """
    GET INITIALIZATION FUNCTION
    ============================
    
    Returns a function that initializes a tensor's weights.
    
    Args:
    -----
    args: InitArgs configuration
    input_dim: Input dimension of the layer (for scaling)
    init_depth: Optional depth scaling factor
    
    Returns:
    --------
    A function that takes a tensor and initializes it in-place
    
    How it works:
    ------------
    1. Calculates standard deviation based on input dimension
    2. Optionally scales by depth (for deep networks)
    3. Chooses Gaussian or Uniform distribution
    4. Returns initialization function
    
    Mathematical basis:
    -------------------
    Standard deviation = 1 / sqrt(input_dim)
    
    This is based on Xavier/Glorot initialization principle:
    - Weights should scale with 1/sqrt(fan_in)
    - Prevents activations from growing/shrinking too much
    
    Depth scaling:
    --------------
    For very deep networks, we scale by 1/sqrt(2*depth)
    This prevents activations from vanishing/exploding through layers.
    
    Example:
    --------
    init_fn = get_init_fn(InitArgs(), input_dim=768, init_depth=24)
    
    # Use it to initialize a layer
    layer = nn.Linear(768, 1024)
    init_fn(layer.weight)
    init_fn(layer.bias)
    """
    
    # ========================================================================
    # SKIP INITIALIZATION
    # ========================================================================
    if args.no_init:
        # Return identity function (does nothing)
        # PyTorch will use its default initialization
        return lambda x: x
    
    # ========================================================================
    # CALCULATE STANDARD DEVIATION
    # ========================================================================
    
    # Base standard deviation: 1 / sqrt(input_dim)
    # This is the Xavier/Glorot initialization
    # Rationale: Variance should scale with 1/fan_in
    std = 1 / math.sqrt(input_dim)
    
    # Apply coefficient if specified
    # This allows fine-tuning the initialization scale
    if args.coeff_std is not None:
        std = args.coeff_std * std
    
    # ========================================================================
    # DEPTH SCALING (FOR DEEP NETWORKS)
    # ========================================================================
    
    # Scale by depth to prevent activation explosion/vanishing
    # Formula: std / sqrt(2 * depth)
    # This is based on residual connection theory
    if init_depth is not None:
        std = std / math.sqrt(2 * init_depth)
        # Example: depth=24, so std is divided by sqrt(48) ≈ 6.93
        # This makes weights smaller in deeper networks
    
    # ========================================================================
    # CHOOSE DISTRIBUTION
    # ========================================================================
    
    if args.use_gaussian:
        # ====================================================================
        # TRUNCATED NORMAL (GAUSSIAN) DISTRIBUTION
        # ====================================================================
        # Samples from normal distribution, but truncated to [-3*std, 3*std]
        # This prevents extreme values that could cause instability
        
        return partial(
            torch.nn.init.trunc_normal_,
            mean=0.0,        # Centered at zero
            std=std,         # Standard deviation
            a=-3 * std,     # Lower bound (3 standard deviations)
            b=3 * std,       # Upper bound (3 standard deviations)
        )
        # Why truncate?
        # - Prevents extreme outliers
        # - More stable training
        # - Still maintains good variance
    
    else:
        # ====================================================================
        # UNIFORM DISTRIBUTION
        # ====================================================================
        # Samples uniformly from [-bound, bound]
        # Bound is chosen so variance = std^2
        
        # For uniform distribution: variance = (bound^2) / 3
        # We want variance = std^2
        # So: (bound^2) / 3 = std^2
        # Therefore: bound = sqrt(3) * std
        bound = math.sqrt(3) * std
        
        return partial(
            torch.nn.init.uniform_,
            a=-bound,  # Lower bound
            b=bound,   # Upper bound
        )


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

def example_basic_init():
    """
    BASIC INITIALIZATION EXAMPLE
    ============================
    """
    from core.utils import get_init_fn, InitArgs
    
    # Create initialization function
    init_fn = get_init_fn(
        InitArgs(use_gaussian=True, coeff_std=None),
        input_dim=768,
        init_depth=None
    )
    
    # Initialize a linear layer
    layer = nn.Linear(768, 1024)
    init_fn(layer.weight)
    init_fn(layer.bias)
    
    # Check statistics
    print(f"Weight mean: {layer.weight.mean():.6f}")  # Should be ~0
    print(f"Weight std: {layer.weight.std():.6f}")     # Should be ~1/sqrt(768)


def example_depth_scaled_init():
    """
    DEPTH-SCALED INITIALIZATION EXAMPLE
    ===================================
    """
    from core.utils import get_init_fn, InitArgs
    
    # For a 24-layer transformer
    init_fn = get_init_fn(
        InitArgs(use_gaussian=True),
        input_dim=768,
        init_depth=24  # Scale by depth
    )
    
    layer = nn.Linear(768, 1024)
    init_fn(layer.weight)
    
    # Weights will be smaller due to depth scaling
    print(f"Weight std: {layer.weight.std():.6f}")


def example_custom_std():
    """
    CUSTOM STANDARD DEVIATION EXAMPLE
    ==================================
    """
    from core.utils import get_init_fn, InitArgs
    
    # Use smaller weights (more conservative)
    init_fn = get_init_fn(
        InitArgs(use_gaussian=True, coeff_std=0.5),
        input_dim=768,
        init_depth=None
    )
    
    layer = nn.Linear(768, 1024)
    init_fn(layer.weight)
    
    # Weights will be half the normal size
    print(f"Weight std: {layer.weight.std():.6f}")


# ============================================================================
# COMPARISON OF INITIALIZATION METHODS
# ============================================================================

"""
GAUSSIAN vs UNIFORM:
-------------------
Gaussian (Normal):
  - More common in practice
  - Better for most cases
  - Truncated to prevent outliers
  
Uniform:
  - Simpler distribution
  - Sometimes used for embeddings
  - Less common in transformers

WHEN TO USE DEPTH SCALING:
-------------------------
- Use when: Network has many layers (10+)
- Don't use when: Shallow network (< 5 layers)
- Formula: std / sqrt(2 * depth)

WHEN TO USE CUSTOM COEFF:
------------------------
- coeff_std < 1.0: More conservative (smaller weights)
  - Use when: Training is unstable
  - Use when: Model is very deep
  
- coeff_std > 1.0: More aggressive (larger weights)
  - Use when: Model is shallow
  - Use when: Need faster convergence (risky!)

TYPICAL VALUES:
--------------
- Default: coeff_std=None, use_gaussian=True
- Conservative: coeff_std=0.5
- Aggressive: coeff_std=2.0 (rarely used)
"""


# ============================================================================
# SUMMARY
# ============================================================================
"""
KEY FUNCTIONS:
-------------
1. get_init_fn(): Returns initialization function
2. InitArgs: Configuration dataclass

KEY CONCEPTS:
------------
- Standard deviation = 1/sqrt(input_dim)
- Depth scaling: std / sqrt(2*depth)
- Truncated normal: Prevents extreme values
- Uniform: Alternative distribution

WHY IT MATTERS:
--------------
- Bad initialization → Training fails or is slow
- Good initialization → Fast, stable training
- Proper scaling → Prevents gradient issues

COMMON PATTERNS:
---------------
- Transformers: Gaussian, depth-scaled
- Embeddings: Sometimes uniform
- Final layers: Sometimes different init
"""
