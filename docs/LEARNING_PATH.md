# Learning Path: Mastering Perception Encoder Codebase

This document provides a structured path to deeply understand the codebase, from basics to advanced concepts.

## Prerequisites Checklist

Before starting, make sure you understand:
- [ ] Basic Python (classes, functions, decorators)
- [ ] NumPy basics (arrays, operations)
- [ ] Basic linear algebra (matrix multiplication, dot product)
- [ ] Basic neural networks (what is a layer, activation function)

## Week 1: PyTorch Fundamentals

### Day 1-2: Tensors and Basic Operations
**Goal:** Understand how PyTorch represents data

**Tasks:**
1. Read: [PyTorch Tensors Tutorial](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
2. Practice: Create tensors, perform operations
   ```python
   # Try these exercises:
   x = torch.randn(2, 3, 4)  # What does this shape mean?
   y = x.permute(0, 2, 1)    # What shape is y?
   z = x @ y                 # Will this work? Why/why not?
   ```

**Code to Study:**
- `core/vision_encoder/pe.py` - Look at tensor shapes in comments
- Try printing shapes at each step in `SelfAttention.forward()`

### Day 3-4: Neural Network Basics
**Goal:** Understand `nn.Module` and basic layers

**Tasks:**
1. Read: [PyTorch Neural Networks Tutorial](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
2. Implement a simple MLP from scratch
3. Compare with `ResidualAttentionBlock.mlp` in the codebase

**Code to Study:**
- `core/vision_encoder/pe.py` lines 189-198 (MLP implementation)
- Understand: `nn.Linear`, `nn.Sequential`, `nn.Parameter`

### Day 5-7: Understanding Matrix Operations
**Goal:** Deeply understand how neural networks compute

**Tasks:**
1. Implement matrix multiplication manually
2. Understand: `F.linear()` vs `@` operator
3. Study: `einops.rearrange()` - read the [einops docs](https://einops.rocks/)

**Code to Study:**
- `core/vision_encoder/pe.py` lines 125-140
- Trace through the tensor reshaping operations
- Draw diagrams of tensor shapes at each step

**Exercise:**
```python
# Given: x shape (2, 100, 768), num_heads=12
# Trace through this:
q = rearrange(x, "b s (h d) -> b h s d", h=12)
# What is the shape of q? Draw it!
```

## Week 2: Attention Mechanism

### Day 1-3: Understanding Attention
**Goal:** Master the attention mechanism

**Reading:**
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Sections 3.1-3.2
- [Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)

**Code to Study:**
- `ANNOTATED_CODE_EXAMPLES.py` - Section 1 (SelfAttention)
- `core/vision_encoder/pe.py` lines 90-151

**Exercises:**
1. Implement attention manually (without using `F.scaled_dot_product_attention`)
2. Visualize attention weights for a simple example
3. Understand why we scale by `1/sqrt(head_dim)`

**Key Questions to Answer:**
- What happens if you remove the scaling factor?
- Why do we use multiple heads?
- What's the difference between self-attention and cross-attention?

### Day 4-5: Multi-Head Attention
**Goal:** Understand how multiple attention heads work

**Code to Study:**
- `core/vision_encoder/pe.py` lines 138-140 (reshaping for multi-head)
- Understand how heads are split and combined

**Exercise:**
```python
# Implement multi-head attention step by step:
# 1. Split embedding dimension across heads
# 2. Compute attention for each head independently
# 3. Concatenate heads back together
```

### Day 6-7: Position Embeddings
**Goal:** Understand how position information is encoded

**Reading:**
- [RoPE Paper](https://arxiv.org/abs/2104.09864) - Focus on Section 3

**Code to Study:**
- `core/vision_encoder/rope.py` - Entire file
- `core/vision_encoder/pe.py` lines 142-143 (RoPE application)

**Exercise:**
1. Compare absolute vs relative position embeddings
2. Implement a simple version of RoPE
3. Visualize how RoPE rotates vectors

## Week 3: Transformer Architecture

### Day 1-2: Residual Connections
**Goal:** Understand why residuals are crucial

**Reading:**
- [ResNet Paper](https://arxiv.org/abs/1512.03385) - Section 3.2
- Understand gradient flow through residuals

**Code to Study:**
- `core/vision_encoder/pe.py` lines 216-225
- `ANNOTATED_CODE_EXAMPLES.py` - Section 2

**Exercise:**
1. Implement a residual block
2. Compare training with/without residuals
3. Understand why pre-norm vs post-norm matters

### Day 3-4: Layer Normalization
**Goal:** Understand normalization techniques

**Reading:**
- [Layer Normalization Paper](https://arxiv.org/abs/1607.06450)

**Code to Study:**
- `core/vision_encoder/pe.py` lines 183-184, 221-224
- Understand when normalization is applied (pre-norm architecture)

**Exercise:**
1. Implement LayerNorm manually
2. Compare LayerNorm vs BatchNorm
3. Understand why we normalize before attention/MLP

### Day 5-6: Feed-Forward Network
**Goal:** Understand the MLP component

**Code to Study:**
- `core/vision_encoder/pe.py` lines 189-198
- Understand the expand-contract pattern

**Key Questions:**
- Why expand to 4x the dimension?
- What's the purpose of GELU activation?
- Why contract back to original dimension?

### Day 7: Complete Transformer Block
**Goal:** Understand the full architecture

**Code to Study:**
- `core/vision_encoder/pe.py` lines 153-226 (ResidualAttentionBlock)
- `core/vision_encoder/pe.py` lines 228-290 (Transformer)

**Exercise:**
1. Draw the complete architecture diagram
2. Trace through a forward pass with example inputs
3. Count the number of parameters

## Week 4: Vision Transformer

### Day 1-2: Patch Embedding
**Goal:** Understand how images become sequences

**Reading:**
- [Vision Transformer Paper](https://arxiv.org/abs/2010.11929) - Section 3.1

**Code to Study:**
- `core/vision_encoder/pe.py` lines 331-337 (conv1)
- `core/vision_encoder/pe.py` lines 509-510 (patch embedding in forward)

**Exercise:**
1. Implement patch embedding manually
2. Visualize how an image is split into patches
3. Understand the relationship between image size, patch size, and sequence length

### Day 3-4: Vision Transformer Architecture
**Goal:** Understand the complete ViT

**Code to Study:**
- `core/vision_encoder/pe.py` lines 293-542 (VisionTransformer class)
- Trace through `forward_features()` step by step

**Exercise:**
1. Implement a minimal ViT from scratch
2. Compare with the codebase implementation
3. Understand pooling strategies (attention, average, CLS token)

### Day 5-7: Position Embeddings for Images
**Goal:** Understand 2D position encoding

**Code to Study:**
- `core/vision_encoder/rope.py` lines 303-347 (Rope2D)
- `core/vision_encoder/pe.py` lines 463-485 (position embedding interpolation)

**Exercise:**
1. Understand how 2D RoPE works
2. Compare absolute vs 2D RoPE
3. Visualize position embeddings

## Week 5: CLIP Architecture

### Day 1-3: Text Encoder
**Goal:** Understand how text is processed

**Code to Study:**
- `core/vision_encoder/pe.py` lines 552-695 (TextTransformer)
- Understand tokenization, embedding, and pooling

**Exercise:**
1. Implement a simple text encoder
2. Understand different pooling strategies
3. Compare with vision encoder architecture

### Day 4-5: CLIP Training
**Goal:** Understand contrastive learning

**Reading:**
- [CLIP Paper](https://arxiv.org/abs/2103.00020) - Sections 2-3

**Code to Study:**
- `core/vision_encoder/pe.py` lines 700-761 (CLIP class)
- `ANNOTATED_CODE_EXAMPLES.py` - Section 5

**Exercise:**
1. Implement contrastive loss manually
2. Understand the logit scale parameter
3. Visualize the embedding space

### Day 6-7: Putting It All Together
**Goal:** Understand the complete CLIP model

**Code to Study:**
- `core/vision_encoder/pe.py` - Entire CLIP implementation
- `core/vision_encoder/config.py` - Model configurations

**Exercise:**
1. Load a pretrained model
2. Encode images and text
3. Compute similarities
4. Understand the full pipeline

## Week 6: Advanced Topics

### Day 1-2: Training Techniques
**Goal:** Understand training optimizations

**Code to Study:**
- `core/vision_encoder/pe.py` lines 263-264 (gradient checkpointing)
- `core/vision_encoder/pe.py` lines 30-41 (LayerScale)
- `core/vision_encoder/pe.py` lines 186-187 (DropPath)

**Reading:**
- [Gradient Checkpointing](https://pytorch.org/docs/stable/checkpoint.html)
- [LayerScale Paper](https://arxiv.org/abs/2103.17239)

**Exercise:**
1. Compare training with/without gradient checkpointing
2. Experiment with different drop_path rates
3. Understand when to use LayerScale

### Day 3-4: Model Variants
**Goal:** Understand different model configurations

**Code to Study:**
- `core/vision_encoder/config.py` - All configurations
- Compare PE-Core, PE-Lang, PE-Spatial

**Exercise:**
1. Compare model sizes and architectures
2. Understand when to use each variant
3. Experiment with different configurations

### Day 5-7: Code Improvements
**Goal:** Learn best practices

**Reading:**
- `DEEP_LEARNING_GUIDE.md` - Section on Code Improvements
- `CODE_IMPROVEMENTS.md` (to be created)

**Exercise:**
1. Refactor a section of code
2. Add type hints
3. Improve error messages
4. Add docstrings

## Week 7-8: Implementation Projects

### Project 1: Minimal Transformer
**Goal:** Implement a transformer from scratch

**Requirements:**
- Self-attention (can use PyTorch's implementation)
- Feed-forward network
- Residual connections
- Layer normalization
- Train on a simple task (e.g., sequence classification)

### Project 2: Vision Transformer Lite
**Goal:** Implement a simplified ViT

**Requirements:**
- Patch embedding
- Transformer blocks
- Classification head
- Train on CIFAR-10 or similar

### Project 3: CLIP Implementation
**Goal:** Implement CLIP from scratch

**Requirements:**
- Vision encoder
- Text encoder
- Contrastive loss
- Training loop
- Evaluation on image-text retrieval

### Project 4: Code Improvements
**Goal:** Improve the codebase

**Tasks:**
1. Add comprehensive type hints
2. Improve docstrings
3. Add unit tests
4. Refactor for clarity
5. Add visualization utilities

## Resources

### Papers (in reading order)
1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer
2. [BERT](https://arxiv.org/abs/1810.04805) - Pre-training
3. [Vision Transformer](https://arxiv.org/abs/2010.11929) - ViT
4. [CLIP](https://arxiv.org/abs/2103.00020) - Contrastive learning
5. [RoPE](https://arxiv.org/abs/2104.09864) - Rotary embeddings

### Tutorials
- [Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)

### Code References
- Original Transformer: [Attention Is All You Need Code](https://github.com/tensorflow/tensor2tensor)
- Vision Transformer: [ViT Official](https://github.com/google-research/vision_transformer)
- CLIP: [OpenAI CLIP](https://github.com/openai/CLIP)

## Tracking Your Progress

Create a checklist:

- [ ] Week 1: PyTorch Fundamentals
- [ ] Week 2: Attention Mechanism
- [ ] Week 3: Transformer Architecture
- [ ] Week 4: Vision Transformer
- [ ] Week 5: CLIP Architecture
- [ ] Week 6: Advanced Topics
- [ ] Week 7-8: Implementation Projects

## Tips for Success

1. **Don't skip the exercises** - Understanding comes from doing
2. **Draw diagrams** - Visualize tensor shapes and data flow
3. **Use print statements** - Print tensor shapes at each step
4. **Read the papers** - They provide crucial context
5. **Experiment** - Modify code and see what happens
6. **Ask questions** - Document what you don't understand
7. **Take notes** - Write down key insights

## Next Steps After Completion

1. Read the full Perception Encoder paper
2. Study the training code
3. Experiment with different architectures
4. Contribute improvements to the codebase
5. Build your own vision-language model

Good luck on your learning journey! 🚀
