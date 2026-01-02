# Annotated Files Index

This document lists all heavily annotated files in the codebase, organized by category.

## Core Architecture Files

### 1. **ANNOTATED_CODE_EXAMPLES.py**
**Original:** `core/vision_encoder/pe.py` (main CLIP/ViT implementation)

**What's annotated:**
- Self-Attention mechanism (lines 90-151)
- Residual Attention Block (lines 153-226)
- Layer Scale (lines 30-41)
- Vision Transformer patch embedding
- CLIP forward pass
- Tensor shape transformations
- PyTorch concepts

**Key concepts:**
- Multi-head attention
- Residual connections
- Layer normalization
- Position embeddings
- Pooling strategies

---

### 2. **ANNOTATED_VISION_PROJECTOR.py**
**Original:** `core/vision_projector/base.py` and `core/vision_projector/mlp.py`

**What's annotated:**
- BaseProjector abstract class
- MLPProjector implementation
- AdaptiveAvgPooling
- Dimension transformations
- Complete forward pass

**Key concepts:**
- Vision-to-language projection
- Sequence length reduction
- MLP architecture
- Dimension matching

---

## Training & Infrastructure Files

### 3. **ANNOTATED_STOOL.py**
**Original:** `core/stool.py`

**What's annotated:**
- Complete SLURM job submission system
- StoolArgs dataclass (all parameters)
- SBATCH script generation
- Code copying for reproducibility
- Cluster resource management
- Every function and line explained

**Key concepts:**
- SLURM job scheduling
- Distributed training setup
- Reproducibility practices
- Cluster computing

---

### 4. **ANNOTATED_METRICS.py**
**Original:** `core/metrics.py`

**What's annotated:**
- MetricLogger class
- WandB integration
- GPUMemoryMonitor
- Parameter counting utilities
- JSONL logging format
- Complete usage examples

**Key concepts:**
- Experiment tracking
- GPU memory monitoring
- Logging best practices
- WandB setup

---

## Utility Files

### 5. **ANNOTATED_UTILS.py**
**Original:** `core/utils.py`

**What's annotated:**
- Weight initialization functions
- Gaussian vs Uniform distributions
- Depth scaling
- Initialization strategies
- Mathematical foundations

**Key concepts:**
- Xavier/Glorot initialization
- Truncated normal distribution
- Depth scaling for deep networks
- Initialization best practices

---

## How to Use These Files

### Reading Strategy

1. **Start with the main guide:**
   - Read `DEEP_LEARNING_GUIDE.md` for architecture overview
   - This explains the big picture

2. **Read annotated files alongside code:**
   - Open the original file (e.g., `core/vision_encoder/pe.py`)
   - Open the annotated version (e.g., `ANNOTATED_CODE_EXAMPLES.py`)
   - Compare side-by-side

3. **Use for specific tasks:**
   - **Training?** → `ANNOTATED_STOOL.py`, `ANNOTATED_METRICS.py`
   - **Understanding architecture?** → `ANNOTATED_CODE_EXAMPLES.py`
   - **Debugging initialization?** → `ANNOTATED_UTILS.py`
   - **Multimodal models?** → `ANNOTATED_VISION_PROJECTOR.py`

### File Mapping

| Annotated File | Original File(s) | Purpose |
|---------------|------------------|---------|
| `ANNOTATED_CODE_EXAMPLES.py` | `core/vision_encoder/pe.py` | Main CLIP/ViT architecture |
| `ANNOTATED_STOOL.py` | `core/stool.py` | SLURM job submission |
| `ANNOTATED_METRICS.py` | `core/metrics.py` | Logging and monitoring |
| `ANNOTATED_VISION_PROJECTOR.py` | `core/vision_projector/*.py` | Vision projection layers |
| `ANNOTATED_UTILS.py` | `core/utils.py` | Initialization utilities |

### Learning Path

**Week 1-2: Architecture**
- `ANNOTATED_CODE_EXAMPLES.py` (Self-Attention, Transformer blocks)
- `ANNOTATED_VISION_PROJECTOR.py` (if doing multimodal work)

**Week 3-4: Training**
- `ANNOTATED_STOOL.py` (cluster training)
- `ANNOTATED_METRICS.py` (monitoring)

**Week 5+: Advanced**
- `ANNOTATED_UTILS.py` (initialization strategies)
- All files for deep understanding

---

## What Each File Teaches

### ANNOTATED_CODE_EXAMPLES.py
**Teaches:**
- How transformers work at code level
- Attention mechanism implementation
- Residual connections
- Layer normalization
- Vision Transformer architecture
- CLIP contrastive learning

**Best for:** Understanding the core model architecture

---

### ANNOTATED_STOOL.py
**Teaches:**
- SLURM job scheduling
- Distributed training setup
- Reproducibility practices
- Cluster resource management
- Bash scripting for ML

**Best for:** Running training jobs on clusters

---

### ANNOTATED_METRICS.py
**Teaches:**
- Experiment tracking
- GPU memory monitoring
- Logging best practices
- WandB integration
- Parameter counting

**Best for:** Monitoring and debugging training

---

### ANNOTATED_VISION_PROJECTOR.py
**Teaches:**
- Multimodal model architecture
- Dimension transformations
- Sequence pooling
- Abstract class design
- MLP implementation

**Best for:** Understanding vision-language models

---

### ANNOTATED_UTILS.py
**Teaches:**
- Weight initialization theory
- Initialization strategies
- Mathematical foundations
- PyTorch initialization functions

**Best for:** Understanding model initialization

---

## Quick Reference

### I want to understand...
- **Attention mechanism** → `ANNOTATED_CODE_EXAMPLES.py` Section 1
- **Transformer blocks** → `ANNOTATED_CODE_EXAMPLES.py` Section 2
- **CLIP architecture** → `ANNOTATED_CODE_EXAMPLES.py` Section 5
- **How to train** → `ANNOTATED_STOOL.py` + `HOW_TO_RUN.md`
- **Monitor training** → `ANNOTATED_METRICS.py`
- **Initialize models** → `ANNOTATED_UTILS.py`
- **Vision projection** → `ANNOTATED_VISION_PROJECTOR.py`

### I'm working on...
- **Model architecture** → `ANNOTATED_CODE_EXAMPLES.py`
- **Training pipeline** → `ANNOTATED_STOOL.py`, `ANNOTATED_METRICS.py`
- **Experiments** → `HOW_TO_RUN.md`
- **Code improvements** → `CODE_IMPROVEMENTS.md`

---

## File Statistics

| File | Lines | Complexity | Time to Study |
|------|-------|------------|---------------|
| `ANNOTATED_CODE_EXAMPLES.py` | ~600 | High | 1 week |
| `ANNOTATED_STOOL.py` | ~970 | Medium | 1-2 days |
| `ANNOTATED_METRICS.py` | ~500 | Medium | 1 day |
| `ANNOTATED_VISION_PROJECTOR.py` | ~400 | Low-Medium | 1 day |
| `ANNOTATED_UTILS.py` | ~300 | Low | 1 day |

**Total annotated lines:** ~2,770 lines of educational content!

---

## Tips for Maximum Learning

1. **Don't read all at once**
   - Focus on one file at a time
   - Understand it deeply before moving on

2. **Compare with original**
   - Always have the original file open
   - See how annotations map to code

3. **Run the code**
   - Try the examples
   - Modify and experiment
   - See what breaks and why

4. **Take notes**
   - Write down key insights
   - Create your own diagrams
   - Explain concepts in your own words

5. **Ask questions**
   - If something is unclear, investigate
   - Try to answer: "Why is it done this way?"
   - Experiment to verify understanding

---

## Next Steps

1. **Choose your focus area** (architecture, training, etc.)
2. **Read the relevant annotated file**
3. **Follow along in the original code**
4. **Try the examples**
5. **Experiment and modify**
6. **Move to the next file**

**Remember:** Understanding comes from doing, not just reading!

---

**Last Updated:** See individual file headers
**Maintained alongside:** `STUDY_GUIDE_INDEX.md`, `DEEP_LEARNING_GUIDE.md`
