# How to Run Perception Encoder: Complete Guide

This guide covers everything you need to run, test, and experiment with the Perception Encoder codebase.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Running Models](#running-models)
5. [Training](#training)
6. [Experiments to Try](#experiments-to-try)
7. [Debugging & Monitoring](#debugging--monitoring)
8. [Common Issues](#common-issues)

---

## Prerequisites

### System Requirements
- **OS**: Linux (recommended) or Windows with WSL
- **Python**: 3.11 or 3.12
- **CUDA**: 11.8+ (for GPU support)
- **GPU**: NVIDIA GPU with 16GB+ VRAM (for training)
- **RAM**: 32GB+ recommended
- **Storage**: 100GB+ free space (for datasets and checkpoints)

### Software Dependencies
```bash
# Check Python version
python --version  # Should be 3.11 or 3.12

# Check CUDA version
nvidia-smi  # Should show CUDA 11.8+

# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Installation

### Step 1: Clone Repository
```bash
git clone https://github.com/facebookresearch/perception_models.git
cd perception_models
```

### Step 2: Create Conda Environment

**Windows Users:** See `WINDOWS_SETUP_GUIDE.md` if you get "conda is not recognized"

**Linux/Mac:**
```bash
# Create environment
conda create --name perception_models python=3.12
conda activate perception_models
```

**Windows (if conda not working):**
```powershell
# Option 1: Use Anaconda Prompt (recommended)
# Open "Anaconda Prompt" from Start menu, then:
conda create --name perception_models python=3.12
conda activate perception_models

# Option 2: Use Python venv instead
# NOTE: Use a different name to avoid conflict with project directory!
python -m venv venv
.\venv\Scripts\Activate.ps1

# Or if you get execution policy error:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\venv\Scripts\Activate.ps1
```

### Step 3: Install PyTorch

**Windows PowerShell (use this):**
```powershell
# Install PyTorch with CUDA support (PowerShell - no backslash!)
pip install torch torchvision torchaudio xformers --index-url https://download.pytorch.org/whl/cu124

# Or if you need specific versions (check what's available first):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install xformers --index-url https://download.pytorch.org/whl/cu124
```

**Linux/Mac (bash):**
```bash
# Install PyTorch with CUDA support
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers \
    --index-url https://download.pytorch.org/whl/cu124
```

**Note:** If torch==2.5.1 is not available, use the latest version:
```powershell
# Check available versions first
pip index versions torch --index-url https://download.pytorch.org/whl/cu124

# Then install latest or specific available version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**Verify installation:**
```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

### Step 4: Install Dependencies

**Windows PowerShell:**
```powershell
# Install ffmpeg (for video processing)
# Option 1: Using conda (if you have Anaconda)
conda install ffmpeg -c conda-forge

# Option 2: Using chocolatey (if installed)
# choco install ffmpeg

# Option 3: Download manually from https://ffmpeg.org/download.html
# Then add to PATH

# Install torchcodec (for video decoding)
pip install torchcodec --index-url https://download.pytorch.org/whl/cu124

# Install project
pip install -e .
```

**Linux/Mac:**
```bash
# Install ffmpeg (for video processing)
conda install ffmpeg -c conda-forge

# Install torchcodec (for video decoding)
pip install torchcodec==0.1 --index-url=https://download.pytorch.org/whl/cu124

# Install project
pip install -e .
```

### Step 5: Verify Installation

**IMPORTANT:** Make sure you:
1. Have the conda environment activated (`conda activate perception_models`)
2. Are in the `perception_models` directory (`cd perception_models`)

**Windows PowerShell:**
```powershell
# Make sure environment is activated
conda activate perception_models

# Navigate to project directory
cd perception_models

# Test import
python -c "from core.vision_encoder.pe import CLIP; print('Import successful!')"

# List available models
python -c "from core.vision_encoder.pe import CLIP; print(CLIP.available_configs())"
```

**Linux/Mac (bash):**
```bash
# Make sure environment is activated
conda activate perception_models

# Navigate to project directory (if not already there)
cd perception_models

# Test import
python -c "from core.vision_encoder.pe import CLIP; print('Import successful!')"

# List available models
python -c "from core.vision_encoder.pe import CLIP; print(CLIP.available_configs())"
```

**Note:** If you get `ModuleNotFoundError: No module named 'core'`, make sure you're in the `perception_models` directory. If you get `ModuleNotFoundError: No module named 'torch'`, make sure the conda environment is activated.

---

## Quick Start

### 1. Load a Pretrained Model

```python
import torch
from PIL import Image
from core.vision_encoder.pe import CLIP
import core.vision_encoder.transforms as transforms

# Load model
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
model = model.cuda()  # Move to GPU
model.eval()  # Set to evaluation mode

# Prepare image
preprocess = transforms.get_image_transform(model.image_size)
image = preprocess(Image.open("path/to/image.jpg")).unsqueeze(0).cuda()

# Prepare text
tokenizer = transforms.get_text_tokenizer(model.context_length)
text = tokenizer(["a cat", "a dog", "a bird"]).cuda()

# Encode
with torch.no_grad(), torch.autocast("cuda"):
    image_features, text_features, logit_scale = model(image, text)
    
    # Compute similarity
    logits = logit_scale * image_features @ text_features.T
    probs = logits.softmax(dim=-1)

print(f"Probabilities: {probs}")
# Output: tensor([[0.1, 0.8, 0.1]])  # Most likely "a dog"
```

### 2. Encode Images

```python
from core.vision_encoder.pe import CLIP
import torch
from PIL import Image

# Load model
model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()

# Load and preprocess image
from core.vision_encoder.transforms import get_image_transform
transform = get_image_transform(model.image_size)

image = Image.open("path/to/image.jpg")
image_tensor = transform(image).unsqueeze(0).cuda()

# Encode
with torch.no_grad():
    embedding = model.encode_image(image_tensor, normalize=True)
    print(f"Embedding shape: {embedding.shape}")  # (1, 1024)
    print(f"Embedding norm: {embedding.norm(dim=-1)}")  # Should be ~1.0 (normalized)
```

### 3. Encode Text

```python
from core.vision_encoder.pe import CLIP
from core.vision_encoder.transforms import get_text_tokenizer

model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()
tokenizer = get_text_tokenizer(model.context_length)

# Tokenize text
texts = ["a photo of a cat", "a photo of a dog"]
text_tokens = tokenizer(texts).cuda()

# Encode
with torch.no_grad():
    embeddings = model.encode_text(text_tokens, normalize=True)
    print(f"Embeddings shape: {embeddings.shape}")  # (2, 1024)
```

### 4. Image-Text Similarity

```python
import torch
from core.vision_encoder.pe import CLIP
from core.vision_encoder.transforms import get_image_transform, get_text_tokenizer
from PIL import Image

model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()
img_transform = get_image_transform(model.image_size)
text_tokenizer = get_text_tokenizer(model.context_length)

# Load image
image = Image.open("cat.jpg")
image_tensor = img_transform(image).unsqueeze(0).cuda()

# Prepare text queries
queries = ["a cat", "a dog", "a bird", "a car"]
text_tokens = text_tokenizer(queries).cuda()

# Compute similarity
with torch.no_grad(), torch.autocast("cuda"):
    img_feat = model.encode_image(image_tensor, normalize=True)
    txt_feat = model.encode_text(text_tokens, normalize=True)
    
    # Cosine similarity (dot product of normalized vectors)
    similarities = img_feat @ txt_feat.T
    probs = similarities.softmax(dim=-1)

# Find best match
best_match_idx = probs.argmax().item()
print(f"Best match: {queries[best_match_idx]} (score: {probs[0][best_match_idx]:.3f})")
```

---

## Running Models

### Available Models

```python
from core.vision_encoder.pe import CLIP

# List all available models
print(CLIP.available_configs())
# Output: ['PE-Core-G14-448', 'PE-Core-L14-336', 'PE-Core-B16-224', ...]

# Load different sizes
tiny = CLIP.from_config("PE-Core-T16-384", pretrained=True)   # Smallest
small = CLIP.from_config("PE-Core-S16-384", pretrained=True)
base = CLIP.from_config("PE-Core-B16-224", pretrained=True)
large = CLIP.from_config("PE-Core-L14-336", pretrained=True)  # Recommended
giant = CLIP.from_config("PE-Core-G14-448", pretrained=True)  # Largest
```

### Model Comparison

| Model | Parameters | Image Size | Use Case |
|-------|-----------|------------|----------|
| PE-Core-T16-384 | ~50M | 384px | Fast inference, debugging |
| PE-Core-S16-384 | ~100M | 384px | Quick experiments |
| PE-Core-B16-224 | ~200M | 224px | Balanced performance |
| PE-Core-L14-336 | ~500M | 336px | **Recommended for most tasks** |
| PE-Core-G14-448 | ~1B+ | 448px | Best accuracy, slower |

### Video Encoding

```python
import torch
from core.vision_encoder.pe import CLIP

model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()

# Video tensor: (batch, num_frames, channels, height, width)
video = torch.randn(1, 16, 3, 336, 336).cuda()  # 16 frames

with torch.no_grad():
    # Encode video (averages frame features)
    video_embedding = model.encode_video(video, normalize=True)
    print(f"Video embedding shape: {video_embedding.shape}")  # (1, 1024)
```

### Audio-Visual Models

```python
from core.audio_visual_encoder import PEAudioVisual, PEAudioVisualTransform
import torch

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PEAudioVisual.from_config("pe-av-large", pretrained=True).to(device)
transform = PEAudioVisualTransform.from_config("pe-av-large")

# Prepare inputs
video_files = ["video1.mp4", "video2.mp4"]
descriptions = [
    "A person talking with background noise",
    "Music playing in a room"
]

# Embed
def embed(videos=None, audio=None, text=None):
    inputs = transform(videos=videos, audio=audio, text=text)
    inputs = inputs.to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        return model(**inputs)

# Get embeddings
outputs = embed(videos=video_files, text=descriptions)

# Compute similarities
similarities = torch.einsum("ij,ij->i", 
    outputs.visual_embeds, 
    outputs.visual_text_embeds
)
print(f"Similarities: {similarities}")
```

---

## Training

### Local Training (Single GPU)

```bash
# Basic training command
python -m apps.plm.train \
    config=configs/plm/train_config.yaml \
    model.dim=1024 \
    optim.lr=1e-4 \
    data.batch_size=4
```

### Multi-GPU Training

```bash
# Using torchrun (recommended)
torchrun --nproc_per_node=8 \
    -m apps.plm.train \
    config=configs/plm/train_config.yaml
```

### Cluster Training (SLURM)

```bash
# Using the stool tool (see ANNOTATED_STOOL.py)
python -m core.stool \
    config=configs/plm/train_config.yaml \
    nodes=4 \
    ngpu=8 \
    partition=gpu \
    time=10080
```

### Training Configuration

Create a config file (`configs/my_train.yaml`):

```yaml
name: my_training_run
dump_dir: outputs/my_training_run

model:
  dim: 1024
  n_layers: 24
  n_heads: 16

data:
  batch_size: 32
  num_workers: 4
  dataset_path: /path/to/dataset

optim:
  lr: 1e-4
  weight_decay: 0.01
  warmup_steps: 1000

training:
  max_steps: 100000
  save_freq: 5000
  eval_freq: 1000
```

---

## Experiments to Try

### Experiment 1: Model Size Comparison

**Goal**: Compare different model sizes on the same task

```python
import torch
from core.vision_encoder.pe import CLIP
from PIL import Image

models = {
    "tiny": CLIP.from_config("PE-Core-T16-384", pretrained=True).cuda(),
    "small": CLIP.from_config("PE-Core-S16-384", pretrained=True).cuda(),
    "base": CLIP.from_config("PE-Core-B16-224", pretrained=True).cuda(),
    "large": CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda(),
}

image = Image.open("test_image.jpg")
texts = ["a cat", "a dog", "a bird"]

for name, model in models.items():
    # Time inference
    import time
    start = time.time()
    
    with torch.no_grad():
        # Encode and compute similarity
        # ... (your code here)
        pass
    
    elapsed = time.time() - start
    print(f"{name}: {elapsed:.3f}s")
```

### Experiment 2: Attention Visualization

**Goal**: Visualize what the model attends to

```python
# Modify SelfAttention to return attention weights
# See CODE_IMPROVEMENTS.md for how to modify the code

# After modification, you can:
from core.vision_encoder.pe import VisionTransformer

model = VisionTransformer.from_config("PE-Core-L14-336", pretrained=True).cuda()

# Forward with return_attn=True
with torch.no_grad():
    features, attention_weights = model.forward_features(
        image_tensor, 
        return_attn=True
    )

# Visualize attention
import matplotlib.pyplot as plt

# attention_weights shape: (batch, heads, seq_len, seq_len)
# Average over heads
attn_avg = attention_weights.mean(dim=1)  # (batch, seq_len, seq_len)

# Visualize first head, first image
plt.imshow(attn_avg[0].cpu().numpy())
plt.title("Attention Weights")
plt.show()
```

### Experiment 3: Embedding Space Analysis

**Goal**: Understand the embedding space structure

```python
import torch
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from core.vision_encoder.pe import CLIP

model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()

# Encode multiple images
images = [Image.open(f"img_{i}.jpg") for i in range(100)]
embeddings = []

for img in images:
    img_tensor = transform(img).unsqueeze(0).cuda()
    with torch.no_grad():
        emb = model.encode_image(img_tensor, normalize=True)
        embeddings.append(emb.cpu().numpy())

embeddings = np.vstack(embeddings)

# Reduce to 2D with PCA
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# Visualize
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])
plt.title("Image Embeddings (PCA)")
plt.show()
```

### Experiment 4: Zero-Shot Classification

**Goal**: Classify images without training

```python
from core.vision_encoder.pe import CLIP
from PIL import Image

model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()

# Define classes
classes = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a bird",
    "a photo of a car",
    "a photo of a person"
]

# Load image
image = Image.open("unknown_image.jpg")
image_tensor = transform(image).unsqueeze(0).cuda()

# Encode
with torch.no_grad():
    img_feat = model.encode_image(image_tensor, normalize=True)
    txt_feat = model.encode_text(tokenizer(classes), normalize=True)
    
    # Compute similarities
    logits = model.logit_scale.exp() * img_feat @ txt_feat.T
    probs = logits.softmax(dim=-1)

# Get predictions
top_k = 3
top_probs, top_indices = probs[0].topk(top_k)

for prob, idx in zip(top_probs, top_indices):
    print(f"{classes[idx]}: {prob:.3f}")
```

### Experiment 5: Fine-Tuning on Custom Data

**Goal**: Adapt the model to your specific task

```python
import torch
import torch.nn as nn
from core.vision_encoder.pe import CLIP

# Load pretrained model
model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()

# Freeze vision encoder (optional)
for param in model.visual.parameters():
    param.requires_grad = False

# Add classification head
classifier = nn.Linear(model.visual.output_dim, num_classes).cuda()

# Training loop
optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3)

for epoch in range(10):
    for images, labels in dataloader:
        # Get image features
        with torch.no_grad():
            img_features = model.encode_image(images, normalize=False)
        
        # Classify
        logits = classifier(img_features)
        loss = nn.CrossEntropyLoss()(logits, labels)
        
        # Update
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Experiment 6: Ablation Studies

**Goal**: Understand which components matter

```python
# Test 1: Remove LayerScale
# Modify ResidualAttentionBlock to not use LayerScale
# Compare training stability

# Test 2: Remove DropPath
# Set drop_path=0.0
# Check for overfitting

# Test 3: Change position encoding
# Compare absolute vs RoPE
# Measure accuracy difference

# Test 4: Different pooling strategies
# Compare attention pooling vs average pooling
# Measure performance impact
```

### Experiment 7: Memory Profiling

**Goal**: Understand memory usage

```python
from core.metrics import GPUMemoryMonitor
import torch

monitor = GPUMemoryMonitor(device="cuda:0")

# Before model
stats_before = monitor.get_peak_stats()
print(f"Before: {stats_before.max_reserved_gib:.2f} GiB")

# Load model
model = CLIP.from_config("PE-Core-L14-336", pretrained=True).cuda()

# After model
stats_after = monitor.get_peak_stats()
print(f"After model: {stats_after.max_reserved_gib:.2f} GiB")

# Forward pass
image = torch.randn(1, 3, 336, 336).cuda()
with torch.no_grad():
    output = model.encode_image(image)

# After forward
stats_forward = monitor.get_peak_stats()
print(f"After forward: {stats_forward.max_reserved_gib:.2f} GiB")
```

---

## Debugging & Monitoring

### Check Model Parameters

```python
from core.metrics import get_num_params, log_model_params

model = CLIP.from_config("PE-Core-L14-336", pretrained=True)

# Count parameters
total_params = get_num_params(model)
print(f"Total parameters: {total_params:,}")

# Detailed breakdown
log_model_params(model)
# Output: Shows frozen vs trainable parameters
```

### Monitor Training

```python
from core.metrics import MetricLogger
from pathlib import Path

# Setup logging
logger = MetricLogger(Path("outputs/logs/metrics.jsonl"), args=your_args)

with logger:
    for step in range(num_steps):
        # Training code...
        loss = compute_loss()
        
        # Log metrics
        logger.log({
            "global_step": step,
            "loss": loss.item(),
            "lr": optimizer.param_groups[0]["lr"],
        })
```

### Use WandB

```python
# In your config file
logging:
  wandb:
    project: "perception-encoder"
    entity: "your-entity"
    name: "experiment-001"

# Metrics will automatically log to WandB
```

### Debug Activation Statistics

```python
from core.probe import enable_probing, log_stats

# Enable probing
enable_probing(True)

# In your model code, add:
x = log_stats(x, "layer_name")

# This will log statistics about activations
# Useful for debugging NaN/Inf values
```

---

## Common Issues

### Issue 1: CUDA Out of Memory

**Symptoms**: `RuntimeError: CUDA out of memory`

**Solutions**:
```python
# 1. Reduce batch size
batch_size = 4  # Instead of 32

# 2. Use gradient checkpointing
model.set_grad_checkpointing(True)

# 3. Use mixed precision
with torch.autocast("cuda", dtype=torch.float16):
    output = model(input)

# 4. Clear cache
torch.cuda.empty_cache()
```

### Issue 2: Model Not Found

**Symptoms**: `RuntimeError: {name} not found in configs`

**Solutions**:
```python
# Check available models
from core.vision_encoder.pe import CLIP
print(CLIP.available_configs())

# Use correct name (case-sensitive)
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
```

### Issue 3: Shape Mismatch

**Symptoms**: `RuntimeError: shape mismatch`

**Solutions**:
```python
# Check input shapes
print(f"Image shape: {image.shape}")
print(f"Expected: (B, 3, H, W)")

# Ensure correct image size
transform = get_image_transform(model.image_size)  # Use model's image_size
image = transform(image).unsqueeze(0)
```

### Issue 4: Slow Inference

**Symptoms**: Model is very slow

**Solutions**:
```python
# 1. Use smaller model
model = CLIP.from_config("PE-Core-S16-384", pretrained=True)

# 2. Use torch.compile (PyTorch 2.0+)
model = torch.compile(model)

# 3. Use half precision
model = model.half()  # float16

# 4. Batch inference
# Process multiple images at once
```

### Issue 5: Download Errors

**Symptoms**: Cannot download pretrained weights

**Solutions**:
```bash
# 1. Check internet connection
ping huggingface.co

# 2. Set HuggingFace cache
export HF_HOME=/path/to/cache

# 3. Manual download
# Download from HuggingFace and place in cache
```

---

## Next Steps

1. **Read the guides**: Start with `STUDY_GUIDE_INDEX.md`
2. **Try experiments**: Work through the experiments above
3. **Modify code**: Make changes and see what happens
4. **Read papers**: Understand the theory behind the models
5. **Contribute**: Improve the codebase (see `CODE_IMPROVEMENTS.md`)

---

## Resources

- **Documentation**: See `DEEP_LEARNING_GUIDE.md`
- **Annotated Code**: See `ANNOTATED_CODE_EXAMPLES.py`
- **Learning Path**: See `LEARNING_PATH.md`
- **Quick Reference**: See `QUICK_REFERENCE.md`

---

**Happy Experimenting!** 🚀
