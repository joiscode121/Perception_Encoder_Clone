# Perception Encoder - Enhanced Learning Repository

This repository contains the [Perception Encoder](https://github.com/facebookresearch/perception_models) codebase with extensive educational annotations, guides, and documentation to help you deeply understand the codebase.

## 📚 What's Inside

### Core Codebase
- **`perception_models/`** - The original Perception Encoder codebase
  - Vision encoders (PE-Core, PE-Lang, PE-Spatial)
  - Audio-visual encoders (PE-AV, PE-A-Frame)
  - Perception Language Model (PLM)
  - Object detection models
  - Training and evaluation scripts

### Educational Resources
- **`docs/`** - Comprehensive learning materials
  - `DEEP_LEARNING_GUIDE.md` - Complete walkthrough of PyTorch, Transformers, CLIP
  - `ANNOTATED_CODE_EXAMPLES.py` - Heavily annotated code with explanations
  - `LEARNING_PATH.md` - 8-week structured learning curriculum
  - `STUDY_GUIDE_INDEX.md` - Master index of all learning resources
  - `HOW_TO_RUN.md` - Complete guide for installation and usage
  - And many more guides!

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/joiscode121/Perception_Encoder_Clone.git
cd Perception_Encoder_Clone

# Navigate to the main codebase
cd perception_models

# Create conda environment
conda create --name perception_models python=3.12
conda activate perception_models

# Install PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install dependencies
pip install -e .
```

See `docs/HOW_TO_RUN.md` for detailed installation instructions.

### Basic Usage

```python
from core.vision_encoder.pe import CLIP
import core.vision_encoder.transforms as transforms
from PIL import Image

# Load model
model = CLIP.from_config("PE-Core-T16-384", pretrained=True)
model.eval()

# Process image
preprocess = transforms.get_image_transform(model.image_size)
image = preprocess(Image.open("your_image.jpg")).unsqueeze(0)

# Encode
with torch.no_grad():
    features = model.encode_image(image, normalize=True)
```

## 📖 Learning Resources

### For Beginners
1. Start with `docs/DEEP_LEARNING_GUIDE.md` - Learn PyTorch and Transformers
2. Read `docs/ANNOTATED_CODE_EXAMPLES.py` - Understand the code line-by-line
3. Follow `docs/LEARNING_PATH.md` - Structured 8-week curriculum

### For Intermediate Users
1. Study `docs/HOW_TO_RUN.md` - Learn to use the models
2. Explore `docs/CODE_IMPROVEMENTS.md` - Understand best practices
3. Check `docs/QUICK_REFERENCE.md` - Quick lookup guide

### For Advanced Users
1. Review `docs/ANNOTATED_STOOL.py` - Distributed training
2. Study `docs/ANNOTATED_METRICS.py` - Training monitoring
3. Explore the full codebase in `perception_models/`

## 🎯 Use Cases

- **Image Understanding**: Zero-shot classification, image-text matching
- **Video Understanding**: Video classification, temporal reasoning
- **Audio-Visual**: Multi-modal understanding, event localization
- **Object Detection**: Detection, segmentation, tracking
- **Language Models**: Image/video captioning, VQA, instruction following
- **Robotics**: Spatial understanding, language-guided manipulation

## 📁 Repository Structure

```
.
├── perception_models/          # Main codebase
│   ├── core/                   # Core components
│   ├── apps/                   # Applications (PE, PLM, Detection)
│   └── requirements.txt        # Dependencies
├── docs/                       # Educational documentation
│   ├── DEEP_LEARNING_GUIDE.md
│   ├── ANNOTATED_CODE_EXAMPLES.py
│   ├── HOW_TO_RUN.md
│   └── ...                     # More guides
└── README.md                   # This file
```

## 🔧 Key Features

- ✅ Heavily annotated code for learning
- ✅ Comprehensive guides and tutorials
- ✅ Step-by-step installation instructions
- ✅ Windows-specific troubleshooting
- ✅ Complete use case examples
- ✅ Robotics adaptation guide

## 📝 Original Repository

This repository is based on:
- **Original**: [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models)
- **Papers**: 
  - [Perception Encoder](https://arxiv.org/abs/2504.13181)
  - [Perception Language Model](https://arxiv.org/abs/2504.13180)

## 🤝 Contributing

This is an educational repository. Feel free to:
- Add more annotations
- Improve documentation
- Share learning resources
- Report issues

## 📄 License

- **Code**: Apache 2.0 (see `perception_models/LICENSE.PE` and `LICENSE.PLM`)
- **Documentation**: Educational use

## 🙏 Acknowledgments

- Original codebase: [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models)
- All the researchers and contributors to Perception Encoder

## 📚 Documentation Index

See `docs/STUDY_GUIDE_INDEX.md` for a complete list of all learning resources.

---

**Happy Learning! 🚀**
