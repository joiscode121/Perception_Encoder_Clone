# Quick Test Commands

## The Problem

The commands in `HOW_TO_RUN.md` don't work because they're missing two critical steps:
1. **Activate the conda environment**
2. **Navigate to the `perception_models` directory**

## Correct Commands

### Windows PowerShell

```powershell
# Step 1: Activate conda environment
conda activate perception_models

# Step 2: Navigate to project directory
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"

# Step 3: Test import
python -c "from core.vision_encoder.pe import CLIP; print('Import successful!')"

# Step 4: List available models
python -c "from core.vision_encoder.pe import CLIP; print(CLIP.available_configs())"
```

### If conda doesn't work in PowerShell

**Option 1: Use Anaconda Prompt**
1. Open "Anaconda Prompt" from Start menu
2. Run the commands above (without the `conda activate` line - it's already activated)

**Option 2: Initialize conda in PowerShell**
```powershell
# Initialize conda (run once)
conda init powershell

# Restart PowerShell, then:
conda activate perception_models
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"
python -c "from core.vision_encoder.pe import CLIP; print('Import successful!')"
```

## Common Errors

### Error: `ModuleNotFoundError: No module named 'core'`
**Solution:** You're not in the `perception_models` directory
```powershell
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"
```

### Error: `ModuleNotFoundError: No module named 'torch'`
**Solution:** Conda environment is not activated
```powershell
conda activate perception_models
```

### Error: `conda: command not found`
**Solution:** Use Anaconda Prompt instead, or initialize conda:
```powershell
conda init powershell
# Then restart PowerShell
```

## One-Liner (After Environment is Activated)

If your environment is already activated and you're in the right directory:

```powershell
python -c "from core.vision_encoder.pe import CLIP; print('✓ Import successful!'); print('Available models:', CLIP.available_configs())"
```

## Test Without Downloading Weights

If you want to test without downloading model weights (useful if network is down):

```powershell
conda activate perception_models
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"
python -c "from core.vision_encoder.pe import CLIP; model = CLIP.from_config('PE-Core-L14-336', pretrained=False); print('✓ Model created (no weights downloaded)'); print('Available models:', CLIP.available_configs())"
```
