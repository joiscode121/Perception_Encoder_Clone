# Windows Installation Guide for Perception Encoder

## Problem: "conda is not recognized"

This error occurs because conda is either:
1. Not installed
2. Not in your PATH
3. PowerShell hasn't been initialized for conda

## Solutions

### Solution 1: Install Anaconda/Miniconda

If conda is not installed:

1. **Download Anaconda:**
   - Go to: https://www.anaconda.com/products/distribution
   - Download the Windows installer
   - Run the installer
   - **Important:** Check "Add Anaconda to PATH" during installation

2. **Or download Miniconda (smaller):**
   - Go to: https://docs.conda.io/en/latest/miniconda.html
   - Download Windows 64-bit installer
   - Run installer
   - Check "Add Miniconda to PATH"

3. **Restart PowerShell** after installation

### Solution 2: Initialize Conda in PowerShell

If conda is installed but not recognized:

```powershell
# Find conda installation (usually in one of these locations)
# C:\Users\YourName\anaconda3
# C:\Users\YourName\miniconda3
# C:\ProgramData\anaconda3

# Initialize conda for PowerShell
# Replace path with your actual conda installation
& "C:\Users\YourName\anaconda3\Scripts\conda.exe" init powershell

# Close and reopen PowerShell, then verify:
conda --version
```

### Solution 3: Use Anaconda Prompt

Instead of regular PowerShell:

1. **Open Anaconda Prompt** (search in Start menu)
2. This has conda pre-configured
3. Run your commands there:

```bash
conda create --name perception_models python=3.12
conda activate perception_models
```

### Solution 4: Manual PATH Addition

If conda is installed but not in PATH:

```powershell
# Find your conda installation
# Common locations:
# C:\Users\YourName\anaconda3
# C:\Users\YourName\miniconda3

# Add to PATH temporarily (this session only)
$env:Path += ";C:\Users\YourName\anaconda3;C:\Users\YourName\anaconda3\Scripts"

# Or add permanently:
[Environment]::SetEnvironmentVariable("Path", $env:Path + ";C:\Users\YourName\anaconda3;C:\Users\YourName\anaconda3\Scripts", "User")
```

## Verify Installation

After fixing, verify conda works:

```powershell
conda --version
# Should output: conda 23.x.x or similar

conda info
# Shows conda installation details
```

## Alternative: Use Python venv (No Conda Needed)

If you prefer not to use conda:

```powershell
# Create virtual environment
python -m venv perception_models

# Activate it
.\perception_models\Scripts\Activate.ps1

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

## Complete Windows Setup Steps

### Option A: With Anaconda (Recommended)

```powershell
# 1. Install Anaconda from https://www.anaconda.com
# 2. Open Anaconda Prompt (not regular PowerShell)

# 3. Create environment
conda create --name perception_models python=3.12
conda activate perception_models

# 4. Install PyTorch
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers --index-url https://download.pytorch.org/whl/cu124

# 5. Install ffmpeg
conda install ffmpeg -c conda-forge

# 6. Install torchcodec
pip install torchcodec==0.1 --index-url=https://download.pytorch.org/whl/cu124

# 7. Install project
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"
pip install -e .
```

### Option B: With Python venv

```powershell
# 1. Navigate to project
cd "C:\Users\joisa\CascadeProjects\Perception Encoder\perception_models"

# 2. Create virtual environment
python -m venv venv

# 3. Activate (PowerShell execution policy might block this)
# If blocked, run: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\venv\Scripts\Activate.ps1

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install PyTorch
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 xformers --index-url https://download.pytorch.org/whl/cu124

# 6. Install ffmpeg (requires separate installation or use conda)
# Download from: https://ffmpeg.org/download.html
# Or use: choco install ffmpeg (if you have Chocolatey)

# 7. Install torchcodec
pip install torchcodec==0.1 --index-url=https://download.pytorch.org/whl/cu124

# 8. Install project
pip install -e .
```

## PowerShell Execution Policy Issue

If you get "execution of scripts is disabled":

```powershell
# Check current policy
Get-ExecutionPolicy

# Allow scripts for current user
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then try activating again
.\venv\Scripts\Activate.ps1
```

## Quick Check Commands

```powershell
# Check if conda is installed
where.exe conda

# Check Python version
python --version

# Check if CUDA is available (after installing PyTorch)
python -c "import torch; print(torch.cuda.is_available())"

# Check GPU
nvidia-smi
```

## Troubleshooting

### Issue: "conda: command not found"
- **Fix:** Use Anaconda Prompt or initialize conda in PowerShell

### Issue: "python: command not found"
- **Fix:** Install Python from python.org or use Anaconda

### Issue: "pip: command not found"
- **Fix:** `python -m pip install ...` instead of `pip install ...`

### Issue: "Activate.ps1 cannot be loaded"
- **Fix:** Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

## Recommended Approach for Windows

**Best option:** Use Anaconda Prompt
1. Easier setup
2. Pre-configured environment
3. Better package management
4. Handles dependencies well

**Steps:**
1. Download and install Anaconda
2. Open "Anaconda Prompt" from Start menu
3. Follow installation steps
4. Done!
