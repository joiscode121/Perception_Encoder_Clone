# Fix: Virtual Environment Activation Error

## The Problem

You got this error:
```
.\perception_models\Scripts\Activate.ps1.\perception_models\Scripts\Activate.ps1 : The term ... is not recognized
```

**Two issues:**
1. **Command was duplicated** - The path got repeated (copy-paste error)
2. **Naming conflict** - You tried to create a venv called `perception_models`, but that's already the name of your project directory!

## The Solution

### Option 1: Use a Different Name for Venv (Recommended)

```powershell
# Create venv with a different name
python -m venv venv

# Activate it
.\venv\Scripts\Activate.ps1
```

### Option 2: If You Get Execution Policy Error

If you see: `cannot be loaded because running scripts is disabled on this system`

```powershell
# Allow scripts to run (one-time setup)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Then activate
.\venv\Scripts\Activate.ps1
```

### Option 3: Use Conda Instead (Easier)

Since you were using conda earlier, just stick with that:

```powershell
# If conda works in your PowerShell:
conda activate perception_models

# Or use Anaconda Prompt (from Start menu):
# Then just: conda activate perception_models
```

## Correct Commands

**If using venv:**
```powershell
# 1. Create venv (use different name!)
python -m venv venv

# 2. Activate it
.\venv\Scripts\Activate.ps1

# 3. Navigate to project
cd perception_models

# 4. Install dependencies
pip install -e .
```

**If using conda (recommended):**
```powershell
# 1. Activate environment
conda activate perception_models

# 2. Navigate to project
cd perception_models

# 3. Install dependencies (if not already done)
pip install -e .
```

## Why the Error Happened

1. **Path duplication**: The command got copied twice somehow:
   - Wrong: `.\perception_models\Scripts\Activate.ps1.\perception_models\Scripts\Activate.ps1`
   - Right: `.\perception_models\Scripts\Activate.ps1`

2. **Naming conflict**: 
   - Your project is in: `perception_models\` directory
   - You tried to create venv: `perception_models\` (same name!)
   - This causes confusion and potential conflicts

## Quick Fix

**Just use conda** (which you already have set up):

```powershell
conda activate perception_models
cd perception_models
```

That's it! No need for venv if conda is working.
