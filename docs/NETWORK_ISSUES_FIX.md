# Network Issues: Can't Download Models from Hugging Face

## The Problem

**Error:** `Failed to resolve 'huggingface.co'` or `getaddrinfo failed`

**What it means:**
- Your computer can't reach huggingface.co
- DNS resolution is failing
- Could be: no internet, firewall, VPN, or DNS issues

## Solutions

### Solution 1: Check Internet Connection

```powershell
# Test basic connectivity
ping google.com

# Test Hugging Face specifically
ping huggingface.co

# If these fail, you have a network issue
```

### Solution 2: Check DNS

```powershell
# Try resolving the domain
nslookup huggingface.co

# If this fails, DNS is the problem
```

### Solution 3: Use Without Pretrained Weights (For Testing)

You can create the model structure without downloading weights:

```python
from core.vision_encoder.pe import CLIP

# Create model WITHOUT downloading weights
model = CLIP.from_config("PE-Core-L14-336", pretrained=False)
print("✓ Model structure created (no weights downloaded)")

# This lets you test the code structure
# You'll need weights later for actual inference
```

### Solution 4: Manual Download (If Network Works Later)

If your network works later, the model will download automatically on first use.

Or download manually:
1. Visit: https://huggingface.co/facebook/PE-Core-L14-336
2. Download the `.pt` file
3. Place it in the cache directory

### Solution 5: Use Proxy/VPN Settings

If you're behind a corporate firewall:

```python
import os

# Set proxy if needed
os.environ['HTTP_PROXY'] = 'http://proxy.example.com:8080'
os.environ['HTTPS_PROXY'] = 'http://proxy.example.com:8080'

# Then try loading model
from core.vision_encoder.pe import CLIP
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
```

### Solution 6: Check Firewall/Antivirus

- Windows Firewall might be blocking
- Antivirus might be blocking
- Corporate firewall might be blocking

**Temporarily disable** to test (remember to re-enable!)

## For Now: Test Without Weights

You can still test the code structure:

```python
from core.vision_encoder.pe import CLIP

# Create model without pretrained weights
model = CLIP.from_config("PE-Core-L14-336", pretrained=False)

# Check model structure
print(f"Model created: {type(model)}")
print(f"Image size: {model.image_size}")
print(f"Available configs: {CLIP.available_configs()}")

# You can't do inference without weights, but you can:
# - Study the architecture
# - Understand the code
# - Test imports
```

## When Network Works

Once your network is working, the model will download automatically:

```python
# This will download on first run (if network works)
model = CLIP.from_config("PE-Core-L14-336", pretrained=True)
```

The download happens automatically and caches the weights locally.

## Quick Test

Try this to see if it's just Hugging Face or all internet:

```powershell
# Test general internet
ping 8.8.8.8

# Test DNS
nslookup huggingface.co

# Test HTTPS connection
Test-NetConnection huggingface.co -Port 443
```

## Summary

- **Code is fine** ✅
- **Network/DNS issue** ❌
- **Can test without weights** ✅
- **Will work when network is fixed** ✅

Try the "without pretrained weights" option above to continue learning while you fix the network!
