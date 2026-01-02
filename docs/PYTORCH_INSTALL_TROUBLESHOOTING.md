# PyTorch Installation Troubleshooting

## Error: Connection Reset During Download

**Error:** `ConnectionResetError: [WinError 10054] An existing connection was forcibly closed by the remote host`

**What happened:**
- PyTorch was downloading (2.5GB file)
- Got to 2.3/2.5 GB (92% complete)
- Connection was dropped/reset
- Download failed

## Solutions (Try in Order)

### Solution 1: Retry the Download (Easiest)

pip usually resumes partial downloads. Just run the command again:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**Why this works:** pip caches partial downloads and will resume from where it left off.

### Solution 2: Increase Timeout and Retries

```powershell
pip install --timeout=1000 --retries=5 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**What this does:**
- `--timeout=1000`: Wait up to 1000 seconds per request (default is usually 15)
- `--retries=5`: Retry up to 5 times if connection fails

### Solution 3: Install Packages One at a Time

Sometimes installing separately helps:

```powershell
# Install torch first
pip install --timeout=1000 torch --index-url https://download.pytorch.org/whl/cu124

# Then torchvision
pip install --timeout=1000 torchvision --index-url https://download.pytorch.org/whl/cu124

# Then torchaudio
pip install --timeout=1000 torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Solution 4: Use a Different Network

If you're on WiFi:
- Try a wired connection (more stable)
- Move closer to router
- Try a different network (mobile hotspot, etc.)

### Solution 5: Disable Antivirus/Firewall Temporarily

Sometimes security software interferes with large downloads:

1. Temporarily disable Windows Defender/Firewall
2. Try the download again
3. Re-enable after installation

**Warning:** Only do this if you trust the source (PyTorch official site is safe)

### Solution 6: Use pip with Trusted Host

Sometimes SSL issues cause problems:

```powershell
pip install --trusted-host download.pytorch.org torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Solution 7: Download Manually (Last Resort)

If all else fails, download the wheel file manually:

1. **Find the download URL:**
   - The URL was: `https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp313-cp313-win_amd64.whl`
   - Copy this URL

2. **Download with browser or wget:**
   ```powershell
   # Using PowerShell
   Invoke-WebRequest -Uri "https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp313-cp313-win_amd64.whl" -OutFile "torch.whl"
   ```

3. **Install from local file:**
   ```powershell
   pip install torch.whl
   pip install torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   ```

## Recommended Approach

**Try this sequence:**

```powershell
# 1. Clear pip cache (optional, but can help)
pip cache purge

# 2. Retry with increased timeout
pip install --timeout=1000 --retries=5 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. If that fails, try one at a time
pip install --timeout=1000 torch --index-url https://download.pytorch.org/whl/cu124
pip install --timeout=1000 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --timeout=1000 torchaudio --index-url https://download.pytorch.org/whl/cu124
```

## Check Your Connection

Before retrying, check your internet:

```powershell
# Test connection to PyTorch servers
Test-NetConnection download.pytorch.org -Port 443

# Check download speed
# Visit: https://www.speedtest.net/
```

## Alternative: Use CPU-Only Version (For Testing)

If you just want to test the code without GPU:

```powershell
# CPU-only version is much smaller (~200MB vs 2.5GB)
pip install torch torchvision torchaudio

# This will work, but no GPU acceleration
# You can install CUDA version later
```

## Why This Happens

1. **Large file size:** 2.5GB is a big download
2. **Network instability:** WiFi drops, router issues
3. **Timeout:** Default pip timeout might be too short
4. **Server-side:** PyTorch servers might be busy
5. **Firewall/Proxy:** Corporate networks often block large downloads

## Prevention Tips

1. **Use stable connection:** Wired > WiFi > Mobile
2. **Download during off-peak hours:** Less server load
3. **Use download manager:** For manual downloads
4. **Check disk space:** Ensure you have enough free space
5. **Close other downloads:** Free up bandwidth

## After Successful Installation

Once PyTorch installs successfully:

```powershell
# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# If CUDA is False but you have GPU:
# - Check CUDA drivers: nvidia-smi
# - You might need to install CUDA toolkit separately
```

## Still Having Issues?

If nothing works:
1. Check PyTorch installation page: https://pytorch.org/get-started/locally/
2. Try different CUDA version (cu118, cu121, etc.)
3. Use conda instead: `conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia`
4. Ask on PyTorch forums: https://discuss.pytorch.org/
