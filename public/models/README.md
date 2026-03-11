# 🧠 LaMa ONNX Model Setup

## Download the Model

The LaMa AI inpainting model needs to be downloaded separately (~208 MB).

### Option 1: Direct Download (Recommended)
Download from Hugging Face and place in `public/models/`:

```
https://huggingface.co/nicjac/lama-onnx/resolve/main/lama_fp32.onnx
```

Save as: `public/models/lama_fp32.onnx`

### Option 2: Using curl
```bash
curl -L -o public/models/lama_fp32.onnx https://huggingface.co/nicjac/lama-onnx/resolve/main/lama_fp32.onnx
```

### Option 3: Using PowerShell
```powershell
Invoke-WebRequest -Uri "https://huggingface.co/nicjac/lama-onnx/resolve/main/lama_fp32.onnx" -OutFile "public/models/lama_fp32.onnx"
```

## Verify
After downloading, you should have:
```
public/
  models/
    lama_fp32.onnx  (~208 MB)
```

## How It Works
- The model is loaded on-demand when user selects "🧠 AI LaMa" mode
- First run downloads/caches the model from `public/models/`
- Uses ONNX Runtime Web (WebGPU/WASM) for inference
- Images are resized to 512×512 for model input, then composited back at original resolution
- For videos, it falls back to FFmpeg delogo filter (LaMa is too slow for frame-by-frame)
