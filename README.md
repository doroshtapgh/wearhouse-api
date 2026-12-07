# Wearhouse API
API Server programmed for Wearhouse group project.

# Setup
## Download RMBG-1.4
```
mkdir models
Invoke-WebRequest "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx" -OutFile models\rmbg-1.4-int8.onnx
```

## Export FashionCLIP via Python
```
python -m venv .venv-export
.\.venv-export\Scripts\Activate.ps1
(OR ./.venv-export/Scripts/activate for Linux)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers onnx onnxruntime pillow
```

## Run the export script
```
python scripts/export_fashion_clip.py
```
- Both files shall print shape (1, 512)
- the fp32 cosine shall be about 1.0000. The int8 should be above ~0.98
- if int8 comes out much lower, use the fp32 file (the larger one) instead

