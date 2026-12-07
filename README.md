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

# Configuration
Settings are read from `config.json` in the folder the server is started from
(`cargo run -- other.json` uses another file). Start from the example:
```
Copy-Item config.example.json config.json
```
- Every field is optional; a missing file or field uses the values in `config.example.json`.
- `bind`: address to listen on. `127.0.0.1:8000` only accepts connections from this computer.
- `apiKey`: when set, every request except `/v1/health` must send it in the `X-Api-Key` header.
- `modelsDir`, `backgroundModel`, `embeddingModel`: where the ONNX files are and the names reported to the app.
  To use the fp32 FashionCLIP file, set `embeddingModel.file` to `fashion-clip-vision.onnx`
  and change `embeddingModel.name` (the app refuses to mix vectors from different models).
- `config.json` is not committed, because it can contain the API key.

# Run
```
cargo run --release
```
The server starts listening immediately and loads the models in the background (a few seconds).
Until then `/v1/health` answers 503 `{"status":"loading"}` and the model endpoints answer `MODELS_LOADING`.
ONNX Runtime is downloaded automatically during the first build.

# Endpoints
| Endpoint | Body | Answer |
|---|---|---|
| `GET /v1/health` | – | `{"status":"ok"}`, or 503 `{"status":"loading"}` |
| `GET /v1/info` | – | API version, model names, vector size and limits |
| `POST /v1/remove-background` | JPEG, PNG or WebP photo (`Content-Type: image/...`) | PNG with a transparent background, cropped to the clothing |
| `POST /v1/embed` | clothing picture, normally the PNG from `remove-background` | `{"model": "...", "vector": [512 numbers]}` with length 1 |
| `POST /v1/score-compatibility` | `{"selected": [{id, type, vector}], "candidates": [...]}` | `{"model": "cosine-v1", "scores": [{id, score}]}` in candidate order |

Errors always look like `{"error": {"code": "...", "message": "..."}}`:
`BAD_REQUEST` (400), `UNAUTHORIZED` (401), `NOT_FOUND` (404), `TOO_LARGE` (413),
`UNSUPPORTED_MEDIA_TYPE` (415), `NO_CLOTHING_FOUND` (422), `INTERNAL` (500), `MODELS_LOADING` (503).

# Tests
```
cargo test
```
The tests above use small fake models. To also run the real models from `models/`:
```
cargo test -- --ignored
```

