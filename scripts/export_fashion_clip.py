"""One-time export of FashionCLIP's image encoder to ONNX (fp32 + int8)."""
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import CLIPVisionModelWithProjection

MODEL_ID = "patrickjohncyh/fashion-clip"
FP32 = "models/fashion-clip-vision.onnx"
INT8 = "models/fashion-clip-vision-int8.onnx"


class ImageEncoder(torch.nn.Module):
    """Returns only the 512-number image embedding, nothing else."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).image_embeds


model = CLIPVisionModelWithProjection.from_pretrained(MODEL_ID).eval()
encoder = ImageEncoder(model).eval()
dummy = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    encoder, (dummy,), FP32,
    input_names=["pixel_values"], output_names=["image_embeds"],
    dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
    opset_version=17,
    dynamo=False,  # classic exporter; remove this line if your torch version rejects it
)
quantize_dynamic(FP32, INT8, weight_type=QuantType.QUInt8)

# Check: the ONNX models must give (almost) the same vectors as PyTorch.
with torch.no_grad():
    expected = encoder(dummy).numpy()
for path in (FP32, INT8):
    got = ort.InferenceSession(path).run(None, {"pixel_values": dummy.numpy()})[0]
    cos = float(np.dot(expected[0], got[0]) / (np.linalg.norm(expected[0]) * np.linalg.norm(got[0])))
    print(f"{path}: shape {got.shape}, cosine vs PyTorch = {cos:.4f}")

