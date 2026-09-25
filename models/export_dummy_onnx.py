"""
models/export_dummy_onnx.py
Export a base (ImageNet-pretrained, NOT fine-tuned) MobileNetV3-Small
to ONNX so you can test the full pipeline before training on your dataset.

This gives you a real, runnable ONNX model immediately. Predictions will be
random on aerospace images (ImageNet classes, not defect classes), but the
pipeline plumbing — preprocessing → CNN → FIS → triage — will all run correctly.

Run:
  python models/export_dummy_onnx.py

Output:
  models/checkpoints/mobilenetv3_aero.onnx  (~10 MB)
"""

import torch
import torchvision.models as models
from pathlib import Path

CHECKPOINT_DIR = Path("models/checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = CHECKPOINT_DIR / "mobilenetv3_aero.onnx"

# ---- NOTE: For testing we use 2 output classes (benign=0, defect=1)
# so the pipeline's softmax[1] convention works correctly.
NUM_CLASSES = 2

print("Loading MobileNetV3-Small (ImageNet pretrained)...")
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)

# Replace classifier head with a 2-class head (random weights — fine for pipeline testing)
import torch.nn as nn
in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
model.eval()

print("Exporting to ONNX...")
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    str(OUTPUT_PATH),
    input_names=["image"],
    output_names=["logits"],
    dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    opset_version=17,
    verbose=False,
)

size_mb = round(OUTPUT_PATH.stat().st_size / 1e6, 2)
print(f"✅ ONNX model saved: {OUTPUT_PATH} ({size_mb} MB)")
print(f"\nNOTE: This is an ImageNet-pretrained model with a random 2-class head.")
print(f"      Predictions are NOT meaningful yet — but the pipeline will run end-to-end.")
print(f"      Replace with your trained model after running: python models/train_mobilenetv3.py")

