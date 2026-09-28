# ============================================================
# Neuro-Fuzzy Aero-Inspector — Project-Root Environment
# Loaded by api/main.py (python-dotenv) for the FastAPI server
# ============================================================

# ONNX model to use for inference
# Options:
#   mobilenetv3_aircraft.onnx  ← Aircraft surface dataset (ACTIVE)
#   mobilenetv3_aero.onnx      ← Legacy generic model
ONNX_MODEL_PATH=models/checkpoints/mobilenetv3_aircraft.onnx
