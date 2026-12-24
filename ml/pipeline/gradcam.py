"""
pipeline/gradcam.py
Grad-CAM overlay generation for Neuro-Fuzzy Aero-Inspector.

Produces a heatmap overlay showing which image regions the CNN attended to,
color-coded by triage label. Used in the Streamlit dashboard for explainability.

For the hackathon POC, we provide both:
  1. A fast Laplacian-based approximation (works without PyTorch, for ONNX deploy)
  2. A proper Grad-CAM implementation (requires PyTorch model)
"""

from __future__ import annotations

import cv2
import numpy as np


TRIAGE_COLORS = {
    "GREEN": (0, 200, 0),
    "YELLOW": (0, 200, 255),
    "RED": (0, 0, 220),
}

TRIAGE_EMOJI = {
    "GREEN": "AUTO-CLEAR",
    "YELLOW": "HUMAN REVIEW",
    "RED": "ESCALATE NOW",
}


# --------------------------------------------------------------------------- #
# Fast approximation (ONNX-compatible, no autograd needed)                   #
# --------------------------------------------------------------------------- #

def laplacian_heatmap_overlay(img_bgr: np.ndarray, triage_label: str) -> np.ndarray:
    """
    Generate a heatmap overlay using Laplacian edge magnitude as a proxy for
    CNN saliency. Fast and works without PyTorch / autograd.
    
    Suitable for demo purposes — highlights crack-like sharp edges in red/yellow.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))

    # Normalize and apply colormap
    lap_norm = (lap / (lap.max() + 1e-8) * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(lap_norm, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_bgr, 0.55, heatmap, 0.45, 0)

    # Triage label banner
    _add_triage_banner(overlay, triage_label)
    return overlay


# --------------------------------------------------------------------------- #
# PyTorch Grad-CAM (proper implementation, used when PyTorch model is loaded) #
# --------------------------------------------------------------------------- #

def pytorch_gradcam_overlay(
    img_bgr: np.ndarray,
    model,
    triage_label: str,
    target_class: int = 1,
    target_layer_name: str = "features.16",
) -> np.ndarray:
    """
    Proper Grad-CAM using PyTorch autograd hooks on the last conv layer.
    
    Args:
        img_bgr: Input image in BGR format (OpenCV)
        model: PyTorch MobileNetV3 model (eval mode)
        triage_label: Triage decision for banner display
        target_class: Class index for gradient computation (1 = defect)
        target_layer_name: Name of the target layer in the model
    
    Returns:
        Annotated BGR image with Grad-CAM heatmap overlay
    """
    import torch
    import torch.nn.functional as F

    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    h, w = img_bgr.shape[:2]

    # Preprocess
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_norm = (img_rgb - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float()
    tensor.requires_grad_(True)

    # Hook setup
    activations = {}
    gradients = {}

    def forward_hook(module, input, output):
        activations["feat"] = output.detach()

    def backward_hook(module, grad_in, grad_out):
        gradients["grad"] = grad_out[0].detach()

    # Find and attach hooks to target layer
    target_layer = None
    for name, module in model.named_modules():
        if name == target_layer_name:
            target_layer = module
            break

    if target_layer is None:
        # Fallback: use last Conv2d layer
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module
        if target_layer is None:
            return laplacian_heatmap_overlay(img_bgr, triage_label)

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        output = model(tensor)
        score = output[0, target_class]
        model.zero_grad()
        score.backward()

        # Compute Grad-CAM
        grads = gradients["grad"]           # (1, C, H, W)
        acts = activations["feat"]          # (1, C, H, W)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # Global average pool
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    # Resize CAM to image size
    cam_resized = cv2.resize(cam, (w, h))
    cam_uint8 = (cam_resized * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_bgr, 0.55, heatmap, 0.45, 0)
    _add_triage_banner(overlay, triage_label)
    return overlay


# --------------------------------------------------------------------------- #
# Banner utility                                                              #
# --------------------------------------------------------------------------- #

def _add_triage_banner(img: np.ndarray, triage_label: str):
    """Mutates img in place — adds a colored status banner at the top."""
    h, w = img.shape[:2]
    color = TRIAGE_COLORS.get(triage_label, (128, 128, 128))
    status = TRIAGE_EMOJI.get(triage_label, triage_label)
    cv2.rectangle(img, (0, 0), (w, 42), color, -1)
    cv2.putText(img, f"▶ {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #

def apply_gradcam_overlay(
    img_bgr: np.ndarray,
    triage_label: str,
    model=None,
) -> np.ndarray:
    """
    Apply Grad-CAM overlay. Uses proper Grad-CAM if PyTorch model is provided,
    otherwise falls back to Laplacian approximation.
    """
    if model is not None:
        try:
            return pytorch_gradcam_overlay(img_bgr, model, triage_label)
        except Exception:
            pass
    return laplacian_heatmap_overlay(img_bgr, triage_label)

