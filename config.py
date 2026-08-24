"""
Configuration for the Depth-Aware Relighting application.
"""
import os

import torch
# --- Device Configuration ---
DEVICE: str = os.getenv("DEVICE", "cuda")

# --- Model Configuration ---
DEPTH_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_ONNX_MODEL_PATH: str = "./models/depth/depth_anything_v2_vits.onnx"

# --- Depth Estimation ---
DEPTH_CACHE_ENABLED: bool = True

# --- Image Processing ---
MAX_IMAGE_SIZE: int = 1024  # Maximum width or height in pixels
