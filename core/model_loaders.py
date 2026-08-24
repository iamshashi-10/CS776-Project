"""
Model Loaders — Depth-Aware Relighting only.
Provides on-demand loading of the Depth-Anything V2 ONNX model.
"""

import os

# NumPy 2.0 compatibility shim (needed by some transitive deps)
import numpy as np
if not hasattr(np, 'sctypes'):
    np.sctypes = {
        'int': [np.int8, np.int16, np.int32, np.int64],
        'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
        'float': [np.float16, np.float32, np.float64],
        'complex': [np.complex64, np.complex128],
        'others': [bool, object, str, bytes]
    }

from config import DEPTH_ONNX_MODEL_PATH, DEVICE

# Global ONNX session (lazy-loaded)
DEPTH_MODEL = None
DEPTH_PROCESSOR = None  # Not used for ONNX, kept for API compatibility


def get_depth_model():
    """Loads depth estimation ONNX model on demand."""
    global DEPTH_MODEL, DEPTH_PROCESSOR

    if DEPTH_MODEL is None:
        print("... loading depth estimation ONNX model ...")
        try:
            import onnxruntime as ort
        except ImportError:
            raise RuntimeError(
                "onnxruntime is required for depth estimation. "
                "Install with: pip install onnxruntime"
            )

        onnx_model_path = os.path.abspath(DEPTH_ONNX_MODEL_PATH)

        if not os.path.exists(onnx_model_path):
            raise FileNotFoundError(f"Depth ONNX model not found at {onnx_model_path}")

        available_providers = ort.get_available_providers()
        if DEVICE == "cuda" and "CUDAExecutionProvider" in available_providers:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            print("... using CUDA provider for depth model")
        else:
            providers = ["CPUExecutionProvider"]
            print("... using CPU provider for depth model")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.enable_mem_pattern = False

        try:
            DEPTH_MODEL = ort.InferenceSession(
                onnx_model_path,
                sess_options=sess_options,
                providers=providers
            )
        except Exception as load_error:
            error_str = str(load_error)
            if ".data" in error_str or "external data" in error_str.lower():
                print("... external data file issue detected, loading model as bytes...")
                with open(onnx_model_path, 'rb') as f:
                    model_bytes = f.read()
                DEPTH_MODEL = ort.InferenceSession(
                    model_bytes,
                    sess_options=sess_options,
                    providers=providers
                )
                print("... model loaded successfully from bytes")
            else:
                raise load_error

        input_names = [inp.name for inp in DEPTH_MODEL.get_inputs()]
        output_names = [out.name for out in DEPTH_MODEL.get_outputs()]
        print(f"... depth ONNX model loaded - inputs: {input_names}, outputs: {output_names}")
        DEPTH_PROCESSOR = None  # ONNX doesn't need a HF processor

    return DEPTH_PROCESSOR, DEPTH_MODEL
