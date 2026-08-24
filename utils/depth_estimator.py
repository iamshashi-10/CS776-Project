"""
Depth estimation module using depth_anything_v2.

Provides depth estimation functionality with caching support.
"""

import os
from typing import Optional
import numpy as np
from PIL import Image
import cv2

# Cache for depth maps (keyed by image path)
_DEPTH_CACHE: dict[str, np.ndarray] = {}

try:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
except ImportError:
    AutoImageProcessor = None
    AutoModelForDepthEstimation = None


def get_depth_model():
    """
    Loads the depth estimation ONNX model on demand.
    
    Returns:
        Tuple of (processor, model) where processor is None and model is ONNX InferenceSession
        
    Raises:
        RuntimeError: If onnxruntime is not installed or model loading fails
    """
    # This function is now a compatibility wrapper
    # Actual loading is done in core.model_loaders.get_depth_model()
    from core.model_loaders import get_depth_model as _get_depth_model
    return _get_depth_model()


def estimate_depth(image_path: str, use_cache: bool = True) -> np.ndarray:
    """
    Estimates depth map for an image.
    
    Args:
        image_path: Path to the input image
        use_cache: Whether to use cached depth maps if available
        
    Returns:
        Depth map as numpy array (H, W) with normalized depth values (0-1)
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        RuntimeError: If depth estimation fails
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Check cache first
    if use_cache and image_path in _DEPTH_CACHE:
        return _DEPTH_CACHE[image_path].copy()
    
    try:
        processor, session = get_depth_model()  # session is ONNX InferenceSession
        
        # Load image using OpenCV (BGR format) - following reference implementation
        raw_image = cv2.imread(image_path)
        if raw_image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        
        orig_h, orig_w = raw_image.shape[:2]
        
        # Preprocess for Depth Anything V2 ONNX model (following reference implementation)
        input_size = 518  # Default input size for Depth Anything V2
        
        # Resize to input_size x input_size
        image_resized = cv2.resize(raw_image, (input_size, input_size))
        
        # Convert to float and normalize to [0, 1]
        image_normalized = image_resized.astype(np.float32) / 255.0
        
        # Convert BGR to RGB
        image_normalized = cv2.cvtColor(image_normalized, cv2.COLOR_BGR2RGB)
        
        # Convert to CHW format (channels first) and add batch dimension
        input_tensor = np.transpose(image_normalized, (2, 0, 1))  # HWC -> CHW
        input_tensor = np.expand_dims(input_tensor, axis=0)  # Add batch dimension [1, 3, H, W]
        
        # Get input name from model (usually 'image')
        input_details = session.get_inputs()[0]
        input_name = input_details.name
        
        # Get output name dynamically
        output_name = session.get_outputs()[0].name
        
        # Run inference
        outputs = session.run([output_name], {input_name: input_tensor})
        depth = outputs[0].squeeze()  # Remove batch and channel dimensions if present
        
        # Resize back to original size using OpenCV
        depth = cv2.resize(depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        
        # Normalize depth map (following reference: min-max normalization)
        depth_min = depth.min()
        depth_max = depth.max()
        if depth_max > depth_min:
            depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.ones_like(depth) * 0.5
        
        # Invert so closer objects have higher values (standard convention)
        depth_map = 1.0 - depth_normalized
        
        # Cache the result
        if use_cache:
            _DEPTH_CACHE[image_path] = depth_map.copy()
        
        return depth_map
        
    except Exception as e:
        raise RuntimeError(f"Failed to estimate depth: {str(e)}") from e


def get_average_depth_in_region(depth_map: np.ndarray, mask: np.ndarray) -> float:
    """
    Calculates the average depth value within a masked region.
    
    Args:
        depth_map: Depth map array (H, W)
        mask: Binary mask array (H, W) where 1 indicates the region of interest
        
    Returns:
        Average depth value in the masked region (0-1 range)
    """
    if depth_map.shape != mask.shape:
        raise ValueError(f"Depth map shape {depth_map.shape} doesn't match mask shape {mask.shape}")
    
    # Normalize mask to 0-1
    if mask.dtype != np.float32 and mask.dtype != np.float64:
        mask_normalized = (mask > 0).astype(np.float32)
    else:
        mask_normalized = (mask > 0.5).astype(np.float32)
    
    # Calculate weighted average
    masked_depth = depth_map * mask_normalized
    mask_sum = mask_normalized.sum()
    
    if mask_sum > 0:
        avg_depth = masked_depth.sum() / mask_sum
    else:
        # If mask is empty, return middle depth
        avg_depth = 0.5
    
    return float(avg_depth)


def get_depth_at_location(depth_map: np.ndarray, x: int, y: int, radius: int = 5) -> float:
    """
    Gets depth value at a specific location, using a small region for robustness.
    
    Args:
        depth_map: Depth map array (H, W)
        x: X coordinate
        y: Y coordinate
        radius: Radius of the region to average over
        
    Returns:
        Average depth value in the region around (x, y)
    """
    h, w = depth_map.shape
    
    # Clamp coordinates
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    
    # Extract region
    y_min = max(0, y - radius)
    y_max = min(h, y + radius + 1)
    x_min = max(0, x - radius)
    x_max = min(w, x + radius + 1)
    
    region = depth_map[y_min:y_max, x_min:x_max]
    return float(region.mean())


def clear_depth_cache():
    """Clears the depth map cache."""
    global _DEPTH_CACHE
    _DEPTH_CACHE.clear()


def get_cache_size() -> int:
    """Returns the number of cached depth maps."""
    return len(_DEPTH_CACHE)