"""
SAM Segmenter — Segment Anything Model integration (MobileSAM + SAM2).

Provides point-prompt segmentation for the spatial grounding pipeline.
Given a user click (x, y) on an image, SAM produces a precise segment mask
which is then extended using depth correlation.

Backends (set via SAM_BACKEND environment variable):
    "mobile_sam" (default) — MobileSAM (~10MB, ~10ms per prompt)
        pip install git+https://github.com/ChaoningZhang/MobileSAM.git
        Checkpoint: models/mobile_sam.pt

    "sam2" — Meta SAM 2.1 Hiera (~300MB, higher quality)
        pip install -e .  (from cloned facebookresearch/sam2 repo)
        Checkpoint: auto-downloaded from HuggingFace
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ── Backend selection ─────────────────────────────────────────────
SAM_BACKEND = os.getenv("SAM_BACKEND", "mobile_sam")  # "mobile_sam" | "sam2"

# Lazy-loaded predictor (shared across calls)
_SAM_PREDICTOR = None


def get_sam_predictor(
    checkpoint_path: str = None,
    device: str = "cuda",
):
    """
    Lazy-load the configured SAM backend.

    Returns a predictor with .set_image() and .predict() methods.
    Backend is selected via SAM_BACKEND env var ("mobile_sam" or "sam2").
    """
    global _SAM_PREDICTOR

    if _SAM_PREDICTOR is not None:
        return _SAM_PREDICTOR

    if SAM_BACKEND == "sam2":
        _SAM_PREDICTOR = _load_sam2(device)
    else:
        _SAM_PREDICTOR = _load_mobile_sam(checkpoint_path, device)

    return _SAM_PREDICTOR


def _load_mobile_sam(checkpoint_path: str = None, device: str = "cuda"):
    """Load MobileSAM (default, lightweight backend)."""
    from mobile_sam import sam_model_registry, SamPredictor

    if checkpoint_path is None:
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        checkpoint_path = os.path.join(models_dir, "mobile_sam.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"MobileSAM checkpoint not found at {checkpoint_path}. "
            f"Download from https://github.com/ChaoningZhang/MobileSAM "
            f"and place mobile_sam.pt in the models/ directory."
        )

    print(f"Loading MobileSAM from {checkpoint_path}...")
    model = sam_model_registry["vit_t"](checkpoint=checkpoint_path)
    model.to(device=device)
    model.eval()

    predictor = SamPredictor(model)
    print("✓ MobileSAM loaded successfully.")
    return predictor


def _load_sam2(device: str = "cuda"):
    """
    Load SAM 2.1 from HuggingFace (facebook/sam2.1-hiera-small).

    SAM2 uses a different API so we wrap it to match MobileSAM's interface.
    """
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError:
        raise ImportError(
            "SAM2 is not installed. Install with:\n"
            "  git clone https://github.com/facebookresearch/sam2.git\n"
            "  cd sam2 && pip install -e .\n"
            "Or set SAM_BACKEND=mobile_sam to use MobileSAM instead."
        )

    print("Loading SAM 2.1 (facebook/sam2.1-hiera-small)...")
    predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-small")
    print("✓ SAM 2.1 loaded successfully.")
    return predictor


def segment_at_point(
    image: Image.Image,
    point_x: int,
    point_y: int,
    device: str = "cuda",
) -> np.ndarray:
    """
    Segment the region at a clicked point using MobileSAM.
    
    Args:
        image: PIL image
        point_x: X coordinate of the click
        point_y: Y coordinate of the click
        device: Device for inference
        
    Returns:
        Binary mask [H, W] as numpy array (1 = selected segment, 0 = background)
    """
    predictor = get_sam_predictor(device=device)
    
    # Convert PIL to numpy RGB
    image_np = np.array(image.convert("RGB"))
    
    # Set the image (SAM encodes it internally)
    predictor.set_image(image_np)
    
    # Point prompt: foreground point at click location
    input_point = np.array([[point_x, point_y]])
    input_label = np.array([1])  # 1 = foreground
    
    # Predict with multimask_output=True to get 3 masks at different granularities
    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )
    
    # Pick the mask with the highest confidence score
    best_idx = np.argmax(scores)
    best_mask = masks[best_idx].astype(np.float32)  # [H, W], binary {0, 1}
    
    print(f"[MobileSAM] Segmented at ({point_x}, {point_y}) — "
          f"mask coverage: {best_mask.mean():.1%}, score: {scores[best_idx]:.3f}")
    
    return best_mask


def depth_extended_mask(
    sam_mask: np.ndarray,
    depth_map: np.ndarray,
    depth_threshold: float = 0.1,
    blend_factor: float = 0.5,
) -> np.ndarray:
    """
    Extend a SAM segment mask to include all regions at similar depth.
    
    This is the key novelty: clicking one object in the background
    automatically selects ALL objects at similar depth. The depth map
    provides scene-relative information — no hardcoded depth zones needed.
    
    The final mask is: SAM_mask ∪ (depth_similar_mask × blend_factor)
    This ensures the clicked segment is always fully selected, while
    depth-similar regions get a softer (blended) selection.
    
    Args:
        sam_mask: Binary SAM segment [H, W], {0, 1}
        depth_map: Normalized depth map [H, W], [0, 1] (1=close, 0=far)
        depth_threshold: How much depth variation to include (relative)
        blend_factor: How strongly to include depth-extended regions (0-1)
        
    Returns:
        Extended soft mask [H, W], range [0, 1]
    """
    # Compute the depth statistics of the SAM segment
    segment_depths = depth_map[sam_mask > 0.5]
    
    if len(segment_depths) == 0:
        return sam_mask
    
    # Depth range of the selected segment
    d_median = np.median(segment_depths)
    d_std = np.std(segment_depths)
    
    # Adaptive threshold based on segment's own depth variation
    # If the segment spans a wide depth range, use a wider threshold
    effective_threshold = max(depth_threshold, d_std * 2.0)
    
    # Find all pixels at similar depth (soft gaussian membership)
    depth_distance = np.abs(depth_map - d_median)
    depth_similarity = np.exp(-(depth_distance / (effective_threshold + 1e-6)) ** 2)
    
    # 1. Dilate the mask to pad the inner core
    # A 3x3 or 5x5 max pool acts as a spatial dilation
    sam_mask_tensor = torch.from_numpy(sam_mask).unsqueeze(0).unsqueeze(0)
    dilation_kernel_size = 5 # Adjust based on how thick the unedited rim is
    padding = dilation_kernel_size // 2
    dilated_tensor = F.max_pool2d(sam_mask_tensor, kernel_size=dilation_kernel_size, stride=1, padding=padding)
    dilated_mask = dilated_tensor.squeeze(0).squeeze(0).numpy()
    
    # Combine: SAM mask (hard) + depth-extended (soft)
    # The SAM segment is always fully included (weight 1.0)
    # Depth-similar regions are added with blend_factor intensity
    combined = np.maximum(dilated_mask, depth_similarity * blend_factor)
    combined = np.clip(combined, 0.0, 1.0).astype(np.float32)
    
    coverage_sam = sam_mask.mean()
    coverage_extended = combined.mean()
    print(f"[Depth Extension] SAM: {coverage_sam:.1%} → Extended: {coverage_extended:.1%} "
          f"(depth median={d_median:.2f}, threshold={effective_threshold:.2f})")
    
    return combined
