"""
VLM Spatial Grounding — Depth-Conditioned Editing Masks from SmolVLM.

This module bridges vision-language understanding with depth geometry to create
spatially-grounded editing masks. When a user says "make the background foggy",
SmolVLM identifies what spatial zone the edit targets, and the depth map provides
the geometric grounding to build a precise mask.

The mask is then used in CosXL's denoising loop via latent-space blending, so
the edit only affects the targeted region while preserving the rest of the image.

Architecture:
    1. Parse edit instruction → ask SmolVLM which depth zone is relevant
    2. SmolVLM responds with: foreground / midground / background / sky / everywhere
    3. Map the zone label to a soft depth mask using the estimated depth map
    4. Gaussian-blur the mask edges for seamless blending
    5. Downscale mask to latent resolution for use in denoising loop

This is the core novelty contribution — cross-modal spatial grounding
(language × depth × diffusion) for instruction-based image editing.
"""

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F


# ============================================================
# Depth Zone Definitions
# ============================================================

# Depth maps are normalized [0, 1] where:
#   0.0 = farthest (sky, distant mountains)
#   1.0 = closest (foreground objects)
# (This follows your depth_estimator.py convention: "Invert so closer objects have higher values")

DEPTH_ZONES = {
    "background": {"min": 0.0, "max": 0.35, "description": "Far away objects, sky, distant landscape"},
    "midground":  {"min": 0.25, "max": 0.65, "description": "Middle distance objects"},
    "foreground": {"min": 0.55, "max": 1.0, "description": "Close objects, things near the camera"},
    "sky":        {"min": 0.0, "max": 0.15, "description": "Sky, very far background"},
    "everywhere": {"min": 0.0, "max": 1.0, "description": "The entire image"},
}

# SmolVLM prompt template for spatial zone classification
ZONE_CLASSIFICATION_PROMPT = """Look at this image. I want to edit it with this instruction: "{edit_instruction}"

Which spatial depth zone does this edit primarily target? Choose exactly one:
- background (far away things: sky, distant mountains, horizon)
- midground (middle distance objects)  
- foreground (close objects near the camera)
- sky (only the sky area)
- everywhere (the entire image equally)

Answer with just one word: background, midground, foreground, sky, or everywhere."""


# ============================================================
# Core Functions
# ============================================================

def classify_edit_zone(
    image: Image.Image,
    edit_instruction: str,
    smol_model,
    smol_processor,
) -> str:
    """
    Use SmolVLM to classify which depth zone an edit instruction targets.
    
    Args:
        image: The input image (PIL)
        edit_instruction: The user's edit instruction, e.g. "make the background foggy"
        smol_model: Loaded SmolVLM model
        smol_processor: SmolVLM processor
        
    Returns:
        Zone label: one of "background", "midground", "foreground", "sky", "everywhere"
    """
    # Disabled autonomous pipeline as requested by user.
    # We bypass semantic keyword matching and VLM processing, always returning 'everywhere'.
    # This forces the user to rely on manual Click-to-Mask if they want spatial grounding.
    print(f"[Spatial Grounding] Autonomous pipeline disabled by user. Defaulting to 'everywhere'.")
    return "everywhere"


def depth_to_mask(
    depth_map: np.ndarray,
    zone: str,
    blur_radius: int = 15,
    softness: float = 8.0,
) -> np.ndarray:
    """
    Convert a depth map into a soft editing mask for a given spatial zone.
    
    Uses a sigmoid-based soft thresholding (not hard binary) to create smooth
    transitions at zone boundaries, preventing visible seams in the final edit.
    
    Args:
        depth_map: Normalized depth map [H, W], range [0, 1] (1=close, 0=far)
        zone: Zone label from classify_edit_zone()
        blur_radius: Gaussian blur radius for mask edge softening
        softness: Controls the sigmoid steepness (lower = softer transitions)
        
    Returns:
        Soft mask [H, W], range [0, 1] where 1 = fully edit, 0 = preserve original
    """
    if zone == "everywhere":
        return np.ones_like(depth_map, dtype=np.float32)
    
    zone_info = DEPTH_ZONES.get(zone, DEPTH_ZONES["everywhere"])
    z_min = zone_info["min"]
    z_max = zone_info["max"]
    
    # Center and half-width of the zone
    center = (z_min + z_max) / 2.0
    half_width = (z_max - z_min) / 2.0
    
    # Soft membership function: smooth bell curve centered on the zone
    # Using exp(-((d - center) / half_width)^2 * softness)
    distance_from_center = (depth_map - center) / (half_width + 1e-6)
    mask = np.exp(-(distance_from_center ** 2) * softness / 2.0)
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    
    # Gaussian blur for smooth edges
    if blur_radius > 0:
        mask_pil = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        mask = np.array(mask_pil).astype(np.float32) / 255.0
    
    return mask


def mask_to_latent_mask(
    mask: np.ndarray,
    latent_height: int,
    latent_width: int,
) -> torch.Tensor:
    """
    Downscale a pixel-space mask to latent space dimensions.
    
    CosXL operates in latent space (typically 1/8 of pixel resolution).
    We need the mask at the same resolution as the latents for blending.
    
    Args:
        mask: Pixel-space mask [H, W], range [0, 1]
        latent_height: Height of the latent tensor
        latent_width: Width of the latent tensor
        
    Returns:
        Latent-space mask tensor [1, 1, latent_H, latent_W]
    """
    # Convert to tensor [1, 1, H, W]
    mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)
    
    # Bilinear interpolation to latent resolution
    latent_mask = F.interpolate(
        mask_tensor, 
        size=(latent_height, latent_width), 
        mode='bilinear', 
        align_corners=False
    )
    
    return latent_mask


def estimate_depth_from_pil(image: Image.Image) -> np.ndarray:
    """
    Estimate depth from a PIL image (wrapper around existing depth estimator).
    
    Saves to a temp file since the existing estimator expects a path.
    
    Args:
        image: PIL image
        
    Returns:
        Depth map [H, W], normalized [0, 1] (1=close, 0=far)
    """
    import tempfile
    import os
    
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        temp_path = f.name
        image.save(temp_path)
    
    try:
        from utils.depth_estimator import estimate_depth
        depth_map = estimate_depth(temp_path, use_cache=False)
        return depth_map
    finally:
        os.unlink(temp_path)


def generate_editing_mask(
    image: Image.Image,
    edit_instruction: str,
    smol_model,
    smol_processor,
    latent_height: int = None,
    latent_width: int = None,
    blur_radius: int = 15,
    vae_scale_factor: int = 8,
) -> dict:
    """
    Full pipeline: image + edit instruction → spatially-grounded editing mask.
    
    This is the main entry point that combines VLM understanding + depth estimation
    to produce an editing mask for use in CosXL's denoising loop.
    
    Args:
        image: Input PIL image
        edit_instruction: User's edit instruction
        smol_model: Loaded SmolVLM model
        smol_processor: SmolVLM processor
        latent_height: Height of latent tensor (if None, computed from image)
        latent_width: Width of latent tensor (if None, computed from image)
        blur_radius: Blur radius for mask softening
        vae_scale_factor: VAE downscale factor (typically 8 for SDXL)
        
    Returns:
        Dictionary with:
            - 'zone': detected zone label
            - 'pixel_mask': [H, W] numpy array, range [0, 1]
            - 'latent_mask': [1, 1, lH, lW] torch tensor, range [0, 1] 
            - 'mask_preview': PIL Image for UI display
    """
    print(f"[Spatial Grounding] Instruction: '{edit_instruction}'")
    
    # Step 1: Classify which zone this edit targets
    zone = classify_edit_zone(image, edit_instruction, smol_model, smol_processor)
    print(f"[Spatial Grounding] Detected zone: {zone}")
    
    if zone == "everywhere":
        # No masking needed — return all-ones
        w, h = image.size
        pixel_mask = np.ones((h, w), dtype=np.float32)
        
        if latent_height is None:
            latent_height = h // vae_scale_factor
        if latent_width is None:
            latent_width = w // vae_scale_factor
            
        latent_mask = torch.ones(1, 1, latent_height, latent_width)
        mask_preview = Image.fromarray(np.ones((h, w), dtype=np.uint8) * 255, mode='L')
        
        return {
            'zone': zone,
            'pixel_mask': pixel_mask,
            'latent_mask': latent_mask,
            'mask_preview': mask_preview,
        }
    
    # Step 2: Estimate depth
    print(f"[Spatial Grounding] Estimating depth...")
    depth_map = estimate_depth_from_pil(image)
    print(f"[Spatial Grounding] Depth map: shape={depth_map.shape}, range=[{depth_map.min():.2f}, {depth_map.max():.2f}]")
    
    # Step 3: Build soft mask from depth + zone
    pixel_mask = depth_to_mask(depth_map, zone, blur_radius=blur_radius)
    print(f"[Spatial Grounding] Mask coverage: {pixel_mask.mean():.1%} of image")
    
    # Step 4: Downscale to latent resolution
    w, h = image.size
    if latent_height is None:
        latent_height = h // vae_scale_factor
    if latent_width is None:
        latent_width = w // vae_scale_factor
    
    latent_mask = mask_to_latent_mask(pixel_mask, latent_height, latent_width)
    
    # Step 5: Create preview for UI
    mask_preview = Image.fromarray((pixel_mask * 255).astype(np.uint8), mode='L')
    
    return {
        'zone': zone,
        'pixel_mask': pixel_mask,
        'latent_mask': latent_mask,
        'mask_preview': mask_preview,
    }


def generate_click_mask(
    image: Image.Image,
    click_x: int,
    click_y: int,
    depth_extend: bool = True,
    depth_threshold: float = 0.1,
    depth_blend: float = 0.5,
    blur_radius: int = 10,
    latent_height: int = None,
    latent_width: int = None,
    vae_scale_factor: int = 8,
) -> dict:
    """
    Click-to-mask pipeline: user click → MobileSAM segment → depth extension.
    
    This is the manual mode for spatial grounding. The user clicks on the region
    they want to edit, MobileSAM provides a precise segment, and the depth map
    extends the selection to all objects at similar depth.
    
    This is the NOVEL contribution: depth-correlated region propagation.
    Clicking one tree in the background selects ALL background objects.
    
    Args:
        image: Input PIL image
        click_x: X coordinate of user click
        click_y: Y coordinate of user click
        depth_extend: Whether to extend the mask using depth correlation
        depth_threshold: Depth similarity threshold for extension
        depth_blend: Blend factor for depth-extended regions (0 = SAM only, 1 = full depth extension)
        blur_radius: Gaussian blur for mask edge softening
        latent_height: Latent space height (computed from image if None)
        latent_width: Latent space width (computed from image if None)
        vae_scale_factor: VAE downscale factor (8 for SDXL)
        
    Returns:
        Dictionary with zone, pixel_mask, latent_mask, mask_preview
    """
    from core.mobile_sam_segmenter import segment_at_point, depth_extended_mask
    
    w, h = image.size
    print(f"\n[Click-to-Mask] Click at ({click_x}, {click_y}) on {w}×{h} image")
    
    # Step 1: MobileSAM segmentation at the click point
    sam_mask = segment_at_point(image, click_x, click_y)
    
    # Step 2: Depth-based extension (the novel part)
    if depth_extend:
        print(f"[Click-to-Mask] Estimating depth for extension...")
        depth_map = estimate_depth_from_pil(image)
        
        pixel_mask = depth_extended_mask(
            sam_mask=sam_mask,
            depth_map=depth_map,
            depth_threshold=depth_threshold,
            blend_factor=depth_blend,
        )
    else:
        pixel_mask = sam_mask
    
    # Step 3: Blur edges for smooth blending
    if blur_radius > 0:
        mask_pil = Image.fromarray((pixel_mask * 255).astype(np.uint8), mode='L')
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        pixel_mask = np.array(mask_pil).astype(np.float32) / 255.0
    
    print(f"[Click-to-Mask] Final mask coverage: {pixel_mask.mean():.1%}")
    
    # Step 4: Downscale to latent resolution
    if latent_height is None:
        latent_height = h // vae_scale_factor
    if latent_width is None:
        latent_width = w // vae_scale_factor
    
    latent_mask = mask_to_latent_mask(pixel_mask, latent_height, latent_width)
    
    # Step 5: Create preview
    mask_preview = Image.fromarray((pixel_mask * 255).astype(np.uint8), mode='L')
    
    return {
        'zone': 'click',
        'pixel_mask': pixel_mask,
        'latent_mask': latent_mask,
        'mask_preview': mask_preview,
    }

