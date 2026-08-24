"""
Object Segmenter — VLM-guided object segmentation via SAM.

Given a natural-language object description (e.g. "mountains", "the person",
"red car"), this module:
  1. Asks Gemini Vision to locate the object in the image → (x, y) coordinates
  2. Uses SAM (MobileSAM or SAM2) to segment at that point → precise binary mask
  3. Optionally extends the mask using depth correlation (our novel contribution)
  4. Returns a latent-resolution soft mask ready for CosXL denoising-loop blending

This bridges the gap between the agentic planner's abstract "segment_object"
instruction and the concrete pixel-level masks needed by the diffusion pipeline.
"""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFilter

from core.mobile_sam_segmenter import segment_at_point, depth_extended_mask
from core.vlm_spatial_grounding import (
    estimate_depth_from_pil,
    mask_to_latent_mask,
)


# ============================================================================
# VLM Object Localization Prompt
# ============================================================================

_LOCATE_OBJECT_PROMPT = """Look at this image carefully. I need to find: "{object_name}"

Return the approximate center coordinates of this object as JSON:
{{"x": <float 0.0-1.0>, "y": <float 0.0-1.0>}}

Coordinate system:
  - (0.0, 0.0) = top-left corner
  - (1.0, 1.0) = bottom-right corner
  - (0.5, 0.5) = image center

If there are multiple instances, return the largest or most prominent one.
If the object is not visible in the image, return {{"x": -1, "y": -1}}."""


# ============================================================================
# Main Entry Point
# ============================================================================

def segment_named_object(
    image: Image.Image,
    object_name: str,
    provider,  # BaseLLMProvider — for visual localization
    depth_extend: bool = True,
    depth_threshold: float = 0.1,
    depth_blend: float = 0.5,
    blur_radius: int = 15,
    latent_height: int | None = None,
    latent_width: int | None = None,
    vae_scale_factor: int = 8,
) -> dict:
    """
    Full pipeline: object name → VLM locates → SAM segments → depth extends.

    This is the key function that makes "make the mountains snowy" work:
    the planner says segment_object=mountains, and this function turns
    that into a pixel-precise, depth-aware mask.

    Args:
        image:           Input PIL image.
        object_name:     Natural-language object description ("mountains", "person").
        provider:        LLM provider with multimodal support (for localization).
        depth_extend:    Whether to extend the SAM mask via depth correlation.
        depth_threshold: Depth similarity threshold for extension.
        depth_blend:     Blend factor for depth-extended regions (0-1).
        blur_radius:     Gaussian blur for mask edge softening.
        latent_height:   Height  of latent tensor (computed from image if None).
        latent_width:    Width of latent tensor (computed from image if None).
        vae_scale_factor: VAE downscale factor (8 for SDXL).

    Returns:
        Dictionary with:
            - 'object':       the queried object name
            - 'click_point':  (x, y) normalized coords where the VLM found it
            - 'pixel_mask':   [H, W] numpy array, range [0, 1]
            - 'latent_mask':  [1, 1, lH, lW] torch tensor, range [0, 1]
            - 'mask_preview': PIL Image for display
    """
    w, h = image.size
    print(f"\n[ObjectSegmenter] Locating '{object_name}' in {w}×{h} image...")

    # ── Step 1: Ask Gemini Vision where the object is ─────────────
    click_x, click_y = _locate_object_with_vlm(image, object_name, provider)

    if click_x < 0 or click_y < 0:
        print(f"[ObjectSegmenter] Object '{object_name}' not found — returning full mask")
        return _full_mask_result(image, object_name, latent_height, latent_width, vae_scale_factor)

    # Convert normalized (0-1) coords to pixel coords
    px = int(click_x * w)
    py = int(click_y * h)
    px = max(0, min(px, w - 1))
    py = max(0, min(py, h - 1))
    print(f"[ObjectSegmenter] VLM located '{object_name}' at normalized ({click_x:.2f}, {click_y:.2f}) → pixel ({px}, {py})")

    # ── Step 2: SAM segments at that point ────────────────────────
    sam_mask = segment_at_point(image, px, py)

    # ── Step 3: Depth-based extension ─────────────────────────────
    if depth_extend:
        print("[ObjectSegmenter] Extending mask with depth correlation...")
        depth_map = estimate_depth_from_pil(image)
        pixel_mask = depth_extended_mask(
            sam_mask=sam_mask,
            depth_map=depth_map,
            depth_threshold=depth_threshold,
            blend_factor=depth_blend,
        )
    else:
        pixel_mask = sam_mask

    # ── Step 4: Blur edges for smooth blending ────────────────────
    if blur_radius > 0:
        mask_pil = Image.fromarray((pixel_mask * 255).astype(np.uint8), mode='L')
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        pixel_mask = np.array(mask_pil).astype(np.float32) / 255.0

    print(f"[ObjectSegmenter] Final mask coverage: {pixel_mask.mean():.1%}")

    # ── Step 5: Downscale to latent resolution ────────────────────
    if latent_height is None:
        latent_height = h // vae_scale_factor
    if latent_width is None:
        latent_width = w // vae_scale_factor

    latent_mask = mask_to_latent_mask(pixel_mask, latent_height, latent_width)

    # ── Step 6: Preview image ─────────────────────────────────────
    mask_preview = Image.fromarray((pixel_mask * 255).astype(np.uint8), mode='L')

    return {
        'object': object_name,
        'click_point': (click_x, click_y),
        'pixel_mask': pixel_mask,
        'latent_mask': latent_mask,
        'mask_preview': mask_preview,
    }


# ============================================================================
# Internal: VLM-based object localization
# ============================================================================

def _locate_object_with_vlm(
    image: Image.Image,
    object_name: str,
    provider,
) -> tuple[float, float]:
    """
    Ask Gemini Vision to find an object in the image and return its
    approximate center coordinates (normalized 0-1).

    Returns:
        (x, y) normalized coords, or (-1, -1) if not found.
    """
    prompt = _LOCATE_OBJECT_PROMPT.format(object_name=object_name)

    try:
        raw_response = provider.generate_multimodal(
            system_prompt="You are a precise visual object locator. Return only JSON.",
            user_prompt=prompt,
            images=[image],
        )

        # Parse JSON response
        text = raw_response.strip()
        # Handle markdown code fences
        if text.startswith("```"):
            text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].rstrip()

        # Find JSON object
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1:
            text = text[brace_start:brace_end + 1]

        coords = json.loads(text)
        x = float(coords.get("x", -1))
        y = float(coords.get("y", -1))

        # Validate range
        if 0 <= x <= 1 and 0 <= y <= 1:
            return (x, y)
        else:
            return (-1.0, -1.0)

    except Exception as exc:
        print(f"[ObjectSegmenter] VLM localization failed: {exc}")
        return (-1.0, -1.0)


# ============================================================================
# Internal: full-image fallback mask
# ============================================================================

def _full_mask_result(
    image: Image.Image,
    object_name: str,
    latent_height: int | None,
    latent_width: int | None,
    vae_scale_factor: int,
) -> dict:
    """Return an all-ones mask (fallback when object is not found)."""
    w, h = image.size
    pixel_mask = np.ones((h, w), dtype=np.float32)

    if latent_height is None:
        latent_height = h // vae_scale_factor
    if latent_width is None:
        latent_width = w // vae_scale_factor

    latent_mask = torch.ones(1, 1, latent_height, latent_width)
    mask_preview = Image.fromarray(np.ones((h, w), dtype=np.uint8) * 255, mode='L')

    return {
        'object': object_name,
        'click_point': (-1, -1),
        'pixel_mask': pixel_mask,
        'latent_mask': latent_mask,
        'mask_preview': mask_preview,
    }
