"""
Spatia+ Headless API Server
============================
A comprehensive FastAPI backend wrapping the entire agentic image-editing
pipeline (CosXL, Spatial Relighting, VLM captioning, depth estimation).

Model loading is handled by model_registry.py, which caches models in memory.
This means you can restart this server without reloading ~12GB of weights.

Colab usage:
    # Cell 1 — run ONCE (takes ~30s)
    from model_registry import models
    models.load_all()

    # Cell 2 — restart freely for code changes
    %run api_server.py

Endpoints:
    GET  /health                  — server liveness
    POST /api/generate_plan       — LLM agent creates an editing strategy
    POST /api/caption             — VLM describes an image
    POST /api/depth_map           — depth map visualisation
    POST /api/relight             — spatial relighting (4 modes, tunable)
    POST /api/preview_click_mask  — mask preview from click coordinates
    POST /api/style_transfer      — CosXL edit ± reference image ± mask
    POST /api/agentic_edit        — all-in-one agent flow (plan + execute)
"""

import os
import io
import time
import base64
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

# ── Model registry (loads once, persists across restarts) ────────────────
from model_registry import models

if not models.is_loaded:
    print("⚠ Models not loaded yet. Run this first in a separate cell:")
    print("    from model_registry import models")
    print("    models.load_all()")
    print("  Auto-loading now (use separate cells to avoid reloads) …")
    models.load_all()

# Convenience aliases — these reference the SAME objects in the registry
pipe_edit = models.pipe_edit
smol_model = models.smol_model
smol_processor = models.smol_processor
IP_ADAPTER_LOADED = models.ip_adapter_loaded

# ── Core pipeline imports ────────────────────────────────────────────────
from pipeline_engine import ToolRegistry, PlannerAgent, run_plan, run_agentic_loop
from llm_provider import make_provider

# ── Functional imports (lightweight, no model loading) ───────────────────
from core.vlm_spatial_grounding import generate_click_mask, generate_editing_mask
from utils.depth_estimator import estimate_depth
from utils.lighting_utils import (
    apply_tunnel_lighting,
    apply_area_spotlight,
    apply_cone_spotlight,
    apply_zone_lighting,
)


def resize_image(image: Image.Image, resolution: int) -> Image.Image:
    """Resize image so the longest side equals `resolution`."""
    w, h = image.size
    if w > h:
        new_w, new_h = resolution, int((resolution / w) * h)
    else:
        new_h, new_w = resolution, int((resolution / h) * w)
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def run_caption(image, question="Analyze the visual style of this image and provide a concise text prompt command for cosxl-edit to make another image follow the exact same style, weather, lighting, and ambiance. Respond in less than 10 words."):
    """Run SmolVLM captioning on a PIL image."""
    import torch
    if smol_model is None or smol_processor is None:
        raise RuntimeError("SmolVLM model is not loaded.")
    device = smol_model.device
    image = image.convert("RGB")
    if not question or not question.strip():
        question = "Analyze the visual style of this image and provide a concise text prompt command for cosxl-edit to make another image follow the exact same style, weather, lighting, and ambiance.Respond in less than 10 words."
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = smol_processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = smol_processor(text=prompt, images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        ids = smol_model.generate(**inputs, max_new_tokens=500)
        answer = smol_processor.batch_decode(ids, skip_special_tokens=True)[0]
        if "Assistant:" in answer:
            answer = answer.split("Assistant:")[-1].strip()
    return answer.strip()


# ── FastAPI app ──────────────────────────────────────────────────────────
app = FastAPI(
    title="Spatia+ API Server",
    description="Headless REST API for the agentic image-editing pipeline.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Tool Registry (for the agentic endpoints) ───────────────────────────
registry = ToolRegistry()
registry.inject_text_diffusion(pipe_edit)
# Note: run_style_edit is defined locally now, inject if ToolRegistry supports it

# ── Project root for temp files ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# ── Mask cache (avoids recomputing SAM+depth when style_transfer follows preview) ─
_mask_cache = {"key": None, "latent_mask": None}


# =====================================================================
#  Helpers
# =====================================================================

def _pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Convert a PIL image to a data-URI base64 string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{b64}"


def _save_temp_image(img: Image.Image) -> str:
    """Save a PIL image to a temp file and return the path (for depth estimator)."""
    out_dir = PROJECT_ROOT / "outputs" / "temp"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{int(time.time() * 1000)}_api.png"
    img.save(p)
    return str(p)


def _get_provider(api_key: Optional[str] = None):
    """Create the LLM provider. Requires an API key for the selected backend."""
    try:
        return make_provider(api_key=api_key)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def _read_upload(upload: UploadFile) -> Image.Image:
    """Read an UploadFile into a PIL RGB image."""
    data = await upload.read()
    return Image.open(io.BytesIO(data)).convert("RGB")


# =====================================================================
#  1. GET /health
# =====================================================================

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Spatia+ API is running."}


# =====================================================================
#  2. POST /api/generate_plan
# =====================================================================

@app.post("/api/generate_plan")
async def generate_plan(
    prompt: str = Form(...),
    image: Optional[UploadFile] = File(None),
    api_key: Optional[str] = Form(None),
):
    """
    Ask the multimodal LLM agent to create an editing strategy.
    If an image is provided, the planner SEES it to make spatial decisions.
    Returns the plan JSON without executing it.
    """
    try:
        provider = _get_provider(api_key)
        planner = PlannerAgent(registry, provider)

        # Send the image to the planner if provided
        pil_image = None
        if image is not None:
            print(f"[API/generate_plan] Received image: {image.filename} ({image.content_type})")
            pil_image = await _read_upload(image)
            pil_image = resize_image(pil_image, 1024)
        else:
            print("[API/generate_plan] Received NO image")

        print(f"[API/generate_plan] Incoming prompt: '{prompt}'")

        plan = planner.generate_plan(prompt, image=pil_image)
        
        # Print the JSON plan in the terminal for debugging purposes
        import json
        print("\n[API] Generated Plan:")
        print(json.dumps(plan, indent=2))
        
        summary_parts = []
        for step in plan:
            tool = step.get("tool", "unknown")
            sg = step.get("spatial_grounding", {})
            mode = sg.get("mode", "none")
            if mode != "none":
                target = sg.get("target") or sg.get("depth_zone") or mode
                tool = f"{tool}[{target}]"
            summary_parts.append(tool)

        return JSONResponse(content={
            "status": "success",
            "plan": plan,
            "summary": f"Plan: {' → '.join(summary_parts)}",
        })
    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  3. POST /api/caption
# =====================================================================

@app.post("/api/caption")
async def caption(
    image: UploadFile = File(...),
    question: str = Form("Analyze the visual style of this image and provide a concise text prompt command for cosxl-edit to make another image follow the exact same style, weather, lighting, and ambiance. Respond in less than 10 words."),
):
    """
    Run VLM (SmolVLM) captioning on an uploaded image.
    Useful when the user uploads a reference style image without a text
    prompt — the frontend can pre-fill the prompt field with this caption.
    """
    try:
        if smol_model is None or smol_processor is None:
            raise HTTPException(
                status_code=503,
                detail="SmolVLM model is not loaded on this server."
            )

        pil_image = await _read_upload(image)
        result = run_caption(pil_image, question)

        return JSONResponse(content={
            "status": "success",
            "caption": result,
        })
    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  4. POST /api/depth_map
# =====================================================================

@app.post("/api/depth_map")
async def depth_map(
    image: UploadFile = File(...),
):
    """
    Estimate and return a depth map visualisation for the uploaded image.
    """
    try:
        pil_image = await _read_upload(image)
        pil_image = resize_image(pil_image, 1024)

        # The depth estimator expects a file path
        temp_path = _save_temp_image(pil_image)
        depth_array = estimate_depth(temp_path, use_cache=True)

        # Normalise to 0-255 for visualisation
        depth_vis = (depth_array * 255).clip(0, 255).astype(np.uint8)
        depth_pil = Image.fromarray(depth_vis, mode="L")

        return JSONResponse(content={
            "status": "success",
            "depth_map_base64": _pil_to_base64(depth_pil),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  5. POST /api/relight
# =====================================================================

@app.post("/api/relight")
async def relight(
    image: UploadFile = File(...),
    mode: str = Form("Tunnel Lighting"),
    # ── Tunnel params ──
    tunnel_target_depth: float = Form(0.5),
    tunnel_intensity: float = Form(1.5),
    tunnel_beam_width: float = Form(0.4),
    tunnel_beam_softness: float = Form(1.0),
    tunnel_ambient: float = Form(0.15),
    # ── Area Spotlight params ──
    area_x: float = Form(0.5),
    area_y: float = Form(0.5),
    area_depth: float = Form(0.5),
    area_spread: float = Form(0.3),
    area_depth_tol: float = Form(0.3),
    area_edge_blur: float = Form(0.5),
    area_intensity: float = Form(2.0),
    area_bg_intensity: float = Form(0.2),
    area_falloff: float = Form(1.5),
    # ── Cone Spotlight params ──
    cone_target_x: float = Form(0.5),
    cone_target_y: float = Form(0.5),
    cone_target_z: float = Form(0.5),
    cone_light_x: float = Form(0.0),
    cone_light_y: float = Form(0.0),
    cone_light_z: float = Form(100.0),
    cone_angle: float = Form(30.0),
    cone_intensity: float = Form(2.0),
    cone_bg_intensity: float = Form(0.15),
    cone_falloff: float = Form(1.5),
    # ── Zone Lighting params ──
    zone_center: float = Form(0.5),
    zone_bandwidth: float = Form(0.3),
    zone_center_brightness: float = Form(0.0),
    zone_far_brightness: float = Form(0.0),
    zone_near_brightness: float = Form(0.0),
):
    """
    Apply spatial relighting to the uploaded image.  Fast (~200ms), no GPU
    needed.  Designed to be called repeatedly as the user drags sliders.

    Modes: "Tunnel Lighting", "Area Spotlighting",
           "Cone Spotlight (3D)", "Zone Lighting"
    """
    try:
        pil_image = await _read_upload(image)
        pil_image = resize_image(pil_image, 1024)
        img_array = np.array(pil_image)

        # Compute depth map
        temp_path = _save_temp_image(pil_image)
        depth_array = estimate_depth(temp_path, use_cache=True)

        # Dispatch to the correct lighting function
        if mode == "Tunnel Lighting":
            out = apply_tunnel_lighting(
                img_array, depth_array,
                tunnel_target_depth, tunnel_intensity,
                tunnel_beam_width, tunnel_beam_softness, tunnel_ambient,
            )
        elif mode == "Area Spotlighting":
            out = apply_area_spotlight(
                img_array, depth_array,
                area_x, area_y, area_depth, area_spread,
                area_depth_tol, area_edge_blur, area_intensity,
                area_bg_intensity, area_falloff,
            )
        elif mode == "Cone Spotlight (3D)":
            out = apply_cone_spotlight(
                img_array, depth_array,
                cone_target_x, cone_target_y, cone_target_z,
                cone_light_x, cone_light_y, cone_light_z,
                cone_angle, cone_intensity, cone_bg_intensity, cone_falloff,
            )
        elif mode == "Zone Lighting":
            out = apply_zone_lighting(
                img_array, depth_array,
                zone_center, zone_bandwidth,
                center_brightness=zone_center_brightness,
                far_brightness=zone_far_brightness,
                near_brightness=zone_near_brightness,
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown lighting mode: '{mode}'. "
                       f"Valid modes: Tunnel Lighting, Area Spotlighting, "
                       f"Cone Spotlight (3D), Zone Lighting",
            )

        result_pil = Image.fromarray(out)
        return JSONResponse(content={
            "status": "success",
            "image_base64": _pil_to_base64(result_pil),
        })
    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  6. POST /api/preview_click_mask
# =====================================================================

@app.post("/api/preview_click_mask")
async def preview_click_mask(
    image: UploadFile = File(...),
    click_x: int = Form(...),
    click_y: int = Form(...),
    depth_threshold: float = Form(0.1),
    depth_blend: float = Form(0.5),
    mask_blur: int = Form(15),
):
    """
    Generate a mask preview from click coordinates.
    The frontend displays this as an overlay so the user can decide
    whether to use it for the style-transfer edit.
    """
    try:
        pil_image = await _read_upload(image)
        orig_w, orig_h = pil_image.size
        pil_image = resize_image(pil_image, 1024)
        new_w, new_h = pil_image.size

        # Scale click coordinates to match the resized image
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h
        scaled_click_x = int(round(click_x * scale_x))
        scaled_click_y = int(round(click_y * scale_y))
        # Clamp to image bounds
        scaled_click_x = max(0, min(scaled_click_x, new_w - 1))
        scaled_click_y = max(0, min(scaled_click_y, new_h - 1))
        print(f"[API] Click coords: original=({click_x},{click_y}) on {orig_w}x{orig_h} → scaled=({scaled_click_x},{scaled_click_y}) on {new_w}x{new_h}")

        mask_result = generate_click_mask(
            image=pil_image, click_x=scaled_click_x, click_y=scaled_click_y,
            depth_extend=True, depth_threshold=depth_threshold,
            depth_blend=depth_blend, blur_radius=mask_blur,
        )

        # Cache the latent mask so style_transfer can reuse it
        cache_key = (scaled_click_x, scaled_click_y, new_w, new_h)
        _mask_cache["key"] = cache_key
        _mask_cache["latent_mask"] = mask_result["latent_mask"]
        print(f"[API] Mask cached for key={cache_key}")

        return JSONResponse(content={
            "status": "success",
            "mask_preview_base64": _pil_to_base64(mask_result["mask_preview"]),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  7. POST /api/style_transfer
# =====================================================================

@app.post("/api/style_transfer")
async def style_transfer(
    image: UploadFile = File(...),
    prompt: Optional[str] = Form(""),
    style_image: Optional[UploadFile] = File(None),
    negative_prompt: str = Form(""),
    guidance_scale: float = Form(7.0),
    steps: int = Form(20),
    ip_adapter_scale: float = Form(0.6),
    grounding_mode: str = Form("None"),
    click_x: Optional[int] = Form(None),
    click_y: Optional[int] = Form(None),
    mask_blur: int = Form(15),
    depth_threshold: float = Form(0.1),
    depth_blend: float = Form(0.5),
):
    """
    Run CosXL style-conditioned editing.

    Supports:
      - Text-only prompt editing
      - Reference style image (with or without prompt)
      - Auto VLM grounding (grounding_mode="Auto (VLM + Keywords)")
      - Manual click-to-mask (grounding_mode="Manual (Click to Select)")
    """
    try:
        import torch
        if pipe_edit.device.type != "cuda":
            pipe_edit.to("cuda")

        # Load main image
        pil_image = await _read_upload(image)
        orig_w, orig_h = pil_image.size
        pil_image = resize_image(pil_image, 1024)
        width, height = pil_image.size

        # Compute scale factors for click coordinate mapping
        scale_x = width / orig_w
        scale_y = height / orig_h

        # Load style image if provided
        pil_style = None
        if style_image is not None:
            pil_style = await _read_upload(style_image)

        # Auto-caption if reference image provided but no prompt
        if pil_style is not None and not prompt.strip():
            prompt = run_caption(
                pil_style,
                "Analyze the visual style of this image and provide a concise text prompt command for cosxl-edit to make another image follow the exact same style, weather, lighting, and ambiance. Respond in less than 10 words.",
            )

        # Compute editing mask if requested
        editing_mask = None

        if grounding_mode == "Auto (VLM + Keywords)" and smol_model is not None and prompt.strip():
            mr = generate_editing_mask(
                image=pil_image, edit_instruction=prompt,
                smol_model=smol_model, smol_processor=smol_processor,
                latent_height=height // 8, latent_width=width // 8,
                blur_radius=mask_blur,
            )
            editing_mask = mr["latent_mask"]
        elif grounding_mode == "Manual (Click to Select)" and click_x is not None and click_y is not None:
            # Scale click coordinates to match resized image
            scaled_cx = max(0, min(int(round(click_x * scale_x)), width - 1))
            scaled_cy = max(0, min(int(round(click_y * scale_y)), height - 1))

            # Check if we already computed this mask in preview_click_mask
            cache_key = (scaled_cx, scaled_cy, width, height)
            if _mask_cache["key"] == cache_key and _mask_cache["latent_mask"] is not None:
                print(f"[API/style_transfer] ✓ Reusing cached mask for ({scaled_cx},{scaled_cy}) — skipping SAM+depth")
                editing_mask = _mask_cache["latent_mask"]
            else:
                print(f"[API/style_transfer] Cache miss — recomputing mask at ({scaled_cx},{scaled_cy}) on {width}x{height}")
                mr = generate_click_mask(
                    image=pil_image, click_x=scaled_cx, click_y=scaled_cy,
                    depth_extend=True, depth_threshold=depth_threshold,
                    depth_blend=depth_blend, blur_radius=mask_blur,
                )
                editing_mask = mr["latent_mask"]

        # Build pipeline kwargs
        kwargs = dict(
            prompt=prompt, image=pil_image, height=height, width=width,
            negative_prompt=negative_prompt, guidance_scale=guidance_scale,
            num_inference_steps=steps, editing_mask=editing_mask,
        )

        if pil_style is not None and IP_ADAPTER_LOADED:
            pipe_edit.set_ip_adapter_scale(ip_adapter_scale)
            kwargs["ip_adapter_image"] = pil_style
        elif IP_ADAPTER_LOADED:
            pipe_edit.set_ip_adapter_scale(0.0)
            kwargs["ip_adapter_image"] = Image.new("RGB", (224, 224), (0, 0, 0))

        result_image = pipe_edit(**kwargs).images[0]

        return JSONResponse(content={
            "status": "success",
            "image_base64": _pil_to_base64(result_image),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  8. POST /api/agentic_edit  (all-in-one fallback)
# =====================================================================

@app.post("/api/agentic_edit")
async def agentic_edit(
    image: UploadFile = File(...),
    instruction: str = Form(...),
    api_key: Optional[str] = Form(None),
    max_iterations: int = Form(3),
    score_threshold: float = Form(7.0),
):
    """
    Autonomous agentic editing — fully self-correcting, no human in the loop.

    Flow:
      1. Multimodal planner SEES the image + instruction → generates plan
      2. Executes the plan with spatial grounding (SAM + depth masking)
      3. Gemini Vision critiques the result (compares original vs edited)
      4. If score < threshold: refines and retries (up to max_iterations)
      5. Returns the best result

    The response includes the reasoning log showing the agent's full
    thought process across iterations.
    """
    try:
        pil_image = await _read_upload(image)
        pil_image = resize_image(pil_image, 1024)

        provider = _get_provider(api_key)

        print(f"[agentic_edit] Instruction: '{instruction}'")
        print(f"[agentic_edit] Max iterations: {max_iterations}, threshold: {score_threshold}")

        result = run_agentic_loop(
            input_image=pil_image,
            instruction=instruction,
            registry=registry,
            provider=provider,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
        )

        return JSONResponse(content={
            "status": "success",
            "plan_executed": result.plan,
            "iterations": result.iterations,
            "final_score": result.score,
            "reasoning_log": result.reasoning_log,
            "image_base64": _pil_to_base64(result.image),
        })
    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  Static file serving — serves the frontend at /
#  MUST be last so API routes take priority over the catch-all mount.
# =====================================================================

FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

