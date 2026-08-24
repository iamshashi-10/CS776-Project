"""
Pipeline Engine — Multimodal, spatially-aware, self-correcting agentic engine.

This is the brain of the Spatia+ agentic pipeline.  It:
  1. Uses a multimodal LLM (Gemini Vision) that SEES the image before planning
  2. Generates spatially-grounded plans — the planner can request object
     segmentation ("segment mountains") or depth-zone masking
  3. Executes plans with automatic mask generation via SAM + depth
  4. Self-critiques results using a cloud VLM and iteratively refines

Components:
    ToolRegistry      — maps string tool names to backend callables
    PlannerAgent      — multimodal LLM planner (sees the image)
    execute_step()    — step executor with spatial grounding resolution
    run_agentic_loop  — autonomous plan→execute→critique→refine loop

No human in the loop.  The agent converges autonomously.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Depth estimation  (existing backend — NOT modified)
# ---------------------------------------------------------------------------
from utils.depth_estimator import estimate_depth as _estimate_depth_from_path

# ---------------------------------------------------------------------------
# Lighting tools  (existing backend — NOT modified)
# ---------------------------------------------------------------------------
from utils.lighting_utils import (
    apply_tunnel_lighting,
    apply_area_spotlight,
)


# ============================================================================
# Type-coercion helpers
# ============================================================================

def pil_to_numpy_rgb(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a uint8 RGB numpy array (H, W, 3)."""
    return np.array(image.convert("RGB"))


def numpy_to_pil(array: np.ndarray) -> Image.Image:
    """Convert a uint8 RGB numpy array (H, W, 3) to a PIL Image."""
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def estimate_depth_from_pil(image: Image.Image) -> np.ndarray:
    """
    Estimate depth from a PIL image.

    Wraps utils.depth_estimator.estimate_depth() which expects a file path.

    Returns:
        np.ndarray (H, W) float32, normalized [0, 1].  1 = close, 0 = far.
    """
    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    try:
        image.save(tmp_path)
        depth_map = _estimate_depth_from_path(tmp_path, use_cache=False)
        return depth_map
    finally:
        os.close(fd)
        os.unlink(tmp_path)


# ============================================================================
# ToolSpec — metadata for a single registered tool
# ============================================================================

@dataclass
class ToolSpec:
    """Describes a registered tool and how to invoke it."""
    name: str
    description: str
    callable_fn: Optional[Callable]
    # Parameter schema:  {param_name: {"type": str, "default": Any, "desc": str}}
    param_schema: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Category tag used by execute_step routing logic
    category: str = "diffusion"  # "diffusion" | "style" | "lighting"


# ============================================================================
# ToolRegistry — maps string names → existing backend functions
# ============================================================================

class ToolRegistry:
    """
    Central registry of available image-editing tools.

    Built-in tools are registered on construction.  GPU-dependent callables
    (CosXL pipeline, run_style_edit) are injected after model loading via
    inject_text_diffusion() / inject_style_transfer().
    """

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}
        self._register_defaults()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, spec: ToolSpec) -> None:
        """Register (or overwrite) a tool specification."""
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        """Retrieve a tool by name.  Raises KeyError if not found."""
        if name not in self._tools:
            available = ", ".join(sorted(self._tools.keys()))
            raise KeyError(f"Unknown tool '{name}'. Available: {available}")
        return self._tools[name]

    def list_tools(self) -> List[str]:
        """Sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def describe(self) -> str:
        """Human-readable summary of all tools + params."""
        lines: List[str] = []
        for name in self.list_tools():
            spec = self._tools[name]
            params = ", ".join(
                "%s: %s = %s" % (k, v.get("type", "any"), v.get("default", "?"))
                for k, v in spec.param_schema.items()
            )
            lines.append("  %s(%s)" % (name, params))
            lines.append("    -> %s  [%s]" % (spec.description, spec.category))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Dependency injection for GPU-loaded models
    # ------------------------------------------------------------------

    def inject_text_diffusion(self, pipe_edit) -> None:
        """Inject the CosXL pipeline callable.  Called once at startup."""
        spec = self._tools["text_diffusion"]
        spec.callable_fn = pipe_edit

    def inject_style_transfer(self, run_style_edit_fn: Callable) -> None:
        """Inject the run_style_edit function.  Called once at startup."""
        spec = self._tools["style_transfer"]
        spec.callable_fn = run_style_edit_fn

    # ------------------------------------------------------------------
    # Default registrations
    # ------------------------------------------------------------------

    def _register_defaults(self) -> None:
        """Register the four required tools."""

        # ── 1. text_diffusion  (CosXL pipeline — injected later) ─────
        self.register(ToolSpec(
            name="text_diffusion",
            description="CosXL InstructPix2Pix text-guided image edit",
            callable_fn=None,   # injected via inject_text_diffusion()
            param_schema={
                "prompt":               {"type": "str",   "default": "",   "desc": "Edit instruction"},
                "negative_prompt":      {"type": "str",   "default": "",   "desc": "Negative prompt"},
                "guidance_scale":       {"type": "float", "default": 7.0,  "desc": "Text guidance strength"},
                "image_guidance_scale": {"type": "float", "default": 1.5,  "desc": "Image fidelity strength"},
                "num_inference_steps":  {"type": "int",   "default": 20,   "desc": "Denoising steps"},
            },
            category="diffusion",
        ))

        # ── 2. style_transfer  (run_style_edit — injected later) ─────
        self.register(ToolSpec(
            name="style_transfer",
            description="IP-Adapter + CosXL style transfer with optional VLM grounding",
            callable_fn=None,   # injected via inject_style_transfer()
            param_schema={
                "prompt":            {"type": "str",   "default": "",   "desc": "Edit instruction (auto-captioned if empty)"},
                "negative_prompt":   {"type": "str",   "default": "",   "desc": "Negative prompt"},
                "guidance_scale":    {"type": "float", "default": 7.0,  "desc": "Text guidance strength"},
                "steps":             {"type": "int",   "default": 20,   "desc": "Denoising steps"},
                "ip_adapter_scale":  {"type": "float", "default": 0.6,  "desc": "IP-Adapter strength (0.0–1.5)"},
                "grounding_mode":    {"type": "str",   "default": "None", "desc": "None | Auto (VLM + Keywords) | Manual (Click to Select)"},
            },
            category="style",
        ))

        # ── 3. tunnel_lighting  (apply_tunnel_lighting) ──────────────
        self.register(ToolSpec(
            name="tunnel_lighting",
            description="Depth-aware tunnel lighting beam at a target depth",
            callable_fn=apply_tunnel_lighting,
            param_schema={
                "target_depth":  {"type": "float", "default": 0.5, "desc": "Depth to illuminate (0=far, 1=close)"},
                "intensity":     {"type": "float", "default": 1.0, "desc": "Light intensity multiplier"},
                "beam_width":    {"type": "float", "default": 0.2, "desc": "Beam width"},
                "beam_softness": {"type": "float", "default": 5.0, "desc": "Beam edge softness"},
                "ambient":       {"type": "float", "default": 0.2, "desc": "Ambient light level"},
            },
            category="lighting",
        ))

        # ── 4. area_spotlight  (apply_area_spotlight) ────────────────
        self.register(ToolSpec(
            name="area_spotlight",
            description="Depth-aware area spotlight at (x, y, depth) position",
            callable_fn=apply_area_spotlight,
            param_schema={
                "x_pos":                {"type": "float", "default": 0.5,  "desc": "Spotlight X (0–1)"},
                "y_pos":                {"type": "float", "default": 0.5,  "desc": "Spotlight Y (0–1)"},
                "depth_pos":            {"type": "float", "default": 0.5,  "desc": "Target depth (0–1)"},
                "spread":               {"type": "float", "default": 0.4,  "desc": "Spotlight radius"},
                "depth_tol":            {"type": "float", "default": 0.25, "desc": "Depth tolerance"},
                "edge_blur":            {"type": "float", "default": 0.8,  "desc": "Edge blur amount"},
                "intensity":            {"type": "float", "default": 2.0,  "desc": "Spotlight intensity"},
                "background_intensity": {"type": "float", "default": 0.3,  "desc": "Background brightness"},
                "falloff":              {"type": "float", "default": 1.5,  "desc": "Distance falloff exponent"},
            },
            category="lighting",
        ))


# ============================================================================
# PlannerAgent — Multimodal LLM planner (SEES the image)
# ============================================================================

# The system prompt teaches the planner about spatial grounding and relighting
# in deep detail.  This is the most critical piece — a well-informed planner
# makes the entire pipeline work.
_PLANNER_SYSTEM_PROMPT = """You are an expert image-editing planner for the Spatia+ pipeline.
You can SEE the user's image. Use what you see to make informed spatial decisions.

Available tools (use ONLY these exact names):

  1. "text_diffusion" — CosXL InstructPix2Pix text-guided image edit.
     Modifies the image based on a text prompt.
     Required: "prompt" (str) — the editing instruction.
     Optional: "negative_prompt" (str), "guidance_scale" (float, default 7.0),
               "image_guidance_scale" (float, default 1.5), "num_inference_steps" (int, default 20).
     BEST FOR: weather changes, style changes, adding/removing elements, color shifts.

  2. "style_transfer" — IP-Adapter + CosXL style-conditioned editing.
     Transfers visual style from a reference image, or applies style via prompt.
     Optional: "prompt" (str), "ip_adapter_scale" (float, default 0.6),
               "guidance_scale" (float, default 7.0), "steps" (int, default 20).
     BEST FOR: painterly styles, artistic transformations, mood transfer.

  3. "tunnel_lighting" — Depth-aware tunnel/beam lighting.
     Creates a focused illumination beam at a specific depth plane.
     Think of it as shining a powerful flashlight INTO the scene at a specific distance.
     
     Params:
       target_depth (float, 0-1): WHERE to focus the light in depth space.
         0.0 = illuminate the farthest background (sky, distant mountains)
         0.3 = illuminate mid-background
         0.5 = illuminate middle distance
         0.8 = illuminate near-foreground
         1.0 = illuminate the closest objects to camera
       intensity (float, 0-2, default 1.0): brightness of the beam. 1.5-2.0 for dramatic.
       beam_width (float, 0.05-0.5, default 0.2): depth range illuminated.
         0.1 = narrow (only a thin depth slice lit)
         0.3 = medium (broad depth range lit)
         0.5 = very wide (almost everything lit)
       beam_softness (float, 1-20, default 5.0): edge softness. Higher = softer falloff.
       ambient (float, 0-1, default 0.2): brightness of UNlit areas.
         0.0 = pitch black outside beam (very dramatic)
         0.1 = very dark (moody)
         0.3 = dim (natural looking)
         0.5 = subtle effect
     BEST FOR: "illuminate the background", "spotlight the foreground", "moody depth lighting"

  4. "area_spotlight" — Depth-aware area spotlight at a specific (x, y, depth) position.
     Places a circular spotlight at a precise location in both image space and depth space.
     
     Params:
       x_pos (float, 0-1): horizontal position. 0=left, 0.5=center, 1=right.
       y_pos (float, 0-1): vertical position. 0=top, 0.5=center, 1=bottom.
       depth_pos (float, 0-1): depth of the spotlight. 0=far, 1=close.
       spread (float, 0.1-1.0, default 0.4): spotlight radius.
       intensity (float, 0.5-5.0, default 2.0): spotlight brightness.
       background_intensity (float, 0-1, default 0.3): brightness outside spotlight.
         Use 0.1-0.2 for dramatic isolation, 0.4-0.5 for subtle.
       falloff (float, 0.3-3.0, default 1.5): how quickly light falls off with distance.
     LOOK AT THE IMAGE to decide where to place x_pos and y_pos!
     BEST FOR: "spotlight the person", "illuminate the building on the right",
               "add dramatic light on the subject"

──────────────────────────────────────────────────────────────────
SPATIAL GROUNDING — Decide WHERE the edit should apply:
──────────────────────────────────────────────────────────────────
Each step has an optional "spatial_grounding" field that controls masking:

  • "none" (default) — Edit applies to the entire image globally.
    Use for: "make it look like a painting", "increase contrast", global style changes.

  • "segment_object" — Use SAM to segment a specific named object, then extend with depth.
    You MUST specify "target" = the object name.
    Use for: "make the mountains snowy", "change the car's color",
             "blur the person", "make the trees autumn-colored".
    The system will: find the object visually → SAM segment → depth-extend the mask.

  • "depth_zone" — Use depth-based zone masking (no object segmentation).
    Specify "depth_zone" = one of: "background", "midground", "foreground", "sky".
    Use for: "make the background foggy", "darken the foreground",
             "make the sky stormy" (when targeting a depth layer, not a specific object).

DECISION GUIDE for choosing grounding mode:
  - Is the instruction about a SPECIFIC OBJECT? (mountains, person, car, building)
    → Use "segment_object" with target = the object name
  - Is the instruction about a SPATIAL ZONE? (background, foreground, sky)
    → Use "depth_zone" with the appropriate zone
  - Is the instruction GLOBAL? (entire image style/mood)
    → Use "none"

──────────────────────────────────────────────────────────────────
OUTPUT FORMAT:
──────────────────────────────────────────────────────────────────
Output a JSON array of 1-3 step objects. Each step:
{
    "tool": "<tool_name>",
    "params": {<param_key>: <param_value>, ...},
    "spatial_grounding": {
        "mode": "none" | "segment_object" | "depth_zone",
        "target": "<object name for segment_object, or null>",
        "depth_zone": "<zone name for depth_zone, or null>"
    }
}

Rules:
  1. Output ONLY the JSON array — no markdown, no explanation.
  2. Order steps logically (e.g., lighting before diffusion if both apply).
  3. Use 1-3 steps maximum.
  4. LOOK AT THE IMAGE to decide spotlight positions, depth targets, etc.
  5. Default spatial_grounding to {"mode": "none"} if the edit is global.
"""


class PlannerAgent:
    """
    Multimodal LLM-backed planner.

    Key upgrade: the planner SEES the image via generate_multimodal(),
    enabling visual-spatial decisions (e.g. where to place a spotlight).
    """

    def __init__(self, registry: ToolRegistry, provider) -> None:
        self._registry = registry
        self._provider = provider

    def generate_plan(
        self,
        user_prompt: str,
        image: Optional[Image.Image] = None,
    ) -> List[Dict[str, Any]]:
        """
        Convert a free-text user prompt into an ordered execution plan.

        If an image is provided, it's sent to the LLM so the planner
        can make visual/spatial decisions.

        Returns:
            JSON-serialisable list of step dicts with spatial_grounding.
        """
        images = [image] if image is not None else None

        raw_response = self._provider.generate_multimodal(
            system_prompt=_PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            images=images,
        )

        plan = self._parse_plan_json(raw_response)

        # Validate tool names and normalize spatial_grounding
        for step in plan:
            tool_name = step.get("tool", "")
            self._registry.get(tool_name)  # raises KeyError if invalid
            # Ensure spatial_grounding exists with defaults
            if "spatial_grounding" not in step:
                step["spatial_grounding"] = {"mode": "none", "target": None, "depth_zone": None}
            sg = step["spatial_grounding"]
            sg.setdefault("mode", "none")
            sg.setdefault("target", None)
            sg.setdefault("depth_zone", None)

        return plan

    @staticmethod
    def plan_to_json(plan: List[Dict[str, Any]], indent: int = 2) -> str:
        """Serialise a plan to a pretty-printed JSON string."""
        return json.dumps(plan, indent=indent, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Internal: robust JSON extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_plan_json(raw: str) -> List[Dict[str, Any]]:
        """
        Extract and validate a plan from a raw LLM response string.

        Handles common LLM quirks:
          - Response wrapped in ```json ... ``` code fences
          - Leading/trailing whitespace or prose
          - Single-object response (wraps in a list)
        """
        text = raw.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].rstrip()

        # Try to find the JSON array in the text
        bracket_start = text.find("[")
        bracket_end = text.rfind("]")
        if bracket_start != -1 and bracket_end != -1 and bracket_end > bracket_start:
            text = text[bracket_start:bracket_end + 1]
        else:
            brace_start = text.find("{")
            brace_end = text.rfind("}")
            if brace_start != -1 and brace_end != -1:
                text = "[" + text[brace_start:brace_end + 1] + "]"

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "LLM response is not valid JSON: %s\nRaw response:\n%s"
                % (exc, raw)
            )

        valid_steps = []
        def _extract_steps(data: Any) -> None:
            if isinstance(data, dict) and "tool" in data:
                valid_steps.append(data)
            elif isinstance(data, list):
                for item in data:
                    _extract_steps(item)
            elif isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, (list, dict)):
                        _extract_steps(v)

        _extract_steps(parsed)

        if not valid_steps:
            raise ValueError(
                "Could not find any valid steps with a 'tool' key in the response.\nRaw response:\n%s" % raw
            )

        for step in valid_steps:
            if "params" not in step:
                step["params"] = {}

        return valid_steps


# ============================================================================
# execute_step() — step executor with spatial grounding resolution
# ============================================================================

def execute_step(
    input_image: Image.Image,
    plan: List[Dict[str, Any]],
    current_step: int,
    registry: Optional[ToolRegistry] = None,
    provider=None,
) -> Tuple[Image.Image, str]:
    """
    Execute a single step of an execution plan.

    Key upgrade: resolves spatial_grounding BEFORE tool invocation.
    If a step says segment_object="mountains", this function:
      1. Calls object_segmenter to get a mask via VLM + SAM + depth
      2. Injects the mask into the tool's params (editing_mask)
      3. Then invokes the tool

    Args:
        input_image:  Current image (PIL.Image.Image, RGB).
        plan:         Full execution plan (list of step dicts).
        current_step: Zero-based index of the step to execute.
        registry:     ToolRegistry instance.
        provider:     LLM provider (needed for segment_object grounding).

    Returns:
        (edited_image: PIL.Image.Image, result_message: str)
    """
    if registry is None:
        registry = ToolRegistry()

    # ── Bounds check ──────────────────────────────────────────────
    if current_step < 0 or current_step >= len(plan):
        raise IndexError(
            "Step %d out of range for plan with %d steps (valid: 0–%d)."
            % (current_step, len(plan), len(plan) - 1)
        )

    step = plan[current_step]
    tool_name: str = step["tool"]
    raw_params: Dict[str, Any] = dict(step.get("params", {}))
    spatial_grounding = step.get("spatial_grounding", {"mode": "none"})

    spec = registry.get(tool_name)

    # ── Guard: callable must have been injected for GPU tools ─────
    if spec.callable_fn is None:
        raise RuntimeError(
            "Tool '%s' has no callable — call inject_%s() at startup."
            % (tool_name, tool_name)
        )

    # ── Resolve spatial grounding → editing mask ──────────────────
    editing_mask = _resolve_spatial_grounding(
        input_image, spatial_grounding, provider
    )

    # ── Resolve params against the schema defaults ────────────────
    resolved: Dict[str, Any] = {}
    for param_name, meta in spec.param_schema.items():
        if param_name in raw_params:
            resolved[param_name] = _cast(raw_params[param_name], meta.get("type", "str"))
        else:
            resolved[param_name] = meta.get("default")

    # ── ROUTING LOGIC ─────────────────────────────────────────────
    t0 = time.time()

    if spec.category in ("diffusion", "style"):
        # Inject the editing mask if one was generated by spatial grounding
        if editing_mask is not None and spec.category == "diffusion":
            resolved["editing_mask"] = editing_mask

        try:
            raw_result = spec.callable_fn(
                image=input_image.convert("RGB"),
                **resolved,
            )
        except Exception as exc:
            raise RuntimeError(
                "Tool '%s' failed at step %d: %s" % (tool_name, current_step, exc)
            ) from exc

        # Adapter: extract PIL image from tuple returns
        if isinstance(raw_result, (tuple, list)):
            result_image = raw_result[0]
        else:
            result_image = raw_result

    elif spec.category == "lighting":
        image_np = pil_to_numpy_rgb(input_image)
        depth_map = estimate_depth_from_pil(input_image)

        try:
            raw_result = spec.callable_fn(image_np, depth_map, **resolved)
        except Exception as exc:
            raise RuntimeError(
                "Tool '%s' failed at step %d: %s" % (tool_name, current_step, exc)
            ) from exc

        result_image = numpy_to_pil(raw_result)

    else:
        raise RuntimeError("Unknown tool category '%s' for tool '%s'." % (spec.category, tool_name))

    # ── Final guard: ensure we return a valid PIL.Image ───────────
    if isinstance(result_image, np.ndarray):
        result_image = numpy_to_pil(result_image)
    if not isinstance(result_image, Image.Image):
        raise RuntimeError(
            "Tool '%s' returned %s instead of PIL.Image.Image."
            % (tool_name, type(result_image).__name__)
        )

    elapsed = time.time() - t0
    grounding_info = ""
    mode = spatial_grounding.get("mode", "none")
    if mode != "none":
        target = spatial_grounding.get("target") or spatial_grounding.get("depth_zone") or mode
        grounding_info = " [grounding: %s → %s]" % (mode, target)

    message = "Step %d/%d: '%s' completed in %.2fs%s" % (
        current_step + 1, len(plan), tool_name, elapsed, grounding_info
    )
    return result_image, message


# ============================================================================
# Spatial grounding resolution
# ============================================================================

def _resolve_spatial_grounding(
    image: Image.Image,
    spatial_grounding: Dict[str, Any],
    provider=None,
) -> Optional[Any]:
    """
    Resolve spatial_grounding dict into an editing mask.

    Returns:
        A latent-space mask tensor [1, 1, lH, lW] or None (for "none" mode).
    """
    mode = spatial_grounding.get("mode", "none")

    if mode == "none":
        return None

    elif mode == "segment_object":
        target = spatial_grounding.get("target")
        if not target:
            print("[SpatialGrounding] segment_object mode but no target specified — skipping")
            return None

        if provider is None:
            print("[SpatialGrounding] segment_object requires a provider — skipping")
            return None

        # VLM locates object → SAM segments → depth extends → latent mask
        from core.object_segmenter import segment_named_object
        result = segment_named_object(
            image=image,
            object_name=target,
            provider=provider,
        )
        return result["latent_mask"]

    elif mode == "depth_zone":
        zone = spatial_grounding.get("depth_zone", "everywhere")

        # Use the existing VLM spatial grounding to build a depth-zone mask
        from core.vlm_spatial_grounding import (
            depth_to_mask,
            mask_to_latent_mask,
            estimate_depth_from_pil as vlm_estimate_depth,
        )

        if zone == "everywhere":
            return None  # No masking needed

        depth_map = vlm_estimate_depth(image)
        pixel_mask = depth_to_mask(depth_map, zone, blur_radius=15)

        w, h = image.size
        latent_mask = mask_to_latent_mask(pixel_mask, h // 8, w // 8)
        return latent_mask

    else:
        print(f"[SpatialGrounding] Unknown mode '{mode}' — skipping")
        return None


# ============================================================================
# Convenience: run an entire plan sequentially
# ============================================================================

def run_plan(
    input_image: Image.Image,
    plan: List[Dict[str, Any]],
    registry: Optional[ToolRegistry] = None,
    provider=None,
) -> Tuple[Image.Image, List[str]]:
    """
    Execute every step of a plan in sequence, piping each output into
    the next step.

    Returns:
        (final_image, list_of_step_messages)
    """
    if registry is None:
        registry = ToolRegistry()

    current = input_image
    messages: List[str] = []
    for i in range(len(plan)):
        current, msg = execute_step(current, plan, i, registry, provider)
        messages.append(msg)
    return current, messages


# ============================================================================
# AgenticResult — returned by run_agentic_loop
# ============================================================================

@dataclass
class AgenticResult:
    """Complete result from the autonomous agentic editing loop."""
    image: Image.Image
    plan: List[Dict[str, Any]]
    iterations: int
    reasoning_log: str
    score: float


# ============================================================================
# run_agentic_loop — autonomous plan→execute→critique→refine loop
# ============================================================================

def run_agentic_loop(
    input_image: Image.Image,
    instruction: str,
    registry: ToolRegistry,
    provider,
    max_iterations: int = 3,
    score_threshold: float = 7.0,
) -> AgenticResult:
    """
    Fully autonomous agentic editing loop — NO human in the loop.

    Flow:
      1. Multimodal planner SEES the image + instruction → generates plan
      2. Execute the plan (with spatial grounding via SAM + depth)
      3. Critique agent evaluates (Gemini Vision compares original vs result)
      4. If score < threshold and iterations remain:
         - Refine plan based on critique feedback
         - Re-execute with adjusted parameters
      5. Return the best result from memory

    Args:
        input_image:     The original image to edit.
        instruction:     Natural-language editing instruction.
        registry:        Tool registry with injected callables.
        provider:        Multimodal LLM provider (for planning + critique).
        max_iterations:  Maximum refinement attempts (default 3).
        score_threshold: Stop if score >= this (default 7.0).

    Returns:
        AgenticResult with the best image, plan, reasoning log, etc.
    """
    from core.critique_agent import CritiqueAgent
    from core.edit_memory import EditMemory, EditAttempt

    memory = EditMemory(instruction)
    planner = PlannerAgent(registry, provider)
    critic = CritiqueAgent(provider)

    best_image = input_image
    best_score = 0.0
    final_plan: List[Dict[str, Any]] = []

    print(f"\n{'='*60}")
    print(f"  Agentic Loop: \"{instruction}\"")
    print(f"  Max iterations: {max_iterations}, threshold: {score_threshold}")
    print(f"{'='*60}")

    for iteration in range(max_iterations):
        print(f"\n── Iteration {iteration + 1}/{max_iterations} ──")

        # ── Plan ──────────────────────────────────────────────
        if iteration == 0:
            plan_prompt = instruction
        else:
            # Include critique feedback for refinement
            latest = memory.get_latest_attempt()
            plan_prompt = _build_refinement_prompt(instruction, latest)
            print(f"[Agentic] Refined prompt: {plan_prompt[:200]}")

        try:
            plan = planner.generate_plan(plan_prompt, image=input_image)
            print(f"[Agentic] Plan: {PlannerAgent.plan_to_json(plan)}")
        except (ValueError, KeyError) as exc:
            print(f"[Agentic] Plan generation failed: {exc}")
            break

        final_plan = plan

        # ── Execute ───────────────────────────────────────────
        try:
            result_image, step_messages = run_plan(
                input_image, plan, registry, provider
            )
            for msg in step_messages:
                print(f"  {msg}")
        except Exception as exc:
            print(f"[Agentic] Execution failed: {exc}")
            break

        # ── Critique ──────────────────────────────────────────
        history_text = memory.format_history_for_vlm() if len(memory) > 0 else ""
        critique = critic.critique(
            original=input_image,
            edited=result_image,
            instruction=instruction,
            history_text=history_text,
        )

        print(f"[Agentic] Critique: score={critique.score}/10")
        print(f"  Feedback: {critique.feedback}")

        # ── Record in memory ──────────────────────────────────
        grounding_mode = plan[0].get("spatial_grounding", {}).get("mode", "none") if plan else "none"
        memory.add_attempt(EditAttempt(
            iteration=iteration + 1,
            prompt=plan_prompt,
            zone=grounding_mode,
            mask_coverage=0.0,
            critique_score=critique.score,
            critique_feedback=critique.feedback,
            refinement_reasoning=critique.mask_adjustment or critique.prompt_adjustment or "",
            image=result_image,
        ))

        # Track best
        if critique.score > best_score:
            best_score = critique.score
            best_image = result_image

        # ── Check stopping conditions ─────────────────────────
        if critique.score >= score_threshold:
            print(f"[Agentic] Score {critique.score} >= threshold {score_threshold} — done!")
            break

        if not critique.should_retry:
            print(f"[Agentic] Critic says no retry — stopping.")
            break

        if iteration > 0 and not memory.is_improving():
            print(f"[Agentic] Scores not improving — stopping (diminishing returns).")
            break

    # ── Return best result ────────────────────────────────────
    reasoning_log = memory.format_reasoning_log()
    print(f"\n{'='*60}")
    print(f"  Agentic Loop Complete: {len(memory)} iterations, best score: {best_score}/10")
    print(f"{'='*60}\n")

    return AgenticResult(
        image=best_image,
        plan=final_plan,
        iterations=len(memory),
        reasoning_log=reasoning_log,
        score=best_score,
    )


def _build_refinement_prompt(
    original_instruction: str,
    latest_attempt,
) -> str:
    """
    Build a refinement prompt incorporating critique feedback.

    The refined prompt tells the planner what went wrong and how to fix it.
    """
    parts = [original_instruction]

    if latest_attempt is not None:
        parts.append(
            f"\n\n[REFINEMENT CONTEXT — previous attempt scored {latest_attempt.critique_score}/10]"
        )
        parts.append(f"Previous feedback: {latest_attempt.critique_feedback}")

        if latest_attempt.refinement_reasoning:
            parts.append(f"Suggested fix: {latest_attempt.refinement_reasoning}")

        parts.append(
            "\nPlease generate an IMPROVED plan that addresses the above feedback. "
            "Try a different approach if the previous one didn't work."
        )

    return "\n".join(parts)


# ============================================================================
# Internal helpers
# ============================================================================

def _cast(value: Any, target_type: str) -> Any:
    """Best-effort type coercion for plan parameters."""
    try:
        if target_type == "float":
            return float(value)
        if target_type == "int":
            return int(value)
        if target_type == "str":
            return str(value)
        if target_type == "bool":
            if isinstance(value, str):
                return value.lower() in ("true", "1", "yes")
            return bool(value)
    except (ValueError, TypeError):
        pass
    return value


# ============================================================================
# CLI Tester  (plan-only — does NOT execute tools)
# ============================================================================

if __name__ == "__main__":
    from llm_provider import GeminiProvider

    print("=" * 60)
    print("  Pipeline Engine — CLI Plan Tester")
    print("  (plan generation only — no tool execution)")
    print("=" * 60)

    registry = ToolRegistry()

    print("\nRegistered tools:")
    print(registry.describe())

    # ── Instantiate the LLM provider ──────────────────────────────
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key:
        print("\n⚠ GEMINI_API_KEY not set. Cannot run CLI tester.")
        print("  Set it via: export GEMINI_API_KEY=your_key")
        sys.exit(1)

    provider = GeminiProvider(api_key=gemini_key)
    print("\nActive LLM provider: GeminiProvider (gemini-2.0-flash, multimodal)")

    planner = PlannerAgent(registry, provider=provider)

    print("\n" + "-" * 60)
    print("Enter an editing instruction (or 'quit' to exit).")
    print("The planner will generate a JSON execution plan.\n")

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        try:
            plan = planner.generate_plan(user_input)
        except (ValueError, KeyError) as exc:
            print("\n⚠ Plan generation failed: %s\n" % exc)
            continue

        print("\n--- Generated Plan (%d step%s) ---" % (
            len(plan), "s" if len(plan) != 1 else ""
        ))
        print(PlannerAgent.plan_to_json(plan))
        print()
