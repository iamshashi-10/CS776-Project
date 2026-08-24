"""
Critique Agent — Multimodal cloud-VLM quality judge for the agentic loop.

Uses Gemini Vision (NOT SmolVLM — too weak for reliable critique) to evaluate
edit quality by comparing the original and edited images against the user's
instruction. Returns structured feedback that the agent uses to decide
whether to retry and how to refine.

This is the core of the autonomous critique loop: the system self-evaluates
without any human in the loop, converging on a high-quality result through
iterative refinement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from PIL import Image


# ============================================================================
# Critique Result
# ============================================================================

@dataclass
class CritiqueResult:
    """Structured output from the critique agent."""
    score: float            # 1-10 quality score
    feedback: str           # What went right/wrong
    should_retry: bool      # Whether the agent should attempt refinement
    mask_adjustment: str    # How to fix spatial targeting (or empty)
    prompt_adjustment: str  # Refined edit instruction (or empty)

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "feedback": self.feedback,
            "should_retry": self.should_retry,
            "mask_adjustment": self.mask_adjustment,
            "prompt_adjustment": self.prompt_adjustment,
        }


# ============================================================================
# Critique System Prompt
# ============================================================================

_CRITIQUE_SYSTEM_PROMPT = """You are an expert image editing quality judge. You will see:
1. The ORIGINAL image (before editing)
2. The EDITED image (after editing)
3. The user's editing instruction

Evaluate how well the edit achieves the user's intent. Be specific and honest.

Return your evaluation as JSON with exactly these fields:
{
    "score": <integer 1-10>,
    "feedback": "<what went right and what went wrong>",
    "should_retry": <true if score < 7 and the issues are fixable>,
    "mask_adjustment": "<how to fix the spatial targeting, or empty string if fine>",
    "prompt_adjustment": "<refined edit instruction that would work better, or empty string if fine>"
}

Scoring guide:
  10: Perfect — edit exactly matches instruction, no artifacts, clean boundaries
  8-9: Very good — edit is correct, minor imperfections
  6-7: Acceptable — edit is roughly right but has visible issues
  4-5: Below average — edit partially works but has major problems
  1-3: Failed — edit doesn't match instruction or has severe artifacts

Common issues to check:
- Did the edit LEAK into regions it shouldn't have? (e.g. "make sky stormy" but foreground also darkened)
- Did the edit MISS the targeted region? (e.g. "make mountains snowy" but mountains unchanged)
- Are there visible SEAMS or artifacts at mask boundaries?
- Is the edit COHERENT and natural-looking?
- Does the edit match the INTENSITY of the instruction? (subtle vs dramatic)

If you suggest a retry, be specific about what to change:
- mask_adjustment: "tighten mask to exclude foreground", "expand mask to include all mountains"
- prompt_adjustment: "make ONLY the sky dark and stormy, preserve foreground brightness"
"""

_CRITIQUE_WITH_HISTORY_TEMPLATE = """Previous attempts on this same instruction:
{history}

The agent has already tried the approaches above. Your refinement suggestions
should be DIFFERENT from what was tried before. If the same approach keeps
failing, suggest a fundamentally different strategy or recommend stopping.

Now evaluate the latest attempt:"""


# ============================================================================
# CritiqueAgent
# ============================================================================

class CritiqueAgent:
    """
    Uses a multimodal cloud model (Gemini Vision) to judge edit quality.

    Designed for the autonomous critique loop — no human in the loop.
    The agent executes a plan, the critic evaluates, and the agent refines
    if the score is below threshold.
    """

    def __init__(self, provider) -> None:
        """
        Args:
            provider: A BaseLLMProvider instance with multimodal support
                      (must implement generate_multimodal with image inputs).
        """
        self._provider = provider

    def critique(
        self,
        original: Image.Image,
        edited: Image.Image,
        instruction: str,
        history_text: str = "",
    ) -> CritiqueResult:
        """
        Evaluate an edit by comparing original and edited images.

        Args:
            original:     The image before editing.
            edited:       The image after editing.
            instruction:  The user's original editing instruction.
            history_text: Formatted text of previous attempts (from EditMemory).

        Returns:
            CritiqueResult with score, feedback, and refinement suggestions.
        """
        # Build the user prompt
        user_prompt_parts = []

        if history_text:
            user_prompt_parts.append(
                _CRITIQUE_WITH_HISTORY_TEMPLATE.format(history=history_text)
            )

        user_prompt_parts.append(
            'User\'s editing instruction: "%s"\n\n'
            "The FIRST image is the ORIGINAL (before editing).\n"
            "The SECOND image is the EDITED result (after editing).\n\n"
            "Evaluate the edit quality." % instruction
        )

        user_prompt = "\n".join(user_prompt_parts)

        # Send both images to the VLM
        try:
            raw_response = self._provider.generate_multimodal(
                system_prompt=_CRITIQUE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                images=[original, edited],
            )
            return self._parse_critique(raw_response)

        except Exception as exc:
            print(f"[CritiqueAgent] Critique failed: {exc}")
            # On failure, return a neutral result that doesn't trigger retry
            return CritiqueResult(
                score=5.0,
                feedback=f"Critique failed: {exc}",
                should_retry=False,
                mask_adjustment="",
                prompt_adjustment="",
            )

    def _parse_critique(self, raw: str) -> CritiqueResult:
        """Parse the JSON response from the critique VLM."""
        text = raw.strip()

        # Strip markdown code fences
        if text.startswith("```"):
            text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].rstrip()

        # Find JSON object
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1:
            text = text[brace_start:brace_end + 1]

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            print(f"[CritiqueAgent] Failed to parse critique JSON: {raw[:200]}")
            return CritiqueResult(
                score=5.0,
                feedback="Could not parse critique response",
                should_retry=False,
                mask_adjustment="",
                prompt_adjustment="",
            )

        return CritiqueResult(
            score=float(data.get("score", 5)),
            feedback=str(data.get("feedback", "")),
            should_retry=bool(data.get("should_retry", False)),
            mask_adjustment=str(data.get("mask_adjustment", "")),
            prompt_adjustment=str(data.get("prompt_adjustment", "")),
        )
