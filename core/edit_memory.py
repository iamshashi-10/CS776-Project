"""
Edit Memory — Short-term memory for the Agentic Self-Critiquing Edit Loop.

Stores the history of each edit attempt within a single agentic session,
enabling the agent to:
  1. Avoid repeating failed strategies
  2. Track which prompts/masks worked best
  3. Provide context to SmolVLM for informed refinement

Each editing session creates a fresh EditMemory. The memory persists only
for the duration of one user instruction (not across instructions).
"""

from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
from PIL import Image


@dataclass
class EditAttempt:
    """One iteration of the agent loop: plan → act → critique."""
    iteration: int
    prompt: str
    zone: str
    mask_coverage: float  # fraction of image covered by the mask
    critique_score: float  # 1-10 quality score from SmolVLM
    critique_feedback: str  # SmolVLM's textual critique
    refinement_reasoning: str = ""  # Why the agent refined (empty for first attempt)
    image: Optional[Image.Image] = None  # The edited image (stored for comparison)


class EditMemory:
    """
    Short-term memory for one agentic editing session.
    
    Tracks the sequence of attempts, enabling the agent to learn from
    its mistakes and converge on a high-quality edit.
    """
    
    def __init__(self, original_instruction: str, max_history: int = 10):
        self.original_instruction = original_instruction
        self.max_history = max_history
        self.attempts: List[EditAttempt] = []
    
    def add_attempt(self, attempt: EditAttempt) -> None:
        """Record a new attempt in memory."""
        self.attempts.append(attempt)
        # Evict oldest if over limit (shouldn't happen with max 5 iterations)
        if len(self.attempts) > self.max_history:
            self.attempts = self.attempts[-self.max_history:]
    
    def get_best_attempt(self) -> Optional[EditAttempt]:
        """Return the attempt with the highest critique score."""
        if not self.attempts:
            return None
        return max(self.attempts, key=lambda a: a.critique_score)
    
    def get_latest_attempt(self) -> Optional[EditAttempt]:
        """Return the most recent attempt."""
        return self.attempts[-1] if self.attempts else None
    
    def get_failed_strategies(self, threshold: float = 5.0) -> List[str]:
        """Return prompts that scored below the threshold."""
        return [a.prompt for a in self.attempts if a.critique_score < threshold]
    
    def get_score_trend(self) -> List[float]:
        """Return the sequence of critique scores across attempts."""
        return [a.critique_score for a in self.attempts]
    
    def is_improving(self, window: int = 2) -> bool:
        """
        Check if scores are improving over the last `window` attempts.
        Returns False if scores are stagnant or declining (diminishing returns).
        """
        scores = self.get_score_trend()
        if len(scores) < window:
            return True  # Not enough data to judge
        recent = scores[-window:]
        return recent[-1] > recent[0]  # Latest better than earliest in window
    
    def format_history_for_vlm(self) -> str:
        """
        Serialize the edit history into a concise text summary for SmolVLM.
        
        This gives the VLM context about what's been tried before, so it can
        generate better refinements instead of repeating failed strategies.
        """
        if not self.attempts:
            return "No previous attempts."
        
        lines = []
        for a in self.attempts:
            lines.append(
                f"Attempt {a.iteration}: prompt=\"{a.prompt}\" → "
                f"score={a.critique_score}/10. "
                f"Feedback: {a.critique_feedback}"
            )
        return "\n".join(lines)
    
    def format_reasoning_log(self) -> str:
        """
        Format a human-readable reasoning log for the Gradio UI.
        Shows the agent's full thought process across iterations.
        """
        if not self.attempts:
            return "No attempts yet."
        
        lines = []
        for a in self.attempts:
            lines.append(f"{'='*50}")
            lines.append(f"🔄 Iteration {a.iteration}")
            lines.append(f"{'='*50}")
            lines.append(f"📝 Prompt: \"{a.prompt}\"")
            lines.append(f"🎯 Zone: {a.zone} (coverage: {a.mask_coverage:.1%})")
            
            if a.refinement_reasoning:
                lines.append(f"💡 Refinement: {a.refinement_reasoning}")
            
            lines.append(f"📊 Score: {a.critique_score}/10")
            lines.append(f"🔍 Critique: {a.critique_feedback}")
            lines.append("")
        
        best = self.get_best_attempt()
        if best:
            lines.append(f"{'='*50}")
            lines.append(f"✅ Best result: Iteration {best.iteration} (score: {best.critique_score}/10)")
        
        return "\n".join(lines)
    
    def to_dict(self) -> dict:
        """Serialize the memory for JSON API responses."""
        return {
            "instruction": self.original_instruction,
            "num_attempts": len(self.attempts),
            "score_trend": self.get_score_trend(),
            "best_score": self.get_best_attempt().critique_score if self.get_best_attempt() else 0,
            "reasoning_log": self.format_reasoning_log(),
        }

    def __len__(self) -> int:
        return len(self.attempts)
    
    def __repr__(self) -> str:
        scores = self.get_score_trend()
        return (
            f"EditMemory(instruction='{self.original_instruction}', "
            f"attempts={len(self)}, scores={scores})"
        )
