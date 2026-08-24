"""
LLM Provider — Swappable backend for the PlannerAgent and CritiqueAgent.

Defines a clean abstract interface (BaseLLMProvider) and concrete
implementations for different LLM backends.  To add a new provider,
subclass BaseLLMProvider and implement `.generate()` and
`.generate_multimodal()`.

Available providers:
    GeminiProvider   — Google Gemini via the google-genai SDK (vision + JSON mode)
                       Env: GEMINI_API_KEY, model: gemini-2.0-flash
    GroqProvider     — Groq API with llama-3.2-vision (FREE tier, very fast, recommended)
                       Env: GROQ_API_KEY, model: meta-llama/llama-4-scout-17b-16e-instruct
    OpenAIProvider   — OpenAI GPT-4o-mini (vision + JSON mode, $5 free credit)
                       Env: OPENAI_API_KEY, model: gpt-4o-mini

Select backend via LLM_PROVIDER env var: "gemini" | "groq" | "openai"
Default: "gemini"

The key upgrade: generate_multimodal() sends images alongside text,
enabling the planner to SEE the image before making spatial decisions,
and the critic to compare original vs edited images.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from PIL import Image


# ============================================================================
# Abstract Base Class
# ============================================================================

class BaseLLMProvider(ABC):
    """
    Abstract LLM provider interface.

    Every provider must implement:
      - generate()            — text-only (backward compat)
      - generate_multimodal() — text + optional images (used by planner & critic)
    """

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Text-only generation.  Backward compatible with existing callers.

        Args:
            system_prompt: Instructions defining the model's role/output format.
            user_prompt:   The end-user's instruction.

        Returns:
            Raw model response string (should be valid JSON for planning).
        """
        ...

    @abstractmethod
    def generate_multimodal(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[Image.Image]] = None,
    ) -> str:
        """
        Multimodal generation — text + optional images.

        Used by:
          - PlannerAgent: sends the user's image so the planner can make
            visual/spatial decisions (e.g. where to place a spotlight).
          - CritiqueAgent: sends original + edited images for quality
            assessment.

        Args:
            system_prompt: Role/format instructions.
            user_prompt:   User's instruction or critique query.
            images:        Optional list of PIL Images to include.

        Returns:
            Raw model response string (should be valid JSON).
        """
        ...


# ============================================================================
# GeminiProvider — google-genai SDK (vision + JSON-strict mode)
# ============================================================================

class GeminiProvider(BaseLLMProvider):
    """
    LLM provider backed by Google Gemini via the google-genai SDK.

    Supports:
      - Text-only generation (backward compat)
      - Multimodal generation (images + text) with JSON output mode
      - Both planning and critique use cases

    Configuration:
        API key: GEMINI_API_KEY environment variable or explicit api_key=
        Model:   gemini-2.0-flash (fast, good vision, cheap)
    """

    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        api_key: str | None = None,
    ) -> None:
        """
        Args:
            model_name: Gemini model identifier.
            api_key:    Explicit API key. Falls back to os.getenv("GEMINI_API_KEY").
        """
        self._model_name = model_name
        self._api_key = api_key or os.getenv("GEMINI_API_KEY", "")

        if not self._api_key:
            raise RuntimeError(
                "GeminiProvider requires a GEMINI_API_KEY. "
                "Set it via environment variable or pass api_key= explicitly."
            )

        try:
            from google import genai
        except ImportError:
            raise ImportError(
                "google-genai is required for GeminiProvider. "
                "Install with:  pip install -U google-genai"
            )

        self._client = genai.Client(api_key=self._api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Text-only generation.  Delegates to generate_multimodal(images=None)."""
        return self.generate_multimodal(system_prompt, user_prompt, images=None)

    def generate_multimodal(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[Image.Image]] = None,
    ) -> str:
        """
        Call Gemini with optional images and strict JSON output mode.

        Images are placed first in the content list (Gemini processes them
        before text), followed by the combined system + user prompt.
        """
        from google.genai import types

        combined_text = "%s\n\nUser instruction:\n%s" % (system_prompt, user_prompt)

        # Build the content list: images first, then text
        contents: list = []
        if images:
            for img in images:
                contents.append(img)
        contents.append(combined_text)

        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            return response.text
        except Exception as exc:
            raise RuntimeError(
                "Gemini API call failed: %s" % exc
            ) from exc


# ============================================================================
# GroqProvider — llama-4-scout (FREE tier, vision, very fast)
# ============================================================================

class GroqProvider(BaseLLMProvider):
    """
    LLM provider backed by Groq API.

    Recommended FREE alternative to Gemini.  Uses llama-4-scout-17b which
    supports vision (image inputs) and structured JSON output.

    Get a free API key at: https://console.groq.com

    Configuration:
        API key: GROQ_API_KEY environment variable or explicit api_key=
        Model:   llama-3.2-90b-vision-preview  (vision, free)

    Note: Images are base64-encoded and sent via OpenAI-compatible chat API.
    """

    DEFAULT_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        api_key: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key or os.getenv("GROQ_API_KEY", "")

        if not self._api_key:
            raise RuntimeError(
                "GroqProvider requires GROQ_API_KEY. "
                "Get a free key at https://console.groq.com and set it via "
                "environment variable or pass api_key= explicitly."
            )

        try:
            from groq import Groq  # pip install groq
        except ImportError:
            raise ImportError(
                "groq package is required for GroqProvider. "
                "Install with:  pip install groq"
            )

        from groq import Groq
        self._client = Groq(api_key=self._api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Text-only generation.  Delegates to generate_multimodal(images=None)."""
        return self.generate_multimodal(system_prompt, user_prompt, images=None)

    def generate_multimodal(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[Image.Image]] = None,
    ) -> str:
        """
        Call Groq with optional images using the OpenAI-compatible chat API.

        Images are base64-encoded and sent as image_url content parts,
        which is the standard vision format for llama-4-scout on Groq.
        """
        import base64, io

        # Build user message content
        user_content: list = []

        if images:
            for img in images:
                # Convert PIL → base64 PNG
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })

        user_content.append({"type": "text", "text": user_prompt})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ]

        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
            )
            return response.choices[0].message.content
        except Exception as exc:
            raise RuntimeError("Groq API call failed: %s" % exc) from exc


# ============================================================================
# OpenAIProvider — GPT-4o-mini (vision + JSON mode)
# ============================================================================

class OpenAIProvider(BaseLLMProvider):
    """
    LLM provider backed by OpenAI GPT-4o-mini.

    Good paid alternative. New accounts get ~$5 free credit which is
    plenty for development and demos (GPT-4o-mini is very cheap).

    Get an API key at: https://platform.openai.com/api-keys

    Configuration:
        API key: OPENAI_API_KEY environment variable or explicit api_key=
        Model:   gpt-4o-mini  (vision, cheap, fast)
    """

    DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        api_key: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")

        if not self._api_key:
            raise RuntimeError(
                "OpenAIProvider requires OPENAI_API_KEY. "
                "Get a key at https://platform.openai.com/api-keys and set it "
                "via environment variable or pass api_key= explicitly."
            )

        try:
            from openai import OpenAI  # pip install openai
        except ImportError:
            raise ImportError(
                "openai package is required for OpenAIProvider. "
                "Install with:  pip install openai"
            )

        from openai import OpenAI
        self._client = OpenAI(api_key=self._api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Text-only generation.  Delegates to generate_multimodal(images=None)."""
        return self.generate_multimodal(system_prompt, user_prompt, images=None)

    def generate_multimodal(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[Image.Image]] = None,
    ) -> str:
        """
        Call GPT-4o-mini with optional images via the standard OpenAI chat API.
        """
        import base64, io

        user_content: list = []

        if images:
            for img in images:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"},
                })

        user_content.append({"type": "text", "text": user_prompt})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ]

        try:
            response = self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
            )
            return response.choices[0].message.content
        except Exception as exc:
            raise RuntimeError("OpenAI API call failed: %s" % exc) from exc


# ============================================================================
# Factory — auto-select provider from LLM_PROVIDER env var
# ============================================================================

def make_provider(api_key: str | None = None) -> BaseLLMProvider:
    """
    Factory that creates the configured LLM provider.

    Reads the LLM_PROVIDER environment variable:
        "groq"    →  GroqProvider   (free, recommended when Gemini quota is hit)
        "openai"  →  OpenAIProvider (gpt-4o-mini, cheap paid)
        "gemini"  →  GeminiProvider (default)

    The corresponding API key env var must also be set:
        GROQ_API_KEY   for groq
        OPENAI_API_KEY for openai
        GEMINI_API_KEY for gemini

    Example (in Colab):
        import os
        os.environ["LLM_PROVIDER"] = "groq"
        os.environ["GROQ_API_KEY"]  = "gsk_..."

    Args:
        api_key: Optional override; passed to whichever provider is selected.

    Returns:
        Configured BaseLLMProvider instance.
    """
    backend = os.getenv("LLM_PROVIDER", "gemini").lower().strip()
    print(f"🤖 [make_provider] LLM_PROVIDER is set to: '{backend}'")

    if backend == "groq":
        return GroqProvider(api_key=api_key or os.getenv("GROQ_API_KEY"))
    elif backend == "openai":
        return OpenAIProvider(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    else:
        # Default: Gemini — reads GEMINI_API_KEY
        return GeminiProvider(api_key=api_key or os.getenv("GEMINI_API_KEY"))
