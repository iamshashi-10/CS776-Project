"""
Model Registry — Singleton model loader for Colab-friendly restarts.

Load heavy models ONCE in Cell 1, then restart just the server code
in Cell 2 without reloading ~12GB of weights.

Usage (Colab):
    # Cell 1 — run ONCE (takes ~30s)
    from model_registry import models
    models.load_all()

    # Cell 2 — restart freely, models stay in memory
    # ... start server ...
"""

import os
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


class ModelRegistry:
    """Lazy-loading, cached model container. Models load once and persist."""

    def __init__(self):
        self.pipe_edit = None
        self.smol_model = None
        self.smol_processor = None
        self.ip_adapter_loaded = False
        self._loaded = False

    @property
    def is_loaded(self):
        return self._loaded

    def load_all(self):
        """Load all models. Safe to call multiple times — skips if already loaded."""
        if self._loaded:
            print("✓ Models already in memory — skipping reload.")
            return
        self._load_pipeline()
        self._load_ip_adapter()
        self._load_smolvlm()
        self._loaded = True
        print("═" * 60)
        print("  All models ready.")
        print("═" * 60)

    def unload(self):
        """Free all models from GPU/CPU memory. Call models.load_all() to reload."""
        import gc
        if self.pipe_edit is not None:
            self.pipe_edit.to("cpu")
            del self.pipe_edit
            self.pipe_edit = None
        if self.smol_model is not None:
            self.smol_model.to("cpu")
            del self.smol_model
            self.smol_model = None
        self.smol_processor = None
        self.ip_adapter_loaded = False
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("✓ All models unloaded. VRAM freed.")

    def _load_pipeline(self):
        """Load CosXL pipeline + INT8 quantization."""
        import bitsandbytes as bnb
        from safetensors.torch import load_file
        from diffusers import EDMEulerScheduler, AutoencoderKL
        from custom_pipeline import StableDiffusionXLInstructPix2PixPipeline

        print("═" * 60)
        print("  Loading models …")
        print("═" * 60)

        edit_file = str(MODELS_DIR / "cosxl_edit.safetensors")

        vae = AutoencoderKL.from_pretrained(
            str(MODELS_DIR / "sdxl-vae-fp16-fix"), torch_dtype=torch.float16,
        )
        self.pipe_edit = StableDiffusionXLInstructPix2PixPipeline.from_single_file(
            edit_file, num_in_channels=8, is_cosxl_edit=True, vae=vae,
            torch_dtype=torch.float16,
        )
        self.pipe_edit.scheduler = EDMEulerScheduler(
            sigma_min=0.002, sigma_max=120.0, sigma_data=1.0,
            prediction_type="v_prediction", sigma_schedule="exponential",
        )
        self.pipe_edit.to("cuda")

        # INT8 quantization
        quant_path = os.getenv(
            "COSXL_EDIT_INT8_PATH",
            str(MODELS_DIR / "cosxl_edit_int8.safetensors"),
        )
        if os.path.exists(quant_path):
            print(f"Loading quantized weights from {quant_path}")
            state = load_file(quant_path)
            self._replace_linear_with_int8(self.pipe_edit.unet)
            self._load_prefixed_state(self.pipe_edit.unet, state, "unet.")
            self._load_prefixed_state(self.pipe_edit.text_encoder, state, "text_encoder.")
            self._load_prefixed_state(self.pipe_edit.text_encoder_2, state, "text_encoder_2.")
            self._load_prefixed_state(self.pipe_edit.vae, state, "vae.")

    def _load_ip_adapter(self):
        """Load IP-Adapter for style transfer."""
        for wn in ["ip-adapter-plus_sdxl_vit-h.safetensors", "ip-adapter-plus_sdxl_vit-h.bin"]:
            try:
                self.pipe_edit.load_ip_adapter(
                    "h94/IP-Adapter", subfolder="sdxl_models",
                    weight_name=wn, image_encoder_folder="models/image_encoder",
                )
                self.pipe_edit.set_ip_adapter_scale(0.6)
                self.ip_adapter_loaded = True
                print(f"✓ IP-Adapter loaded ({wn})")
                return
            except Exception:
                continue
        print("⚠ IP-Adapter not loaded — style-reference features disabled.")

    def _load_smolvlm(self):
        """Load SmolVLM + optional LoRA adapter."""
        from transformers import AutoProcessor, AutoModelForImageTextToText
        from peft import PeftModel

        SMOL_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
        SMOL_LORA_PATH = str(MODELS_DIR / "smol500_lora")
        SMOL_DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        try:
            self.smol_processor = AutoProcessor.from_pretrained(SMOL_MODEL_ID)
            base_model = AutoModelForImageTextToText.from_pretrained(
                SMOL_MODEL_ID, torch_dtype=SMOL_DTYPE,
            )
            if os.path.exists(SMOL_LORA_PATH):
                self.smol_model = PeftModel.from_pretrained(base_model, SMOL_LORA_PATH)
                print("✓ SmolVLM LoRA adapter loaded.")
            else:
                self.smol_model = base_model
                print("✓ SmolVLM base model loaded (no LoRA).")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.smol_model = self.smol_model.to(device).eval()
        except Exception as e:
            print(f"⚠ SmolVLM load failed: {e}")

    # ── Utility methods (moved from combined_app.py) ──

    @staticmethod
    def _replace_linear_with_int8(module):
        import bitsandbytes as bnb
        replaced = 0
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear):
                device = child.weight.device
                new_linear = bnb.nn.Linear8bitLt(
                    child.in_features, child.out_features,
                    bias=child.bias is not None, has_fp16_weights=False, threshold=6.0,
                )
                state = {k: v.detach().cpu() for k, v in child.state_dict().items()}
                new_linear.load_state_dict(state, strict=False)
                new_linear = new_linear.to(device)
                setattr(module, name, new_linear)
                replaced += 1
            else:
                replaced += ModelRegistry._replace_linear_with_int8(child)
        return replaced

    @staticmethod
    def _load_prefixed_state(module, state, prefix):
        sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        missing, unexpected = module.load_state_dict(sub, strict=False)
        if missing or unexpected:
            print(f"State load for {prefix}: missing={len(missing)} unexpected={len(unexpected)}")


# ── Module-level singleton ──
# Import this from anywhere: `from model_registry import models`
models = ModelRegistry()
