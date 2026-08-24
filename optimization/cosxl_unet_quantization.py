#!/usr/bin/env python3
"""
Quantize the UNet component of cosxl_edit.safetensors to INT8 using BitsAndBytes
and save to a new safetensors file.
"""

import os
import torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from diffusers import StableDiffusionXLInstructPix2PixPipeline, AutoencoderKL, BitsAndBytesConfig
from diffusers.quantizers import PipelineQuantizationConfig

def quantize_unet_to_int8(
    input_model_path: str,
    output_model_path: str,
    vae_path: str = None,
    device: str = "cuda"
):
    """
    Quantize the UNet component of a safetensors model to INT8 using BitsAndBytes.
    
    Args:
        input_model_path: Path to the input safetensors file
        output_model_path: Path to save the quantized safetensors file
        vae_path: Path to the VAE (required for loading the pipeline)
        device: Device to use for quantization (default: "cuda")
    """
    print(f"Loading original model from {input_model_path}...")
    
    # Load original safetensors to preserve all components
    print("Reading original safetensors file...")
    original_state_dict = load_file(input_model_path)
    print(f"Original file contains {len(original_state_dict)} tensors")
    
    # Determine VAE path
    if vae_path is None:
        model_dir = Path(input_model_path).parent
        vae_path = model_dir / "sdxl-vae-fp16-fix"
        if not vae_path.exists():
            raise ValueError(f"VAE path not found at {vae_path}. Please specify vae_path.")
    
    # Load VAE
    print(f"Loading VAE from {vae_path}...")
    vae = AutoencoderKL.from_pretrained(str(vae_path), torch_dtype=torch.float16)
    
    # Load pipeline first without quantization
    print("Loading pipeline (without quantization)...")
    pipe = StableDiffusionXLInstructPix2PixPipeline.from_single_file(
        input_model_path,
        num_in_channels=8,
        is_cosxl_edit=True,
        vae=vae,
        torch_dtype=torch.float16,
    )
    
    # Move UNet to device first (before quantization)
    print(f"Moving UNet to {device}...")
    if device == "cuda" and torch.cuda.is_available():
        pipe.unet = pipe.unet.to(device)
    else:
        raise RuntimeError("CUDA is required for BitsAndBytes quantization")
    
    # Configure BitsAndBytes 8-bit quantization for UNet only
    # 8-bit is more reliable, simpler, and provides ~50% size reduction
    print("Configuring BitsAndBytes 8-bit quantization for UNet...")
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,  # Use 8-bit instead of 4-bit for better reliability
        llm_int8_threshold=6.0,
    )
    
    # Apply quantization to UNet using diffusers utilities
    # This must be done AFTER moving to device
    print("Applying quantization to UNet...")
    from diffusers.quantizers.bitsandbytes.utils import replace_with_bnb_linear
    
    replace_with_bnb_linear(
        pipe.unet,
        quantization_config=bnb_config,
        modules_to_not_convert=[],  # Empty list, not None
        current_key_name=["unet"],  # Should be a list, not a string
    )
    
    # Trigger quantization by accessing parameters and running a forward pass
    # BitsAndBytes quantizes weights when they're first accessed on CUDA
    print("Triggering quantization by accessing parameters...")
    
    # Force quantization by accessing weight parameters
    import bitsandbytes as bnb
    for name, module in pipe.unet.named_modules():
        # Check for 8-bit quantized linear layers (Linear8bitLt is the correct class name)
        if isinstance(module, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
            # Access the weight to trigger quantization
            try:
                _ = module.weight
            except:
                pass
    
    # Run a dummy forward pass to ensure quantization is complete
    print("Running dummy forward pass to finalize quantization...")
    dummy_input = torch.randn(1, 8, 64, 64, dtype=torch.float16, device=device)
    dummy_timestep = torch.tensor([500], dtype=torch.long, device=device)
    dummy_text_embeds = torch.randn(1, 2048, dtype=torch.float16, device=device)
    dummy_time_ids = torch.randn(1, 6, dtype=torch.float16, device=device)
    
    with torch.no_grad():
        try:
            _ = pipe.unet(
                dummy_input,
                dummy_timestep,
                encoder_hidden_states=torch.randn(1, 77, 2048, dtype=torch.float16, device=device),
                added_cond_kwargs={"text_embeds": dummy_text_embeds, "time_ids": dummy_time_ids},
            )
            print("Dummy forward pass completed successfully - quantization triggered.")
        except Exception as e:
            print(f"Warning: Dummy forward pass failed: {e}")
            print("Continuing anyway - accessing parameters should have triggered quantization.")
    
    # Extract quantized UNet state dict
    print("Extracting quantized UNet state dict...")
    
    # Filter out meta tensors - only get real tensors that can be saved
    quantized_unet_state_dict = {}
    full_state_dict = pipe.unet.state_dict()
    
    meta_tensors_skipped = 0
    for key, value in full_state_dict.items():
        # Skip meta tensors - they have no actual data
        try:
            # Check if it's a meta tensor by trying to access device
            if hasattr(value, 'device'):
                device_str = str(value.device)
                if device_str == 'meta':
                    meta_tensors_skipped += 1
                    continue
                
                # Try to move to CPU to verify it's a real tensor
                try:
                    cpu_value = value.cpu() if value.device.type != 'cpu' else value
                    quantized_unet_state_dict[key] = cpu_value
                except NotImplementedError:
                    # This is likely a meta tensor or quantized parameter that can't be moved
                    meta_tensors_skipped += 1
                    continue
            else:
                # Not a tensor, save as-is
                quantized_unet_state_dict[key] = value
        except Exception as e:
            # Skip tensors that can't be processed
            print(f"  Warning: Could not process tensor {key}: {e}")
            meta_tensors_skipped += 1
            continue
    
    if meta_tensors_skipped > 0:
        print(f"  Skipped {meta_tensors_skipped} meta/unserializable tensors")
    
    # Filter UNet keys from original state dict
    print("Filtering UNet components from original state dict...")
    unet_keys_to_replace = set()
    for key in original_state_dict.keys():
        if key.startswith("model.diffusion_model.") or key.startswith("unet."):
            unet_keys_to_replace.add(key)
    
    print(f"Found {len(unet_keys_to_replace)} UNet keys in original file")
    print(f"Quantized UNet has {len(quantized_unet_state_dict)} parameters")
    
    # Normalize quantized UNet keys to use model.diffusion_model.* format
    print("Normalizing quantized UNet keys...")
    normalized_quantized_dict = {}
    normalized_keys_set = set()  # Track which keys we have quantized versions of
    
    for quantized_key, quantized_value in quantized_unet_state_dict.items():
        # Normalize key format to match original safetensors
        if quantized_key.startswith("model.diffusion_model."):
            # Already in correct format
            normalized_key = quantized_key
        elif quantized_key.startswith("unet."):
            # Convert unet.* to model.diffusion_model.*
            normalized_key = quantized_key.replace("unet.", "model.diffusion_model.", 1)
        else:
            # Keys without prefix (shouldn't happen, but handle it)
            normalized_key = f"model.diffusion_model.{quantized_key}"
        
        normalized_quantized_dict[normalized_key] = quantized_value
        normalized_keys_set.add(normalized_key)
        
        # Extract base key for matching original weights
        # For 8-bit: "weight.SCB" -> "weight"
        for suffix in [".SCB", ".weight_format", "_fp16_statistics", "_fp16_format", 
                       ".quant_state.bitsandbytes__nf4", ".quant_state.bitsandbytes__fp4",
                       ".quant_state"]:
            if suffix in base_key:
                base_key = base_key.rsplit(suffix, 1)[0]
                break
        normalized_keys_set.add(base_key)  # Track base keys for matching
    
    print(f"Normalized to {len(normalized_quantized_dict)} quantized keys")
    
    # Create new state dict with quantized UNet and original other components
    print("Merging quantized UNet with original components...")
    merged_state_dict = {}
    
    # First, add all non-UNet components from original
    for key, value in original_state_dict.items():
        if key not in unet_keys_to_replace:
            merged_state_dict[key] = value
    
    # Add quantized UNet keys (these REPLACE the original weights)
    for normalized_key, quantized_value in normalized_quantized_dict.items():
        merged_state_dict[normalized_key] = quantized_value
    
    # Build a set of original keys that have quantized versions
    # This is critical to avoid preserving duplicates
    quantized_original_keys = set()
    for quantized_key in normalized_keys_set:
        # Extract the original key name (remove quantization suffixes)
        original_key = quantized_key
        # Remove 8-bit quantization suffixes (.SCB, statistics, etc.)
        if ".SCB" in original_key:
            original_key = original_key.replace(".SCB", "")
        if "_fp16_statistics" in original_key:
            original_key = original_key.replace("_fp16_statistics", "")
        if "_fp16_format" in original_key:
            original_key = original_key.replace("_fp16_format", "")
        if ".weight_format" in original_key:
            original_key = original_key.replace(".weight_format", "")
        # Remove 4-bit quantization suffixes
        if ".quant_state" in original_key:
            original_key = original_key.rsplit(".quant_state", 1)[0]
        quantized_original_keys.add(original_key)
    
    print(f"  Mapped {len(quantized_original_keys)} original keys that were quantized")
    
    # Only preserve original UNet keys that were NOT quantized
    # This prevents duplicates and reduces file size significantly
    preserved_original_keys = 0
    skipped_keys = 0
    
    for key in unet_keys_to_replace:
        # Check if this original key has a quantized version
        key_has_quantized = key in quantized_original_keys
        
        # Only preserve if NOT quantized
        if not key_has_quantized:
            merged_state_dict[key] = original_state_dict[key]
            preserved_original_keys += 1
        else:
            skipped_keys += 1
    
    print(f"  Preserved {preserved_original_keys} non-quantized UNet keys (embeddings, etc.)")
    print(f"  Skipped {skipped_keys} original keys (replaced with quantized versions)")
    
    print(f"Merged state dict has {len(merged_state_dict)} tensors")
    
    # Save quantized model
    print(f"Saving quantized model to {output_model_path}...")
    save_file(merged_state_dict, output_model_path)
    
    # Calculate size reduction
    original_size = os.path.getsize(input_model_path) / (1024**3)  # GB
    quantized_size = os.path.getsize(output_model_path) / (1024**3)  # GB
    reduction = (1 - quantized_size / original_size) * 100
    
    print(f"\n✓ Quantization complete!")
    print(f"  Original size: {original_size:.2f} GB")
    print(f"  Quantized size: {quantized_size:.2f} GB")
    print(f"  Size reduction: {reduction:.1f}%")
    print(f"  Output saved to: {output_model_path}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Quantize UNet to INT8 using BitsAndBytes")
    parser.add_argument(
        "--input",
        type=str,
        default="models/cosxl_edit.safetensors",
        help="Path to input safetensors file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/cosxl_edit_int8.safetensors",
        help="Path to output quantized safetensors file",
    )
    parser.add_argument(
        "--vae",
        type=str,
        default=None,
        help="Path to VAE (default: models/sdxl-vae-fp16-fix)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for quantization",
    )
    
    args = parser.parse_args()
    
    # Resolve paths relative to script directory
    script_dir = Path(__file__).parent
    input_path = script_dir / args.input if not os.path.isabs(args.input) else Path(args.input)
    output_path = script_dir / args.output if not os.path.isabs(args.output) else Path(args.output)
    vae_path = script_dir / args.vae if args.vae and not os.path.isabs(args.vae) else (Path(args.vae) if args.vae else None)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    quantize_unet_to_int8(
        input_model_path=str(input_path),
        output_model_path=str(output_path),
        vae_path=str(vae_path) if vae_path else None,
        device=args.device,
    )


if __name__ == "__main__":
    main()

