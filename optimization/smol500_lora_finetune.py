"""
LoRA Finetuning script for SmolVLM-500M-Instruct
Uses PEFT (Parameter-Efficient Fine-Tuning) for memory-efficient training
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import math
import os
import json
from PIL import Image
from tqdm import tqdm
from bitsandbytes.optim import AdamW8bit
import wandb
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import LoraConfig, get_peft_model, TaskType

# Configuration
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
OUTPUT_LORA_PATH = "models/smol500_lora"  # Directory for LoRA adapter
DATASET_PATH = "dataset.json"

# LoRA Configuration
LORA_R = 16  # LoRA rank (higher = more parameters, more capacity)
LORA_ALPHA = 32  # LoRA alpha (scaling factor, typically 2x rank)
LORA_DROPOUT = 0.1  # LoRA dropout
TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]  # Target attention modules

# Training hyperparameters
LR = 1e-4  # Higher LR for LoRA (typically 1e-4 to 5e-4)
EPOCHS = 3
GRAD_ACCUM_STEPS = 1
BATCH_SIZE = 2  # Can use larger batch size with LoRA
MAX_NEW_TOKENS = 500

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32

print(f"Using device: {DEVICE}")
print(f"LoRA Config: r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}")


def lr_schedule(step, max_steps):
    """Learning rate schedule with warmup and cosine decay"""
    x = step / max_steps
    if x < 0.1:
        return 0.1 * LR + 0.9 * LR * x / 0.1
    else:
        return 0.1 * LR + 0.9 * LR * (1 + math.cos(math.pi * (x - 0.1))) / 2


class SmolVLMDataset(Dataset):
    """Dataset for SmolVLM finetuning"""
    
    def __init__(self, dataset_path=DATASET_PATH, processor=None):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_file = os.path.join(script_dir, dataset_path)
        
        with open(dataset_file, 'r') as f:
            self.data = json.load(f)
        
        self.processor = processor
        self.script_dir = script_dir
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        # Load image
        image_path = os.path.join(self.script_dir, sample["relative_path"])
        image = Image.open(image_path).convert("RGB")
        
        # Get question and answer
        question = sample["prompt"]
        answer = sample["caption"]
        
        # Format for SmolVLM chat template
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}]
            }
        ]
        
        return {
            "image": image,
            "messages": messages,
            "question": question,
            "answer": answer
        }


def collate_fn(batch, processor):
    """Collate function for DataLoader"""
    images = [item["image"] for item in batch]
    messages = [item["messages"] for item in batch]
    
    # Apply chat template (full conversation including answer)
    prompts = [processor.apply_chat_template(msg, add_generation_prompt=False, tokenize=False) for msg in messages]
    
    # Process images and text
    inputs = processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048
    )
    
    # Create labels: mask out the question part, keep only answer
    labels = inputs["input_ids"].clone()
    
    # Find where assistant response starts
    for i, (msg, prompt) in enumerate(zip(messages, prompts)):
        # Get question and answer text
        question = msg[0]["content"][1]["text"]  # User question text
        answer = msg[1]["content"][0]["text"]    # Assistant answer
        
        # Find where answer starts in the prompt
        answer_start_char = prompt.find(answer)
        if answer_start_char != -1:
            # Tokenize up to answer start
            prompt_before_answer = prompt[:answer_start_char]
            tokens_before_answer = processor.tokenizer.encode(prompt_before_answer, add_special_tokens=False)
            answer_start_token_idx = len(tokens_before_answer)
            
            # Mask everything before answer (set to -100 to ignore in loss)
            if answer_start_token_idx < labels.shape[1]:
                labels[i, :answer_start_token_idx] = -100
        else:
            # Fallback: mask first 80% of tokens (approximate)
            mask_length = int(labels.shape[1] * 0.8)
            labels[i, :mask_length] = -100
    
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "pixel_values": inputs["pixel_values"],
        "labels": labels
    }


def print_trainable_parameters(model):
    """Print the number of trainable parameters in the model"""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_param:,} || "
        f"Trainable%: {100 * trainable_params / all_param:.4f}%"
    )


def main():
    # Initialize wandb
    wandb.init(
        project="smolvlm-lora-ft",
        config={
            "EPOCHS": EPOCHS,
            "GRAD_ACCUM_STEPS": GRAD_ACCUM_STEPS,
            "LR": LR,
            "BATCH_SIZE": BATCH_SIZE,
            "MODEL_ID": MODEL_ID,
            "LORA_R": LORA_R,
            "LORA_ALPHA": LORA_ALPHA,
            "LORA_DROPOUT": LORA_DROPOUT,
        },
    )
    
    print(f"Loading model: {MODEL_ID}")
    
    # Load processor and model
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=torch_dtype,
    )
    
    # Freeze vision encoder BEFORE applying LoRA (easier to access)
    # Try different possible paths to find vision_model
    vision_model = None
    if hasattr(model, 'model') and hasattr(model.model, 'vision_model'):
        vision_model = model.model.vision_model
    elif hasattr(model, 'vision_model'):
        vision_model = model.vision_model
    
    if vision_model is not None:
        for param in vision_model.parameters():
            param.requires_grad = False
        print("Vision encoder frozen.")
    else:
        print("Warning: Could not find vision_model to freeze. LoRA will only train text model layers.")
    
    # Configure LoRA
    # For SmolVLM, we target the language model's attention layers
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,  # Causal language modeling
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
    )
    
    # Apply LoRA to model (this will only add LoRA to text model layers matching TARGET_MODULES)
    model = get_peft_model(model, peft_config)
    
    # Enable input requires_grads - REQUIRED for LoRA with gradient checkpointing
    # This ensures gradients flow through input embeddings
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        print("Input requires_grads enabled (required for LoRA + gradient checkpointing).")
    elif hasattr(model, "base_model") and hasattr(model.base_model, "enable_input_require_grads"):
        model.base_model.enable_input_require_grads()
        print("Input requires_grads enabled via base_model (required for LoRA + gradient checkpointing).")
    
    # Print trainable parameters
    print("\n" + "="*50)
    print("Model Parameters:")
    print_trainable_parameters(model)
    print("="*50 + "\n")
    
    # Verify LoRA parameters are trainable
    lora_params = [p for p in model.parameters() if p.requires_grad]
    if len(lora_params) == 0:
        raise RuntimeError("ERROR: No trainable parameters found! LoRA adapter may not be applied correctly.")
    print(f"Found {len(lora_params)} trainable parameter tensors")
    
    model = model.to(DEVICE)
    
    # Set model to training mode AFTER moving to device
    model.train()
    
    # Enable gradient checkpointing to save memory (but disable use_cache)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled.")
    
    # Create dataset
    dataset = SmolVLMDataset(dataset_path=DATASET_PATH, processor=processor)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, processor)
    )
    
    # Setup optimizer (only for trainable LoRA parameters)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW8bit(
        trainable_params,
        lr=LR,
        betas=(0.9, 0.95),
        eps=1e-6,
    )
    
    # Calculate total steps
    total_steps = EPOCHS * len(dataloader) // GRAD_ACCUM_STEPS
    pbar = tqdm(total=total_steps, desc="Training")
    
    step = 0
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        
        for batch_idx, batch in enumerate(dataloader):
            # Move batch to device
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            pixel_values = batch["pixel_values"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            
            # Forward pass
            # Ensure use_cache=False when gradient checkpointing is enabled
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                labels=labels,
                use_cache=False,  # Required when gradient checkpointing is enabled
            )
            
            loss = outputs.loss
            
            # Check if loss is valid
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Invalid loss value: {loss.item()}, skipping batch")
                continue
            
            # Backward pass
            loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
                # Update learning rate
                current_step = step // GRAD_ACCUM_STEPS
                lr = lr_schedule(current_step, total_steps)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                
                # Optimizer step
                optimizer.step()
                optimizer.zero_grad()
                
                step += 1
                pbar.update(1)
                
                # Log metrics
                pbar.set_postfix({
                    "step": current_step,
                    "loss": loss.item(),
                    "lr": lr
                })
                wandb.log({
                    "loss/train": loss.item(),
                    "lr": lr,
                    "epoch": epoch + 1,
                    "step": current_step
                })
    
    pbar.close()
    wandb.finish()
    
    # Save LoRA adapter
    print(f"\nSaving LoRA adapter to {OUTPUT_LORA_PATH}...")
    
    # Create output directory if it doesn't exist
    if not os.path.exists(OUTPUT_LORA_PATH):
        os.makedirs(OUTPUT_LORA_PATH, exist_ok=True)
    
    # Save LoRA adapter (only saves LoRA weights, not full model)
    model.save_pretrained(OUTPUT_LORA_PATH)
    
    # Also save processor for convenience
    processor.save_pretrained(OUTPUT_LORA_PATH)
    
    print(f"✓ LoRA adapter saved to {OUTPUT_LORA_PATH}")
    
    # Calculate adapter size
    adapter_size = 0
    for file in os.listdir(OUTPUT_LORA_PATH):
        file_path = os.path.join(OUTPUT_LORA_PATH, file)
        if os.path.isfile(file_path):
            adapter_size += os.path.getsize(file_path)
    
    print(f"Adapter size: {adapter_size / (1024**2):.2f} MB")
    print("\nTo use this LoRA adapter, load it with:")
    print(f"  from peft import PeftModel")
    print(f"  base_model = AutoModelForVision2Seq.from_pretrained('{MODEL_ID}')")
    print(f"  model = PeftModel.from_pretrained(base_model, '{OUTPUT_LORA_PATH}')")


if __name__ == "__main__":
    main()

