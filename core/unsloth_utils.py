"""Utilities for loading models with Unsloth optimizations."""

from typing import Optional, Tuple, Any
import torch
from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


def get_quantization_config(quantization: str = "4bit") -> Optional[BitsAndBytesConfig]:
    """Get quantization configuration for model loading.
    
    Args:
        quantization: Type of quantization ("4bit", "8bit", or None)
        
    Returns:
        BitsAndBytesConfig or None
    """
    if quantization == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            bnb_8bit_compute_dtype=torch.bfloat16,
        )
    return None


def get_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
    task_type: str = "CAUSAL_LM",
) -> LoraConfig:
    """Get LoRA configuration for PEFT.
    
    Args:
        r: LoRA rank
        lora_alpha: LoRA alpha parameter
        lora_dropout: Dropout probability for LoRA layers
        target_modules: List of module names to apply LoRA to
        task_type: Type of task for PEFT
        
    Returns:
        LoraConfig
    """
    if target_modules is None:
        # Default target modules for common architectures
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=task_type,
    )


def setup_lora_adapters(
    model: Any,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
) -> Any:
    """Apply LoRA adapters to a model using PEFT.
    
    Args:
        model: The base model to apply LoRA to
        r: LoRA rank
        lora_alpha: LoRA alpha parameter
        lora_dropout: Dropout probability for LoRA layers
        target_modules: List of module names to apply LoRA to
        
    Returns:
        Model with LoRA adapters applied
    """
    lora_config = get_lora_config(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )
    
    return get_peft_model(model, lora_config)


def load_model_with_unsloth(
    model_name: str,
    quantization: str = "4bit",
    max_seq_length: int = 2048,
    device_map: str = "auto",
    use_gradient_checkpointing: bool = True,
) -> Tuple[Any, Any]:
    """Load a vision-language model with Unsloth optimizations.
    
    Args:
        model_name: HuggingFace model identifier
        quantization: Quantization type ("4bit", "8bit", "bf16", "fp16")
        max_seq_length: Maximum sequence length
        device_map: Device mapping strategy
        use_gradient_checkpointing: Whether to use gradient checkpointing
        
    Returns:
        Tuple of (model, tokenizer/processor)
    """
    try:
        # Try to use Unsloth for supported models
        from unsloth import FastLanguageModel
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=(quantization == "4bit"),
            device_map=device_map,
        )
        
        if use_gradient_checkpointing:
            model = FastLanguageModel.get_peft_model(
                model,
                r=16,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ],
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
        
        print(f"✓ Loaded {model_name} with Unsloth optimizations")
        return model, tokenizer
        
    except (ImportError, Exception) as e:
        print(f"⚠ Unsloth not available or failed ({e}), falling back to standard loading")
        
        # Fallback to standard transformers loading
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
        
        quantization_config = get_quantization_config(quantization)
        
        # Determine compute dtype
        if quantization in ["4bit", "8bit"]:
            torch_dtype = torch.bfloat16
        elif quantization == "bf16":
            torch_dtype = torch.bfloat16
        elif quantization == "fp16":
            torch_dtype = torch.float16
        else:
            torch_dtype = "auto"
        
        # Try to load as vision-language model first
        try:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=True,
            )
            
            if use_gradient_checkpointing:
                model.gradient_checkpointing_enable()
            
            print(f"✓ Loaded {model_name} with standard transformers (vision-language)")
            return model, processor
            
        except Exception:
            # Fallback to text-only model
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=True,
            )
            
            if use_gradient_checkpointing:
                model.gradient_checkpointing_enable()
            
            print(f"✓ Loaded {model_name} with standard transformers (text-only)")
            return model, tokenizer


def print_model_memory_usage(model: Any) -> None:
    """Print memory usage statistics for a model.
    
    Args:
        model: The model to analyze
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3  # GB
        print(f"GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Trainable Percentage: {100 * trainable_params / total_params:.2f}%")
