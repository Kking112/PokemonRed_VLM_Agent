"""Abstract base classes for Manager and Worker agents."""

from abc import ABC, abstractmethod
from typing import List, Union, Optional, Any, Dict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from pydantic import BaseModel


class AgentConfig(BaseModel):
    """Base configuration for agents."""
    
    model: str
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    quantization: str = "4bit"  # "4bit", "8bit", "bf16", "fp16"
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    use_gradient_checkpointing: bool = True
    device_map: str = "auto"
    
    class Config:
        extra = "allow"


class AbstractAgent(nn.Module, ABC):
    """Abstract base class for Manager and Worker agents.
    
    This class defines the interface that both Manager (high-level planner)
    and Worker (low-level executor) must implement. It handles model loading
    via Unsloth, LoRA adapter management, and provides freeze/unfreeze capabilities.
    """
    
    def __init__(self, config: AgentConfig):
        super().__init__()
        self.config = config
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self.processor: Optional[Any] = None
        self._frozen: bool = False
        
    @abstractmethod
    def load_backbone(self) -> None:
        """Load the base model with Unsloth optimizations.
        
        This method should:
        1. Load the model using Unsloth utilities
        2. Apply quantization if specified
        3. Set up LoRA adapters
        4. Initialize tokenizer/processor
        """
        pass
    
    @abstractmethod
    def forward(
        self,
        images: Optional[List[Image.Image]] = None,
        text: Optional[str] = None,
        **kwargs
    ) -> Union[torch.Tensor, str, Dict[str, torch.Tensor]]:
        """Forward pass through the model.
        
        Args:
            images: List of PIL Images for visual input
            text: Text input (instructions, prompts, etc.)
            **kwargs: Additional model-specific arguments
            
        Returns:
            Model outputs (can be logits, generated text, or dict of outputs)
        """
        pass
    
    @abstractmethod
    def save_adapter(self, path: Union[str, Path]) -> None:
        """Save the LoRA adapter weights.
        
        Args:
            path: Directory or file path to save adapters
        """
        pass
    
    @abstractmethod
    def load_adapter(self, path: Union[str, Path]) -> None:
        """Load LoRA adapter weights from disk.
        
        Args:
            path: Directory or file path to load adapters from
        """
        pass
    
    def freeze(self) -> None:
        """Freeze all model parameters (disable training)."""
        if self.model is not None:
            for param in self.model.parameters():
                param.requires_grad = False
        self._frozen = True
        
    def unfreeze(self) -> None:
        """Unfreeze model parameters (enable training).
        
        Note: This will only unfreeze LoRA parameters, not the base model.
        """
        if self.model is not None:
            # Only unfreeze LoRA parameters, keep base model frozen
            for name, param in self.model.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True
        self._frozen = False
        
    def is_frozen(self) -> bool:
        """Check if the agent is frozen."""
        return self._frozen
    
    def get_trainable_parameters(self) -> int:
        """Get count of trainable parameters."""
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def get_total_parameters(self) -> int:
        """Get count of total parameters."""
        if self.model is None:
            return 0
        return sum(p.numel() for p in self.model.parameters())
    
    def print_trainable_parameters(self) -> None:
        """Print statistics about trainable parameters."""
        trainable = self.get_trainable_parameters()
        total = self.get_total_parameters()
        percentage = 100 * trainable / total if total > 0 else 0
        print(f"Trainable params: {trainable:,} || Total params: {total:,} || Trainable%: {percentage:.2f}%")
