"""Worker agent implementation using LiquidAI LFM2.5-VL-1.2B for low-level action execution."""

from typing import List, Optional, Dict, Any, Union, Tuple
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from core.interfaces import AbstractAgent, AgentConfig
from core.unsloth_utils import load_model_with_unsloth, print_model_memory_usage
from .heads import ActionHead, ValueHead


class WorkerConfig(AgentConfig):
    """Configuration for the Worker agent."""
    
    model: str = "liquid/lfm-2.5-vl-1.2b"  # LiquidAI LFM2.5-VL-1.2B
    action_chunk_size: int = 1  # Number of actions to predict at once
    observation_format: str = "stacked_frames_text"  # "single_frame", "stacked_frames_text", etc.
    num_actions: int = 7  # Pokemon Red action space
    temperature: float = 1.0
    deterministic: bool = False  # For evaluation
    

class LiquidWorker(AbstractAgent):
    """Worker agent using LiquidAI LFM2.5-VL-1.2B for action execution.
    
    The Worker receives instructions from the Manager and executes
    low-level actions in the environment. It is trained to follow
    instructions while interacting with the game.
    """
    
    def __init__(self, config: WorkerConfig):
        super().__init__(config)
        self.config: WorkerConfig = config
        self.action_head: Optional[ActionHead] = None
        self.value_head: Optional[ValueHead] = None
        
    def load_backbone(self) -> None:
        """Load LiquidAI LFM2.5-VL-1.2B with Unsloth optimizations."""
        print(f"\n{'='*60}")
        print(f"Loading Worker: {self.config.model}")
        print(f"{'='*60}")
        
        self.model, self.processor = load_model_with_unsloth(
            model_name=self.config.model,
            quantization=self.config.quantization,
            max_seq_length=self.config.max_seq_length,
            device_map=self.config.device_map,
            use_gradient_checkpointing=self.config.use_gradient_checkpointing,
        )
        
        # Get hidden size from model config
        hidden_size = self.model.config.hidden_size
        
        # Add action head for policy
        self.action_head = ActionHead(
            hidden_size=hidden_size,
            num_actions=self.config.num_actions,
            action_chunk_size=self.config.action_chunk_size,
        )
        
        # Add value head for PPO training
        self.value_head = ValueHead(hidden_size=hidden_size)
        
        # Move heads to same device as model
        if torch.cuda.is_available():
            self.action_head = self.action_head.cuda()
            self.value_head = self.value_head.cuda()
        
        # Print model statistics
        print_model_memory_usage(self.model)
        print(f"{'='*60}\n")
    
    def forward(
        self,
        images: Optional[List[Image.Image]] = None,
        text: Optional[str] = None,
        return_dict: bool = True,
        **kwargs
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass through the Worker model.
        
        Args:
            images: List of PIL Images (game frames)
            text: Text input (Manager's instruction)
            return_dict: If True, return dict with all outputs
            **kwargs: Additional arguments
            
        Returns:
            Model outputs (hidden states for action/value heads)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_backbone() first.")
        
        # Build the prompt with instruction
        prompt = self._build_prompt(text)
        
        # Process inputs (image + text)
        if images is not None and len(images) > 0:
            # Multimodal input
            inputs = self.processor(
                text=prompt,
                images=images,
                return_tensors="pt",
                padding=True,
            )
        else:
            # Text-only input (fallback)
            inputs = self.processor(
                text=prompt,
                return_tensors="pt",
                padding=True,
            )
        
        # Move to device
        if torch.cuda.is_available():
            inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
        
        # Forward pass through model
        outputs = self.model(**inputs, output_hidden_states=True)
        
        # Get the last hidden state
        hidden_states = outputs.hidden_states[-1][:, -1, :]
        
        if return_dict:
            return {
                "hidden_states": hidden_states,
                "logits": outputs.logits,
            }
        else:
            return hidden_states
    
    def select_action(
        self,
        frames: Union[Image.Image, List[Image.Image]],
        instruction: str,
        deterministic: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select an action based on frames and instruction.
        
        Args:
            frames: Current game frame(s)
            instruction: Natural language instruction from Manager
            deterministic: If True, take argmax; if None, use config default
            
        Returns:
            Tuple of (actions, log_probs, entropy, value)
        """
        if deterministic is None:
            deterministic = self.config.deterministic
        
        # Ensure frames is a list
        if isinstance(frames, Image.Image):
            frames = [frames]
        
        # Forward pass
        outputs = self.forward(images=frames, text=instruction)
        hidden_states = outputs["hidden_states"]
        
        # Sample actions from action head
        actions, log_probs, entropy = self.action_head.sample_actions(
            hidden_states,
            temperature=self.config.temperature,
            deterministic=deterministic,
        )
        
        # Compute value
        value = self.value_head(hidden_states)
        
        return actions, log_probs, entropy, value
    
    def compute_value(
        self,
        frames: Union[Image.Image, List[Image.Image]],
        instruction: str,
    ) -> torch.Tensor:
        """Compute value estimate for the current state.
        
        Args:
            frames: Current game frame(s)
            instruction: Natural language instruction from Manager
            
        Returns:
            Value estimate
        """
        # Ensure frames is a list
        if isinstance(frames, Image.Image):
            frames = [frames]
        
        # Forward pass
        outputs = self.forward(images=frames, text=instruction)
        hidden_states = outputs["hidden_states"]
        
        # Compute value
        value = self.value_head(hidden_states)
        return value
    
    def get_action_logits(
        self,
        frames: Union[Image.Image, List[Image.Image]],
        instruction: str,
    ) -> torch.Tensor:
        """Get action logits for computing policy loss.
        
        Args:
            frames: Current game frame(s)
            instruction: Natural language instruction from Manager
            
        Returns:
            Action logits
        """
        # Ensure frames is a list
        if isinstance(frames, Image.Image):
            frames = [frames]
        
        # Forward pass
        outputs = self.forward(images=frames, text=instruction)
        hidden_states = outputs["hidden_states"]
        
        # Get action logits
        action_logits = self.action_head(hidden_states)
        return action_logits
    
    def _build_prompt(self, instruction: Optional[str] = None) -> str:
        """Build the prompt for the Worker.
        
        Args:
            instruction: Instruction from Manager
            
        Returns:
            Formatted prompt
        """
        if instruction is None or instruction.strip() == "":
            instruction = "Explore and interact with the environment."
        
        prompt = f"""You are playing Pokemon Red. Follow this instruction:

Instruction: {instruction}

Based on the game screen and the instruction above, what action should you take?
Available actions: Down, Left, Right, Up, A (interact/confirm), B (cancel/run), Start (menu)

Your action:"""
        
        return prompt
    
    def save_adapter(self, path: Union[str, Path]) -> None:
        """Save LoRA adapter weights.
        
        Args:
            path: Directory to save adapters
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        if self.model is not None:
            # Save model adapters
            self.model.save_pretrained(path / "worker_model")
        
        if self.action_head is not None:
            # Save action head
            torch.save(
                self.action_head.state_dict(),
                path / "worker_action_head.pt"
            )
        
        if self.value_head is not None:
            # Save value head
            torch.save(
                self.value_head.state_dict(),
                path / "worker_value_head.pt"
            )
        
        print(f"✓ Saved Worker adapters to {path}")
    
    def load_adapter(self, path: Union[str, Path]) -> None:
        """Load LoRA adapter weights.
        
        Args:
            path: Directory to load adapters from
        """
        path = Path(path)
        
        if self.model is not None and (path / "worker_model").exists():
            # Load model adapters
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model,
                path / "worker_model"
            )
        
        if self.action_head is not None and (path / "worker_action_head.pt").exists():
            # Load action head
            self.action_head.load_state_dict(
                torch.load(path / "worker_action_head.pt")
            )
        
        if self.value_head is not None and (path / "worker_value_head.pt").exists():
            # Load value head
            self.value_head.load_state_dict(
                torch.load(path / "worker_value_head.pt")
            )
        
        print(f"✓ Loaded Worker adapters from {path}")
