"""Manager agent implementation using Gemma3-12B for high-level planning."""

from typing import List, Optional, Dict, Any, Union
from pathlib import Path
import io
import base64

import torch
import torch.nn as nn
from PIL import Image

from core.interfaces import AbstractAgent, AgentConfig
from core.unsloth_utils import load_model_with_unsloth, print_model_memory_usage
from .heads import ValueHead


class ManagerConfig(AgentConfig):
    """Configuration for the Manager agent."""
    
    model: str = "google/gemma-2-12b-it"  # Gemma 3 12B instruction-tuned
    trigger_steps: int = 64
    trigger_on_events: bool = True
    instruction_granularity: str = "mid"  # "low", "mid", "high", "adaptive"
    frozen: bool = False
    max_instruction_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    
    
class GemmaManager(AbstractAgent):
    """Manager agent using Gemma3-12B for strategic planning.
    
    The Manager observes the game state and generates natural language
    instructions for the Worker to execute. It operates at a higher level
    of abstraction, planning multi-step strategies.
    """
    
    def __init__(self, config: ManagerConfig):
        super().__init__(config)
        self.config: ManagerConfig = config
        self.value_head: Optional[ValueHead] = None
        
    def load_backbone(self) -> None:
        """Load Gemma3-12B with Unsloth optimizations."""
        print(f"\n{'='*60}")
        print(f"Loading Manager: {self.config.model}")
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
        
        # Add value head for PPO training
        self.value_head = ValueHead(hidden_size=hidden_size)
        
        # Move value head to same device as model
        if torch.cuda.is_available():
            self.value_head = self.value_head.cuda()
        
        # Print model statistics
        print_model_memory_usage(self.model)
        print(f"{'='*60}\n")
        
        # Apply freezing if specified
        if self.config.frozen:
            self.freeze()
    
    def forward(
        self,
        images: Optional[List[Image.Image]] = None,
        text: Optional[str] = None,
        return_hidden_states: bool = False,
        **kwargs
    ) -> Union[torch.Tensor, str, Dict[str, torch.Tensor]]:
        """Forward pass through the Manager model.
        
        Args:
            images: List of PIL Images (game frames)
            text: Text prompt for instruction generation
            return_hidden_states: If True, return hidden states for value head
            **kwargs: Additional arguments
            
        Returns:
            Generated instruction text or model outputs
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_backbone() first.")
        
        # Build the prompt
        prompt = self._build_prompt(text, **kwargs)
        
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
            # Text-only input
            inputs = self.processor(
                text=prompt,
                return_tensors="pt",
                padding=True,
            )
        
        # Move to device
        if torch.cuda.is_available():
            inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
        
        if return_hidden_states:
            # Return hidden states for value computation
            outputs = self.model(**inputs, output_hidden_states=True)
            return {
                "hidden_states": outputs.hidden_states[-1],
                "logits": outputs.logits,
            }
        else:
            # Generate instruction
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_instruction_length,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    do_sample=True,
                )
            
            # Decode the generated instruction
            instruction = self.processor.decode(
                output_ids[0],
                skip_special_tokens=True,
            )
            
            # Extract only the generated part (after the prompt)
            if prompt in instruction:
                instruction = instruction.split(prompt)[-1].strip()
            
            return instruction
    
    def generate_instruction(
        self,
        frame: Optional[Image.Image] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a natural language instruction for the Worker.
        
        Args:
            frame: Current game frame
            metadata: Game state metadata (position, HP, badges, etc.)
            
        Returns:
            Natural language instruction
        """
        # Build context from metadata
        context = self._build_context(metadata)
        
        # Generate instruction based on granularity
        images = [frame] if frame is not None else None
        instruction = self.forward(
            images=images,
            text=context,
            granularity=self.config.instruction_granularity,
        )
        
        return instruction
    
    def compute_value(
        self,
        frame: Optional[Image.Image] = None,
        text: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute value estimate for the current state.
        
        Args:
            frame: Current game frame
            text: Text context
            
        Returns:
            Value estimate
        """
        images = [frame] if frame is not None else None
        outputs = self.forward(
            images=images,
            text=text,
            return_hidden_states=True,
        )
        
        # Get the last hidden state
        hidden_states = outputs["hidden_states"][:, -1, :]
        
        # Compute value
        value = self.value_head(hidden_states)
        return value
    
    def _build_prompt(
        self,
        text: Optional[str] = None,
        granularity: Optional[str] = None,
        **kwargs
    ) -> str:
        """Build the prompt for instruction generation.
        
        Args:
            text: Base text context
            granularity: Instruction granularity level
            **kwargs: Additional context
            
        Returns:
            Formatted prompt
        """
        granularity = granularity or self.config.instruction_granularity
        
        # Define granularity-specific prompts
        granularity_prompts = {
            "low": "Give a simple, single-action instruction (e.g., 'Press A', 'Go right'):",
            "mid": "Give a tactical instruction for the next few steps (e.g., 'Go north to the exit', 'Talk to the NPC'):",
            "high": "Give a strategic goal (e.g., 'Navigate to Viridian City', 'Defeat the wild Pokemon'):",
            "adaptive": "Analyze the situation and give an appropriate instruction:",
        }
        
        base_prompt = f"""You are playing Pokemon Red. Based on the current game state, provide a clear instruction for what to do next.

Current State:
{text or 'No additional context'}

{granularity_prompts.get(granularity, granularity_prompts['mid'])}

Instruction:"""
        
        return base_prompt
    
    def _build_context(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Build context string from metadata.
        
        Args:
            metadata: Game state metadata
            
        Returns:
            Formatted context string
        """
        if metadata is None:
            return "Unknown location"
        
        context_parts = []
        
        # Position
        if "position" in metadata:
            pos = metadata["position"]
            context_parts.append(f"Position: ({pos[0]}, {pos[1]}) on map {pos[2]}")
        
        # HP
        if "health" in metadata:
            context_parts.append(f"Party HP: {metadata['health']:.0%}")
        
        # Level
        if "level_sum" in metadata:
            context_parts.append(f"Party Level Sum: {metadata['level_sum']}")
        
        # Badges
        if "badges" in metadata:
            badge_count = sum(metadata["badges"])
            context_parts.append(f"Badges: {badge_count}/8")
        
        # In battle
        if "in_battle" in metadata:
            if metadata["in_battle"]:
                context_parts.append("Status: In battle")
            else:
                context_parts.append("Status: Exploring")
        
        # Exploration
        if "seen_coords_count" in metadata:
            context_parts.append(f"Tiles explored: {metadata['seen_coords_count']}")
        
        return "\n".join(context_parts)
    
    def save_adapter(self, path: Union[str, Path]) -> None:
        """Save LoRA adapter weights.
        
        Args:
            path: Directory to save adapters
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        if self.model is not None:
            # Save model adapters
            self.model.save_pretrained(path / "manager_model")
        
        if self.value_head is not None:
            # Save value head
            torch.save(
                self.value_head.state_dict(),
                path / "manager_value_head.pt"
            )
        
        print(f"✓ Saved Manager adapters to {path}")
    
    def load_adapter(self, path: Union[str, Path]) -> None:
        """Load LoRA adapter weights.
        
        Args:
            path: Directory to load adapters from
        """
        path = Path(path)
        
        if self.model is not None and (path / "manager_model").exists():
            # Load model adapters
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model,
                path / "manager_model"
            )
        
        if self.value_head is not None and (path / "manager_value_head.pt").exists():
            # Load value head
            self.value_head.load_state_dict(
                torch.load(path / "manager_value_head.pt")
            )
        
        print(f"✓ Loaded Manager adapters from {path}")
