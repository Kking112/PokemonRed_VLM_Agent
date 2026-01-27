"""Worker reward calculation based on instruction following."""

from typing import Dict, Any, Optional
from pydantic import BaseModel

from .instruction_verifier import InstructionVerifier, InstructionType


class WorkerRewardConfig(BaseModel):
    """Configuration for Worker rewards."""
    
    instruction_success_weight: float = 1.0
    progress_weight: float = 0.1
    efficiency_weight: float = 0.01
    movement_reward: float = 1.0
    navigation_reward: float = 2.0
    interaction_reward: float = 1.5
    partial_reward_multiplier: float = 0.3
    reward_scale: float = 1.0
    

class WorkerRewardCalculator:
    """Calculates rewards for Worker based on instruction following.
    
    The Worker is rewarded for:
    - Successfully completing instructions
    - Making progress toward instruction goals
    - Efficiency (fewer steps to complete)
    """
    
    def __init__(self, config: Optional[WorkerRewardConfig] = None):
        """Initialize the Worker reward calculator.
        
        Args:
            config: Configuration for reward weights
        """
        self.config = config or WorkerRewardConfig()
        
        # Initialize instruction verifier
        self.verifier = InstructionVerifier(
            movement_reward=self.config.movement_reward,
            navigation_reward=self.config.navigation_reward,
            interaction_reward=self.config.interaction_reward,
            partial_reward_multiplier=self.config.partial_reward_multiplier,
        )
        
        # Track steps for efficiency
        self._steps_on_instruction = 0
        self._instruction_completed = False
    
    def calculate(
        self,
        instruction: str,
        state_before: Dict[str, Any],
        state_after: Dict[str, Any],
        steps_taken: int = 1,
    ) -> Dict[str, float]:
        """Calculate reward for Worker action(s).
        
        Args:
            instruction: Current instruction from Manager
            state_before: Game state before action(s)
            state_after: Game state after action(s)
            steps_taken: Number of steps taken
            
        Returns:
            Dictionary with reward breakdown
        """
        # Verify instruction completion
        instruction_reward, instruction_type = self.verifier.verify(
            instruction,
            state_before,
            state_after,
        )
        
        # Track steps for this instruction
        self._steps_on_instruction += steps_taken
        
        # Compute components
        reward_breakdown = {
            "instruction_success": instruction_reward * self.config.instruction_success_weight,
            "progress": 0.0,
            "efficiency": 0.0,
            "total": 0.0,
        }
        
        # Progress reward (partial credit)
        # This is already included in instruction_reward via partial multipliers
        progress_reward = 0.0
        
        # Check for any positive movement or state change
        if "position" in state_before and "position" in state_after:
            pos_change = abs(state_after["position"][0] - state_before["position"][0]) + \
                        abs(state_after["position"][1] - state_before["position"][1])
            if pos_change > 0:
                progress_reward += 0.1 * self.config.progress_weight
        
        if "seen_coords_count" in state_before and "seen_coords_count" in state_after:
            new_tiles = state_after["seen_coords_count"] - state_before["seen_coords_count"]
            if new_tiles > 0:
                progress_reward += new_tiles * 0.05 * self.config.progress_weight
        
        reward_breakdown["progress"] = progress_reward
        
        # Efficiency reward (inverse of steps, capped)
        if instruction_reward > 0 and self._steps_on_instruction > 0:
            # Reward for completing quickly
            efficiency_reward = (1.0 / max(self._steps_on_instruction, 1)) * self.config.efficiency_weight
            reward_breakdown["efficiency"] = efficiency_reward
            
            # Reset step counter on success
            self._steps_on_instruction = 0
            self._instruction_completed = True
        
        # Total reward
        total = sum(reward_breakdown.values())
        reward_breakdown["total"] = total * self.config.reward_scale
        
        # Add metadata
        reward_breakdown["instruction_type"] = instruction_type.value
        reward_breakdown["steps_on_instruction"] = self._steps_on_instruction
        
        return reward_breakdown
    
    def reset_instruction(self) -> None:
        """Reset state when new instruction is given."""
        self._steps_on_instruction = 0
        self._instruction_completed = False
    
    def reset(self) -> None:
        """Reset the calculator state completely."""
        self._steps_on_instruction = 0
        self._instruction_completed = False
