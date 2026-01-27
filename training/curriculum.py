"""Curriculum learning wrapper for progressive training."""

from typing import Optional, Dict, Any, List
from enum import Enum
from pydantic import BaseModel
import random


class CurriculumLevel(Enum):
    """Curriculum difficulty levels."""
    
    LEVEL_1 = 1  # Single button presses
    LEVEL_2 = 2  # Simple movement instructions
    LEVEL_3 = 3  # Navigation to nearby targets
    LEVEL_4 = 4  # Complex goals and strategies
    

class CurriculumConfig(BaseModel):
    """Configuration for curriculum learning."""
    
    enabled: bool = True
    start_level: int = 1
    level_steps: int = 5000  # Steps per level before advancing
    success_threshold: float = 0.7  # Success rate to advance
    auto_advance: bool = True
    

class CurriculumWrapper:
    """Curriculum learning wrapper for HRL training.
    
    This wrapper provides a progressive curriculum:
    - Level 1: Single-button instructions ("Press A", "Go right")
    - Level 2: Movement instructions ("Go right 3 tiles", "Move to exit")
    - Level 3: Navigation ("Go to the door", "Find the Poke Center")
    - Level 4: Complex goals ("Get to Viridian City", "Defeat wild Pokemon")
    
    The curriculum can be disabled to use full Manager generation.
    """
    
    def __init__(
        self,
        config: CurriculumConfig,
    ):
        """Initialize the curriculum wrapper.
        
        Args:
            config: Curriculum configuration
        """
        self.config = config
        self.current_level = config.start_level
        self.steps_at_level = 0
        self.successes_at_level = 0
        self.attempts_at_level = 0
        
        # Pre-defined instructions for each level
        self._level_1_instructions = [
            "Press A",
            "Press B",
            "Press Start",
            "Go up",
            "Go down",
            "Go left",
            "Go right",
        ]
        
        self._level_2_instructions = [
            "Go north until you see a door",
            "Move right to the exit",
            "Walk down to the grass",
            "Head left to the building",
            "Go up 5 steps",
            "Move right 3 tiles",
        ]
        
        self._level_3_instructions = [
            "Navigate to the door",
            "Go to the Poke Center entrance",
            "Find the nearby NPC",
            "Walk to the building ahead",
            "Reach the exit to the north",
            "Approach the grass area",
        ]
        
        self._level_4_instructions = [
            "Get to Viridian City",
            "Navigate through Route 1",
            "Find and talk to Professor Oak",
            "Reach the next town",
            "Explore the entire map",
            "Defeat wild Pokemon and level up",
        ]
    
    def get_instruction(
        self,
        manager_instruction: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Get instruction based on current curriculum level.
        
        Args:
            manager_instruction: Instruction from Manager (used if curriculum disabled)
            metadata: Game state metadata for context-aware instructions
            
        Returns:
            Instruction string
        """
        if not self.config.enabled:
            return manager_instruction or "Explore the environment"
        
        # Get instruction based on level
        if self.current_level == CurriculumLevel.LEVEL_1.value:
            instruction = self._get_level_1_instruction(metadata)
        elif self.current_level == CurriculumLevel.LEVEL_2.value:
            instruction = self._get_level_2_instruction(metadata)
        elif self.current_level == CurriculumLevel.LEVEL_3.value:
            instruction = self._get_level_3_instruction(metadata)
        else:  # Level 4 or higher - use Manager
            instruction = manager_instruction or self._get_level_4_instruction(metadata)
        
        return instruction
    
    def _get_level_1_instruction(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Get Level 1 instruction (single buttons)."""
        return random.choice(self._level_1_instructions)
    
    def _get_level_2_instruction(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Get Level 2 instruction (simple movement)."""
        return random.choice(self._level_2_instructions)
    
    def _get_level_3_instruction(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Get Level 3 instruction (navigation)."""
        return random.choice(self._level_3_instructions)
    
    def _get_level_4_instruction(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Get Level 4 instruction (complex goals)."""
        return random.choice(self._level_4_instructions)
    
    def record_attempt(self, success: bool) -> None:
        """Record an instruction attempt.
        
        Args:
            success: Whether the instruction was successfully followed
        """
        if not self.config.enabled:
            return
        
        self.attempts_at_level += 1
        if success:
            self.successes_at_level += 1
        
        self.steps_at_level += 1
        
        # Check for level advancement
        if self.config.auto_advance:
            self._check_advancement()
    
    def _check_advancement(self) -> None:
        """Check if we should advance to next level."""
        if self.steps_at_level < self.config.level_steps:
            return
        
        if self.attempts_at_level == 0:
            return
        
        # Calculate success rate
        success_rate = self.successes_at_level / self.attempts_at_level
        
        # Advance if success rate is high enough
        if success_rate >= self.config.success_threshold:
            self.advance_level()
        else:
            # Stay at current level, reset counters
            print(f"⚠ Level {self.current_level} not passed (success rate: {success_rate:.2%})")
            print(f"   Staying at level {self.current_level} for another {self.config.level_steps} steps")
            self.steps_at_level = 0
            self.successes_at_level = 0
            self.attempts_at_level = 0
    
    def advance_level(self) -> None:
        """Advance to the next curriculum level."""
        if self.current_level < 4:
            self.current_level += 1
            print(f"\n🎓 CURRICULUM ADVANCEMENT: Now at Level {self.current_level}\n")
            
            # Reset counters
            self.steps_at_level = 0
            self.successes_at_level = 0
            self.attempts_at_level = 0
    
    def set_level(self, level: int) -> None:
        """Manually set curriculum level.
        
        Args:
            level: Level to set (1-4)
        """
        if 1 <= level <= 4:
            self.current_level = level
            self.steps_at_level = 0
            self.successes_at_level = 0
            self.attempts_at_level = 0
            print(f"✓ Curriculum level manually set to {level}")
        else:
            print(f"⚠ Invalid level {level}. Must be 1-4.")
    
    def get_status(self) -> Dict[str, Any]:
        """Get current curriculum status.
        
        Returns:
            Status dictionary
        """
        success_rate = (
            self.successes_at_level / self.attempts_at_level
            if self.attempts_at_level > 0
            else 0.0
        )
        
        return {
            "enabled": self.config.enabled,
            "current_level": self.current_level,
            "steps_at_level": self.steps_at_level,
            "attempts_at_level": self.attempts_at_level,
            "successes_at_level": self.successes_at_level,
            "success_rate": success_rate,
            "next_advancement": self.config.level_steps - self.steps_at_level,
        }
    
    def reset(self) -> None:
        """Reset curriculum to starting level."""
        self.current_level = self.config.start_level
        self.steps_at_level = 0
        self.successes_at_level = 0
        self.attempts_at_level = 0
