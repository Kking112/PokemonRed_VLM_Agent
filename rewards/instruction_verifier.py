"""Instruction verification for Worker reward calculation."""

from enum import Enum
from typing import Dict, Any, Tuple, Optional
import re


class InstructionType(Enum):
    """Types of instructions that can be verified."""
    
    MOVEMENT = "movement"  # "Go north", "Move right"
    NAVIGATION = "navigation"  # "Go to the door", "Navigate to Poke Center"
    INTERACTION = "interaction"  # "Talk to NPC", "Open menu"
    BATTLE = "battle"  # "Use Tackle", "Select attack"
    GENERIC = "generic"  # General instructions


class InstructionVerifier:
    """Verifies whether Worker successfully followed Manager's instruction.
    
    This class parses instructions, classifies them, and checks if the
    Worker's actions achieved the instruction's goal based on state changes.
    """
    
    def __init__(
        self,
        movement_reward: float = 1.0,
        navigation_reward: float = 2.0,
        interaction_reward: float = 1.5,
        partial_reward_multiplier: float = 0.3,
    ):
        """Initialize the instruction verifier.
        
        Args:
            movement_reward: Reward for successful movement instructions
            navigation_reward: Reward for successful navigation instructions
            interaction_reward: Reward for successful interaction instructions
            partial_reward_multiplier: Multiplier for partial progress
        """
        self.movement_reward = movement_reward
        self.navigation_reward = navigation_reward
        self.interaction_reward = interaction_reward
        self.partial_reward_multiplier = partial_reward_multiplier
        
        # Direction mappings
        self.direction_map = {
            "north": (0, -1),
            "up": (0, -1),
            "south": (0, 1),
            "down": (0, 1),
            "east": (1, 0),
            "right": (1, 0),
            "west": (-1, 0),
            "left": (-1, 0),
        }
    
    def classify_instruction(self, instruction: str) -> InstructionType:
        """Classify the type of instruction.
        
        Args:
            instruction: Natural language instruction
            
        Returns:
            InstructionType
        """
        instruction_lower = instruction.lower()
        
        # Check for movement keywords
        if any(word in instruction_lower for word in ["go", "move", "walk", "head"]):
            # Check if it's navigation (mentions a location) or simple movement
            if any(word in instruction_lower for word in ["to", "door", "center", "city", "exit", "building"]):
                return InstructionType.NAVIGATION
            else:
                return InstructionType.MOVEMENT
        
        # Check for interaction keywords
        if any(word in instruction_lower for word in ["talk", "interact", "press a", "open", "use"]):
            return InstructionType.INTERACTION
        
        # Check for battle keywords
        if any(word in instruction_lower for word in ["attack", "tackle", "battle", "fight", "use move"]):
            return InstructionType.BATTLE
        
        return InstructionType.GENERIC
    
    def parse_direction(self, instruction: str) -> Optional[Tuple[int, int]]:
        """Parse direction from instruction.
        
        Args:
            instruction: Natural language instruction
            
        Returns:
            Tuple of (dx, dy) or None
        """
        instruction_lower = instruction.lower()
        
        for direction, (dx, dy) in self.direction_map.items():
            if direction in instruction_lower:
                return (dx, dy)
        
        return None
    
    def parse_distance(self, instruction: str) -> int:
        """Parse distance/count from instruction.
        
        Args:
            instruction: Natural language instruction
            
        Returns:
            Distance in tiles (default 1)
        """
        # Look for numbers in instruction
        numbers = re.findall(r'\d+', instruction)
        if numbers:
            return int(numbers[0])
        
        # Look for words like "few", "several"
        instruction_lower = instruction.lower()
        if "few" in instruction_lower or "couple" in instruction_lower:
            return 3
        elif "several" in instruction_lower:
            return 5
        
        return 1  # Default
    
    def verify_movement(
        self,
        instruction: str,
        pos_before: Tuple[int, int, int],
        pos_after: Tuple[int, int, int],
    ) -> float:
        """Verify movement instruction.
        
        Args:
            instruction: Movement instruction
            pos_before: Position before (x, y, map_id)
            pos_after: Position after (x, y, map_id)
            
        Returns:
            Reward value
        """
        # Parse expected direction
        direction = self.parse_direction(instruction)
        if direction is None:
            # Can't verify without direction
            return 0.0
        
        dx_expected, dy_expected = direction
        
        # Calculate actual movement
        dx_actual = pos_after[0] - pos_before[0]
        dy_actual = pos_after[1] - pos_before[1]
        
        # Check if movement matches direction
        if dx_expected != 0:  # Horizontal movement
            if dx_actual * dx_expected > 0:  # Moved in correct direction
                return self.movement_reward
            elif abs(dx_actual) > 0:  # Moved but wrong direction
                return -self.movement_reward * 0.5
        
        if dy_expected != 0:  # Vertical movement
            if dy_actual * dy_expected > 0:  # Moved in correct direction
                return self.movement_reward
            elif abs(dy_actual) > 0:  # Moved but wrong direction
                return -self.movement_reward * 0.5
        
        # No movement
        return 0.0
    
    def verify_navigation(
        self,
        instruction: str,
        pos_before: Tuple[int, int, int],
        pos_after: Tuple[int, int, int],
        metadata_before: Dict[str, Any],
        metadata_after: Dict[str, Any],
    ) -> float:
        """Verify navigation instruction.
        
        Args:
            instruction: Navigation instruction
            pos_before: Position before
            pos_after: Position after
            metadata_before: State before
            metadata_after: State after
            
        Returns:
            Reward value
        """
        # For navigation, we check:
        # 1. Map changes (reached a new area)
        # 2. Exploration progress
        # 3. Movement in general direction
        
        reward = 0.0
        
        # Map change is good for navigation
        if pos_after[2] != pos_before[2]:
            reward += self.navigation_reward
        
        # Exploration progress
        if "seen_coords_count" in metadata_after and "seen_coords_count" in metadata_before:
            new_tiles = metadata_after["seen_coords_count"] - metadata_before["seen_coords_count"]
            if new_tiles > 0:
                # Partial reward for exploration
                reward += self.partial_reward_multiplier * min(new_tiles / 5.0, 1.0)
        
        # Check for movement in any direction (better than standing still)
        dx = abs(pos_after[0] - pos_before[0])
        dy = abs(pos_after[1] - pos_before[1])
        if dx > 0 or dy > 0:
            reward += self.partial_reward_multiplier * 0.5
        
        return reward
    
    def verify_interaction(
        self,
        instruction: str,
        metadata_before: Dict[str, Any],
        metadata_after: Dict[str, Any],
    ) -> float:
        """Verify interaction instruction.
        
        Args:
            instruction: Interaction instruction
            metadata_before: State before
            metadata_after: State after
            
        Returns:
            Reward value
        """
        instruction_lower = instruction.lower()
        
        # Check for menu opening
        if "menu" in instruction_lower or "start" in instruction_lower:
            # TODO: Need menu state from environment
            # For now, assume success if instruction mentions menu
            return self.partial_reward_multiplier
        
        # Check for battle engagement
        if "talk" in instruction_lower or "interact" in instruction_lower:
            # Check if battle state changed
            if "in_battle" in metadata_after and "in_battle" in metadata_before:
                if metadata_after["in_battle"] and not metadata_before["in_battle"]:
                    return self.interaction_reward
        
        # Check for item use or other state changes
        if "health" in metadata_after and "health" in metadata_before:
            health_change = metadata_after["health"] - metadata_before["health"]
            if "potion" in instruction_lower and health_change > 0:
                return self.interaction_reward
        
        return 0.0
    
    def verify(
        self,
        instruction: str,
        state_before: Dict[str, Any],
        state_after: Dict[str, Any],
    ) -> Tuple[float, InstructionType]:
        """Verify instruction completion and compute reward.
        
        Args:
            instruction: Natural language instruction
            state_before: Game state before Worker actions
            state_after: Game state after Worker actions
            
        Returns:
            Tuple of (reward, instruction_type)
        """
        # Classify instruction
        instruction_type = self.classify_instruction(instruction)
        
        # Extract positions
        pos_before = tuple(state_before.get("position", [0, 0, 0]))
        pos_after = tuple(state_after.get("position", [0, 0, 0]))
        
        # Verify based on type
        if instruction_type == InstructionType.MOVEMENT:
            reward = self.verify_movement(instruction, pos_before, pos_after)
        
        elif instruction_type == InstructionType.NAVIGATION:
            reward = self.verify_navigation(
                instruction, pos_before, pos_after,
                state_before, state_after
            )
        
        elif instruction_type == InstructionType.INTERACTION:
            reward = self.verify_interaction(
                instruction, state_before, state_after
            )
        
        elif instruction_type == InstructionType.BATTLE:
            # Battle verification is complex, give partial reward
            reward = self.partial_reward_multiplier
        
        else:
            # Generic instruction, small reward for any action
            reward = self.partial_reward_multiplier * 0.5
        
        return reward, instruction_type
