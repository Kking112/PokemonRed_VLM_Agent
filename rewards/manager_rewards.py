"""Manager reward calculation based on game progress."""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class ManagerRewardConfig(BaseModel):
    """Configuration for Manager rewards."""
    
    exploration_weight: float = 0.02
    badge_weight: float = 5.0
    level_weight: float = 1.0
    event_weight: float = 0.1
    reward_scale: float = 1.0
    

class ManagerRewardCalculator:
    """Calculates rewards for Manager based on long-horizon game progress.
    
    The Manager is rewarded for:
    - Exploration (new tiles visited)
    - Gym badges acquired
    - Pokemon level increases
    - Game events triggered
    """
    
    def __init__(self, config: Optional[ManagerRewardConfig] = None):
        """Initialize the Manager reward calculator.
        
        Args:
            config: Configuration for reward weights
        """
        self.config = config or ManagerRewardConfig()
        
        # Track cumulative progress
        self._prev_state: Optional[Dict[str, Any]] = None
    
    def calculate(
        self,
        trajectory: List[Dict[str, Any]],
    ) -> float:
        """Calculate reward for a Manager episode/trajectory.
        
        Args:
            trajectory: List of game states over the Manager's horizon
            
        Returns:
            Total reward value
        """
        if len(trajectory) == 0:
            return 0.0
        
        # Compare first and last state in trajectory
        start_state = trajectory[0]
        end_state = trajectory[-1]
        
        reward = 0.0
        
        # Exploration reward
        if "seen_coords_count" in start_state and "seen_coords_count" in end_state:
            new_coords = end_state["seen_coords_count"] - start_state["seen_coords_count"]
            reward += new_coords * self.config.exploration_weight
        
        # Badge reward
        if "badges" in start_state and "badges" in end_state:
            start_badges = sum(start_state["badges"])
            end_badges = sum(end_state["badges"])
            badge_diff = end_badges - start_badges
            if badge_diff > 0:
                reward += badge_diff * self.config.badge_weight
        
        # Level reward
        if "level_sum" in start_state and "level_sum" in end_state:
            level_diff = end_state["level_sum"] - start_state["level_sum"]
            if level_diff > 0:
                reward += level_diff * self.config.level_weight
        
        # Event reward (approximate from state changes)
        # This is a placeholder - could be improved with explicit event tracking
        event_count = 0
        
        # Check for map changes (indicates progression)
        if "position" in start_state and "position" in end_state:
            if start_state["position"][2] != end_state["position"][2]:
                event_count += 1
        
        # Check for battle state changes
        if "in_battle" in start_state and "in_battle" in end_state:
            # Count transitions (either way)
            if start_state["in_battle"] != end_state["in_battle"]:
                event_count += 1
        
        reward += event_count * self.config.event_weight
        
        # Apply global reward scale
        reward *= self.config.reward_scale
        
        return reward
    
    def calculate_step(
        self,
        current_state: Dict[str, Any],
    ) -> float:
        """Calculate step-by-step reward (for online training).
        
        Args:
            current_state: Current game state
            
        Returns:
            Reward for this step
        """
        if self._prev_state is None:
            self._prev_state = current_state
            return 0.0
        
        reward = 0.0
        
        # Exploration
        if "seen_coords_count" in current_state and "seen_coords_count" in self._prev_state:
            new_coords = current_state["seen_coords_count"] - self._prev_state["seen_coords_count"]
            reward += new_coords * self.config.exploration_weight
        
        # Badges
        if "badges" in current_state and "badges" in self._prev_state:
            badge_diff = sum(current_state["badges"]) - sum(self._prev_state["badges"])
            if badge_diff > 0:
                reward += badge_diff * self.config.badge_weight
        
        # Levels
        if "level_sum" in current_state and "level_sum" in self._prev_state:
            level_diff = current_state["level_sum"] - self._prev_state["level_sum"]
            if level_diff > 0:
                reward += level_diff * self.config.level_weight
        
        # Update previous state
        self._prev_state = current_state
        
        return reward * self.config.reward_scale
    
    def reset(self) -> None:
        """Reset the calculator state."""
        self._prev_state = None
