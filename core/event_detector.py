"""Event detection system for triggering Manager re-planning."""

from enum import Enum
from typing import List, Optional, Any
from dataclasses import dataclass


class GameEvent(Enum):
    """Enumeration of detectable game events."""
    
    BATTLE_START = "battle_start"
    BATTLE_END = "battle_end"
    MAP_CHANGE = "map_change"
    POKEMON_FAINT = "pokemon_faint"
    POKEMON_LEVELUP = "pokemon_levelup"
    BADGE_ACQUIRED = "badge_acquired"
    HP_CRITICAL = "hp_critical"  # HP below 25%
    HP_RECOVERED = "hp_recovered"  # HP recovered significantly
    NEW_AREA_EXPLORED = "new_area_explored"  # Significant exploration progress
    

@dataclass
class GameState:
    """Container for game state information."""
    
    position: tuple[int, int, int]  # (x, y, map_id)
    health: float  # HP fraction [0.0, 1.0]
    level_sum: int
    badges: list[int]
    in_battle: bool
    seen_coords_count: int
    step_count: int = 0
    
    @classmethod
    def from_observation(cls, obs: Any, step_count: int = 0) -> "GameState":
        """Create GameState from environment observation.
        
        Args:
            obs: PokemonRedObservation from environment
            step_count: Current step count
            
        Returns:
            GameState instance
        """
        return cls(
            position=tuple(obs.position),
            health=obs.health,
            level_sum=obs.level_sum,
            badges=list(obs.badges),
            in_battle=obs.in_battle,
            seen_coords_count=obs.seen_coords_count,
            step_count=step_count,
        )


class EventDetector:
    """Detects game events that should trigger Manager re-planning.
    
    This class compares previous and current game states to detect
    significant events like battle state changes, map transitions,
    Pokemon level ups, etc.
    """
    
    def __init__(
        self,
        hp_critical_threshold: float = 0.25,
        hp_recovery_threshold: float = 0.3,
        exploration_threshold: int = 20,
    ):
        """Initialize the event detector.
        
        Args:
            hp_critical_threshold: HP fraction below which triggers critical event
            hp_recovery_threshold: HP increase that triggers recovery event
            exploration_threshold: New coords that trigger exploration event
        """
        self.hp_critical_threshold = hp_critical_threshold
        self.hp_recovery_threshold = hp_recovery_threshold
        self.exploration_threshold = exploration_threshold
        
        self._prev_state: Optional[GameState] = None
    
    def detect_events(
        self,
        current_state: GameState,
    ) -> List[GameEvent]:
        """Detect events by comparing current state with previous state.
        
        Args:
            current_state: Current game state
            
        Returns:
            List of detected GameEvents
        """
        events = []
        
        # If no previous state, initialize and return
        if self._prev_state is None:
            self._prev_state = current_state
            return events
        
        prev = self._prev_state
        curr = current_state
        
        # Battle state changes
        if not prev.in_battle and curr.in_battle:
            events.append(GameEvent.BATTLE_START)
        elif prev.in_battle and not curr.in_battle:
            events.append(GameEvent.BATTLE_END)
        
        # Map changes
        if prev.position[2] != curr.position[2]:  # map_id changed
            events.append(GameEvent.MAP_CHANGE)
        
        # Level ups
        if curr.level_sum > prev.level_sum:
            events.append(GameEvent.POKEMON_LEVELUP)
        
        # Badge acquisition
        prev_badge_count = sum(prev.badges)
        curr_badge_count = sum(curr.badges)
        if curr_badge_count > prev_badge_count:
            events.append(GameEvent.BADGE_ACQUIRED)
        
        # HP critical
        if curr.health < self.hp_critical_threshold and prev.health >= self.hp_critical_threshold:
            events.append(GameEvent.HP_CRITICAL)
        
        # HP recovery
        hp_increase = curr.health - prev.health
        if hp_increase >= self.hp_recovery_threshold:
            events.append(GameEvent.HP_RECOVERED)
        
        # Significant exploration
        coords_increase = curr.seen_coords_count - prev.seen_coords_count
        if coords_increase >= self.exploration_threshold:
            events.append(GameEvent.NEW_AREA_EXPLORED)
        
        # Pokemon faint (HP went to 0 while not in battle end)
        # This is approximated by HP dropping significantly
        if prev.health > 0.1 and curr.health == 0.0:
            events.append(GameEvent.POKEMON_FAINT)
        
        # Update previous state
        self._prev_state = current_state
        
        return events
    
    def should_trigger_manager(
        self,
        current_state: GameState,
        steps_since_last_trigger: int,
        trigger_steps: int = 64,
        trigger_on_events: bool = True,
    ) -> tuple[bool, List[GameEvent]]:
        """Determine if Manager should be triggered.
        
        Args:
            current_state: Current game state
            steps_since_last_trigger: Steps since Manager was last called
            trigger_steps: Number of steps between Manager calls
            trigger_on_events: Whether to trigger on game events
            
        Returns:
            Tuple of (should_trigger, detected_events)
        """
        # Detect events
        events = self.detect_events(current_state)
        
        # Check step-based trigger
        step_trigger = steps_since_last_trigger >= trigger_steps
        
        # Check event-based trigger
        event_trigger = trigger_on_events and len(events) > 0
        
        should_trigger = step_trigger or event_trigger
        
        return should_trigger, events
    
    def reset(self) -> None:
        """Reset the detector state."""
        self._prev_state = None
    
    def get_event_summary(self, events: List[GameEvent]) -> str:
        """Get a human-readable summary of detected events.
        
        Args:
            events: List of detected events
            
        Returns:
            Formatted event summary string
        """
        if not events:
            return "No events detected"
        
        event_names = [event.value.replace("_", " ").title() for event in events]
        return f"Events: {', '.join(event_names)}"
