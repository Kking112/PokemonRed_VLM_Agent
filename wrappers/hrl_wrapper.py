"""HRL environment wrapper for Pokemon Red."""

from typing import Optional, Dict, Any, Tuple
from pydantic import BaseModel

try:
    from pokemonred_env import PokemonRedEnv
    from pokemonred_env.wrappers import FrameStackWrapper
except ImportError:
    # Fallback for development without env installed
    PokemonRedEnv = Any
    FrameStackWrapper = Any

from core.event_detector import EventDetector, GameState, GameEvent
from .observation_builder import ObservationBuilder, ObservationFormat


class HRLConfig(BaseModel):
    """Configuration for HRL environment wrapper."""
    
    server_url: str = "http://localhost:8000"
    trigger_steps: int = 64
    trigger_on_events: bool = True
    manager_obs_format: str = "single_frame_text"
    worker_obs_format: str = "stacked_frames_text"
    frame_stack_size: int = 4
    hp_critical_threshold: float = 0.25
    hp_recovery_threshold: float = 0.3
    exploration_threshold: int = 20
    

class HRLEnvWrapper:
    """Hierarchical RL wrapper for Pokemon Red environment.
    
    This wrapper:
    - Manages Manager and Worker interaction
    - Detects game events for triggering Manager
    - Builds observations in the correct format for each agent
    - Tracks episode progress and state changes
    """
    
    def __init__(
        self,
        config: HRLConfig,
    ):
        """Initialize the HRL wrapper.
        
        Args:
            config: Configuration for the wrapper
        """
        self.config = config
        
        # Initialize the base environment
        self.env = PokemonRedEnv(server_url=config.server_url)
        
        # Initialize event detector
        self.event_detector = EventDetector(
            hp_critical_threshold=config.hp_critical_threshold,
            hp_recovery_threshold=config.hp_recovery_threshold,
            exploration_threshold=config.exploration_threshold,
        )
        
        # Initialize observation builder
        self.obs_builder = ObservationBuilder(
            manager_format=ObservationFormat(config.manager_obs_format),
            worker_format=ObservationFormat(config.worker_obs_format),
            frame_stack_size=config.frame_stack_size,
        )
        
        # State tracking
        self.current_instruction: str = ""
        self.steps_since_manager: int = 0
        self.episode_step: int = 0
        self.current_obs: Optional[Any] = None
        self.current_state: Optional[GameState] = None
        
        # Event tracking
        self.last_events: list[GameEvent] = []
    
    def reset(self) -> Tuple[Any, Dict[str, Any]]:
        """Reset the environment.
        
        Returns:
            Tuple of (observation, info)
        """
        # Reset environment
        obs = self.env.reset()
        
        # Reset internal state
        self.obs_builder.reset()
        self.event_detector.reset()
        self.current_instruction = ""
        self.steps_since_manager = 0
        self.episode_step = 0
        self.last_events = []
        
        # Store current observation and state
        self.current_obs = obs
        self.current_state = GameState.from_observation(obs, step_count=0)
        
        # Build info dict
        info = {
            "needs_manager": True,  # Always need Manager on reset
            "events": [],
            "steps_since_manager": 0,
            "episode_step": 0,
        }
        
        return obs, info
    
    def step(
        self,
        action: int,
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """Take a step in the environment.
        
        Args:
            action: Action to take (from Worker)
            
        Returns:
            Tuple of (observation, reward, done, info)
        """
        # Execute action in environment
        obs, reward, done, info = self.env.step(action)
        
        # Update counters
        self.episode_step += 1
        self.steps_since_manager += 1
        
        # Store current observation
        self.current_obs = obs
        
        # Create current game state
        self.current_state = GameState.from_observation(obs, step_count=self.episode_step)
        
        # Check if Manager should be triggered
        needs_manager, events = self.event_detector.should_trigger_manager(
            current_state=self.current_state,
            steps_since_last_trigger=self.steps_since_manager,
            trigger_steps=self.config.trigger_steps,
            trigger_on_events=self.config.trigger_on_events,
        )
        
        # Store events
        self.last_events = events
        
        # Add HRL-specific info
        info["needs_manager"] = needs_manager
        info["events"] = [event.value for event in events]
        info["steps_since_manager"] = self.steps_since_manager
        info["episode_step"] = self.episode_step
        info["current_instruction"] = self.current_instruction
        
        # If Manager was triggered, reset the counter
        if needs_manager:
            self.steps_since_manager = 0
        
        return obs, reward, done, info
    
    def set_instruction(self, instruction: str) -> None:
        """Set the current instruction from Manager.
        
        Args:
            instruction: Natural language instruction
        """
        self.current_instruction = instruction
    
    def get_manager_observation(self) -> Tuple[Any, Optional[str]]:
        """Get observation formatted for Manager.
        
        Returns:
            Tuple of (images, text)
        """
        if self.current_obs is None:
            raise RuntimeError("No current observation. Call reset() first.")
        
        return self.obs_builder.build_manager_observation(self.current_obs)
    
    def get_worker_observation(self) -> Tuple[Any, str]:
        """Get observation formatted for Worker.
        
        Returns:
            Tuple of (images, text with instruction)
        """
        if self.current_obs is None:
            raise RuntimeError("No current observation. Call reset() first.")
        
        return self.obs_builder.build_worker_observation(
            self.current_obs,
            self.current_instruction,
        )
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get current game state metadata.
        
        Returns:
            Dictionary with game state information
        """
        if self.current_obs is None:
            return {}
        
        return {
            "position": self.current_obs.position,
            "health": self.current_obs.health,
            "level_sum": self.current_obs.level_sum,
            "badges": self.current_obs.badges,
            "in_battle": self.current_obs.in_battle,
            "seen_coords_count": self.current_obs.seen_coords_count,
        }
    
    def get_event_summary(self) -> str:
        """Get summary of last detected events.
        
        Returns:
            Human-readable event summary
        """
        return self.event_detector.get_event_summary(self.last_events)
    
    def close(self) -> None:
        """Close the environment."""
        if hasattr(self.env, 'close'):
            self.env.close()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
