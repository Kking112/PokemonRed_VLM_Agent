"""Rollout buffers for PPO training."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import torch
import numpy as np


@dataclass
class Transition:
    """Single transition for PPO."""
    
    observation: Any
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ManagerEpisode:
    """Manager episode data."""
    
    observation: Any
    instruction: str
    cumulative_reward: float
    value: float
    length: int  # Number of Worker steps


class RolloutBuffer:
    """Simple rollout buffer for PPO training."""
    
    def __init__(self, capacity: int = 10000):
        """Initialize the rollout buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.transitions: List[Transition] = []
        
    def add(
        self,
        observation: Any,
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a transition to the buffer.
        
        Args:
            observation: Observation
            action: Action taken
            log_prob: Log probability of action
            value: Value estimate
            reward: Reward received
            done: Episode termination flag
            info: Additional information
        """
        transition = Transition(
            observation=observation,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            done=done,
            info=info or {},
        )
        
        self.transitions.append(transition)
        
        # Remove oldest if over capacity
        if len(self.transitions) > self.capacity:
            self.transitions = self.transitions[-self.capacity:]
    
    def get_batch(
        self,
        batch_size: Optional[int] = None,
    ) -> Dict[str, List[Any]]:
        """Get a batch of transitions.
        
        Args:
            batch_size: If None, return all transitions
            
        Returns:
            Dictionary with lists of transition components
        """
        if batch_size is None:
            batch_size = len(self.transitions)
        
        # Sample or get all
        if batch_size >= len(self.transitions):
            batch = self.transitions
        else:
            indices = np.random.choice(len(self.transitions), batch_size, replace=False)
            batch = [self.transitions[i] for i in indices]
        
        # Convert to dictionary of lists
        return {
            "observations": [t.observation for t in batch],
            "actions": [t.action for t in batch],
            "log_probs": [t.log_prob for t in batch],
            "values": [t.value for t in batch],
            "rewards": [t.reward for t in batch],
            "dones": [t.done for t in batch],
            "infos": [t.info for t in batch],
        }
    
    def compute_returns(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> tuple[List[float], List[float]]:
        """Compute returns and advantages using GAE.
        
        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            
        Returns:
            Tuple of (returns, advantages)
        """
        returns = []
        advantages = []
        
        gae = 0.0
        next_value = 0.0
        
        # Process in reverse
        for t in reversed(self.transitions):
            if t.done:
                next_value = 0.0
                gae = 0.0
            
            # TD error
            td_error = t.reward + gamma * next_value - t.value
            
            # GAE
            gae = td_error + gamma * gae_lambda * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + t.value)
            
            next_value = t.value
        
        return returns, advantages
    
    def clear(self) -> None:
        """Clear the buffer."""
        self.transitions = []
    
    def __len__(self) -> int:
        """Get buffer size."""
        return len(self.transitions)


class HierarchicalRolloutBuffer:
    """Hierarchical rollout buffer for Manager and Worker.
    
    This buffer manages separate rollouts for Manager (long-horizon)
    and Worker (per-step) with proper reward attribution.
    """
    
    def __init__(
        self,
        worker_capacity: int = 10000,
        manager_capacity: int = 1000,
    ):
        """Initialize the hierarchical buffer.
        
        Args:
            worker_capacity: Capacity for Worker transitions
            manager_capacity: Capacity for Manager episodes
        """
        self.worker_buffer = RolloutBuffer(capacity=worker_capacity)
        self.manager_episodes: List[ManagerEpisode] = []
        self.manager_capacity = manager_capacity
        
        # Current Manager episode tracking
        self._current_manager_obs: Optional[Any] = None
        self._current_manager_instruction: Optional[str] = None
        self._current_manager_value: float = 0.0
        self._manager_episode_reward: float = 0.0
        self._manager_episode_length: int = 0
    
    def start_manager_episode(
        self,
        observation: Any,
        instruction: str,
        value: float,
    ) -> None:
        """Start tracking a new Manager episode.
        
        Args:
            observation: Manager's observation
            instruction: Generated instruction
            value: Manager's value estimate
        """
        self._current_manager_obs = observation
        self._current_manager_instruction = instruction
        self._current_manager_value = value
        self._manager_episode_reward = 0.0
        self._manager_episode_length = 0
    
    def add_worker_step(
        self,
        observation: Any,
        action: int,
        log_prob: float,
        value: float,
        worker_reward: float,
        manager_reward: float,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a Worker step to the buffer.
        
        Args:
            observation: Worker's observation
            action: Action taken
            log_prob: Log probability of action
            value: Worker's value estimate
            worker_reward: Reward for instruction following
            manager_reward: Reward for game progress (accumulated for Manager)
            done: Episode termination flag
            info: Additional information
        """
        # Add to Worker buffer
        self.worker_buffer.add(
            observation=observation,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=worker_reward,
            done=done,
            info=info,
        )
        
        # Accumulate Manager reward
        self._manager_episode_reward += manager_reward
        self._manager_episode_length += 1
    
    def end_manager_episode(self) -> None:
        """End the current Manager episode and store it."""
        if self._current_manager_obs is not None:
            episode = ManagerEpisode(
                observation=self._current_manager_obs,
                instruction=self._current_manager_instruction or "",
                cumulative_reward=self._manager_episode_reward,
                value=self._current_manager_value,
                length=self._manager_episode_length,
            )
            
            self.manager_episodes.append(episode)
            
            # Remove oldest if over capacity
            if len(self.manager_episodes) > self.manager_capacity:
                self.manager_episodes = self.manager_episodes[-self.manager_capacity:]
            
            # Reset tracking
            self._current_manager_obs = None
            self._current_manager_instruction = None
            self._current_manager_value = 0.0
            self._manager_episode_reward = 0.0
            self._manager_episode_length = 0
    
    def get_worker_batch(self, batch_size: Optional[int] = None) -> Dict[str, List[Any]]:
        """Get a batch of Worker transitions.
        
        Args:
            batch_size: Batch size (None for all)
            
        Returns:
            Batch dictionary
        """
        return self.worker_buffer.get_batch(batch_size)
    
    def get_manager_batch(self, batch_size: Optional[int] = None) -> Dict[str, List[Any]]:
        """Get a batch of Manager episodes.
        
        Args:
            batch_size: Batch size (None for all)
            
        Returns:
            Batch dictionary
        """
        if batch_size is None or batch_size >= len(self.manager_episodes):
            batch = self.manager_episodes
        else:
            indices = np.random.choice(len(self.manager_episodes), batch_size, replace=False)
            batch = [self.manager_episodes[i] for i in indices]
        
        return {
            "observations": [e.observation for e in batch],
            "instructions": [e.instruction for e in batch],
            "cumulative_rewards": [e.cumulative_reward for e in batch],
            "values": [e.value for e in batch],
            "lengths": [e.length for e in batch],
        }
    
    def compute_worker_returns(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> tuple[List[float], List[float]]:
        """Compute Worker returns and advantages.
        
        Args:
            gamma: Discount factor
            gae_lambda: GAE lambda
            
        Returns:
            Tuple of (returns, advantages)
        """
        return self.worker_buffer.compute_returns(gamma, gae_lambda)
    
    def compute_manager_advantages(self) -> List[float]:
        """Compute Manager advantages.
        
        Returns:
            List of advantages
        """
        advantages = []
        
        for episode in self.manager_episodes:
            # Simple advantage: reward - value
            advantage = episode.cumulative_reward - episode.value
            advantages.append(advantage)
        
        return advantages
    
    def clear(self) -> None:
        """Clear all buffers."""
        self.worker_buffer.clear()
        self.manager_episodes = []
        self._current_manager_obs = None
        self._current_manager_instruction = None
        self._current_manager_value = 0.0
        self._manager_episode_reward = 0.0
        self._manager_episode_length = 0
    
    def __len__(self) -> int:
        """Get total size (Worker + Manager)."""
        return len(self.worker_buffer) + len(self.manager_episodes)
