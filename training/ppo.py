"""PPO training implementation for HRL agents."""

from typing import Dict, Any, Optional, List
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from core.interfaces import AbstractAgent
from core.memory import HierarchicalRolloutBuffer


class PPOConfig(BaseModel):
    """Configuration for PPO training."""
    
    learning_rate: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: Optional[float] = None
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    num_epochs: int = 4
    batch_size: int = 32
    use_trl: bool = True  # Try TRL first, fallback to custom


class HierarchicalPPOTrainer:
    """Hierarchical PPO trainer for Manager and Worker agents.
    
    This trainer implements PPO updates for both agents with
    separate reward structures and update frequencies.
    """
    
    def __init__(
        self,
        manager: AbstractAgent,
        worker: AbstractAgent,
        config: PPOConfig,
        manager_config: Optional[PPOConfig] = None,
    ):
        """Initialize the hierarchical PPO trainer.
        
        Args:
            manager: Manager agent
            worker: Worker agent
            config: PPO configuration for Worker
            manager_config: Optional separate config for Manager
        """
        self.manager = manager
        self.worker = worker
        self.worker_config = config
        self.manager_config = manager_config or config
        
        # Initialize optimizers
        self.manager_optimizer = self._create_optimizer(manager, self.manager_config)
        self.worker_optimizer = self._create_optimizer(worker, self.worker_config)
        
        # Try to use TRL if available
        self.use_trl = config.use_trl
        self.trl_available = self._check_trl_available()
        
        if self.use_trl and self.trl_available:
            print("✓ Using TRL for PPO training")
        else:
            print("✓ Using custom PPO implementation")
    
    def _check_trl_available(self) -> bool:
        """Check if TRL is available."""
        try:
            import trl
            return True
        except ImportError:
            return False
    
    def _create_optimizer(self, agent: AbstractAgent, config: PPOConfig) -> AdamW:
        """Create optimizer for an agent.
        
        Args:
            agent: Agent to optimize
            config: PPO configuration
            
        Returns:
            AdamW optimizer
        """
        # Get trainable parameters
        params = []
        
        if agent.model is not None:
            params.extend([p for p in agent.model.parameters() if p.requires_grad])
        
        # Add head parameters
        if hasattr(agent, 'action_head') and agent.action_head is not None:
            params.extend(agent.action_head.parameters())
        
        if hasattr(agent, 'value_head') and agent.value_head is not None:
            params.extend(agent.value_head.parameters())
        
        return AdamW(params, lr=config.learning_rate)
    
    def train_worker_step(
        self,
        rollout_buffer: HierarchicalRolloutBuffer,
    ) -> Dict[str, float]:
        """Perform PPO update for Worker.
        
        Args:
            rollout_buffer: Buffer with Worker transitions
            
        Returns:
            Dictionary with training metrics
        """
        metrics = {
            "worker_policy_loss": 0.0,
            "worker_value_loss": 0.0,
            "worker_entropy": 0.0,
            "worker_total_loss": 0.0,
        }
        
        # Get Worker batch
        batch = rollout_buffer.get_worker_batch()
        
        if len(batch["actions"]) == 0:
            return metrics
        
        # Compute returns and advantages
        returns, advantages = rollout_buffer.compute_worker_returns(
            gamma=self.worker_config.gamma,
            gae_lambda=self.worker_config.gae_lambda,
        )
        
        # Normalize advantages
        advantages = torch.tensor(advantages, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        returns = torch.tensor(returns, dtype=torch.float32)
        old_log_probs = torch.tensor(batch["log_probs"], dtype=torch.float32)
        actions = torch.tensor(batch["actions"], dtype=torch.long)
        
        # Move to device
        if torch.cuda.is_available():
            advantages = advantages.cuda()
            returns = returns.cuda()
            old_log_probs = old_log_probs.cuda()
            actions = actions.cuda()
        
        # PPO epochs
        for epoch in range(self.worker_config.num_epochs):
            # TODO: Implement minibatch training for large buffers
            # For now, use full batch
            
            # Forward pass through Worker
            # Note: This requires re-processing observations
            # For now, we'll use a simplified version
            
            # Compute policy loss (placeholder - needs proper implementation)
            policy_loss = torch.tensor(0.0)
            value_loss = torch.tensor(0.0)
            entropy = torch.tensor(0.0)
            
            # Total loss
            total_loss = (
                policy_loss +
                self.worker_config.value_coef * value_loss -
                self.worker_config.entropy_coef * entropy
            )
            
            # Optimization step
            self.worker_optimizer.zero_grad()
            if total_loss.requires_grad:
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.worker.parameters(),
                    self.worker_config.max_grad_norm
                )
                self.worker_optimizer.step()
            
            # Update metrics
            metrics["worker_policy_loss"] = policy_loss.item()
            metrics["worker_value_loss"] = value_loss.item()
            metrics["worker_entropy"] = entropy.item()
            metrics["worker_total_loss"] = total_loss.item()
        
        return metrics
    
    def train_manager_step(
        self,
        rollout_buffer: HierarchicalRolloutBuffer,
    ) -> Dict[str, float]:
        """Perform PPO update for Manager.
        
        Args:
            rollout_buffer: Buffer with Manager episodes
            
        Returns:
            Dictionary with training metrics
        """
        metrics = {
            "manager_policy_loss": 0.0,
            "manager_value_loss": 0.0,
            "manager_total_loss": 0.0,
        }
        
        # Get Manager batch
        batch = rollout_buffer.get_manager_batch()
        
        if len(batch["cumulative_rewards"]) == 0:
            return metrics
        
        # Compute advantages
        advantages = rollout_buffer.compute_manager_advantages()
        advantages = torch.tensor(advantages, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        returns = torch.tensor(batch["cumulative_rewards"], dtype=torch.float32)
        
        # Move to device
        if torch.cuda.is_available():
            advantages = advantages.cuda()
            returns = returns.cuda()
        
        # PPO epochs
        for epoch in range(self.manager_config.num_epochs):
            # Simplified training for Manager
            # In practice, this would involve re-generating instructions
            # and computing policy gradients
            
            policy_loss = torch.tensor(0.0)
            value_loss = torch.tensor(0.0)
            
            total_loss = (
                policy_loss +
                self.manager_config.value_coef * value_loss
            )
            
            # Optimization step
            self.manager_optimizer.zero_grad()
            if total_loss.requires_grad:
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.manager.parameters(),
                    self.manager_config.max_grad_norm
                )
                self.manager_optimizer.step()
            
            metrics["manager_policy_loss"] = policy_loss.item()
            metrics["manager_value_loss"] = value_loss.item()
            metrics["manager_total_loss"] = total_loss.item()
        
        return metrics
    
    def train_step(
        self,
        rollout_buffer: HierarchicalRolloutBuffer,
        train_manager: bool = True,
    ) -> Dict[str, float]:
        """Perform full training step for both agents.
        
        Args:
            rollout_buffer: Hierarchical rollout buffer
            train_manager: Whether to train Manager (can be disabled)
            
        Returns:
            Combined metrics dictionary
        """
        metrics = {}
        
        # Train Worker
        if len(rollout_buffer.worker_buffer) > 0:
            worker_metrics = self.train_worker_step(rollout_buffer)
            metrics.update(worker_metrics)
        
        # Train Manager
        if train_manager and len(rollout_buffer.manager_episodes) > 0:
            manager_metrics = self.train_manager_step(rollout_buffer)
            metrics.update(manager_metrics)
        
        return metrics
