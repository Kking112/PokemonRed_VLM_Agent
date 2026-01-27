"""Main HRL trainer orchestrating Manager and Worker training."""

from typing import Optional, Dict, Any
from pathlib import Path
from pydantic import BaseModel
import time

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠ wandb not available, logging will be limited")

from models.manager import GemmaManager, ManagerConfig
from models.worker import LiquidWorker, WorkerConfig
from wrappers.hrl_wrapper import HRLEnvWrapper, HRLConfig
from rewards.manager_rewards import ManagerRewardCalculator, ManagerRewardConfig
from rewards.worker_rewards import WorkerRewardCalculator, WorkerRewardConfig
from core.memory import HierarchicalRolloutBuffer
from .ppo import HierarchicalPPOTrainer, PPOConfig


class TrainingConfig(BaseModel):
    """Configuration for HRL training."""
    
    # Training parameters
    num_episodes: int = 1000
    max_steps_per_episode: int = 10000
    update_frequency: int = 2048  # Steps between PPO updates
    save_frequency: int = 10  # Episodes between checkpoints
    
    # Manager training
    train_manager: bool = True
    manager_update_frequency: int = 10  # Episodes between Manager updates
    
    # Evaluation
    eval_frequency: int = 50  # Episodes between evaluations
    eval_episodes: int = 5
    
    # Logging
    log_frequency: int = 1  # Episodes between logs
    use_wandb: bool = True
    wandb_project: str = "pokemon-hrl-agent"
    wandb_run_name: Optional[str] = None
    
    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_best_only: bool = False
    

class HRLTrainer:
    """Main trainer for Hierarchical RL agents.
    
    This trainer orchestrates the full training loop:
    1. Manager generates instructions
    2. Worker executes actions
    3. Rewards are computed
    4. PPO updates are performed
    5. Logging and checkpointing
    """
    
    def __init__(
        self,
        manager: GemmaManager,
        worker: LiquidWorker,
        env: HRLEnvWrapper,
        training_config: TrainingConfig,
        ppo_config: PPOConfig,
        manager_reward_config: Optional[ManagerRewardConfig] = None,
        worker_reward_config: Optional[WorkerRewardConfig] = None,
    ):
        """Initialize the HRL trainer.
        
        Args:
            manager: Manager agent
            worker: Worker agent
            env: HRL environment wrapper
            training_config: Training configuration
            ppo_config: PPO configuration
            manager_reward_config: Manager reward configuration
            worker_reward_config: Worker reward configuration
        """
        self.manager = manager
        self.worker = worker
        self.env = env
        self.config = training_config
        
        # Initialize reward calculators
        self.manager_reward_calc = ManagerRewardCalculator(manager_reward_config)
        self.worker_reward_calc = WorkerRewardCalculator(worker_reward_config)
        
        # Initialize rollout buffer
        self.rollout_buffer = HierarchicalRolloutBuffer()
        
        # Initialize PPO trainer
        self.ppo_trainer = HierarchicalPPOTrainer(
            manager=manager,
            worker=worker,
            config=ppo_config,
        )
        
        # Initialize wandb
        self.use_wandb = training_config.use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=training_config.wandb_project,
                name=training_config.wandb_run_name,
                config={
                    "training": training_config.model_dump(),
                    "ppo": ppo_config.model_dump(),
                },
            )
        
        # Training state
        self.global_step = 0
        self.episode = 0
        self.best_reward = float('-inf')
        
        # Create checkpoint directory
        Path(training_config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def train(self) -> None:
        """Main training loop."""
        print(f"\n{'='*70}")
        print("STARTING HRL TRAINING")
        print(f"{'='*70}\n")
        
        for episode in range(self.config.num_episodes):
            self.episode = episode
            
            # Run episode
            episode_metrics = self._run_episode()
            
            # PPO update
            if self.global_step % self.config.update_frequency == 0:
                train_metrics = self.ppo_trainer.train_step(
                    self.rollout_buffer,
                    train_manager=(episode % self.config.manager_update_frequency == 0),
                )
                episode_metrics.update(train_metrics)
                
                # Clear buffer after update
                self.rollout_buffer.clear()
            
            # Logging
            if episode % self.config.log_frequency == 0:
                self._log_metrics(episode_metrics)
            
            # Checkpointing
            if episode % self.config.save_frequency == 0:
                self._save_checkpoint()
            
            # Evaluation
            if episode % self.config.eval_frequency == 0:
                eval_metrics = self._evaluate()
                self._log_metrics(eval_metrics, prefix="eval")
        
        print(f"\n{'='*70}")
        print("TRAINING COMPLETE")
        print(f"{'='*70}\n")
        
        # Final checkpoint
        self._save_checkpoint(final=True)
        
        if self.use_wandb:
            wandb.finish()
    
    def _run_episode(self) -> Dict[str, Any]:
        """Run a single training episode.
        
        Returns:
            Dictionary with episode metrics
        """
        # Reset environment
        obs, info = self.env.reset()
        self.manager_reward_calc.reset()
        self.worker_reward_calc.reset()
        
        episode_reward = 0.0
        episode_manager_reward = 0.0
        episode_worker_reward = 0.0
        episode_steps = 0
        
        # Get initial instruction from Manager
        manager_frames, manager_text = self.env.get_manager_observation()
        metadata = self.env.get_metadata()
        
        instruction = self.manager.generate_instruction(
            frame=manager_frames,
            metadata=metadata,
        )
        self.env.set_instruction(instruction)
        
        # Start Manager episode tracking
        manager_value = self.manager.compute_value(
            frame=manager_frames,
            text=manager_text,
        )
        self.rollout_buffer.start_manager_episode(
            observation=(manager_frames, manager_text),
            instruction=instruction,
            value=manager_value.item(),
        )
        
        done = False
        while not done and episode_steps < self.config.max_steps_per_episode:
            # Get Worker observation
            worker_frames, worker_text = self.env.get_worker_observation()
            
            # Worker selects action
            actions, log_probs, entropy, value = self.worker.select_action(
                frames=worker_frames,
                instruction=worker_text,
            )
            
            action = actions.item() if hasattr(actions, 'item') else actions
            
            # Execute action
            state_before = self.env.get_metadata()
            next_obs, env_reward, done, info = self.env.step(action)
            state_after = self.env.get_metadata()
            
            # Compute rewards
            manager_reward = self.manager_reward_calc.calculate_step(state_after)
            
            worker_reward_dict = self.worker_reward_calc.calculate(
                instruction=instruction,
                state_before=state_before,
                state_after=state_after,
            )
            worker_reward = worker_reward_dict["total"]
            
            # Add to buffer
            self.rollout_buffer.add_worker_step(
                observation=(worker_frames, worker_text),
                action=action,
                log_prob=log_probs.item(),
                value=value.item(),
                worker_reward=worker_reward,
                manager_reward=manager_reward,
                done=done,
                info=info,
            )
            
            # Update metrics
            episode_reward += env_reward
            episode_manager_reward += manager_reward
            episode_worker_reward += worker_reward
            episode_steps += 1
            self.global_step += 1
            
            # Check if Manager should be triggered
            if info.get("needs_manager", False):
                # End current Manager episode
                self.rollout_buffer.end_manager_episode()
                
                # Generate new instruction
                manager_frames, manager_text = self.env.get_manager_observation()
                metadata = self.env.get_metadata()
                
                instruction = self.manager.generate_instruction(
                    frame=manager_frames,
                    metadata=metadata,
                )
                self.env.set_instruction(instruction)
                
                # Start new Manager episode
                manager_value = self.manager.compute_value(
                    frame=manager_frames,
                    text=manager_text,
                )
                self.rollout_buffer.start_manager_episode(
                    observation=(manager_frames, manager_text),
                    instruction=instruction,
                    value=manager_value.item(),
                )
                
                # Reset Worker reward calculator for new instruction
                self.worker_reward_calc.reset_instruction()
        
        # End final Manager episode
        self.rollout_buffer.end_manager_episode()
        
        return {
            "episode_reward": episode_reward,
            "episode_manager_reward": episode_manager_reward,
            "episode_worker_reward": episode_worker_reward,
            "episode_steps": episode_steps,
            "episode": self.episode,
            "global_step": self.global_step,
        }
    
    def _evaluate(self) -> Dict[str, Any]:
        """Run evaluation episodes.
        
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\n--- Evaluation (Episode {self.episode}) ---")
        
        eval_rewards = []
        eval_steps = []
        
        for _ in range(self.config.eval_episodes):
            obs, info = self.env.reset()
            episode_reward = 0.0
            episode_steps = 0
            done = False
            
            # Get initial instruction
            manager_frames, _ = self.env.get_manager_observation()
            metadata = self.env.get_metadata()
            instruction = self.manager.generate_instruction(
                frame=manager_frames,
                metadata=metadata,
            )
            self.env.set_instruction(instruction)
            
            while not done and episode_steps < self.config.max_steps_per_episode:
                # Worker selects action (deterministic)
                worker_frames, worker_text = self.env.get_worker_observation()
                actions, _, _, _ = self.worker.select_action(
                    frames=worker_frames,
                    instruction=worker_text,
                    deterministic=True,
                )
                
                action = actions.item() if hasattr(actions, 'item') else actions
                next_obs, reward, done, info = self.env.step(action)
                
                episode_reward += reward
                episode_steps += 1
                
                # Update instruction if needed
                if info.get("needs_manager", False):
                    manager_frames, _ = self.env.get_manager_observation()
                    metadata = self.env.get_metadata()
                    instruction = self.manager.generate_instruction(
                        frame=manager_frames,
                        metadata=metadata,
                    )
                    self.env.set_instruction(instruction)
            
            eval_rewards.append(episode_reward)
            eval_steps.append(episode_steps)
        
        avg_reward = sum(eval_rewards) / len(eval_rewards)
        avg_steps = sum(eval_steps) / len(eval_steps)
        
        print(f"Avg Reward: {avg_reward:.2f}, Avg Steps: {avg_steps:.0f}\n")
        
        return {
            "avg_reward": avg_reward,
            "avg_steps": avg_steps,
            "min_reward": min(eval_rewards),
            "max_reward": max(eval_rewards),
        }
    
    def _log_metrics(self, metrics: Dict[str, Any], prefix: str = "") -> None:
        """Log metrics to console and wandb.
        
        Args:
            metrics: Dictionary of metrics
            prefix: Prefix for metric names
        """
        # Console logging
        print(f"Episode {self.episode}: ", end="")
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"{key}={value:.4f} ", end="")
        print()
        
        # Wandb logging
        if self.use_wandb:
            log_dict = {f"{prefix}/{k}" if prefix else k: v for k, v in metrics.items()}
            wandb.log(log_dict, step=self.global_step)
    
    def _save_checkpoint(self, final: bool = False) -> None:
        """Save model checkpoint.
        
        Args:
            final: Whether this is the final checkpoint
        """
        checkpoint_dir = Path(self.config.checkpoint_dir)
        
        if final:
            save_path = checkpoint_dir / "final"
        else:
            save_path = checkpoint_dir / f"episode_{self.episode}"
        
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save Manager
        self.manager.save_adapter(save_path / "manager")
        
        # Save Worker
        self.worker.save_adapter(save_path / "worker")
        
        print(f"✓ Saved checkpoint to {save_path}")
