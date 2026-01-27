"""Main entry point for Pokemon HRL Agent training."""

import sys
from pathlib import Path
import click

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.manager import GemmaManager
from models.worker import LiquidWorker
from wrappers.hrl_wrapper import HRLEnvWrapper
from training.trainer import HRLTrainer
from core.config import load_config, save_config


@click.group()
def cli():
    """Pokemon Hierarchical RL Agent CLI."""
    pass


@cli.command()
@click.option(
    "--config",
    "-c",
    default="configs/defaults.yaml",
    help="Path to configuration file",
    type=click.Path(exists=False),
)
@click.option(
    "--resume",
    "-r",
    default=None,
    help="Path to checkpoint to resume from",
    type=click.Path(exists=True),
)
@click.option(
    "--no-wandb",
    is_flag=True,
    help="Disable Weights & Biases logging",
)
def train(config: str, resume: str, no_wandb: bool):
    """Train the HRL agent."""
    print("\n" + "="*70)
    print("POKEMON HIERARCHICAL RL AGENT - TRAINING")
    print("="*70 + "\n")
    
    # Load configuration
    full_config = load_config(config)
    
    # Override wandb if flag set
    if no_wandb:
        full_config.training.use_wandb = False
    
    # Initialize Manager
    print("\nInitializing Manager...")
    manager = GemmaManager(full_config.manager)
    manager.load_backbone()
    
    # Load checkpoint if resuming
    if resume:
        print(f"\nLoading Manager checkpoint from {resume}")
        manager.load_adapter(Path(resume) / "manager")
    
    # Initialize Worker
    print("\nInitializing Worker...")
    worker = LiquidWorker(full_config.worker)
    worker.load_backbone()
    
    # Load checkpoint if resuming
    if resume:
        print(f"\nLoading Worker checkpoint from {resume}")
        worker.load_adapter(Path(resume) / "worker")
    
    # Initialize environment
    print("\nInitializing environment...")
    env = HRLEnvWrapper(full_config.environment)
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = HRLTrainer(
        manager=manager,
        worker=worker,
        env=env,
        training_config=full_config.training,
        ppo_config=full_config.ppo,
        manager_reward_config=full_config.manager_rewards,
        worker_reward_config=full_config.worker_rewards,
    )
    
    # Start training
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70 + "\n")
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer._save_checkpoint()
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70 + "\n")


@cli.command()
@click.option(
    "--config",
    "-c",
    default="configs/defaults.yaml",
    help="Path to configuration file",
    type=click.Path(exists=False),
)
@click.option(
    "--output",
    "-o",
    default="configs/custom.yaml",
    help="Path to save configuration",
    type=click.Path(exists=False),
)
def init_config(config: str, output: str):
    """Create a configuration file."""
    print(f"\nCreating configuration file at {output}")
    
    if Path(config).exists():
        # Load and save to new location
        full_config = load_config(config)
        save_config(full_config, output)
    else:
        # Create default config
        from core.config import FullConfig
        full_config = FullConfig()
        save_config(full_config, output)
    
    print(f"✓ Configuration saved to {output}")
    print(f"\nYou can now edit {output} and run:")
    print(f"  python main.py train --config {output}")


@cli.command()
@click.option(
    "--checkpoint",
    "-c",
    required=True,
    help="Path to checkpoint directory",
    type=click.Path(exists=True),
)
@click.option(
    "--episodes",
    "-e",
    default=10,
    help="Number of evaluation episodes",
    type=int,
)
def evaluate(checkpoint: str, episodes: int):
    """Evaluate a trained agent."""
    print("\n" + "="*70)
    print("POKEMON HIERARCHICAL RL AGENT - EVALUATION")
    print("="*70 + "\n")
    
    # Load default config
    full_config = load_config("configs/defaults.yaml")
    
    # Load Manager
    print("Loading Manager...")
    manager = GemmaManager(full_config.manager)
    manager.load_backbone()
    manager.load_adapter(Path(checkpoint) / "manager")
    
    # Load Worker
    print("Loading Worker...")
    worker = LiquidWorker(full_config.worker)
    worker.load_backbone()
    worker.load_adapter(Path(checkpoint) / "worker")
    
    # Initialize environment
    print("Initializing environment...")
    env = HRLEnvWrapper(full_config.environment)
    
    # Run evaluation episodes
    print(f"\nRunning {episodes} evaluation episodes...\n")
    
    total_reward = 0.0
    total_steps = 0
    
    for ep in range(episodes):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        done = False
        
        # Get initial instruction
        manager_frames, _ = env.get_manager_observation()
        metadata = env.get_metadata()
        instruction = manager.generate_instruction(
            frame=manager_frames,
            metadata=metadata,
        )
        env.set_instruction(instruction)
        
        print(f"Episode {ep + 1}: Initial instruction = '{instruction}'")
        
        while not done and episode_steps < 10000:
            # Worker selects action
            worker_frames, worker_text = env.get_worker_observation()
            actions, _, _, _ = worker.select_action(
                frames=worker_frames,
                instruction=worker_text,
                deterministic=True,
            )
            
            action = actions.item() if hasattr(actions, 'item') else actions
            next_obs, reward, done, info = env.step(action)
            
            episode_reward += reward
            episode_steps += 1
            
            # Update instruction if needed
            if info.get("needs_manager", False):
                manager_frames, _ = env.get_manager_observation()
                metadata = env.get_metadata()
                instruction = manager.generate_instruction(
                    frame=manager_frames,
                    metadata=metadata,
                )
                env.set_instruction(instruction)
                print(f"  New instruction = '{instruction}'")
        
        print(f"  Reward: {episode_reward:.2f}, Steps: {episode_steps}")
        
        total_reward += episode_reward
        total_steps += episode_steps
    
    avg_reward = total_reward / episodes
    avg_steps = total_steps / episodes
    
    print(f"\n{'='*70}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*70}")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Steps: {avg_steps:.0f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    cli()
