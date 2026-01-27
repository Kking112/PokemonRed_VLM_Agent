"""Configuration management for HRL agent."""

from typing import Optional, Dict, Any
from pathlib import Path
import yaml
from pydantic import BaseModel

from models.manager import ManagerConfig
from models.worker import WorkerConfig
from wrappers.hrl_wrapper import HRLConfig
from rewards.manager_rewards import ManagerRewardConfig
from rewards.worker_rewards import WorkerRewardConfig
from training.trainer import TrainingConfig
from training.ppo import PPOConfig
from training.curriculum import CurriculumConfig


class FullConfig(BaseModel):
    """Complete configuration for HRL training."""
    
    manager: ManagerConfig = ManagerConfig()
    worker: WorkerConfig = WorkerConfig()
    environment: HRLConfig = HRLConfig()
    manager_rewards: ManagerRewardConfig = ManagerRewardConfig()
    worker_rewards: WorkerRewardConfig = WorkerRewardConfig()
    training: TrainingConfig = TrainingConfig()
    ppo: PPOConfig = PPOConfig()
    curriculum: CurriculumConfig = CurriculumConfig()
    

def load_config(config_path: str) -> FullConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        FullConfig object
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        print(f"⚠ Config file not found: {config_path}")
        print("Using default configuration")
        return FullConfig()
    
    with open(config_file, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    if config_dict is None:
        print("⚠ Empty config file, using defaults")
        return FullConfig()
    
    # Parse nested configs
    full_config = FullConfig(
        manager=ManagerConfig(**config_dict.get("manager", {})),
        worker=WorkerConfig(**config_dict.get("worker", {})),
        environment=HRLConfig(**config_dict.get("environment", {})),
        manager_rewards=ManagerRewardConfig(**config_dict.get("manager_rewards", {})),
        worker_rewards=WorkerRewardConfig(**config_dict.get("worker_rewards", {})),
        training=TrainingConfig(**config_dict.get("training", {})),
        ppo=PPOConfig(**config_dict.get("ppo", {})),
        curriculum=CurriculumConfig(**config_dict.get("curriculum", {})),
    )
    
    print(f"✓ Loaded configuration from {config_path}")
    return full_config


def save_config(config: FullConfig, config_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration to save
        config_path: Path to save YAML file
    """
    config_file = Path(config_path)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to dict
    config_dict = {
        "manager": config.manager.model_dump(),
        "worker": config.worker.model_dump(),
        "environment": config.environment.model_dump(),
        "manager_rewards": config.manager_rewards.model_dump(),
        "worker_rewards": config.worker_rewards.model_dump(),
        "training": config.training.model_dump(),
        "ppo": config.ppo.model_dump(),
        "curriculum": config.curriculum.model_dump(),
    }
    
    with open(config_file, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    
    print(f"✓ Saved configuration to {config_path}")
