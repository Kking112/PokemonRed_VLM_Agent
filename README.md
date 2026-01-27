# Pokemon Hierarchical VLM Agent

A Hierarchical Reinforcement Learning system using Vision-Language Models to play Pokemon Red. This project implements a "Manager-Worker" architecture where:

- **Manager** (Gemma3-12B): High-level strategic planning and instruction generation
- **Worker** (LiquidAI LFM2.5-VL-1.2B): Low-level action execution based on instructions

## Features

- ✅ Model-agnostic design supporting any VLM
- ✅ Unsloth optimization for efficient training on single GPU
- ✅ Hierarchical reward system (game progress + instruction following)
- ✅ Event-driven Manager triggering
- ✅ Optional curriculum learning
- ✅ Weights & Biases integration
- ✅ Configurable via YAML files

## Installation

### Prerequisites

- Python 3.13
- CUDA 12.9 (for GPU acceleration)
- Pokemon Red ROM file
- Pokemon Red OpenEnv server running

### Setup

```bash
# Install dependencies
uv sync

# Verify models fit in VRAM
uv run python scripts/verify_models.py
```

## Quick Start

### 1. Start the Pokemon Red Environment Server

```bash
cd ../OpenEnv_Challenge/Pokemon_Red_OpenEnv/pokemonred_env
uv run uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### 2. Train the HRL Agent

```bash
# With default configuration
uv run python main.py train

# With custom configuration
uv run python main.py train --config configs/custom.yaml

# Resume from checkpoint
uv run python main.py train --resume checkpoints/episode_100
```

### 3. Evaluate a Trained Agent

```bash
uv run python main.py evaluate --checkpoint checkpoints/final --episodes 10
```

## Configuration

The system is highly configurable via YAML files. Create a custom config:

```bash
uv run python main.py init-config --output configs/my_config.yaml
```

Edit the generated file to customize:

- **Manager**: Model, trigger frequency, instruction granularity
- **Worker**: Model, action chunking, observation format
- **Training**: Episodes, update frequency, PPO hyperparameters
- **Rewards**: Weights for different reward components
- **Curriculum**: Enable/disable, level progression settings

## Architecture Overview

```
Manager (Gemma3-12B)
  ↓ Natural Language Instruction
Worker (LFM2.5-VL-1.2B)
  ↓ Actions (0-6)
Pokemon Red Environment
  ↓ Observations + Rewards
PPO Training Loop
```

### Key Components

- **`models/`**: Manager and Worker agent implementations
- **`wrappers/`**: Environment wrappers, observation builders
- **`rewards/`**: Reward calculation and instruction verification
- **`training/`**: PPO trainer, curriculum learning
- **`core/`**: Abstract interfaces, event detection, memory buffers

## Training Process

1. **Phase 1**: Model loading verification
2. **Phase 2**: Random agent testing (optional)
3. **Phase 3**: Curriculum Level 1 - Single button presses
4. **Phase 4**: Curriculum Level 2 - Movement instructions
5. **Phase 5**: Curriculum Level 3 - Navigation tasks
6. **Phase 6**: Full HRL with Manager guidance

## Curriculum Levels

- **Level 1**: Single-button instructions ("Press A", "Go right")
- **Level 2**: Simple movement ("Go north 3 tiles", "Move to exit")
- **Level 3**: Navigation ("Go to the door", "Find Poke Center")
- **Level 4**: Complex goals ("Get to Viridian City", "Defeat Pokemon")

Curriculum can be disabled in config to use full Manager from the start.

## Monitoring

Training metrics are logged to:

- **Console**: Episode rewards, steps, losses
- **Weights & Biases**: Full training curves, model parameters
- **Checkpoints**: Saved every N episodes in `./checkpoints/`

## Hardware Requirements

- **GPU**: NVIDIA RTX 5090 (32GB VRAM) or similar
- **RAM**: 64GB recommended
- **Storage**: 100GB for models and checkpoints

### VRAM Usage (Estimated)

| Component | VRAM |
|-----------|------|
| Manager (Gemma3-12B 4-bit) | ~8-10 GB |
| Worker (LFM2.5-VL-1.2B 4-bit) | ~2-3 GB |
| Training State | ~4-6 GB |
| PPO Buffers | ~8-10 GB |
| **Total** | **~22-29 GB** |

## Troubleshooting

### CUDA Out of Memory

- Reduce `batch_size` in PPO config
- Use more aggressive quantization
- Reduce `update_frequency` (fewer samples per update)
- Enable gradient checkpointing

### Model Loading Fails

- Check Unsloth installation: `pip install unsloth`
- Verify model names in config match HuggingFace
- Ensure sufficient disk space for model downloads

### Environment Connection Issues

- Verify Pokemon Red server is running on port 8000
- Check `server_url` in environment config
- Test server with: `curl http://localhost:8000/health`

## Development

### Running Tests

```bash
# Verify model loading
uv run python scripts/verify_models.py

# Test random agent (requires server)
uv run python scripts/test_random_agent.py
```

### Code Structure

All code follows these principles:

- Type hints throughout
- Pydantic models for configuration
- Abstract base classes for extensibility
- Separate concerns (models, training, rewards)

## Citation

If you use this code, please cite:

```bibtex
@software{pokemon_hrl_agent,
  title={Hierarchical VLM Agent for Pokemon Red},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/pokemon-hrl-agent}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Pokemon Red OpenEnv environment
- Unsloth for efficient model training
- Transformers v5 for VLM support
- TRL for RL training utilities
