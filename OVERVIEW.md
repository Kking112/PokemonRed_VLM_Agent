# Project Outline: Modular HRL Agent for Pokemon Red (OpenEnv Edition)

## 1. Executive Summary

This project aims to build a modular **Hierarchical Reinforcement Learning (HRL)** system to solve *Pokemon Red*. We will implement a "Director-Actor" architecture where a high-level **Manager** (VLM) issues natural language instructions to a low-level **Worker** (VLM) that executes actions.

**Key Technical Differentiators:**

1. **Model Agnosticism:** The system will use abstract base classes to support *any* Vision-Language Model (VLM). We launch with **Gemma3-12B** (Manager) and **LiquidAI LFM2.5-VL-1.2B** (Worker), but the codebase allows swapping these for other architectures with config changes only.
2. **Modern Stack:** We utilize **Hugging Face Transformers v5** and **Unsloth** to maximize training throughput and minimize VRAM usage on a single RTX 5090.
3. **OpenEnv Integration:** The agent interacts with the game via the `pokemon_red_openenv` API, decoupling the simulation logic from the inference logic.
4. **Hierarchical Reward System:** Separate reward structures for Manager (game progress) and Worker (instruction following), both configurable.

---

## 2. Tech Stack & Optimization Strategy

### The Engine: Transformers v5 + Unsloth

We use a modern, optimized pipeline for efficient training.

**Unsloth (The Accelerator):**
- **Role:** Primary library for loading base models, handling quantization, and managing LoRA adapters.
- **Benefits:**
  - **2x Faster Training:** Custom Triton kernels for LoRA/QLoRA backward passes.
  - **60% Less VRAM:** Manual autograd engine optimizations allow larger batch sizes.
  - **Gemma Optimization:** Unsloth provides specific kernels for Gemma architectures, enabling efficient fine-tuning.

**Transformers v5:**
- **Role:** Provides the newest standard for VLM processors and chat templates, ensuring uniform handling of diverse inputs (interleaved images/text) from different model families.

**TRL (Transformers Reinforcement Learning):**
- **Role:** Primary library for PPO implementation with native Hugging Face integration.
- **Fallback:** CleanRL for simpler, more readable PPO if TRL causes issues.

**Weights & Biases (wandb):**
- **Role:** Experiment tracking, model checkpointing, and training visualization.

---

## 3. System Architecture

### A. The "Model-Agnostic" Interface

To ensure we aren't locked into specific models, we define abstract interfaces.

**`class AbstractAgent(nn.Module):`**
- `load_backbone(config)`: Loads the model via **Unsloth** (if supported) or Transformers.
- `forward(images, text)`: Returns hidden states (for heads) or generated text.
- `save_adapter(path)`: Saves the LoRA weights.
- `freeze()` / `unfreeze()`: Control whether the agent is trainable.

**Concrete Implementations:**
- **`GemmaManager`**: Implements the interface for Gemma3-12B (multimodal).
- **`LiquidWorker`**: Implements the interface for LiquidAI LFM2.5-VL-1.2B.
- **`LlamaWorker`** (Future): Implements the interface for Llama 3.2 Vision.

### B. The Hierarchy (Logic Flow)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         MANAGER (Gemma3-12B)                         │
│  Trigger: Every 64 steps OR on game events (configurable)           │
│  Input: Frame + Metadata (Location, Party, Events, HP)              │
│  Output: Natural Language Instruction (mid-level by default)        │
│  Training: LoRA + PPO with long-horizon game progress rewards       │
│  Optimization: 4-bit QLoRA via Unsloth                              │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ Instruction
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     WORKER (LFM2.5-VL-1.2B)                          │
│  Trigger: Every step (or every action chunk)                        │
│  Input: Frame(s) + Manager's Instruction + Game Metadata            │
│  Output: Action or Action Chunk (configurable size)                 │
│  Training: LoRA + PPO with instruction-following rewards            │
│  Optimization: BF16 or 4-bit via Unsloth                            │
└─────────────────────────────────────────────────────────────────────┘
```

**1. Manager (System 2 - Strategic Planning):**
- **Trigger Conditions (Configurable):**
  - Every N steps (default: 64)
  - On game events: Battle Start/End, Map Change, Menu Open, Pokemon Faint/Level Up
- **Input:** Current frame + structured metadata (position, HP, badges, active events)
- **Output:** Natural language instruction at configurable granularity:
  - High-level: "Navigate to Viridian City"
  - Mid-level (default): "Go north until you reach the exit"
  - Low-level: "Press Up repeatedly"
- **Reward:** Long-horizon game progress (exploration, badges, events, levels)
- **Training:** LoRA adapters trained via PPO (can be frozen if desired)

**2. Worker (System 1 - Reactive Execution):**
- **Trigger:** Every environment step (or per action chunk)
- **Input:** Configurable observation format:
  - Single frame + instruction text
  - Stacked frames (2x2 grid) + instruction text
  - Frame(s) + structured JSON (instruction, position, HP, etc.)
- **Output:** Action chunk (configurable size: 1, 4, 8 actions)
- **Reward:** Instruction-following success verified by:
  - Coordinate changes (for movement instructions)
  - Event flag changes (for interaction instructions)
  - Memory state changes (for battle/menu instructions)
- **Training:** LoRA adapters trained via PPO

### C. Event Detection System

The Manager needs to detect game events to trigger re-planning. Required detections:
- **Battle Start/End:** `in_battle` flag from environment
- **Map Change:** Compare current vs previous `map_id`
- **Menu State:** Memory read for menu flags (environment change needed)
- **Pokemon Events:** Party HP changes, level ups, evolution, fainting

> **Note:** Event detection beyond what's currently in the environment should be implemented via environment modifications. See `ENV_CHANGES_NEEDED.md` for required changes.

### D. Instruction Achievement Verification

The Worker's instruction-following reward is computed by verifying instruction completion:

| Instruction Type | Verification Method |
|-----------------|---------------------|
| Movement ("Go north") | Coordinate delta matches direction |
| Navigation ("Go to door") | Distance to target decreased |
| Interaction ("Talk to NPC") | Relevant event flag triggered |
| Battle ("Use Tackle") | Move selection memory changed |
| Menu ("Open inventory") | Menu state memory changed |

---

## 4. Repository Structure

```text
pokemon-vla-agent/
├── configs/
│   ├── defaults.yaml           # Global settings (PPO params, env config)
│   ├── manager/
│   │   ├── gemma3_12b.yaml     # Config for Gemma3-12B (Unsloth settings)
│   │   └── gemma3n_4b.yaml     # Config for smaller Gemma (fallback)
│   └── worker/
│       ├── lfm25_1b.yaml       # Config for LFM2.5-VL-1.2B
│       └── llama_3_2.yaml      # Config for future Llama experiments
├── core/
│   ├── interfaces.py           # Abstract Base Classes for Agents
│   ├── unsloth_utils.py        # Helpers for Unsloth loading/patching
│   ├── memory.py               # PPO Rollout Buffer (supports action chunks)
│   └── event_detector.py       # Game event detection logic
├── models/
│   ├── heads.py                # Action/Value Heads (Linear layers)
│   ├── manager.py              # The High-Level Planner (GemmaManager)
│   └── worker.py               # The Low-Level Actor-Critic (LiquidWorker)
├── rewards/
│   ├── base.py                 # BaseRewardComponent ABC
│   ├── manager_rewards.py      # Game progress rewards for Manager
│   ├── worker_rewards.py       # Instruction-following rewards for Worker
│   └── instruction_verifier.py # Verify instruction completion
├── training/
│   ├── ppo.py                  # PPO implementation (TRL or CleanRL)
│   ├── trainer.py              # Main HRL Trainer Class
│   └── curriculum.py           # Curriculum learning wrapper (optional)
├── wrappers/
│   ├── hrl_wrapper.py          # Wraps OpenEnv client for HRL
│   ├── observation_builder.py  # Build observations for Manager/Worker
│   └── vectorized_env.py       # Multi-environment wrapper (future)
├── ENV_CHANGES_NEEDED.md       # Required environment modifications
├── main.py                     # Entry point
└── pyproject.toml              # Dependencies
```

---

## 5. Integration with `pokemon_red_openenv`

The environment repository uses a Client-Server model. The Agent repo wraps the OpenEnv client.

**Client Wrapper (`wrappers/hrl_wrapper.py`):**
- Wraps the OpenEnv `PokemonRedEnv` client
- **Frame Handling:** Uses existing `FrameStackWrapper` for temporal context
- **Metadata Extraction:** Parses `info` dictionary for Manager context (Map Name, Coords, Events, HP)
- **Instruction Overlay:** Renders Manager's current instruction onto video feed for debugging

**Observation Builder (`wrappers/observation_builder.py`):**
- Configurable observation formats for Manager and Worker
- Supports: single frame, stacked frames, structured metadata

**Required Environment Changes:**
- Menu state detection (memory reads)
- Move selection detection (battle memory)
- Additional event flags for instruction verification

> Document environment change requests in `ENV_CHANGES_NEEDED.md` for delegation.

---

## 6. Reward Configuration

### Manager Rewards (Long-Horizon Game Progress)

| Component | Default Weight | Description |
|-----------|---------------|-------------|
| Exploration | 0.02 | New coordinates visited |
| Badge | 5.0 | Gym badge acquisition |
| Level | 1.0 | Party level increases |
| Event | 0.1 | Game event flags triggered |

### Worker Rewards (Instruction Following)

| Component | Default Weight | Description |
|-----------|---------------|-------------|
| Instruction Success | 1.0 | Binary: did instruction complete? |
| Progress Toward Goal | 0.1 | Partial credit for progress |
| Efficiency | 0.01 | Fewer steps = better |

All reward weights are configurable via YAML configs.

---

## 7. Development Roadmap

### Phase 1: The "Unsloth Skeleton"
- **Goal:** Create abstract `Agent` classes and load **Gemma3-12B** and **LFM2.5-VL-1.2B** using Unsloth.
- **Deliverable:** A script that loads both models on RTX 5090, performs dummy forward pass without OOM.
- **Verify:** Both models fit in VRAM with room for training.

### Phase 2: OpenEnv Connection & Random Agent
- **Goal:** Connect Agent repo to `pokemon_red_openenv` server.
- **Task:** Implement Worker with random action heads, wrap OpenEnv client.
- **Deliverable:** Agent runs in environment (random actions), saves video logs via wandb.

### Phase 3: The Obedient Worker (Curriculum Level 1-2)
- **Goal:** Train Worker to follow simple instructions without Manager.
- **Method:** 
  - Level 1: Single-button instructions ("Press A") - reward for correct button
  - Level 2: Movement instructions ("Go right 5 tiles") - reward for coordinate changes
- **Tech:** LoRA fine-tuning via Unsloth + TRL PPO.
- **Note:** Curriculum wrapper should be easily disabled for experimentation.

### Phase 4: Full HRL (Manager + Worker)
- **Goal:** Activate Manager logic, connect to Worker.
- **Task:** 
  - Manager generates instructions from game state
  - Worker conditions on Manager's instruction
  - Both trained with respective reward signals
- **Deliverable:** Training run where Manager guides Worker through Pallet Town.

### Phase 5: Curriculum Expansion (Level 3-4)
- **Goal:** Increase instruction complexity.
- **Tasks:**
  - Level 3: Navigation ("Go to the door", "Find the Poke Center")
  - Level 4: Complex goals ("Get to Viridian City", "Defeat wild Pokemon")
- **Note:** Design curriculum system after core HRL is tested and debugged.

### Phase 6: Scaling & Optimization
- **Goal:** Improve training throughput.
- **Tasks:**
  - Implement vectorized environment wrapper
  - Scale to 4+ parallel environments
  - Optimize inference latency if needed

---

## 8. Hardware Strategy (RTX 5090 - 32GB VRAM)

With **Unsloth** and **4-bit QLoRA**, the VRAM budget is manageable:

| Component | Estimated VRAM | Notes |
|-----------|---------------|-------|
| **Manager (Gemma3-12B)** | ~8-10 GB | 4-bit QLoRA |
| **Worker (LFM2.5-VL-1.2B)** | ~2-3 GB | BF16 or 4-bit |
| **Training State (LoRA gradients)** | ~4-6 GB | Both models |
| **PPO Buffers/Batch** | ~8-10 GB | Configurable |
| **Headroom** | ~3-4 GB | Safety margin |
| **Total** | **~25-33 GB** | Fits RTX 5090 |

**Optimization Strategies if VRAM is tight:**
1. Reduce batch size
2. Use gradient checkpointing
3. Use 4-bit for Worker as well
4. Use smaller Manager (Gemma3n-4B) as fallback

---

## 9. Configuration System

All hyperparameters are configurable via YAML:

```yaml
# configs/defaults.yaml
manager:
  model: "google/gemma-3-12b-it"
  trigger_steps: 64
  trigger_on_events: true
  instruction_granularity: "mid"  # low, mid, high, adaptive
  frozen: false
  lora_r: 16
  lora_alpha: 32

worker:
  model: "LiquidAI/LFM2.5-VL-1.2B"
  action_chunk_size: 1  # 1, 4, or 8
  observation_format: "stacked_frames_text"
  lora_r: 16
  lora_alpha: 32

training:
  ppo_library: "trl"  # trl or cleanrl
  learning_rate: 1e-5
  batch_size: 32
  num_epochs: 4
  clip_range: 0.2
  curriculum_enabled: true
  curriculum_level: 1

environment:
  num_envs: 1  # Start small, scale later
  max_steps: 163840
  action_freq: 24

logging:
  use_wandb: true
  project_name: "pokemon-hrl-agent"
  save_video: true
  log_interval: 100
```

---

## 10. Key Design Principles

1. **Configurability:** Every hyperparameter, model choice, and architectural decision should be configurable via YAML.

2. **Modularity:** Clear separation between Manager, Worker, rewards, and environment interaction.

3. **Separation of Concerns:** Agent/RL/Training code is separate from environment code. Environment changes are documented in `ENV_CHANGES_NEEDED.md`.

4. **Graceful Degradation:** If primary choices fail (TRL, Gemma3-12B), fallbacks exist (CleanRL, Gemma3n-4B).

5. **Experiment Tracking:** All runs logged to wandb for reproducibility and analysis.

6. **Iterative Development:** Start simple (random agent), add complexity incrementally (Worker only, then full HRL).
