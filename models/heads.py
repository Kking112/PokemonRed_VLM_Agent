"""Neural network heads for action selection, value estimation, and instruction generation."""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionHead(nn.Module):
    """Action selection head for Worker agent.
    
    Maps model hidden states to action logits for the Pokemon Red environment.
    Supports both single action and action chunking.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_actions: int = 7,  # Pokemon Red has 7 actions
        action_chunk_size: int = 1,
        dropout: float = 0.1,
    ):
        """Initialize the action head.
        
        Args:
            hidden_size: Size of input hidden states
            num_actions: Number of discrete actions
            action_chunk_size: Number of actions to predict at once
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_actions = num_actions
        self.action_chunk_size = action_chunk_size
        
        # MLP for action prediction
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_actions * action_chunk_size),
        )
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            hidden_states: Model hidden states [batch_size, hidden_size]
            
        Returns:
            Action logits [batch_size, action_chunk_size, num_actions]
        """
        logits = self.mlp(hidden_states)
        # Reshape to [batch_size, action_chunk_size, num_actions]
        batch_size = logits.shape[0]
        logits = logits.view(batch_size, self.action_chunk_size, self.num_actions)
        return logits
    
    def sample_actions(
        self,
        hidden_states: torch.Tensor,
        temperature: float = 1.0,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions from the action distribution.
        
        Args:
            hidden_states: Model hidden states
            temperature: Sampling temperature
            deterministic: If True, take argmax instead of sampling
            
        Returns:
            Tuple of (actions, log_probs, entropy)
        """
        logits = self.forward(hidden_states)
        
        # Apply temperature
        logits = logits / temperature
        
        # Create categorical distribution
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        # Sample or take argmax
        if deterministic:
            actions = torch.argmax(probs, dim=-1)
        else:
            actions = dist.sample()
        
        # Compute log probabilities and entropy
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return actions, log_probs, entropy


class ValueHead(nn.Module):
    """Value estimation head for PPO training.
    
    Estimates the state value for advantage computation.
    """
    
    def __init__(
        self,
        hidden_size: int,
        dropout: float = 0.1,
    ):
        """Initialize the value head.
        
        Args:
            hidden_size: Size of input hidden states
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_size = hidden_size
        
        # MLP for value prediction
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            hidden_states: Model hidden states [batch_size, hidden_size]
            
        Returns:
            Value estimates [batch_size, 1]
        """
        return self.mlp(hidden_states)


class InstructionHead(nn.Module):
    """Instruction generation head for Manager agent.
    
    This is a lightweight head that works with the model's text generation
    capabilities. It doesn't need complex architecture since the base model
    already has generation capabilities.
    """
    
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        dropout: float = 0.1,
    ):
        """Initialize the instruction head.
        
        Args:
            hidden_size: Size of input hidden states
            vocab_size: Size of vocabulary
            dropout: Dropout probability
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        
        # Simple projection layer (most work done by base model)
        self.projection = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, vocab_size),
        )
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            hidden_states: Model hidden states [batch_size, seq_len, hidden_size]
            
        Returns:
            Logits over vocabulary [batch_size, seq_len, vocab_size]
        """
        return self.projection(hidden_states)
