"""Observation builder for creating Manager and Worker inputs."""

from enum import Enum
from typing import Optional, Dict, Any, Union
import base64
import io

from PIL import Image
import numpy as np


class ObservationFormat(Enum):
    """Supported observation formats."""
    
    SINGLE_FRAME = "single_frame"  # Single game frame
    STACKED_FRAMES = "stacked_frames"  # Multiple frames in grid
    STACKED_FRAMES_TEXT = "stacked_frames_text"  # Frames + text metadata
    SINGLE_FRAME_TEXT = "single_frame_text"  # Single frame + text metadata
    STRUCTURED_JSON = "structured_json"  # Frame + structured JSON metadata


class ObservationBuilder:
    """Builds observations for Manager and Worker agents.
    
    Handles different observation formats and converts environment
    observations into the format expected by the VLM agents.
    """
    
    def __init__(
        self,
        manager_format: ObservationFormat = ObservationFormat.SINGLE_FRAME_TEXT,
        worker_format: ObservationFormat = ObservationFormat.STACKED_FRAMES_TEXT,
        frame_stack_size: int = 4,
    ):
        """Initialize the observation builder.
        
        Args:
            manager_format: Observation format for Manager
            worker_format: Observation format for Worker
            frame_stack_size: Number of frames to stack
        """
        self.manager_format = manager_format
        self.worker_format = worker_format
        self.frame_stack_size = frame_stack_size
        
        # Frame history for stacking
        self._frame_history = []
    
    def decode_frame(self, screen_b64: str) -> Image.Image:
        """Decode base64-encoded frame to PIL Image.
        
        Args:
            screen_b64: Base64-encoded PNG image
            
        Returns:
            PIL Image
        """
        screen_bytes = base64.b64decode(screen_b64)
        return Image.open(io.BytesIO(screen_bytes))
    
    def add_frame(self, frame: Image.Image) -> None:
        """Add a frame to the history for stacking.
        
        Args:
            frame: PIL Image to add
        """
        self._frame_history.append(frame)
        
        # Keep only the last N frames
        if len(self._frame_history) > self.frame_stack_size:
            self._frame_history = self._frame_history[-self.frame_stack_size:]
    
    def reset(self) -> None:
        """Reset the frame history."""
        self._frame_history = []
    
    def create_stacked_frame(
        self,
        layout: str = "grid",  # "grid" or "horizontal"
    ) -> Image.Image:
        """Create a stacked frame from history.
        
        Args:
            layout: Layout for stacking ("grid" or "horizontal")
            
        Returns:
            Stacked PIL Image
        """
        if len(self._frame_history) == 0:
            # Return blank frame
            return Image.new("RGB", (160, 144), (0, 0, 0))
        
        frames = self._frame_history[-self.frame_stack_size:]
        
        # Pad with blank frames if needed
        while len(frames) < self.frame_stack_size:
            blank = Image.new("RGB", frames[0].size, (0, 0, 0))
            frames.insert(0, blank)
        
        if layout == "grid":
            # Create 2x2 grid for 4 frames
            rows = 2
            cols = 2
            frame_width, frame_height = frames[0].size
            
            stacked = Image.new(
                "RGB",
                (frame_width * cols, frame_height * rows),
            )
            
            for i, frame in enumerate(frames):
                row = i // cols
                col = i % cols
                stacked.paste(frame, (col * frame_width, row * frame_height))
            
            return stacked
        
        elif layout == "horizontal":
            # Stack horizontally
            frame_width, frame_height = frames[0].size
            stacked = Image.new(
                "RGB",
                (frame_width * len(frames), frame_height),
            )
            
            for i, frame in enumerate(frames):
                stacked.paste(frame, (i * frame_width, 0))
            
            return stacked
        
        else:
            raise ValueError(f"Unknown layout: {layout}")
    
    def build_metadata_text(self, metadata: Dict[str, Any]) -> str:
        """Build text representation of metadata.
        
        Args:
            metadata: Game state metadata
            
        Returns:
            Formatted text string
        """
        parts = []
        
        if "position" in metadata:
            pos = metadata["position"]
            parts.append(f"Position: ({pos[0]}, {pos[1]}) Map {pos[2]}")
        
        if "health" in metadata:
            parts.append(f"HP: {metadata['health']:.0%}")
        
        if "level_sum" in metadata:
            parts.append(f"Level Sum: {metadata['level_sum']}")
        
        if "badges" in metadata:
            badge_count = sum(metadata["badges"])
            parts.append(f"Badges: {badge_count}/8")
        
        if "in_battle" in metadata:
            status = "In Battle" if metadata["in_battle"] else "Exploring"
            parts.append(f"Status: {status}")
        
        if "seen_coords_count" in metadata:
            parts.append(f"Explored: {metadata['seen_coords_count']} tiles")
        
        return " | ".join(parts)
    
    def build_manager_observation(
        self,
        obs: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[Union[Image.Image, list[Image.Image]], Optional[str]]:
        """Build observation for Manager agent.
        
        Args:
            obs: Environment observation
            metadata: Additional metadata
            
        Returns:
            Tuple of (image(s), text)
        """
        # Decode current frame
        frame = self.decode_frame(obs.screen_b64)
        
        # Build metadata dict if not provided
        if metadata is None:
            metadata = {
                "position": obs.position,
                "health": obs.health,
                "level_sum": obs.level_sum,
                "badges": obs.badges,
                "in_battle": obs.in_battle,
                "seen_coords_count": obs.seen_coords_count,
            }
        
        if self.manager_format == ObservationFormat.SINGLE_FRAME:
            return frame, None
        
        elif self.manager_format == ObservationFormat.SINGLE_FRAME_TEXT:
            text = self.build_metadata_text(metadata)
            return frame, text
        
        elif self.manager_format == ObservationFormat.STACKED_FRAMES:
            self.add_frame(frame)
            stacked = self.create_stacked_frame()
            return stacked, None
        
        elif self.manager_format == ObservationFormat.STACKED_FRAMES_TEXT:
            self.add_frame(frame)
            stacked = self.create_stacked_frame()
            text = self.build_metadata_text(metadata)
            return stacked, text
        
        else:
            # Default to single frame
            return frame, None
    
    def build_worker_observation(
        self,
        obs: Any,
        instruction: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[Union[Image.Image, list[Image.Image]], str]:
        """Build observation for Worker agent.
        
        Args:
            obs: Environment observation
            instruction: Instruction from Manager
            metadata: Additional metadata
            
        Returns:
            Tuple of (image(s), text with instruction)
        """
        # Decode current frame
        frame = self.decode_frame(obs.screen_b64)
        
        # Build metadata dict if not provided
        if metadata is None:
            metadata = {
                "position": obs.position,
                "health": obs.health,
                "level_sum": obs.level_sum,
                "badges": obs.badges,
                "in_battle": obs.in_battle,
                "seen_coords_count": obs.seen_coords_count,
            }
        
        # Add instruction to text
        if self.worker_format == ObservationFormat.SINGLE_FRAME:
            return frame, instruction
        
        elif self.worker_format == ObservationFormat.SINGLE_FRAME_TEXT:
            metadata_text = self.build_metadata_text(metadata)
            text = f"{instruction}\n\n{metadata_text}"
            return frame, text
        
        elif self.worker_format == ObservationFormat.STACKED_FRAMES:
            self.add_frame(frame)
            stacked = self.create_stacked_frame()
            return stacked, instruction
        
        elif self.worker_format == ObservationFormat.STACKED_FRAMES_TEXT:
            self.add_frame(frame)
            stacked = self.create_stacked_frame()
            metadata_text = self.build_metadata_text(metadata)
            text = f"{instruction}\n\n{metadata_text}"
            return stacked, text
        
        else:
            # Default to stacked frames with text
            self.add_frame(frame)
            stacked = self.create_stacked_frame()
            return stacked, instruction
