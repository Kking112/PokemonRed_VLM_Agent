"""Verification script to test model loading and VRAM usage.

This script loads both the Manager (Gemma3-12B) and Worker (LFM2.5-VL-1.2B)
models to verify they fit in the available VRAM on the RTX 5090.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from PIL import Image
import numpy as np

from models.manager import GemmaManager, ManagerConfig
from models.worker import LiquidWorker, WorkerConfig


def create_dummy_frame() -> Image.Image:
    """Create a dummy game frame for testing."""
    # Pokemon Red resolution: 160x144
    dummy_array = np.random.randint(0, 255, (144, 160, 3), dtype=np.uint8)
    return Image.fromarray(dummy_array)


def verify_manager() -> bool:
    """Verify Manager model loads and runs forward pass.
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*70)
    print("VERIFYING MANAGER (Gemma3-12B)")
    print("="*70)
    
    try:
        # Create config
        config = ManagerConfig(
            model="google/gemma-2-12b-it",
            quantization="4bit",
            frozen=False,
        )
        
        # Initialize manager
        manager = GemmaManager(config)
        
        # Load model
        manager.load_backbone()
        
        # Print VRAM usage
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"\n✓ Manager VRAM - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
        
        # Test forward pass
        print("\nTesting Manager forward pass...")
        dummy_frame = create_dummy_frame()
        metadata = {
            "position": [10, 15, 0],
            "health": 0.8,
            "level_sum": 25,
            "badges": [1, 0, 0, 0, 0, 0, 0, 0],
            "in_battle": False,
            "seen_coords_count": 150,
        }
        
        instruction = manager.generate_instruction(
            frame=dummy_frame,
            metadata=metadata,
        )
        
        print(f"✓ Generated instruction: '{instruction}'")
        
        # Test value computation
        print("\nTesting Manager value computation...")
        value = manager.compute_value(frame=dummy_frame, text="Test context")
        print(f"✓ Value estimate: {value.item():.4f}")
        
        print("\n✓✓✓ MANAGER VERIFICATION SUCCESSFUL ✓✓✓")
        return True
        
    except Exception as e:
        print(f"\n✗✗✗ MANAGER VERIFICATION FAILED ✗✗✗")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_worker() -> bool:
    """Verify Worker model loads and runs forward pass.
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*70)
    print("VERIFYING WORKER (LFM2.5-VL-1.2B)")
    print("="*70)
    
    try:
        # Create config
        config = WorkerConfig(
            model="liquid/lfm-2.5-vl-1.2b",
            quantization="4bit",
            action_chunk_size=1,
        )
        
        # Initialize worker
        worker = LiquidWorker(config)
        
        # Load model
        worker.load_backbone()
        
        # Print VRAM usage
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"\n✓ Worker VRAM - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
        
        # Test forward pass
        print("\nTesting Worker action selection...")
        dummy_frame = create_dummy_frame()
        instruction = "Go north to the exit"
        
        actions, log_probs, entropy, value = worker.select_action(
            frames=dummy_frame,
            instruction=instruction,
        )
        
        print(f"✓ Selected action: {actions.item()}")
        print(f"✓ Log prob: {log_probs.item():.4f}")
        print(f"✓ Entropy: {entropy.item():.4f}")
        print(f"✓ Value: {value.item():.4f}")
        
        print("\n✓✓✓ WORKER VERIFICATION SUCCESSFUL ✓✓✓")
        return True
        
    except Exception as e:
        print(f"\n✗✗✗ WORKER VERIFICATION FAILED ✗✗✗")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_both_models() -> bool:
    """Verify both models can coexist in VRAM.
    
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*70)
    print("VERIFYING BOTH MODELS SIMULTANEOUSLY")
    print("="*70)
    
    try:
        # Create configs
        manager_config = ManagerConfig(
            model="google/gemma-2-12b-it",
            quantization="4bit",
        )
        worker_config = WorkerConfig(
            model="liquid/lfm-2.5-vl-1.2b",
            quantization="4bit",
        )
        
        # Load Manager
        print("\nLoading Manager...")
        manager = GemmaManager(manager_config)
        manager.load_backbone()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated_after_manager = torch.cuda.memory_allocated() / 1024**3
            print(f"VRAM after Manager: {allocated_after_manager:.2f} GB")
        
        # Load Worker
        print("\nLoading Worker...")
        worker = LiquidWorker(worker_config)
        worker.load_backbone()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated_after_worker = torch.cuda.memory_allocated() / 1024**3
            reserved_total = torch.cuda.memory_reserved() / 1024**3
            print(f"VRAM after Worker: {allocated_after_worker:.2f} GB")
            print(f"Total Reserved: {reserved_total:.2f} GB")
            
            # Check if we have headroom
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            remaining = total_vram - reserved_total
            print(f"\nTotal GPU VRAM: {total_vram:.2f} GB")
            print(f"Remaining VRAM: {remaining:.2f} GB")
            
            if remaining < 3.0:
                print("⚠ WARNING: Less than 3GB remaining for training buffers!")
                print("   Consider using smaller batch sizes or more aggressive quantization.")
            else:
                print(f"✓ Sufficient VRAM remaining ({remaining:.2f} GB)")
        
        # Test both models
        print("\nTesting both models together...")
        dummy_frame = create_dummy_frame()
        
        # Manager generates instruction
        manager_instruction = manager.generate_instruction(
            frame=dummy_frame,
            metadata={"position": [10, 15, 0], "health": 0.8},
        )
        print(f"Manager instruction: '{manager_instruction}'")
        
        # Worker executes based on instruction
        actions, _, _, _ = worker.select_action(
            frames=dummy_frame,
            instruction=manager_instruction,
        )
        print(f"Worker action: {actions.item()}")
        
        print("\n✓✓✓ BOTH MODELS VERIFICATION SUCCESSFUL ✓✓✓")
        return True
        
    except Exception as e:
        print(f"\n✗✗✗ BOTH MODELS VERIFICATION FAILED ✗✗✗")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification tests."""
    print("\n" + "="*70)
    print("POKEMON HRL AGENT - MODEL VERIFICATION")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("\n✗ CUDA not available. This system requires a GPU.")
        sys.exit(1)
    
    print(f"\n✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"✓ Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    results = []
    
    # Test Manager
    results.append(("Manager", verify_manager()))
    
    # Clear VRAM
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Test Worker
    results.append(("Worker", verify_worker()))
    
    # Clear VRAM
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Test both together
    results.append(("Both Models", verify_both_models()))
    
    # Summary
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name:.<50} {status}")
        if not passed:
            all_passed = False
    
    print("="*70)
    
    if all_passed:
        print("\n🎉 ALL VERIFICATIONS PASSED! 🎉")
        print("You can proceed with training.")
        sys.exit(0)
    else:
        print("\n⚠ SOME VERIFICATIONS FAILED ⚠")
        print("Please review the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
