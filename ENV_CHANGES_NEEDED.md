# Environment Changes Needed

This document lists modifications needed in the Pokemon Red OpenEnv environment to fully support the HRL agent system.

## Required Changes

### 1. Menu State Detection

**Priority**: High  
**Location**: `pokemonred_env/server/pokemonred_env_environment.py`

**Description**: Add memory reads to detect which menu is currently open.

**Implementation**:
```python
MENU_STATE_ADDR = 0xD057  # Example address (verify with pokered.sym)

def _get_menu_state(self) -> str:
    """Get current menu state.
    
    Returns:
        Menu type: "none", "main", "pokemon", "bag", "battle"
    """
    menu_byte = self.pyboy.memory[MENU_STATE_ADDR]
    
    if menu_byte == 0:
        return "none"
    elif menu_byte == 1:
        return "main"
    elif menu_byte == 2:
        return "pokemon"
    elif menu_byte == 3:
        return "bag"
    elif menu_byte == 4:
        return "battle"
    else:
        return "unknown"
```

**Why Needed**: The instruction verifier needs to confirm "Open menu" instructions were followed.

---

### 2. Battle Menu Detection

**Priority**: High  
**Location**: `pokemonred_env/server/pokemonred_env_environment.py`

**Description**: Detect which move/action is selected in battle menu.

**Implementation**:
```python
BATTLE_MENU_CURSOR_ADDR = 0xCC2A  # Example address

def _get_battle_menu_selection(self) -> int:
    """Get currently selected battle menu option.
    
    Returns:
        Selected option index (0-3)
    """
    return self.pyboy.memory[BATTLE_MENU_CURSOR_ADDR]

def _get_selected_move(self) -> Optional[int]:
    """Get selected move in battle.
    
    Returns:
        Move index (0-3) or None if not in move selection
    """
    if not self._is_in_battle():
        return None
    
    # Check if in move selection submenu
    move_cursor = self.pyboy.memory[BATTLE_MENU_CURSOR_ADDR]
    return move_cursor
```

**Why Needed**: Verify "Use Tackle" and similar battle instructions.

---

### 3. NPC Interaction Detection

**Priority**: Medium  
**Location**: `pokemonred_env/server/pokemonred_env_environment.py`

**Description**: Detect when player is interacting with an NPC (dialogue open).

**Implementation**:
```python
DIALOGUE_ACTIVE_ADDR = 0xD125  # Example address

def _is_in_dialogue(self) -> bool:
    """Check if dialogue/text box is active.
    
    Returns:
        True if in dialogue
    """
    return self.pyboy.memory[DIALOGUE_ACTIVE_ADDR] != 0
```

**Why Needed**: Verify "Talk to NPC" instructions.

---

### 4. Item Usage Detection

**Priority**: Medium  
**Location**: `pokemonred_env/server/pokemonred_env_environment.py`

**Description**: Track when items are used from bag.

**Implementation**:
```python
def _get_bag_state(self) -> Dict[str, Any]:
    """Get bag/inventory state.
    
    Returns:
        Dictionary with bag information
    """
    # This would require reading the item inventory
    # and tracking changes
    return {
        "items_count": self._count_items(),
        "last_used_item": self._get_last_used_item(),
    }
```

**Why Needed**: Verify "Use Potion" instructions and track item consumption.

---

### 5. Door/Warp Detection

**Priority**: Low  
**Location**: `pokemonred_env/server/pokemonred_env_environment.py`

**Description**: Detect when player is standing in front of a door/warp tile.

**Implementation**:
```python
def _is_near_door(self) -> bool:
    """Check if player is adjacent to a door/warp tile.
    
    Returns:
        True if near door
    """
    x, y, map_id = self._get_position()
    
    # Check if current tile or adjacent tiles are warp tiles
    # This requires access to map warp data
    # Could use PyBoy's game_wrapper functionality
    
    return False  # Placeholder
```

**Why Needed**: Improve "Go to the door" instruction verification.

---

### 6. Pokemon Center/Mart Detection

**Priority**: Low  
**Location**: `pokemonred_env/server/pokemonred_env_environment.py`

**Description**: Add metadata to identify important locations.

**Implementation**:
```python
IMPORTANT_LOCATIONS = {
    0: "Pallet Town",
    1: "Viridian City",
    # ... more locations
}

def _get_location_name(self, map_id: int) -> str:
    """Get human-readable location name.
    
    Args:
        map_id: Map identifier
        
    Returns:
        Location name
    """
    return IMPORTANT_LOCATIONS.get(map_id, f"Unknown Map {map_id}")
```

**Why Needed**: Provide better context to Manager for instruction generation.

---

## Implementation Priority

1. **High Priority** (Blocks core functionality):
   - Menu state detection
   - Battle menu detection

2. **Medium Priority** (Improves reward accuracy):
   - NPC interaction detection
   - Item usage detection

3. **Low Priority** (Nice to have):
   - Door/warp detection
   - Location naming

---

## Testing Checklist

After implementing changes:

- [ ] Menu state correctly detects all menu types
- [ ] Battle menu selection tracks cursor position
- [ ] NPC dialogue detection works reliably
- [ ] Item usage is tracked correctly
- [ ] No performance degradation from new memory reads
- [ ] All changes are documented in AGENTS.md
- [ ] Unit tests added for new functionality

---

## Notes

- All memory addresses should be verified using `pokered.sym` symbol table
- Consider caching frequently-read memory values to reduce overhead
- Add logging for debugging new detection systems
- Update observation model to include new fields if needed
- Coordinate with agent team on required metadata format

---

## Contact

For questions or clarification on these changes, please open an issue or contact the agent development team.
