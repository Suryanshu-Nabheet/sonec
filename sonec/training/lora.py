"""Architecture-aware LoRA target selection for hybrid attention models."""

from __future__ import annotations

from collections.abc import Iterable

# Qwen3.5 includes ordinary attention and Gated DeltaNet projection names.
# Select only modules actually present so older/CPU base models remain usable.
LORA_TARGET_CANDIDATES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


def select_lora_target_modules(module_names: Iterable[str]) -> list[str]:
    """Return supported projection suffixes present in a model's module names."""
    available = {name.rsplit(".", maxsplit=1)[-1] for name in module_names}
    selected = [name for name in LORA_TARGET_CANDIDATES if name in available]
    if not selected:
        raise ValueError("model exposes none of the supported LoRA projection modules")
    return selected
