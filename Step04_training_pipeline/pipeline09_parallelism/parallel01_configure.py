"""DDP-only runtime configuration. Legacy YAML is validated at the loader boundary."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelConfig:
    world_size: int = 1

    def __post_init__(self):
        if type(self.world_size) is not int or self.world_size < 1:
            raise ValueError("world_size must be a positive integer.")

    @property
    def dp_size(self) -> int:
        return self.world_size
