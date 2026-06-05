from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CueMask:
    masked_cues: set[str]

    def apply(self, observation: dict[str, Any]) -> dict[str, Any]:
        masked = dict(observation)
        for cue in self.masked_cues:
            if cue in masked:
                masked[cue] = False
        return masked


@dataclass(frozen=True)
class RewardComponentMask:
    masked_components: set[str]

    def apply(self, vector: list[float], names: list[str]) -> list[float]:
        masked = list(vector)
        for name in self.masked_components:
            if name in names:
                masked[names.index(name)] = 0.0
        return masked
