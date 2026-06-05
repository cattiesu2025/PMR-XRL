from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScenarioProfile:
    name: str
    task_length: int
    max_steps: int
    cue_noise: float
    risk_level: str
    preference_mix: str
    hidden_state_volatility: bool
    perception_window: int


def _profile_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "scenario_profiles.json"


def load_profiles() -> dict[str, ScenarioProfile]:
    data = json.loads(_profile_path().read_text())
    return {
        name: ScenarioProfile(name=name, **values)
        for name, values in data.items()
    }


def load_profile(name: str) -> ScenarioProfile:
    profiles = load_profiles()
    try:
        return profiles[name]
    except KeyError as exc:
        valid = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown scenario profile {name!r}. Expected one of: {valid}") from exc
