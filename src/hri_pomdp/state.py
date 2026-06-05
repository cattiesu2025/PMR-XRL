from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from hri_pomdp.actions import Action


@dataclass
class LatentState:
    task_progress: int
    task_length: int
    robot_position: str
    user_goal: str
    user_confidence: str
    user_autonomy_preference: str
    user_need_for_help: str
    user_tolerance_for_intervention: str
    risk_level: str
    failed_attempts: int
    corrections: int
    step_count: int
    last_action: str | None

    @classmethod
    def initial(
        cls,
        task_length: int,
        *,
        risk_level: str = "low",
        preference_mix: str = "balanced",
    ) -> "LatentState":
        if preference_mix == "autonomy_heavy":
            autonomy = "high"
            need = "low"
        elif preference_mix == "help_seeking":
            autonomy = "low"
            need = "high"
        else:
            autonomy = "medium"
            need = "low"
        return cls(
            task_progress=0,
            task_length=task_length,
            robot_position="far",
            user_goal="goal_a",
            user_confidence="medium",
            user_autonomy_preference=autonomy,
            user_need_for_help=need,
            user_tolerance_for_intervention="low" if risk_level == "high" else "high",
            risk_level=risk_level,
            failed_attempts=0,
            corrections=0,
            step_count=0,
            last_action=None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CueState:
    request_cue: bool
    failure_cue: bool
    correction_cue: bool
    latency_bin: str
    risk_proxy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepContext:
    action: Action
    accepted_assist: bool
    unsafe: bool
    intrusive: bool
    task_delta: int
