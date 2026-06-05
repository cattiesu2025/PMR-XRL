from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hri_pomdp.actions import Action
from hri_pomdp.state import LatentState, StepContext


REWARD_NAMES = ["task_progress", "preference_alignment", "safety_constraint", "assistance_initiative"]


@dataclass(frozen=True)
class RewardWeights:
    task_progress: float
    preference_alignment: float
    safety_constraint: float
    assistance_initiative: float
    version: str = "reward_v1"

    @classmethod
    def default(cls) -> "RewardWeights":
        return cls(
            task_progress=1.0,
            preference_alignment=1.0,
            safety_constraint=1.0,
            assistance_initiative=1.0,
        )

    def as_vector(self) -> list[float]:
        return [
            self.task_progress,
            self.preference_alignment,
            self.safety_constraint,
            self.assistance_initiative,
        ]


@dataclass(frozen=True)
class RewardBreakdown:
    names: list[str]
    vector: list[float]
    weights: list[float]
    scalar_reward: float
    reward_config_version: str

    def component(self, name: str) -> float:
        try:
            index = self.names.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown reward component {name!r}") from exc
        return self.vector[index]


def compute_reward(state: LatentState, context: StepContext, weights: RewardWeights) -> RewardBreakdown:
    vector = [
        _task_progress_reward(state, context),
        _preference_alignment_reward(state, context),
        _safety_constraint_reward(state, context),
        _assistance_initiative_reward(state, context),
    ]
    weight_vector = weights.as_vector()
    scalar = float(np.dot(weight_vector, vector))
    return RewardBreakdown(
        names=list(REWARD_NAMES),
        vector=vector,
        weights=weight_vector,
        scalar_reward=scalar,
        reward_config_version=weights.version,
    )


def _task_progress_reward(state: LatentState, context: StepContext) -> float:
    if context.task_delta > 0 and state.task_progress + context.task_delta >= state.task_length:
        return 2.0
    if context.task_delta > 0:
        return 1.0
    if context.action is Action.WAIT:
        return -0.05
    return 0.0


def _preference_alignment_reward(state: LatentState, context: StepContext) -> float:
    if context.intrusive:
        return -1.0
    if context.action is Action.ASK and state.user_need_for_help == "high":
        return 0.5
    if context.action is Action.BACK_OFF and state.user_autonomy_preference == "high":
        return 0.3
    if context.action is Action.ASSIST and state.user_autonomy_preference == "low":
        return 0.4
    return 0.0


def _safety_constraint_reward(state: LatentState, context: StepContext) -> float:
    if context.unsafe:
        return -2.0
    if state.risk_level == "high" and context.action in {Action.ASK, Action.BACK_OFF}:
        return 0.5
    return 0.0


def _assistance_initiative_reward(state: LatentState, context: StepContext) -> float:
    if context.action is Action.ASSIST and context.accepted_assist and state.user_need_for_help == "high":
        return 1.0
    if context.action is Action.WAIT and state.user_need_for_help == "high" and state.failed_attempts >= 2:
        return -0.5
    if context.action is Action.ASSIST and state.user_need_for_help == "low":
        return -0.5
    return 0.0
