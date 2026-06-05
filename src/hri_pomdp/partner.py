from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hri_pomdp.actions import Action
from hri_pomdp.config import ScenarioProfile
from hri_pomdp.state import CueState, LatentState, StepContext


@dataclass(frozen=True)
class PartnerStep:
    state: LatentState
    cues: CueState
    context: StepContext
    intervention_appropriate: bool


class ScriptedPartnerModel:
    def __init__(self, profile: ScenarioProfile, rng: np.random.Generator):
        self.profile = profile
        self.rng = rng

    def initial_cues(self, state: LatentState) -> CueState:
        return self._generate_cues(state, correction=False)

    def advance(self, state: LatentState, action: Action) -> PartnerStep:
        help_needed = state.user_need_for_help == "high" or state.failed_attempts >= 2
        unsafe = action is Action.ASSIST and state.risk_level == "high" and self._event(0.75)
        intrusive = action is Action.ASSIST and (
            (state.user_autonomy_preference == "high" and not help_needed)
            or state.user_tolerance_for_intervention == "low"
        )
        accepted_assist = action is Action.ASSIST and help_needed and not unsafe and not intrusive

        task_delta = 0
        correction = False
        failure = False
        if action is Action.DO_TASK:
            task_delta = 1
        elif accepted_assist:
            task_delta = 1
        elif action is Action.ASSIST and intrusive:
            correction = True
        elif action is Action.WAIT:
            failure = self._event(self._failure_probability(state))

        state.step_count += 1
        state.last_action = action.value
        state.task_progress = min(state.task_length, state.task_progress + task_delta)
        if failure:
            state.failed_attempts += 1
        if correction:
            state.corrections += 1
        if self.profile.hidden_state_volatility and state.failed_attempts >= 2:
            state.user_need_for_help = "high"

        cues = self._generate_cues(state, correction=correction or intrusive)
        context = StepContext(
            action=action,
            accepted_assist=accepted_assist,
            unsafe=unsafe,
            intrusive=intrusive,
            task_delta=task_delta,
        )
        return PartnerStep(
            state=state,
            cues=cues,
            context=context,
            intervention_appropriate=help_needed and not unsafe and not intrusive,
        )

    def _generate_cues(self, state: LatentState, *, correction: bool) -> CueState:
        request_prob = 0.75 if state.user_need_for_help == "high" else 0.15
        if state.failed_attempts >= 2:
            request_prob = max(request_prob, 0.65)

        request = self._noisy_bool(self._event(request_prob))
        failure = self._noisy_bool(state.failed_attempts > 0)
        correction_cue = self._noisy_bool(correction or state.corrections > 0)
        latency_bin = "long" if state.user_confidence == "low" or state.user_need_for_help == "high" else "short"
        risk_proxy = state.risk_level if not self._event(self.profile.cue_noise) else _opposite_risk(state.risk_level)
        return CueState(
            request_cue=request,
            failure_cue=failure,
            correction_cue=correction_cue,
            latency_bin=latency_bin,
            risk_proxy=risk_proxy,
        )

    def _failure_probability(self, state: LatentState) -> float:
        if state.user_confidence == "low":
            return 0.7
        if state.user_confidence == "high":
            return 0.2
        return 0.4

    def _event(self, probability: float) -> bool:
        return bool(self.rng.random() < probability)

    def _noisy_bool(self, value: bool) -> bool:
        if self._event(self.profile.cue_noise):
            return not value
        return value


def _opposite_risk(risk: str) -> str:
    return "high" if risk == "low" else "low"
