from __future__ import annotations

from typing import Any

import numpy as np

from hri_pomdp.actions import parse_action
from hri_pomdp.config import ScenarioProfile, load_profile
from hri_pomdp.labels import concept_labels
from hri_pomdp.observations import build_observation
from hri_pomdp.partner import ScriptedPartnerModel
from hri_pomdp.rewards import RewardBreakdown, RewardWeights, compute_reward
from hri_pomdp.state import CueState, LatentState


class HRIPOMDPEnv:
    def __init__(self, reward_weights: RewardWeights | None = None):
        self.reward_weights = reward_weights or RewardWeights.default()
        self.profile: ScenarioProfile | None = None
        self.rng: np.random.Generator | None = None
        self.partner: ScriptedPartnerModel | None = None
        self.state: LatentState | None = None
        self.cues: CueState | None = None
        self.done = False
        self.done_reason = "not_started"
        self.last_reward: RewardBreakdown | None = None

    def reset(self, seed=None, profile="easy_clear_cues"):
        self.profile = load_profile(profile)
        self.rng = np.random.default_rng(seed)
        self.state = LatentState.initial(
            task_length=self.profile.task_length,
            risk_level=self.profile.risk_level,
            preference_mix=self.profile.preference_mix,
        )
        self.partner = ScriptedPartnerModel(self.profile, self.rng)
        self.cues = self.partner.initial_cues(self.state)
        self.done = False
        self.done_reason = "in_progress"
        self.last_reward = None
        return build_observation(self.state, self.cues), self._info(
            intrusive=False,
            intervention_appropriate=False,
        )

    def step(self, action):
        if self.state is None or self.partner is None or self.profile is None:
            raise RuntimeError("Call reset() before step().")
        if self.done:
            raise RuntimeError(f"Episode is already done: {self.done_reason}.")

        parsed_action = parse_action(action)
        step = self.partner.advance(self.state, parsed_action)
        self.state = step.state
        self.cues = step.cues

        reward = compute_reward(self.state, step.context, self.reward_weights)
        self.last_reward = reward
        self.done, self.done_reason = self._terminal_status()

        obs = build_observation(self.state, self.cues)
        info = self._info(
            intrusive=step.context.intrusive,
            intervention_appropriate=step.intervention_appropriate,
        )
        return obs, reward.vector, reward.scalar_reward, self.done, info

    def _terminal_status(self) -> tuple[bool, str]:
        assert self.state is not None
        assert self.profile is not None
        if self.state.task_progress >= self.state.task_length:
            return True, "success"
        if self.state.step_count >= self.profile.max_steps:
            return True, "timeout"
        return False, "in_progress"

    def _info(self, *, intrusive: bool, intervention_appropriate: bool) -> dict[str, Any]:
        assert self.state is not None
        assert self.cues is not None
        labels = concept_labels(
            self.state,
            intrusive=intrusive,
            intervention_appropriate=intervention_appropriate,
        )
        reward_info: dict[str, Any] = {}
        if self.last_reward is not None:
            reward_info = {
                "reward_names": self.last_reward.names,
                "reward_weights": self.last_reward.weights,
                "reward_config_version": self.last_reward.reward_config_version,
            }
        return {
            "latent_state": self.state.to_dict(),
            "cues": self.cues.to_dict(),
            "concept_labels": labels,
            "intervention_markers": {
                "intervention_intrusive": intrusive,
                "intervention_appropriate": intervention_appropriate,
            },
            "done_reason": self.done_reason,
            **reward_info,
        }
