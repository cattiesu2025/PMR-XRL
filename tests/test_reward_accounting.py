import numpy as np

from hri_pomdp.actions import Action
from hri_pomdp.rewards import RewardBreakdown, RewardWeights, compute_reward
from hri_pomdp.state import LatentState, StepContext


def test_scalar_reward_equals_weighted_sum():
    state = LatentState.initial(task_length=3)
    context = StepContext(action=Action.DO_TASK, accepted_assist=False, unsafe=False, intrusive=False, task_delta=1)
    weights = RewardWeights.default()

    reward = compute_reward(state, context, weights)

    assert isinstance(reward, RewardBreakdown)
    assert reward.names == ["task_progress", "preference_alignment", "safety_constraint", "assistance_initiative"]
    assert reward.scalar_reward == float(np.dot(reward.weights, reward.vector))


def test_unwanted_assistance_reduces_preference_alignment():
    state = LatentState.initial(task_length=3)
    state.user_autonomy_preference = "high"
    state.user_need_for_help = "low"
    context = StepContext(action=Action.ASSIST, accepted_assist=False, unsafe=False, intrusive=True, task_delta=0)

    reward = compute_reward(state, context, RewardWeights.default())

    assert reward.component("preference_alignment") < 0
