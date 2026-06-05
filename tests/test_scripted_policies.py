from hri_pomdp.env import HRIPOMDPEnv
from hri_pomdp.interventions import CueMask, RewardComponentMask
from hri_pomdp.policies import AlwaysAssistPolicy, AlwaysWaitPolicy, AskThenAssistPolicy


def test_scripted_policies_run_without_api_errors():
    for policy in [AlwaysWaitPolicy(), AlwaysAssistPolicy(), AskThenAssistPolicy()]:
        env = HRIPOMDPEnv()
        obs, info = env.reset(seed=3, profile="easy_clear_cues")
        for _ in range(5):
            action = policy.act(obs, info)
            obs, reward_vec, scalar_reward, done, info = env.step(action)
            if done:
                break
        assert "latent_state" in info


def test_reward_component_mask_zeroes_named_component():
    mask = RewardComponentMask(masked_components={"safety_constraint"})
    vector = [1.0, 1.0, -2.0, 1.0]
    names = ["task_progress", "preference_alignment", "safety_constraint", "assistance_initiative"]
    assert mask.apply(vector, names) == [1.0, 1.0, 0.0, 1.0]


def test_cue_mask_sets_observable_cue_to_default():
    obs = {"request_cue": True, "task_progress": 1}
    masked = CueMask(masked_cues={"request_cue"}).apply(obs)
    assert masked["request_cue"] is False
    assert masked["task_progress"] == 1
