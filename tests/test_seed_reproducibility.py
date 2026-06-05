from hri_pomdp.env import HRIPOMDPEnv


def run_actions(seed):
    env = HRIPOMDPEnv()
    obs, info = env.reset(seed=seed, profile="easy_clear_cues")
    records = []
    for action in ["ASK", "ASSIST", "DO_TASK", "WAIT"]:
        obs, reward_vec, scalar_reward, done, info = env.step(action)
        records.append((obs, tuple(reward_vec), scalar_reward, done, info["done_reason"]))
        if done:
            break
    return records


def test_same_seed_reproduces_rollout():
    assert run_actions(11) == run_actions(11)


def test_different_profiles_change_cue_behavior_or_risk():
    env_easy = HRIPOMDPEnv()
    easy_obs, easy_info = env_easy.reset(seed=5, profile="easy_clear_cues")

    env_risk = HRIPOMDPEnv()
    risk_obs, risk_info = env_risk.reset(seed=5, profile="high_risk")

    assert easy_info["latent_state"]["risk_level"] != risk_info["latent_state"]["risk_level"]
