from hri_pomdp.env import HRIPOMDPEnv


def test_reset_and_step_return_expected_api_shape():
    env = HRIPOMDPEnv()

    obs, info = env.reset(seed=7, profile="easy_clear_cues")
    assert isinstance(obs, dict)
    assert isinstance(info, dict)

    obs, reward_vec, scalar_reward, done, info = env.step("WAIT")
    assert isinstance(obs, dict)
    assert len(reward_vec) == 4
    assert isinstance(scalar_reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
