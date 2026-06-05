from pathlib import Path


def test_required_spec_docs_exist_and_state_scope():
    simulator = Path("SIMULATOR_SPEC.md").read_text()
    reward = Path("REWARD_SPEC.md").read_text()

    assert "POMDP" in simulator
    assert "POMDPs.jl" in simulator
    assert "not as an implementation dependency" in simulator
    assert "latent_state" in simulator
    assert "observation" in simulator
    assert "reward_vec" in reward
    assert "scalar_reward = dot" in reward
    assert "Do not use sign clipping" in reward
