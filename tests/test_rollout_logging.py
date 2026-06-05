import json

from hri_pomdp.env import HRIPOMDPEnv
from hri_pomdp.logging import rollout_records
from hri_pomdp.policies import AskThenAssistPolicy


def test_rollout_records_include_auditable_fields():
    env = HRIPOMDPEnv()
    records = list(rollout_records(env, AskThenAssistPolicy(), seed=13, profile="easy_clear_cues", max_steps=3))

    assert records
    record = records[0]
    assert {"episode_id", "step", "observation", "action", "reward_vec", "scalar_reward", "reward_weights", "reward_config_version", "done", "done_reason", "info", "concept_labels", "intervention_markers", "history"} <= set(record)
    assert "latent_state" in record["info"]
    json.dumps(record)


def test_history_supports_perception_window_reconstruction():
    env = HRIPOMDPEnv()
    records = list(rollout_records(env, AskThenAssistPolicy(), seed=14, profile="history_dependent", max_steps=5))

    assert records[-1]["history"]["observations"]
    assert records[-1]["history"]["actions"]
    assert records[-1]["history"]["reward_vecs"]
