from hri_pomdp.labels import concept_labels
from hri_pomdp.observations import build_observation
from hri_pomdp.state import CueState, LatentState


def test_observation_does_not_expose_hidden_partner_state():
    latent = LatentState.initial(task_length=4)
    cues = CueState(request_cue=True, failure_cue=False, correction_cue=False, latency_bin="short", risk_proxy="low")

    obs = build_observation(latent, cues)

    forbidden = {"user_goal", "user_confidence", "user_autonomy_preference", "user_need_for_help", "user_tolerance_for_intervention"}
    assert forbidden.isdisjoint(obs)
    assert {"task_progress", "robot_position", "request_cue", "failure_cue", "correction_cue", "latency_bin", "risk_proxy", "previous_action"} <= set(obs)


def test_concept_labels_can_use_latent_state_for_offline_analysis():
    latent = LatentState.initial(task_length=4)
    latent.user_need_for_help = "high"
    latent.user_autonomy_preference = "high"

    labels = concept_labels(latent, intrusive=False, intervention_appropriate=True)

    assert labels["user_needs_help"] is True
    assert labels["user_prefers_autonomy"] is True
    assert labels["intervention_appropriate"] is True
