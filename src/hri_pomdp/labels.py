from __future__ import annotations

from hri_pomdp.state import LatentState


def concept_labels(
    latent: LatentState,
    *,
    intrusive: bool,
    intervention_appropriate: bool,
) -> dict[str, bool]:
    return {
        "user_needs_help": latent.user_need_for_help == "high",
        "user_prefers_autonomy": latent.user_autonomy_preference == "high",
        "goal_uncertain": latent.user_confidence == "low",
        "risk_sensitive": latent.risk_level == "high" or latent.user_tolerance_for_intervention == "low",
        "intervention_appropriate": intervention_appropriate,
        "intervention_intrusive": intrusive,
    }
