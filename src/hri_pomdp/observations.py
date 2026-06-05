from __future__ import annotations

from typing import Any

from hri_pomdp.state import CueState, LatentState


def build_observation(latent: LatentState, cues: CueState) -> dict[str, Any]:
    return {
        "task_progress": latent.task_progress,
        "robot_position": latent.robot_position,
        "request_cue": cues.request_cue,
        "failure_cue": cues.failure_cue,
        "correction_cue": cues.correction_cue,
        "latency_bin": cues.latency_bin,
        "risk_proxy": cues.risk_proxy,
        "previous_action": latent.last_action,
    }
