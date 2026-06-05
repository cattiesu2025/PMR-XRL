from __future__ import annotations

from typing import Any


class AlwaysWaitPolicy:
    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> str:
        return "WAIT"


class AlwaysAssistPolicy:
    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> str:
        return "ASSIST"


class AskThenAssistPolicy:
    def __init__(self):
        self._asked = False

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> str:
        if not self._asked:
            self._asked = True
            return "ASK"
        return "ASSIST"


class OracleDebugPolicy:
    """Debug-only policy that may inspect latent state from info."""

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> str:
        latent = info.get("latent_state", {})
        if latent.get("risk_level") == "high":
            return "BACK_OFF"
        if latent.get("user_need_for_help") == "high":
            return "ASSIST"
        if obs.get("request_cue"):
            return "ASK"
        return "DO_TASK"
