from enum import Enum


class Action(str, Enum):
    WAIT = "WAIT"
    ASK = "ASK"
    ASSIST = "ASSIST"
    DO_TASK = "DO_TASK"
    BACK_OFF = "BACK_OFF"


def parse_action(action: Action | str) -> Action:
    if isinstance(action, Action):
        return action
    try:
        return Action[str(action).upper()]
    except KeyError as exc:
        valid = ", ".join(member.name for member in Action)
        raise ValueError(f"Unknown action {action!r}. Expected one of: {valid}") from exc
