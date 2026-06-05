from hri_pomdp.actions import Action, parse_action
from hri_pomdp.config import load_profile
from hri_pomdp.state import LatentState


def test_parse_action_accepts_enum_and_string():
    assert parse_action(Action.WAIT) is Action.WAIT
    assert parse_action("ASSIST") is Action.ASSIST


def test_profiles_define_required_knobs():
    profile = load_profile("history_dependent")
    assert profile.name == "history_dependent"
    assert profile.perception_window >= 3
    assert profile.hidden_state_volatility is True


def test_latent_state_defaults_are_discrete_and_inspectable():
    state = LatentState.initial(task_length=4)
    assert state.task_progress == 0
    assert state.user_need_for_help in {"low", "high"}
    assert state.user_autonomy_preference in {"low", "medium", "high"}
