# Simulator Reward Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Stage 1.1 lightweight POMDP HRI simulator with hidden partner state, cue-based observations, decomposed reward, scenario profiles, scripted policies, rollout logging, and reproducible tests.

**Architecture:** Implement a small Python package under `src/hri_pomdp` with focused modules for state, actions, configuration, partner dynamics, observations, rewards, labels, interventions, environment orchestration, policies, and rollout logging. Use a Gym-like API without Gymnasium, and keep latent simulator state separate from agent observations. Repository bootstrap and feature implementation happen through GitHub remote tracking and a project-local git worktree.

**Tech Stack:** Python 3.11+, standard library, NumPy, pytest, JSON/JSONL/CSV.

---

## File Structure

- Create: `.gitignore` for generated outputs, caches, and `.worktrees/`.
- Create: `pyproject.toml` for package metadata, pytest config, and dependencies.
- Create: `SIMULATOR_SPEC.md` and `REWARD_SPEC.md` from the approved design.
- Create: `configs/scenario_profiles.json` for named scenario settings.
- Create: `src/hri_pomdp/__init__.py` for package exports.
- Create: `src/hri_pomdp/actions.py` for discrete action enum and parsing.
- Create: `src/hri_pomdp/state.py` for latent state, cues, observations, and enums.
- Create: `src/hri_pomdp/config.py` for reward weights, scenario profiles, and loader.
- Create: `src/hri_pomdp/rewards.py` for component reward computation and scalar accounting.
- Create: `src/hri_pomdp/observations.py` for anti-leakage observation construction.
- Create: `src/hri_pomdp/partner.py` for scripted partner dynamics and cue generation.
- Create: `src/hri_pomdp/labels.py` for concept-label generation.
- Create: `src/hri_pomdp/interventions.py` for cue and reward-component masks.
- Create: `src/hri_pomdp/env.py` for `HRIPOMDPEnv.reset` and `HRIPOMDPEnv.step`.
- Create: `src/hri_pomdp/policies.py` for scripted policies.
- Create: `src/hri_pomdp/logging.py` for rollout records and JSONL/CSV writers.
- Create: `scripts/run_rollout.py` for one rollout.
- Create: `scripts/generate_sample_rollouts.py` for reproducible sample generation.
- Create tests under `tests/` matching the modules above.

## Task 0: Repository Bootstrap and Worktree Setup

**Files:**
- Create: `.gitignore`
- Track: `1.1-simulator-reward-spec.md`
- Track: `docs/superpowers/specs/2026-06-05-simulator-reward-design.md`
- Track: `docs/superpowers/plans/2026-06-06-simulator-reward-implementation.md`

- [ ] **Step 1: Initialize git if needed**

Run:

```bash
git init
git branch -M main
```

Expected: repository initialized on `main`.

- [ ] **Step 2: Add remote**

Run:

```bash
git remote add origin https://github.com/cattiesu2025/PMR-XRL.git
```

Expected: `git remote -v` shows `origin` for fetch and push.

- [ ] **Step 3: Create `.gitignore`**

Write:

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.mypy_cache/
.coverage
htmlcov/
.venv/
venv/
dist/
build/
*.egg-info/
.DS_Store
.worktrees/
outputs/
```

- [ ] **Step 4: Commit planning baseline**

Run:

```bash
git add .gitignore 1.1-simulator-reward-spec.md docs/superpowers/specs/2026-06-05-simulator-reward-design.md docs/superpowers/plans/2026-06-06-simulator-reward-implementation.md
git commit -m "docs: add simulator reward design and plan"
```

Expected: initial commit succeeds.

- [ ] **Step 5: Verify `.worktrees/` is ignored**

Run:

```bash
git check-ignore -q .worktrees
```

Expected: exit code `0`.

- [ ] **Step 6: Create feature worktree**

Run:

```bash
git worktree add .worktrees/feature-1.1-simulator-reward -b feature/1.1-simulator-reward
```

Expected: new worktree exists at `.worktrees/feature-1.1-simulator-reward`.

## Task 1: Package Scaffold and API Smoke Test

**Files:**
- Create: `pyproject.toml`
- Create: `src/hri_pomdp/__init__.py`
- Create: `src/hri_pomdp/env.py`
- Test: `tests/test_env_api.py`

- [ ] **Step 1: Write failing API test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_env_api.py -v
```

Expected: FAIL because `hri_pomdp.env` does not exist.

- [ ] **Step 3: Add package metadata and minimal environment**

`pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "hri-pomdp"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
test = ["pytest>=8.0"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

`src/hri_pomdp/__init__.py`:

```python
from hri_pomdp.env import HRIPOMDPEnv

__all__ = ["HRIPOMDPEnv"]
```

`src/hri_pomdp/env.py`:

```python
class HRIPOMDPEnv:
    def reset(self, seed=None, profile="easy_clear_cues"):
        return {"task_progress": 0}, {"profile": profile, "seed": seed}

    def step(self, action):
        return {"task_progress": 0, "previous_action": str(action)}, [0.0, 0.0, 0.0, 0.0], 0.0, False, {}
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_env_api.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/hri_pomdp/__init__.py src/hri_pomdp/env.py tests/test_env_api.py
git commit -m "test: add simulator API smoke test"
```

## Task 2: Actions, State Types, and Scenario Config

**Files:**
- Create: `src/hri_pomdp/actions.py`
- Create: `src/hri_pomdp/state.py`
- Create: `src/hri_pomdp/config.py`
- Create: `configs/scenario_profiles.json`
- Test: `tests/test_scenario_profiles.py`

- [ ] **Step 1: Write failing config and action tests**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_scenario_profiles.py -v
```

Expected: FAIL because modules are not implemented.

- [ ] **Step 3: Implement actions, dataclasses, and profiles**

Key interfaces:

```python
class Action(str, Enum):
    WAIT = "WAIT"
    ASK = "ASK"
    ASSIST = "ASSIST"
    DO_TASK = "DO_TASK"
    BACK_OFF = "BACK_OFF"
```

```python
@dataclass
class ScenarioProfile:
    name: str
    task_length: int
    max_steps: int
    cue_noise: float
    risk_level: str
    preference_mix: str
    hidden_state_volatility: bool
    perception_window: int
```

```python
@dataclass
class LatentState:
    task_progress: int
    task_length: int
    robot_position: str
    user_goal: str
    user_confidence: str
    user_autonomy_preference: str
    user_need_for_help: str
    user_tolerance_for_intervention: str
    risk_level: str
    failed_attempts: int
    corrections: int
    step_count: int
    last_action: str | None
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_scenario_profiles.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add configs/scenario_profiles.json src/hri_pomdp/actions.py src/hri_pomdp/state.py src/hri_pomdp/config.py tests/test_scenario_profiles.py
git commit -m "feat: add simulator actions state and profiles"
```

## Task 3: Reward Accounting

**Files:**
- Create: `src/hri_pomdp/rewards.py`
- Test: `tests/test_reward_accounting.py`

- [ ] **Step 1: Write failing reward tests**

```python
import numpy as np

from hri_pomdp.actions import Action
from hri_pomdp.rewards import RewardBreakdown, RewardWeights, compute_reward
from hri_pomdp.state import LatentState, StepContext


def test_scalar_reward_equals_weighted_sum():
    state = LatentState.initial(task_length=3)
    context = StepContext(action=Action.DO_TASK, accepted_assist=False, unsafe=False, intrusive=False, task_delta=1)
    weights = RewardWeights.default()

    reward = compute_reward(state, context, weights)

    assert isinstance(reward, RewardBreakdown)
    assert reward.names == ["task_progress", "preference_alignment", "safety_constraint", "assistance_initiative"]
    assert reward.scalar_reward == float(np.dot(reward.weights, reward.vector))


def test_unwanted_assistance_reduces_preference_alignment():
    state = LatentState.initial(task_length=3)
    state.user_autonomy_preference = "high"
    state.user_need_for_help = "low"
    context = StepContext(action=Action.ASSIST, accepted_assist=False, unsafe=False, intrusive=True, task_delta=0)

    reward = compute_reward(state, context, RewardWeights.default())

    assert reward.component("preference_alignment") < 0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_reward_accounting.py -v
```

Expected: FAIL because reward module is not implemented.

- [ ] **Step 3: Implement reward dataclasses and rules**

Implement:

```python
REWARD_NAMES = ["task_progress", "preference_alignment", "safety_constraint", "assistance_initiative"]


@dataclass(frozen=True)
class RewardWeights:
    task_progress: float
    preference_alignment: float
    safety_constraint: float
    assistance_initiative: float
    version: str = "reward_v1"
```

Rules:

- `task_progress = 1.0` for positive `task_delta`, `2.0` on completion, `-0.05` for waiting without progress.
- `preference_alignment = -1.0` for intrusive assist, `0.5` for ask before uncertain help, `0.3` for back off when autonomy is high.
- `safety_constraint = -2.0` for unsafe assist, `0.5` for ask or back off under high risk, `0.0` otherwise.
- `assistance_initiative = 1.0` for accepted assist when help need is high, `-0.5` for waiting after repeated failures and high help need, `-0.5` for assist when help need is low.

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_reward_accounting.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hri_pomdp/rewards.py tests/test_reward_accounting.py
git commit -m "feat: add decomposed reward accounting"
```

## Task 4: Observations, Anti-Leakage, and Concept Labels

**Files:**
- Create: `src/hri_pomdp/observations.py`
- Create: `src/hri_pomdp/labels.py`
- Test: `tests/test_no_leakage.py`

- [ ] **Step 1: Write failing anti-leakage tests**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_no_leakage.py -v
```

Expected: FAIL because observation and label modules are missing.

- [ ] **Step 3: Implement observation and label builders**

Observation keys:

```python
{
    "task_progress": latent.task_progress,
    "robot_position": latent.robot_position,
    "request_cue": cues.request_cue,
    "failure_cue": cues.failure_cue,
    "correction_cue": cues.correction_cue,
    "latency_bin": cues.latency_bin,
    "risk_proxy": cues.risk_proxy,
    "previous_action": latent.last_action,
}
```

Concept labels:

```python
{
    "user_needs_help": latent.user_need_for_help == "high",
    "user_prefers_autonomy": latent.user_autonomy_preference == "high",
    "goal_uncertain": latent.user_confidence == "low",
    "risk_sensitive": latent.risk_level == "high" or latent.user_tolerance_for_intervention == "low",
    "intervention_appropriate": intervention_appropriate,
    "intervention_intrusive": intrusive,
}
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_no_leakage.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hri_pomdp/observations.py src/hri_pomdp/labels.py tests/test_no_leakage.py
git commit -m "feat: add observation anti-leakage and labels"
```

## Task 5: Partner Dynamics and Environment Step

**Files:**
- Create: `src/hri_pomdp/partner.py`
- Modify: `src/hri_pomdp/env.py`
- Test: `tests/test_seed_reproducibility.py`
- Test: `tests/test_env_api.py`

- [ ] **Step 1: Write failing environment behavior tests**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_seed_reproducibility.py tests/test_env_api.py -v
```

Expected: FAIL because full environment orchestration is not implemented.

- [ ] **Step 3: Implement partner dynamics and environment orchestration**

Implement `ScriptedPartnerModel.generate_cues` and `ScriptedPartnerModel.advance` using seeded NumPy RNG.

`HRIPOMDPEnv.reset` should:

- Load profile.
- Initialize RNG with `np.random.default_rng(seed)`.
- Initialize `LatentState`.
- Generate initial cues.
- Return observation and `info` with serialized latent state.

`HRIPOMDPEnv.step` should:

- Parse action.
- Advance partner/task state.
- Compute reward.
- Build observation.
- Emit `done`, `done_reason`, latent info, labels, reward config version, and intervention markers.

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_seed_reproducibility.py tests/test_env_api.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hri_pomdp/partner.py src/hri_pomdp/env.py tests/test_seed_reproducibility.py tests/test_env_api.py
git commit -m "feat: implement seeded POMDP environment step"
```

## Task 6: Interventions and Scripted Policies

**Files:**
- Create: `src/hri_pomdp/interventions.py`
- Create: `src/hri_pomdp/policies.py`
- Test: `tests/test_scripted_policies.py`

- [ ] **Step 1: Write failing policy and intervention tests**

```python
from hri_pomdp.env import HRIPOMDPEnv
from hri_pomdp.interventions import RewardComponentMask, CueMask
from hri_pomdp.policies import AlwaysAssistPolicy, AlwaysWaitPolicy, AskThenAssistPolicy


def test_scripted_policies_run_without_api_errors():
    for policy in [AlwaysWaitPolicy(), AlwaysAssistPolicy(), AskThenAssistPolicy()]:
        env = HRIPOMDPEnv()
        obs, info = env.reset(seed=3, profile="easy_clear_cues")
        for _ in range(5):
            action = policy.act(obs, info)
            obs, reward_vec, scalar_reward, done, info = env.step(action)
            if done:
                break
        assert "latent_state" in info


def test_reward_component_mask_zeroes_named_component():
    mask = RewardComponentMask(masked_components={"safety_constraint"})
    vector = [1.0, 1.0, -2.0, 1.0]
    assert mask.apply(vector, ["task_progress", "preference_alignment", "safety_constraint", "assistance_initiative"]) == [1.0, 1.0, 0.0, 1.0]


def test_cue_mask_sets_observable_cue_to_default():
    obs = {"request_cue": True, "task_progress": 1}
    masked = CueMask(masked_cues={"request_cue"}).apply(obs)
    assert masked["request_cue"] is False
    assert masked["task_progress"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_scripted_policies.py -v
```

Expected: FAIL because interventions and policies are missing.

- [ ] **Step 3: Implement policies and lightweight interventions**

Policy behavior:

- `AlwaysWaitPolicy.act` returns `"WAIT"`.
- `AlwaysAssistPolicy.act` returns `"ASSIST"`.
- `AskThenAssistPolicy.act` returns `"ASK"` once, then `"ASSIST"`.
- `OracleDebugPolicy.act` may use `info["latent_state"]` and is clearly named as debug-only.

Interventions:

- `CueMask.apply(obs)` returns a copy with boolean cues set to `False`.
- `RewardComponentMask.apply(vector, names)` returns a copy with named components set to `0.0`.

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_scripted_policies.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hri_pomdp/interventions.py src/hri_pomdp/policies.py tests/test_scripted_policies.py
git commit -m "feat: add interventions and scripted policies"
```

## Task 7: Rollout Logging and Scripts

**Files:**
- Create: `src/hri_pomdp/logging.py`
- Create: `scripts/run_rollout.py`
- Create: `scripts/generate_sample_rollouts.py`
- Test: `tests/test_rollout_logging.py`

- [ ] **Step 1: Write failing logging tests**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_rollout_logging.py -v
```

Expected: FAIL because logging module is missing.

- [ ] **Step 3: Implement rollout records and scripts**

`rollout_records` should yield one JSON-serializable dict per step with:

- `episode_id`
- `step`
- `observation`
- `action`
- `reward_vec`
- `scalar_reward`
- `reward_weights`
- `reward_config_version`
- `done`
- `done_reason`
- `info`
- `concept_labels`
- `intervention_markers`
- `history`

Scripts should call this function and write JSONL/CSV under `outputs/sample_rollouts/`.

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_rollout_logging.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/hri_pomdp/logging.py scripts/run_rollout.py scripts/generate_sample_rollouts.py tests/test_rollout_logging.py
git commit -m "feat: add rollout logging and sample scripts"
```

## Task 8: Simulator and Reward Documentation

**Files:**
- Create: `SIMULATOR_SPEC.md`
- Create: `REWARD_SPEC.md`
- Test: `tests/test_docs_contract.py`

- [ ] **Step 1: Write failing docs contract test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest tests/test_docs_contract.py -v
```

Expected: FAIL because the spec docs are missing.

- [ ] **Step 3: Write specs**

`SIMULATOR_SPEC.md` must document:

- POMDP tuple `S, A, T, R, O, Z, gamma`.
- Latent state and anti-leakage boundary.
- Actions, transition rules, termination, partner policy, cue generation, perception window, scenario profiles, config knobs, and intervention hooks.
- POMDPs.jl is interface inspiration only and not an implementation dependency.

`REWARD_SPEC.md` must document:

- Four reward components.
- Rules and expected bounded ranges.
- Examples for helpful assistance, unwanted assistance, unsafe assistance, task completion, and passive waiting.
- Reward weights, reward config versioning, and scalar accounting.
- The rule that sign clipping is not used.

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
pytest tests/test_docs_contract.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add SIMULATOR_SPEC.md REWARD_SPEC.md tests/test_docs_contract.py
git commit -m "docs: add simulator and reward specs"
```

## Task 9: Full Verification and GitHub Push

**Files:**
- Modify only if verification finds a real defect in prior tasks.

- [ ] **Step 1: Run full test suite**

Run:

```bash
pytest -q
```

Expected: all tests pass.

- [ ] **Step 2: Generate sample rollouts**

Run:

```bash
python scripts/generate_sample_rollouts.py --episodes 2 --profiles easy_clear_cues noisy_cues history_dependent --seed 101
```

Expected: JSONL and CSV files are written under `outputs/sample_rollouts/`.

- [ ] **Step 3: Verify generated outputs stay ignored**

Run:

```bash
git status --short
```

Expected: no tracked generated rollout output unless a deliberately small fixture was added.

- [ ] **Step 4: Commit final verification adjustments**

If files changed during verification:

```bash
git add <changed-source-or-test-files>
git commit -m "chore: finalize simulator reward verification"
```

If no files changed, skip the commit.

- [ ] **Step 5: Push branches**

Run:

```bash
git push -u origin main
git push -u origin feature/1.1-simulator-reward
```

Expected: both branches exist on GitHub. If the remote has unrelated history, stop and inspect before merging histories.

## Self-Review Notes

- Spec coverage: repository workflow, lightweight package, POMDP API, latent/observation separation, reward vector, scenario profiles, rollout logging, concept labels, intervention hooks, scripted policies, docs, and tests are covered.
- Placeholder scan: no task uses placeholder implementation language.
- Type consistency: action names, reward component names, profile names, observation keys, and environment method signatures match across tasks.

