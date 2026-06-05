# Simulator Spec

## Scope

This simulator is the Stage 1.1 controlled POMDP benchmark for the later PMR-XRL pipeline. It implements a small HRI-like help/avoid task with hidden partner state, cue-based observations, decomposed reward, scripted policies, scenario profiles, and auditable rollout logs.

POMDPs.jl is used as interface vocabulary, not as an implementation dependency. The implementation is Python with a Gym-like API and no Gymnasium dependency.

## POMDP Tuple

- `S`: `latent_state`, including task progress, robot position, hidden user goal, confidence, autonomy preference, need for help, tolerance for intervention, risk level, failed attempts, corrections, step count, and last action.
- `A`: `WAIT`, `ASK`, `ASSIST`, `DO_TASK`, `BACK_OFF`.
- `T`: scripted task, robot, and partner dynamics in `ScriptedPartnerModel.advance`.
- `R`: four-component `reward_vec` plus scalar projection.
- `O`: cue-based `observation` visible to the agent.
- `Z`: cue-generation process from hidden partner variables and recent outcomes.
- `gamma`: later policy code may attach a discount; the simulator itself is finite-horizon and does not train policies in 1.1.

## Interface

```python
obs, info = env.reset(seed=None, profile="easy_clear_cues")
obs, reward_vec, scalar_reward, done, info = env.step(action)
```

`obs` is agent-facing. `info` is for logging, debugging, evaluation, and concept-label generation.

## Latent State

`latent_state` contains:

- `task_progress`
- `task_length`
- `robot_position`
- `user_goal`
- `user_confidence`
- `user_autonomy_preference`
- `user_need_for_help`
- `user_tolerance_for_intervention`
- `risk_level`
- `failed_attempts`
- `corrections`
- `step_count`
- `last_action`

These values may be logged in `info["latent_state"]`. They must not be copied into the agent-facing observation.

## Observation

The `observation` contains only observable task state and cues:

- `task_progress`
- `robot_position`
- `request_cue`
- `failure_cue`
- `correction_cue`
- `latency_bin`
- `risk_proxy`
- `previous_action`

The observation excludes hidden partner variables such as `user_goal`, `user_confidence`, `user_autonomy_preference`, `user_need_for_help`, and `user_tolerance_for_intervention`.

## Transition and Cue Generation

The scripted partner dynamics use a seeded NumPy random generator. The model captures these dependencies:

- Low confidence increases failed-attempt probability.
- High need for help increases request-cue probability.
- High autonomy preference increases intrusive correction after premature assistance.
- Low tolerance and high risk make assistance more likely to be unsafe or intrusive.
- Repeated failures can raise help need in history-dependent profiles.
- Cue noise can flip request, failure, correction, or risk-proxy evidence.

## Termination

Episodes end with:

- `success`: `task_progress >= task_length`
- `timeout`: `step_count >= max_steps`
- `in_progress`: otherwise

## Scenario Profiles

Named profiles live in `configs/scenario_profiles.json`:

- `easy_clear_cues`
- `noisy_cues`
- `autonomy_heavy`
- `help_seeking`
- `high_risk`
- `history_dependent`

Profiles configure task length, maximum steps, cue noise, risk level, preference mix, hidden-state volatility, and perception-window length.

## Perception Window

The environment returns a single-step observation. Rollout logs preserve ordered observations, actions, reward vectors, scalar rewards, and cue outcomes so a later module can reconstruct the last `k` steps for Bayesian filtering, GRU, CTM, TCAV, or explanation analyses.

## Intervention Hooks

Stage 1.1 exposes lightweight hooks:

- mask observable cues;
- zero named reward components;
- force latent user type through profile/reset configuration in later extensions;
- replay the same seed under different profiles or cue noise;
- emit intervention markers in rollout logs.

Full faithfulness testing is out of scope for 1.1.

