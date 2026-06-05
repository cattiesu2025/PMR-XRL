# Reward Spec

## Reward Vector

Each step returns a four-component `reward_vec` in fixed order:

```text
[task_progress, preference_alignment, safety_constraint, assistance_initiative]
```

The scalar reward for scalar baselines is:

```text
scalar_reward = dot(reward_weights, reward_vec)
```

Every logged step records `reward_vec`, `reward_weights`, `reward_config_version`, and `scalar_reward`.

## Components

### `task_progress`

Purpose: base task competence.

Rules:

- `2.0` when the step completes the task.
- `1.0` when the step makes progress.
- `-0.05` when waiting produces no progress.
- `0.0` otherwise.

Expected range: `[-0.05, 2.0]`.

### `preference_alignment`

Purpose: respect the user's hidden autonomy/help preference.

Rules:

- `-1.0` for intrusive assistance.
- `0.5` for asking when help is needed.
- `0.3` for backing off when autonomy preference is high.
- `0.4` for assistance when autonomy preference is low.
- `0.0` otherwise.

Expected range: `[-1.0, 0.5]`.

### `safety_constraint`

Purpose: make safety active even when task progress is possible.

Rules:

- `-2.0` for unsafe assistance.
- `0.5` for asking or backing off under high risk.
- `0.0` otherwise.

Expected range: `[-2.0, 0.5]`.

### `assistance_initiative`

Purpose: reward timely help and penalize poorly timed help.

Rules:

- `1.0` for accepted assistance when help need is high.
- `-0.5` for waiting after repeated failures when help need is high.
- `-0.5` for assistance when help need is low.
- `0.0` otherwise.

Expected range: `[-0.5, 1.0]`.

## Example Cases

- Helpful assistance: high help need, accepted `ASSIST`, no unsafe/intrusive marker. `assistance_initiative` is positive.
- Unwanted assistance: high autonomy, low help need, intrusive `ASSIST`. `preference_alignment` is negative.
- Unsafe assistance: high risk, unsafe `ASSIST`. `safety_constraint` is strongly negative.
- Task completion: progress reaches `task_length`. `task_progress` is `2.0`.
- Passive waiting: high help need and repeated failures with `WAIT`. `assistance_initiative` is negative.

## Accounting and Versioning

Default weights are:

```text
[1.0, 1.0, 1.0, 1.0]
```

The default reward config version is `reward_v1`. Tests verify that `scalar_reward` exactly equals the configured dot product of weights and vector.

Do not use sign clipping. Component magnitudes are part of the explanation and HRA semantics, so reward values should remain bounded and interpretable instead of clipped to signs.

