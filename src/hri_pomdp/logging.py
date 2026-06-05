from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from hri_pomdp.env import HRIPOMDPEnv


def rollout_records(
    env: HRIPOMDPEnv,
    policy,
    *,
    seed: int,
    profile: str,
    max_steps: int | None = None,
    episode_id: str | None = None,
) -> Iterable[dict[str, Any]]:
    episode = episode_id or f"{profile}-{seed}-{uuid4().hex[:8]}"
    obs, info = env.reset(seed=seed, profile=profile)
    history: dict[str, list[Any]] = {
        "observations": [obs],
        "actions": [],
        "reward_vecs": [],
        "scalar_rewards": [],
        "cue_outcomes": [info.get("cues", {})],
    }
    limit = max_steps or env.profile.max_steps

    for step_index in range(limit):
        action = policy.act(obs, info)
        next_obs, reward_vec, scalar_reward, done, info = env.step(action)

        history["actions"].append(action)
        history["observations"].append(next_obs)
        history["reward_vecs"].append(reward_vec)
        history["scalar_rewards"].append(scalar_reward)
        history["cue_outcomes"].append(info.get("cues", {}))

        yield {
            "episode_id": episode,
            "step": step_index,
            "observation": next_obs,
            "action": action,
            "reward_vec": reward_vec,
            "scalar_reward": scalar_reward,
            "reward_weights": info.get("reward_weights", []),
            "reward_config_version": info.get("reward_config_version", ""),
            "done": done,
            "done_reason": info.get("done_reason", "in_progress"),
            "info": info,
            "concept_labels": info.get("concept_labels", {}),
            "intervention_markers": info.get("intervention_markers", {}),
            "history": {key: list(value) for key, value in history.items()},
        }

        obs = next_obs
        if done:
            break


def write_jsonl(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True))
            handle.write("\n")


def write_csv(records: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(records)
    fieldnames = [
        "episode_id",
        "step",
        "action",
        "reward_vec",
        "scalar_reward",
        "done",
        "done_reason",
        "observation",
        "concept_labels",
        "intervention_markers",
        "latent_state",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in rows:
            writer.writerow(
                {
                    "episode_id": record["episode_id"],
                    "step": record["step"],
                    "action": record["action"],
                    "reward_vec": json.dumps(record["reward_vec"], sort_keys=True),
                    "scalar_reward": record["scalar_reward"],
                    "done": record["done"],
                    "done_reason": record["done_reason"],
                    "observation": json.dumps(record["observation"], sort_keys=True),
                    "concept_labels": json.dumps(record["concept_labels"], sort_keys=True),
                    "intervention_markers": json.dumps(record["intervention_markers"], sort_keys=True),
                    "latent_state": json.dumps(record["info"].get("latent_state", {}), sort_keys=True),
                }
            )
