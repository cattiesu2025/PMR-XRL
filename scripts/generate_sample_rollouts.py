#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hri_pomdp.env import HRIPOMDPEnv
from hri_pomdp.logging import rollout_records, write_csv, write_jsonl
from hri_pomdp.policies import AskThenAssistPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible sample HRI POMDP rollouts.")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--profiles", nargs="+", default=["easy_clear_cues", "noisy_cues", "history_dependent"])
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output-dir", default="outputs/sample_rollouts")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    for profile in args.profiles:
        records = []
        for episode in range(args.episodes):
            episode_seed = args.seed + episode
            records.extend(
                rollout_records(
                    HRIPOMDPEnv(),
                    AskThenAssistPolicy(),
                    seed=episode_seed,
                    profile=profile,
                    episode_id=f"{profile}-{episode_seed}",
                )
            )
        write_jsonl(records, output_dir / f"{profile}.jsonl")
        write_csv(records, output_dir / f"{profile}.csv")


if __name__ == "__main__":
    main()
