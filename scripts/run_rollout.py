#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hri_pomdp.env import HRIPOMDPEnv
from hri_pomdp.logging import rollout_records
from hri_pomdp.policies import AskThenAssistPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one HRI POMDP rollout.")
    parser.add_argument("--profile", default="easy_clear_cues")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    records = rollout_records(
        HRIPOMDPEnv(),
        AskThenAssistPolicy(),
        seed=args.seed,
        profile=args.profile,
        max_steps=args.max_steps,
    )
    for record in records:
        print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
