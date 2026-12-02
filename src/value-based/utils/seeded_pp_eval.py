import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def evaluate_seeded(args, runner, n_episodes):
    """PP evaluation fixtures shared with MAPPO; leave training RNG untouched."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    training_hunts = copy.deepcopy(runner.env.hunts)
    records = []
    try:
        for episode in range(n_episodes):
            eval_seed = 500000 + int(args.seed) + 1000 * episode
            random.seed(eval_seed)
            np.random.seed(eval_seed)
            torch.manual_seed(eval_seed)
            if torch.cuda.is_initialized():
                torch.cuda.manual_seed_all(eval_seed)
            # Matches StagHunt constructor -> hunts sampling -> exactly one reset.
            runner.env.hunts = np.random.permutation(runner.env.n_agents)[:runner.env.n_hunts]
            batch = runner.run(test_mode=True)
            records.append({
                "episode": episode,
                "eval_seed": eval_seed,
                "hunts": runner.env.hunts.tolist(),
                "initial_state_sha256": runner.eval_initial_state_sha256,
                "initial_obs_sha256": runner.eval_initial_obs_sha256,
                "return": float(batch["reward"].sum().item()),
                "length": runner.t,
            })
    finally:
        runner.env.hunts = training_hunts
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    path = Path(args.local_results_path) / "eval_records" / (args.name + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps({
            "run_name": args.name,
            "training_seed": int(args.seed),
            "t_env": int(runner.t_env),
            "greedy": True,
            "n_episodes": n_episodes,
            "seed_formula": "500000 + training_seed + 1000 * zero_based_episode",
            "rng_restored": True,
            "records": records,
        }) + "\n")
    return records
