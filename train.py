"""Train AL-GCM-MARL on a paper benchmark."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["qmix", "qplex", "mappo"], required=True)
    parser.add_argument("--env", choices=["predator-prey-small", "predator-prey-large", "smac"], required=True)
    parser.add_argument("--map", default="MMM2", help="SMAC map name")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, help="Environment-step budget")
    parser.add_argument("--operator", choices=["pc_grad", "config", "ca_grad", "famo", "gcond"], default="pc_grad")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Shorten training and evaluation for installation checks")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args()
    if args.seed < 0 or (args.steps is not None and args.steps <= 0):
        parser.error("Set a nonnegative seed and a positive training budget.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    config_dir = Path(__file__).resolve().parent / "configs"
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.algorithm == "mappo":
        from onpolicy.train import train
    else:
        from pymarl.train import train
    if args.env == "smac":
        from absl import flags
        from pysc2 import run_configs  # Registers the StarCraft launch flags.
        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["train.py"])
    args.output.mkdir(parents=True, exist_ok=False)
    train(args, config_dir)


if __name__ == "__main__":
    main()
