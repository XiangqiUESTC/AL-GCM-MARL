"""Run the shared recurrent policy on the PP or SMAC interface."""
import json
from pathlib import Path
from types import SimpleNamespace

from .envs.predator_prey.pp_env import VectorEnvs, predator_prey
from .runner import Runner


def train(cli):
    config_dir = Path(__file__).resolve().parent / "configs"
    config = json.loads((config_dir / "mappo.json").read_text())
    config.update(device=cli.device, seed=cli.seed, fixer=cli.operator)
    if cli.env == "smac":
        config.update(env_name="StarCraft2", map_name=cli.map, episode_length=400,
                      num_env_steps=2000000, eval_episodes=64, pp_eval_interval_steps=9600,
                      add_local_obs=False, add_move_state=False, add_visible_state=False,
                      add_distance_state=False, add_xy_state=False, add_enemy_action_state=False,
                      add_agent_id=False, use_state_agent=True, use_mustalive=True, add_center_xy=True)
    else:
        benchmark = predator_prey.load_config(cli.env)
        config.update(env_name="PredatorPrey", env_args=benchmark["env_args"],
                      map_name=benchmark["env_args"]["map_name"])
    if cli.smoke:
        config.update(n_rollout_threads=1, episode_length=20, num_mini_batch=1,
                      eval_episodes=1, ppo_epoch=1, num_env_steps=20)
    if cli.steps:
        config["num_env_steps"] = cli.steps
    rollout_steps = config["n_rollout_threads"] * config["episode_length"]
    if config["num_env_steps"] % rollout_steps:
        raise ValueError(f"Choose a step budget divisible by {rollout_steps} (one rollout).")
    args = SimpleNamespace(**config)
    envs = VectorEnvs(args, args.n_rollout_threads)
    try:
        args.num_agents = envs.n_agents
        (cli.output / "config.json").write_text(json.dumps(vars(args), indent=2))
        runner = Runner(args, envs, cli.output)
        try:
            if args.env_name == "StarCraft2":
                eval_envs = VectorEnvs(args, 1, seed_offset=500000)
                try:
                    runner.eval_envs = eval_envs
                    runner.run()
                finally:
                    eval_envs.close()
            else:
                runner.run()
        finally:
            runner.writer.close()
    finally:
        envs.close()
