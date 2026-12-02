"""Episode collection, replay, optimization and greedy evaluation for VD."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from .components.episode_buffer import ReplayBuffer
from .components.transforms import OneHot
from .controllers.independent_param_parallel_controller import IndependentParamParallelController
from .learners.fix_dmaq_qatten_learner import Fix_DMAQ_qattenLearner
from .learners.fix_q_learner import FixQLearner
from .runners.episode_runner import EpisodeRunner
from .envs.stag_hunt import load_config as predator_prey_config
from .utils.seeded_pp_eval import evaluate_seeded


class Metrics:
    def __init__(self, path):
        self.path = path
        self.console_logger = logging.getLogger("training")

    def log_stat(self, key, value, step):
        with self.path.open("a") as f:
            f.write(json.dumps(dict(step=step, metric=key, value=float(value)), allow_nan=False) + "\n")
        if key in {"loss", "test_return_mean", "test_battle_won_mean"}:
            print(f"{step:>8}  {key} = {float(value):.5f}", flush=True)


def train(cli):
    config_dir = Path(__file__).resolve().parent / "configs"
    pp = cli.env != "smac"
    alg = "al_pcgrad_qmix" if cli.algorithm == "qmix" else (
        "al_pcgrad_qplex_pp" if pp else "fix_qplex_qatten_sc2"
    )
    config = yaml.safe_load((config_dir / "pymarl_defaults.yaml").read_text())
    env_config = predator_prey_config(cli.env) if pp else yaml.safe_load((config_dir / "smac.yaml").read_text())
    config.update(env_config)
    config.update(yaml.safe_load((config_dir / (alg + ".yaml")).read_text()))
    config.update(device=cli.device, use_cuda=cli.device == "cuda", seed=cli.seed,
                  local_results_path=str(cli.output), fixer=cli.operator)
    config["env_args"]["seed"] = cli.seed
    if not pp:
        config["env_args"]["map_name"] = cli.map
    if cli.smoke:
        config.update(buffer_size=2, batch_size=1, test_nepisode=1, learner_log_interval=1)
    args = SimpleNamespace(**config)
    logger = Metrics(cli.output / "metrics.jsonl")
    runner = EpisodeRunner(args, logger)
    try:
        info = runner.get_env_info()
        args.n_agents, args.n_actions = info["n_agents"], info["n_actions"]
        args.state_shape = info["state_shape"]
        args.unit_dim = info.get("unit_dim")
        if args.unit_dim is None and not pp:
            args.unit_dim = 4 + runner.env.shield_bits_ally + runner.env.unit_type_bits
        args.t_max = cli.steps or (runner.episode_limit if cli.smoke else args.t_max)
        (cli.output / "config.json").write_text(json.dumps(vars(args), indent=2))
        groups = {"agents": args.n_agents}
        scheme = {
            "state": {"vshape": args.state_shape},
            "obs": {"vshape": info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
            "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": torch.int},
            "reward": {"vshape": (1,)}, "terminated": {"vshape": (1,), "dtype": torch.uint8},
        }
        preprocess = {"actions": ("actions_onehot", [OneHot(args.n_actions)])}
        replay = ReplayBuffer(scheme, groups, args.buffer_size, runner.episode_limit + 1, preprocess=preprocess)
        controller = IndependentParamParallelController(replay.scheme, groups, args)
        if args.use_cuda:
            controller.cuda()
        runner.setup(scheme, groups, preprocess, controller)
        learner_type = FixQLearner if cli.algorithm == "qmix" else Fix_DMAQ_qattenLearner
        learner = learner_type(controller, replay.scheme, logger, args)
        updates = episodes = 0
        last_test = -args.test_interval
        while runner.t_env < args.t_max:
            episode = runner.run()
            episode.to("cpu")
            replay.insert_episode_batch(episode)
            if replay.can_sample(args.batch_size):
                batch = replay.sample(args.batch_size)
                batch = batch[:, :batch.max_t_filled()]
                batch.to(args.device)
                learner.train(batch, runner.t_env, episodes)
                updates += 1
            episodes += 1
            if runner.t_env - last_test >= args.test_interval or runner.t_env >= args.t_max:
                if pp:
                    evaluate_seeded(args, runner, args.test_nepisode)
                else:
                    for _ in range(args.test_nepisode):
                        runner.run(test_mode=True)
                last_test = runner.t_env
        checkpoint = cli.output / "models"
        checkpoint.mkdir()
        controller.save_models(checkpoint)
        torch.save(learner.mixer.state_dict(), checkpoint / "mixer.th")
        torch.save(learner.optimiser.state_dict(), checkpoint / "opt.th")
        print(f"Finished {episodes} episodes, {runner.t_env} environment steps and {updates} learner updates.")
    finally:
        runner.close_env()
