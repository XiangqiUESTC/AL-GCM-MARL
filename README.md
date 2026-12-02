# AL-GCM-MARL

Training code for *A Structure-Aware Gradient Conflict Mitigation Framework for Parameter Sharing in Multi-Agent Reinforcement Learning*. Train AL-PCGrad with QMIX, QPLEX or recurrent MAPPO on SMAC and Predator-Prey. The other operator adapters are listed below.

## Source layout

| Directory | Contents |
| --- | --- |
| [src/policy-based](src/policy-based) | MAPPO rollout, PPO trainer, actor-gradient correction and configuration |
| [src/value-based](src/value-based) | QMIX and QPLEX rollout, replay, TD learners, utility-gradient correction and configurations |

Both paths use the same [Predator-Prey environment and scenarios](src/value-based/envs/stag_hunt). Run the commands below from `src/` after cloning.

## Quick start with Predator-Prey

Predator-Prey is included in the repository. A CPU is sufficient for this check. The following commands start from a fresh checkout and train one seed on the six-agent Small task.

```sh
git clone https://github.com/XiangqiUESTC/AL-GCM-MARL.git
cd AL-GCM-MARL/src
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --algorithm qmix --env predator-prey-small --device cpu --smoke --output results/qmix-small-check
```

The short run collects complete episodes, samples replay, updates the agent network and mixer, evaluates greedily and saves weights under the specified output directory. MAPPO collects a short rollout, updates the shared actor and centralized critic, and evaluates over complete episodes. Use a fresh output directory per run. Python 3.12 was used for the fresh CPU installation.

## Train on SMAC

On Linux, install StarCraft II 4.10 (build 75689), set `SC2PATH` to its installation directory, and install the SMAC dependencies. The game executable is distributed by Blizzard. [StarCraft II Linux downloads](https://github.com/Blizzard/s2client-proto#downloads) · [SMAC installation](https://github.com/oxwhirl/smac#installation)

```sh
export SC2PATH="$HOME/StarCraftII"
python -m pip install -r requirements-smac.txt
python install_maps.py
python train.py --algorithm qplex --env smac --map MMM2 --device cuda --smoke --output results/qplex-mmm2-check
```

The map installer downloads the four standard maps from SMAC and MMM3/MMM4 from MATTAR. It checks all six files against the SHA-256 digests of the research installation. The GPU validation used Python 3.9, PyTorch 2.8 with CUDA 12.6 and StarCraft II build 75689. The base requirements pin the PyTorch 2.6 CPU-tested release. [SMAC maps](https://github.com/oxwhirl/smac/tree/d6aab33f76abc3849c50463a8592a84f59a5ef84/smac/env/starcraft2/maps/SMAC_Maps) · [Extended maps](https://github.com/chenf-ai/MATTAR/blob/a095307dcad7bfe2cf94bc7c330d756743dc6ea9/new_maps.zip)

## Experiment commands

Omit `--smoke` for the normal training settings. Each command runs one seed. Set `--seed` and a separate `--output` for each additional run.

```sh
python train.py --algorithm qmix  --env smac --map MMM2 --seed 1 --output results/qmix-mmm2-s1
python train.py --algorithm qplex --env predator-prey-large --seed 1 --output results/qplex-large-s1
python train.py --algorithm mappo --env predator-prey-small --seed 1 --output results/mappo-small-s1
```

| Option | Values and behavior |
| --- | --- |
| `--algorithm` | `qmix`, `qplex`, `mappo` |
| `--env` | `predator-prey-small` (6 agents), `predator-prey-large` (15 agents), `smac` |
| `--map` | SMAC scenarios used in the paper are `MMM2`, `MMM3`, `MMM4`, `3s5z_vs_3s6z`, `5m_vs_6m`, `27m_vs_30m`. |
| `--steps` | Override the environment-step budget. VD finishes the current episode. MAPPO requires a multiple of the rollout size (1,200 on PP or 3,200 on SMAC with normal settings). |
| `--operator` | `pc_grad` (default), `config`, `ca_grad`, `famo`, `gcond` |
| `--device` | `cpu` or `cuda`. Defaults to CUDA when available. |

Default training budgets in the release presets are 1,050,000 steps on Predator-Prey, 2,050,000 for VD on SMAC, and 2,000,000 for MAPPO on SMAC. These are single-run presets. SMAC budgets or evaluation windows for a specific paper figure can be set separately. The PP QPLEX preset uses the DMAQ mixer from the rebuttal experiments. The SMAC QPLEX preset uses Qatten.

## Outputs

Each run writes its resolved settings to `config.json` and model weights to `models/`. For QMIX and QPLEX, `metrics.jsonl` records learner loss, gradient diagnostics, greedy test return, and SMAC win rate (`test_battle_won_mean`). PP also writes individual evaluation episodes under `eval_records/`. For MAPPO, `training.jsonl` records PPO updates, `evaluation.jsonl` records mean team return and SMAC win rate, and `logs/` contains TensorBoard events.

## Verification

AL-PCGrad was smoke-tested on CUDA with all 24 combinations of the three backbones and eight scenarios above. Each run produced at least one learner update, greedy evaluation metrics and nonempty model files. A separate MAPPO run on Predator-Prey Small used the normal eight rollout environments, 150-step rollout, two minibatches and five PPO epochs for a 1,200-step update. These checks exercise execution and output generation. Reproducing the reported learning curves requires the full budgets and multiple seeds.

## Implementation

The PyMARL rollout and replay loop is in [src/value-based/train.py](src/value-based/train.py). The QMIX and QPLEX learners backpropagate one joint TD loss through synchronized utility networks, correct the selected tensors, then synchronize the networks for the next rollout. The mixer receives its original TD gradient.

The MAPPO entry is [src/policy-based/train.py](src/policy-based/train.py). The recurrent rollout buffer carries agent IDs through minibatch shuffling. The [PPO trainer](src/policy-based/algorithms/r_mappo/r_mappo.py) computes each agent’s actor gradient with fixed advantages, applies the correction, adds the entropy gradient, and updates the critic with the ordinary value loss.

The two [utility](src/value-based/fixers/utils.py) and [actor](src/policy-based/fixers/utils.py) implementations rank candidate layers by their average per-tensor conflict counts. The highest-ranked layer receives tensor-wise correction. Other layers use summed agent contributions. The two PCGrad adapters preserve the projection orders used by their respective backbones. A standalone two-agent example is available in [example.py](src/example.py).

## Operators

The contribution in this repository is adaptive localization and tensor-wise application to agent gradients. The operator keys below identify the experiment adapters. ConFIG calls the external `conflictfree` package. The FAMO adapter updates weights from a gradient-derived progress proxy.

| Key | Operator reference |
| --- | --- |
| `pc_grad` | [Yu et al., Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) |
| `ca_grad` | [Liu et al., Conflict-Averse Gradient Descent for Multi-task Learning](https://proceedings.neurips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html) |
| `config` | [Liu et al., ConFIG](https://openreview.net/forum?id=APojAzJQiq) |
| `famo` | [Liu et al., Fast Adaptive Multitask Optimization](https://papers.nips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract-Conference.html) |
| `gcond` | [Limarenko et al., GCond](https://doi.org/10.1109/ACCESS.2026.3673372) |

## Upstream components

The release adapts the PyMARL rollout, replay and utility-network code, the QPLEX mixers, and the DCG StagHunt environment. The experiment snapshot supplies the synchronized controller, AL learners, environment variants and evaluation protocol. [PyMARL](https://github.com/oxwhirl/pymarl) · [QPLEX](https://github.com/wjh720/QPLEX) · [Deep Coordination Graphs](https://github.com/wendelinboehmer/dcg) · [Apache license](src/value-based/licenses/PyMARL-QPLEX.txt)

The recurrent actor, critic and PPO components derive from on-policy. The release integrates the per-agent update and benchmark runners and uses the SMAC interface for StarCraft II. [on-policy](https://github.com/marlbenchmark/on-policy/tree/de66d7a4b23f) · [on-policy license](src/policy-based/licenses/on-policy.txt) · [SMAC license](src/policy-based/licenses/SMAC.txt)
