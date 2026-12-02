# AL-GCM-MARL

Core method from *A Structure-Aware Gradient Conflict Mitigation Framework for Parameter Sharing in Multi-Agent Reinforcement Learning*.

For each parameter tensor, count agent pairs with a negative gradient dot product. Average these counts over tensors in each candidate layer and select the layer with the largest average. For a fixed number of agents the count and conflict ratio give the same ranking. Correct each tensor in the selected layer independently, and sum the original contributions for all remaining tensors. The first layer in configuration order wins a tie.

## Run a one-step example

From this directory, with Python 3.12 in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python example.py --backend utilities --operator pc_grad
python example.py --backend actor --operator pc_grad
```

The example uses a two-agent synthetic batch. It checks the selected layer, the summed update on the unselected layer, and the shape and finiteness of each update before applying an optimizer step. The dependency pins describe the CPU example environment. Full SMAC and Predator-Prey training requires the respective backbone and benchmark environments.

## Integration

| Backbone | Method implementation | Gradients supplied by the trainer |
| --- | --- | --- |
| QMIX, QPLEX | `value_decomposition/utils.py`, function `auto_fix` | Backpropagate the joint TD loss through synchronized agent-network copies. Supply each copy's utility gradients. Write corrected tensors by name to the first copy, step the optimizer, and synchronize the copies. The mixer receives its usual TD gradient. |
| MAPPO | `policy_gradient/utils.py`, function `auto_fix` | Differentiate the actor objective by agent with fixed advantages. Supply one contribution per agent for each named actor parameter. Write the returned gradients to the shared actor, add the entropy gradient, then clip and step. The critic uses its standard update. |

Initialize the fixer once per trainer so its per-tensor state persists across updates. For the main method, use Top-1 layer selection, tensor-level detection and tensor-level correction. The value-decomposition configuration files under `configs/` record the layer groups and custom learner/controller names used in the research code. These YAMLs target the customized PyMARL trainer. The example shows the method interface independently of the trainer.

The source preserves the two backbones' PCGrad conventions. The value-decomposition implementation uses one shared permutation for projection and protects exact-zero denominators. The MAPPO implementation draws an inner permutation for each agent and clamps denominators at the configured epsilon.

## Operators

The contribution in this repository is adaptive localization and tensor-wise application to agent gradients. The operator keys below identify the experiment adapters. ConFIG calls the external `conflictfree` package. The FAMO adapter updates weights from a gradient-derived progress proxy.

| Key | Operator reference |
| --- | --- |
| `pc_grad` | [Yu et al., Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) |
| `ca_grad` | [Liu et al., Conflict-Averse Gradient Descent for Multi-task Learning](https://proceedings.neurips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html) |
| `config` | [Liu et al., ConFIG](https://openreview.net/forum?id=APojAzJQiq) |
| `famo` | [Liu et al., Fast Adaptive Multitask Optimization](https://papers.nips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract-Conference.html) |
| `gcond` | [Limarenko et al., GCond](https://doi.org/10.1109/ACCESS.2026.3673372) |
