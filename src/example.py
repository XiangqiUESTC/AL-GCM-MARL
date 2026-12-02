"""Run one adaptive update with a two-agent batch on CPU."""

import argparse
from importlib import import_module
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn

actor_fixers = import_module("policy-based.fixers")
utility_fixers = import_module("value-based.fixers")
correct_actor = import_module("policy-based.fixers.utils").auto_fix
correct_utilities = import_module("value-based.fixers.utils").auto_fix



class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Linear(2, 2)
        self.readout = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.features.weight.fill_(1)
            self.features.bias.zero_()
            self.readout.weight.fill_(1)

    def forward(self, x):
        return self.readout(self.features(x)).squeeze(-1)


def utility_update(model, inputs, args):
    # Utility copies share the same initial weights. Each receives its own
    # contribution from one backward pass through a joint scalar loss.
    agents = [model, deepcopy(model)]
    controller = SimpleNamespace(agents=agents)
    joint_value = sum(agent(x) for agent, x in zip(agents, inputs))
    joint_value.square().mul(0.5).backward()
    raw_readout = sum(agent.readout.weight.grad for agent in agents)
    fixer = utility_fixers.REGISTRY[args.fixer](controller, None, None, None, args)
    updates, _, _, _, _, indices = correct_utilities(controller, args, fixer)
    return updates, indices[0], raw_readout


def actor_update(model, inputs, args):
    # The toy actor takes the same binary action for both observations.
    # Feed one policy-loss contribution per agent to the shared actor.
    parameters = dict(model.named_parameters())
    actor_losses = -nn.functional.logsigmoid(model(inputs))
    by_agent = [
        torch.autograd.grad(loss, tuple(parameters.values()), retain_graph=True)
        for loss in actor_losses
    ]
    by_name = dict(zip(parameters, zip(*by_agent)))
    raw_readout = sum(by_name["readout.weight"])
    fixer = actor_fixers.REGISTRY[args.fixer](None, None, None, None, args)
    updates, _, _, _, _, index = correct_actor(by_name, by_agent, args, fixer)
    return updates, index, raw_readout


def run(backend, operator):
    torch.manual_seed(17)
    model = Network()
    inputs = torch.tensor([[-1.0, 2.0], [2.0, -1.0]])
    options = SimpleNamespace(
        fixer=operator,
        n_agents=2,
        num_agents=2,
        top_k=1,
        union=False,
        union_group=False,
        param_groups_to_fix=[["features.weight", "features.bias"], ["readout.weight"]],
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    step = utility_update if backend == "utilities" else actor_update
    updates, selected_index, raw_readout = step(model, inputs, options)

    # The feature weight gradients conflict. The readout gradients agree.
    assert selected_index == 0
    torch.testing.assert_close(updates["readout.weight"], raw_readout)
    for name, parameter in model.named_parameters():
        assert updates[name].shape == parameter.shape
        assert torch.isfinite(updates[name]).all()
        parameter.grad = updates[name]
    optimizer.step()
    print(f"{backend} / {operator}: selected features; updated {len(updates)} tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["utilities", "actor"], default="utilities")
    parser.add_argument(
        "--operator", choices=["pc_grad", "config", "ca_grad", "famo", "gcond"],
        default="pc_grad",
    )
    options = parser.parse_args()
    run(options.backend, options.operator)
