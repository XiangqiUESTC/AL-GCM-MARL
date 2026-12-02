import math

import torch


def get_arg(args, name, default):
    return getattr(args, name, default) if args is not None else default


def get_task_count(args, default=None):
    if args is None:
        return default
    return getattr(args, "num_agents", getattr(args, "n_agents", default))


def check_grads(grads, n_tasks=None):
    assert isinstance(grads, torch.Tensor)
    assert grads.dim() == 2
    if n_tasks is not None:
        assert len(grads) == n_tasks


def pairwise_conflicts(grads):
    if grads.dim() > 2:
        grads = grads.reshape(grads.size(0), -1)
    if grads.size(0) <= 1:
        return 0
    gram = grads @ grads.t()
    mask = ~torch.eye(gram.size(0), device=gram.device, dtype=torch.bool)
    return int((gram[mask] < 0).sum().detach().cpu().item())


def conflict_count(grads):
    if grads.dim() > 2:
        grads = grads.reshape(grads.size(0), -1)
    if grads.size(0) <= 1:
        return torch.zeros(grads.size(0), 1, device=grads.device, dtype=grads.dtype)
    gram = grads @ grads.t()
    mask = ~torch.eye(gram.size(0), device=gram.device, dtype=torch.bool)
    counts = ((gram < 0) & mask).sum(dim=1, keepdim=True)
    return counts.to(dtype=grads.dtype)


def cosine_matrix(grads, eps=1e-8):
    norms = grads.norm(dim=1).clamp_min(eps)
    return (grads @ grads.t()) / (norms[:, None] * norms[None, :])


def entropy(weights, eps=1e-12):
    weights = weights.clamp_min(eps)
    return -(weights * weights.log()).sum()


def detached_float(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def sum_scale(g, n_tasks, mode="sum"):
    if mode == "mean":
        return g
    if mode == "sqrt":
        return g * math.sqrt(n_tasks)
    return g * n_tasks
