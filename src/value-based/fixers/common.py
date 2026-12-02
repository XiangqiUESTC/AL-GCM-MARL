import math

import torch


def get_arg(args, name, default):
    return getattr(args, name, default) if args is not None else default


def check_grads(grads, n_tasks=None):
    assert isinstance(grads, torch.Tensor)
    assert grads.dim() == 2
    if n_tasks is not None:
        assert len(grads) == n_tasks


def safe_norm(x, eps=1e-8):
    return torch.sqrt(torch.sum(x * x).clamp_min(eps))


def pairwise_conflicts(grads):
    gram = grads @ grads.t()
    mask = ~torch.eye(gram.size(0), device=gram.device, dtype=torch.bool)
    return (gram[mask] < 0).sum().item()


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
