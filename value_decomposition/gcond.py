import torch

from .abstract_fixer import AbstractFixer
from .common import (
    check_grads,
    cosine_matrix,
    detached_float,
    get_arg,
    pairwise_conflicts,
)


class GCond(AbstractFixer):
    """
    Gradient conflict resolution with accumulation-based stabilization.

    This adapts GCond's stabilization/arbitration idea to the fixer API, where
    task gradients have already been computed and arrive as an [n_tasks, dim]
    tensor for one parameter group.
    """

    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)
        self.beta = float(get_arg(args, "gcond_beta", 0.85))
        self.norm_beta = float(get_arg(args, "gcond_norm_beta", 0.95))
        self.momentum_beta = float(get_arg(args, "gcond_momentum_beta", 0.0))
        self.max_iters = int(get_arg(args, "gcond_max_iters", 0))
        self.critical = float(get_arg(args, "gcond_critical", -0.8))
        self.main = float(get_arg(args, "gcond_main", -0.5))
        self.weak = float(get_arg(args, "gcond_weak", 0.0))
        self.stability_weight = float(get_arg(args, "gcond_stability_weight", 0.8))
        self.strength_weight = float(get_arg(args, "gcond_strength_weight", 0.2))
        self.remap_power = float(get_arg(args, "gcond_remap_power", 2.0))
        self.eps = float(get_arg(args, "fixer_eps", 1e-8))
        self.state = {}
        self.total_proj = 0
        self.info = {}

    def _state_for(self, grads):
        key = self.grad_key or "__default__"
        state = self.state.get(key)
        if state is None or state["prev"].shape != grads.shape:
            state = {
                "prev": torch.zeros_like(grads),
                "norm_ema": torch.ones(grads.size(0), device=grads.device, dtype=grads.dtype),
                "momentum": torch.zeros(grads.size(1), device=grads.device, dtype=grads.dtype),
                "step": 0,
            }
            self.state[key] = state
        else:
            for name, value in state.items():
                if isinstance(value, torch.Tensor) and (value.device != grads.device or value.dtype != grads.dtype):
                    state[name] = value.to(device=grads.device, dtype=grads.dtype)
        return state

    def _effective_scale(self, cosine):
        if cosine <= self.critical:
            angle = torch.tensor(torch.pi, device=cosine.device, dtype=cosine.dtype)
        elif cosine < self.main:
            t = (cosine - self.main) / (self.critical - self.main + self.eps)
            angle = torch.pi / 2 + torch.pi / 2 * t.clamp(0.0, 1.0).pow(self.remap_power)
        else:
            t = (cosine - self.main) / (self.weak - self.main + self.eps)
            angle = torch.pi / 2 * (1.0 - t.clamp(0.0, 1.0))
        return torch.sin(angle).clamp_min(0.0)

    def _winner_loser(self, grads, prev, norm_ema, i, j):
        norms = grads.norm(dim=1).clamp_min(self.eps)
        prev_norms = prev.norm(dim=1).clamp_min(self.eps)
        stability_i = (grads[i] @ prev[i]) / (norms[i] * prev_norms[i])
        stability_j = (grads[j] @ prev[j]) / (norms[j] * prev_norms[j])

        strength_i = norms[i] / norm_ema[i].clamp_min(self.eps)
        strength_j = norms[j] / norm_ema[j].clamp_min(self.eps)
        strength_sum = (strength_i + strength_j).clamp_min(self.eps)
        strength_i = strength_i / strength_sum
        strength_j = strength_j / strength_sum

        score_i = self.stability_weight * stability_i.clamp_min(0.0) + self.strength_weight * strength_i
        score_j = self.stability_weight * stability_j.clamp_min(0.0) + self.strength_weight * strength_j
        if score_j > score_i:
            return j, i
        return i, j

    def fix_grads(self):
        check_grads(self.grads, self.args.n_agents)

        raw_grads = self.grads
        n_tasks = raw_grads.size(0)
        state = self._state_for(raw_grads)

        with torch.no_grad():
            if state["step"] == 0:
                stable = raw_grads.clone()
            else:
                stable = self.beta * state["prev"] + (1.0 - self.beta) * raw_grads

            current_norms = stable.norm(dim=1)
            state["norm_ema"].mul_(self.norm_beta).add_(current_norms, alpha=1.0 - self.norm_beta)

            resolved = stable.clone()
            max_iters = self.max_iters if self.max_iters > 0 else max(1, n_tasks * 2)
            proj_iters = 0
            min_cosine = 1.0

            for _ in range(max_iters):
                cos = cosine_matrix(resolved, self.eps)
                eye = torch.eye(n_tasks, device=cos.device, dtype=torch.bool)
                cos = cos.masked_fill(eye, 1.0)
                min_value, flat_idx = cos.view(-1).min(dim=0)
                min_cosine = min(min_cosine, detached_float(min_value))
                if min_value >= self.weak:
                    break

                i = int(flat_idx.item() // n_tasks)
                j = int(flat_idx.item() % n_tasks)
                if i == j:
                    break

                winner, loser = self._winner_loser(resolved, state["prev"], state["norm_ema"], i, j)
                if min_value <= self.critical:
                    resolved[loser].zero_()
                else:
                    scale = self._effective_scale(min_value)
                    denom = torch.dot(resolved[winner], resolved[winner]).clamp_min(self.eps)
                    coeff = torch.dot(resolved[loser], resolved[winner]) / denom
                    resolved[loser] = resolved[loser] - scale * coeff.clamp_max(0.0) * resolved[winner]

                    if min_value >= self.main:
                        denom_w = torch.dot(resolved[loser], resolved[loser]).clamp_min(self.eps)
                        coeff_w = torch.dot(resolved[winner], resolved[loser]) / denom_w
                        resolved[winner] = resolved[winner] - 0.5 * scale * coeff_w.clamp_max(0.0) * resolved[loser]

                proj_iters += 1

            aggregated = resolved.sum(dim=0)
            if self.momentum_beta > 0:
                state["momentum"].mul_(self.momentum_beta).add_(aggregated, alpha=1.0 - self.momentum_beta)
                bias = 1.0 - self.momentum_beta ** (state["step"] + 1)
                aggregated = state["momentum"] / max(bias, self.eps)

            state["prev"].copy_(stable)
            state["step"] += 1

        self.fixed_grads = aggregated
        self.total_proj = pairwise_conflicts(raw_grads)
        self.info = {
            "total_proj": self.total_proj,
            "gcond_proj_iters": proj_iters,
            "gcond_min_cosine": min_cosine,
            "gcond_raw_norm": detached_float(raw_grads.sum(dim=0).norm()),
            "gcond_fixed_norm": detached_float(self.fixed_grads.norm()),
        }

    def get_info(self):
        return self.info

    def log_info(self, t_env):
        for key, value in self.info.items():
            self.logger.log_stat(key, value, t_env)
