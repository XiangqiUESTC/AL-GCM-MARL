import torch

from .abstract_fixer import AbstractFixer
from .common import check_grads, detached_float, entropy, get_arg, pairwise_conflicts


class Famo(AbstractFixer):
    """
    Fast Adaptive Multitask Optimization adapted to the post-backward fixer API.

    The original FAMO updates task logits from consecutive task losses. This
    module only receives decomposed gradients, so it keeps the same adaptive
    softmax-weighted aggregation idea and updates logits with a gradient
    conflict/progress proxy.
    """

    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)
        self.w_lr = float(get_arg(args, "famo_w_lr", get_arg(args, "famo_lr", 0.025)))
        self.beta = float(get_arg(args, "famo_beta", 0.9))
        self.gamma = float(get_arg(args, "famo_gamma", 0.0))
        self.max_logit = float(get_arg(args, "famo_max_logit", 8.0))
        self.eps = float(get_arg(args, "fixer_eps", 1e-8))
        self.state = {}
        self.total_proj = 0
        self.info = {}

    def _state_for(self, grads):
        key = self.grad_key or "__default__"
        n_tasks = grads.size(0)
        state = self.state.get(key)
        if state is None or state["logits"].numel() != n_tasks:
            state = {
                "logits": torch.zeros(n_tasks, device=grads.device, dtype=grads.dtype),
                "proxy_ema": torch.zeros(n_tasks, device=grads.device, dtype=grads.dtype),
                "step": 0,
            }
            self.state[key] = state
        else:
            for name, value in state.items():
                if isinstance(value, torch.Tensor) and (value.device != grads.device or value.dtype != grads.dtype):
                    state[name] = value.to(device=grads.device, dtype=grads.dtype)
        return state

    def fix_grads(self):
        check_grads(self.grads, self.args.n_agents)

        grads = self.grads
        n_tasks = grads.size(0)
        state = self._state_for(grads)
        logits = state["logits"]
        weights = torch.softmax(logits, dim=0)

        weighted_grad = weights @ grads
        self.fixed_grads = weighted_grad * n_tasks

        with torch.no_grad():
            grad_norms = grads.norm(dim=1)
            fixed_norm = weighted_grad.norm().clamp_min(self.eps)
            cosine = (grads @ weighted_grad) / (grad_norms.clamp_min(self.eps) * fixed_norm)
            proxy = grad_norms.detach() * (1.0 - cosine.detach()).clamp_min(0.0)
            proxy = proxy - proxy.mean()
            state["proxy_ema"].mul_(self.beta).add_(proxy, alpha=1.0 - self.beta)
            logits.add_(state["proxy_ema"], alpha=self.w_lr)
            if self.gamma > 0:
                logits.mul_(1.0 - self.gamma * self.w_lr)
            logits.sub_(logits.mean())
            logits.clamp_(min=-self.max_logit, max=self.max_logit)
            state["step"] += 1
            new_weights = torch.softmax(logits, dim=0)

        self.total_proj = pairwise_conflicts(grads)
        self.info = {
            "total_proj": self.total_proj,
            "famo_min_w": detached_float(new_weights.min()),
            "famo_max_w": detached_float(new_weights.max()),
            "famo_entropy": detached_float(entropy(new_weights)),
            "famo_proxy_min": detached_float(state["proxy_ema"].min()),
            "famo_proxy_max": detached_float(state["proxy_ema"].max()),
        }

    def get_info(self):
        return self.info

    def log_info(self, t_env):
        for key, value in self.info.items():
            self.logger.log_stat(key, value, t_env)
