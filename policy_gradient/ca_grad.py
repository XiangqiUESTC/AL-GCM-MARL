import torch

from .abstract_fixer import AbstractFixer
from .common import check_grads, detached_float, entropy, get_arg, get_task_count, pairwise_conflicts


class CaGrad(AbstractFixer):
    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)
        self.alpha = float(get_arg(args, "cagrad_alpha", get_arg(args, "cagrad_c", 0.5)))
        self.iters = int(get_arg(args, "cagrad_iters", 25))
        self.lr = float(get_arg(args, "cagrad_lr", 0.25))
        self.rescale = int(get_arg(args, "cagrad_rescale", 1))
        self.eps = float(get_arg(args, "fixer_eps", 1e-8))
        self.total_proj = 0
        self.info = {}

    def fix_grads(self):
        check_grads(self.grads, get_task_count(self.args, len(self.grads)))
        grads = self.grads
        n_tasks = grads.size(0)
        if n_tasks == 1:
            self.fixed_grads = grads[0]
            self.total_proj = 0
            self.info = {"total_proj": 0, "cagrad_obj": 0.0}
            return

        with torch.enable_grad():
            gram = grads.detach() @ grads.detach().t()
            uniform = torch.full((n_tasks,), 1.0 / n_tasks, device=grads.device, dtype=grads.dtype)
            g0_norm = torch.sqrt((uniform @ gram @ uniform).clamp_min(self.eps))
            logits = torch.zeros(n_tasks, device=grads.device, dtype=grads.dtype, requires_grad=True)
            opt = torch.optim.Adam([logits], lr=self.lr)
            obj = None
            for _ in range(self.iters):
                weights = torch.softmax(logits, dim=0)
                gw_norm = torch.sqrt((weights @ gram @ weights).clamp_min(self.eps))
                obj = weights @ gram @ uniform + self.alpha * g0_norm * gw_norm
                opt.zero_grad()
                obj.backward()
                opt.step()
            weights = torch.softmax(logits.detach(), dim=0)

        g0 = grads.mean(dim=0)
        gw = weights @ grads
        gw_norm = torch.norm(gw).clamp_min(self.eps)
        direction = g0 + self.alpha * torch.norm(g0) * gw / gw_norm
        if self.rescale == 1:
            direction = direction / (1 + self.alpha ** 2)
        elif self.rescale == 2:
            direction = direction / (1 + self.alpha)

        self.fixed_grads = direction * n_tasks
        self.total_proj = pairwise_conflicts(grads)
        self.info = {
            "total_proj": self.total_proj,
            "cagrad_obj": detached_float(obj if obj is not None else 0.0),
            "cagrad_min_w": detached_float(weights.min()),
            "cagrad_max_w": detached_float(weights.max()),
            "cagrad_entropy": detached_float(entropy(weights)),
        }

    def get_info(self):
        return self.info

    def log_info(self, t_env):
        if self.logger is not None:
            for key, value in self.info.items():
                self.logger.log_stat(key, value, t_env)
