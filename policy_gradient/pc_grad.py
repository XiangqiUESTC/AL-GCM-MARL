import torch

from .abstract_fixer import AbstractFixer
from .common import check_grads, get_task_count, pairwise_conflicts


class PcGrad(AbstractFixer):
    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)
        self.total_proj = 0
        self.info = {}

    def fix_grads(self):
        check_grads(self.grads, get_task_count(self.args, len(self.grads)))

        grads = self.grads
        n_tasks = grads.size(0)
        order = torch.randperm(n_tasks, device=grads.device)
        shuffled = grads[order]
        fixed = []
        eps = getattr(self.args, "fixer_eps", 1e-8)

        for i in range(n_tasks):
            grad_task = shuffled[i].clone()
            for j in torch.randperm(n_tasks, device=grads.device):
                other = shuffled[int(j.item())]
                inner = torch.sum(grad_task * other)
                if inner < 0:
                    grad_task = grad_task - inner / other.pow(2).sum().clamp_min(eps) * other
            fixed.append(grad_task)

        fixed_grads = torch.stack(fixed, dim=0)
        self.fixed_grads = fixed_grads.sum(dim=0)
        self.total_proj = pairwise_conflicts(grads)
        self.info = {"total_proj": self.total_proj}

    def get_info(self):
        return self.info

    def log_info(self, t_env):
        if self.logger is not None:
            self.logger.log_stat("pc_times", self.total_proj, t_env)
            self.logger.log_stat("pc_ratio", self.total_proj / max(self.args.num_agents ** 2, 1), t_env)
