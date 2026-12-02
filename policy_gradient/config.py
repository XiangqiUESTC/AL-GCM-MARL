from conflictfree.grad_operator import ConFIG_update

from .abstract_fixer import AbstractFixer
from .common import check_grads, conflict_count, get_task_count


class Config(AbstractFixer):
    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)
        self.total_proj = 0
        self.info = {}

    def fix_grads(self):
        check_grads(self.grads, get_task_count(self.args, len(self.grads)))
        self.fixed_grads = ConFIG_update(self.grads)
        if self.fixed_grads.dim() == 2:
            self.fixed_grads = self.fixed_grads.sum(dim=0)
        self.total_proj = conflict_count(self.grads).sum().item()
        self.info = {"total_proj": self.total_proj}

    def get_info(self):
        return self.info

    def log_info(self, t_env):
        if self.logger is not None:
            self.logger.log_stat("config_conflicts", self.total_proj, t_env)
