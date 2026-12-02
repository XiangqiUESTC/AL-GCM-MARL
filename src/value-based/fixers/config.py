from .abstract_fixer import AbstractFixer
from conflictfree.grad_operator import ConFIG_update
from .utils import conflict_count


class Config(AbstractFixer):
    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)

    def fix_grads(self):
        self.fixed_grads = ConFIG_update(self.grads)

        proj_nums = conflict_count(self.grads)
        self.total_proj = proj_nums.sum().item()

        self.info = {
            "total_proj": self.total_proj,
        }

    def log_info(self, t_env):
        pass

    def get_info(self):
        info = {
            "total_proj": self.total_proj,
        }
        return info

