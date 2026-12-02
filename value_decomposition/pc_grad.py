import random

from .abstract_fixer import AbstractFixer
import torch


class PcGrad(AbstractFixer):
    def __init__(self, mac, mixer, params, logger, args):
        super().__init__(mac, mixer, params, logger, args)
        # 个性化的一些变量
        self.total_proj = None
        self.info = None

    def fix_grads(self):
        # 做一些基本的断言
        assert isinstance(self.grads, torch.Tensor)
        assert len(self.grads) == self.args.n_agents

        # 生成随机索引
        idx = torch.randperm(self.grads.size(0))  # 打乱行索引
        self.grads = self.grads[idx]  # 按索引重新排列

        # 参数组数，也是多任务的任务数
        param_group_num = len(self.grads)
        # 用于记录冲突次数
        proj_nums = torch.zeros(param_group_num, 1)

        # PcGrad算法核心，使用vmap函数代替tf中的vectorized_map
        def proj_grads(grad_task, proj_num):
            # 获取 grad_task 的设备
            device = grad_task.device
            # 将 proj_num 移动到同一设备
            proj_num = proj_num.to(device=device)
            for k in range(param_group_num):
                inner_product = torch.sum(grad_task * self.grads[k])
                proj_num += inner_product < 0

                # 为了避免出现NAN值，采取以下做法
                denominator = torch.sum(self.grads[k] ** 2)
                denominator_safe = denominator + (denominator == 0).float()  # 分母为零时设为1，否则保持原值
                proj_direction = inner_product / denominator_safe

                grad_task = grad_task - torch.minimum(proj_direction, torch.tensor(0.0)) * self.grads[k]
            return grad_task, proj_num

        fixed_grads, proj_nums = torch.vmap(proj_grads)(self.grads, proj_nums)

        # 得到冲突总次数
        self.total_proj = proj_nums.sum().item()

        self.fixed_grads = fixed_grads.sum(dim=0)

        self.info = {
            "total_proj": self.total_proj,
        }
    
    def get_info(self):
        info = {
            "total_proj": self.total_proj,
        }
        return info

    def log_info(self, t_env):
        # 在此处统计一些必要的数据,这里统计
        self.logger.log_stat("pc_times", self.total_proj, t_env)
        self.logger.log_stat("pc_ratio", self.total_proj / self.args.n_agents ** 2, t_env)
        print(f"判断冲突的次数：{self.total_proj}")
        print(f"冲突比：{self.total_proj / self.args.n_agents ** 2}")

