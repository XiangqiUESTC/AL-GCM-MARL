from abc import ABC, abstractmethod


class AbstractFixer(ABC):
    def __init__(self, mac, mixer, params, logger, args):
        # 初始化一些必要的内容
        self.mac = mac
        self.mixer = mixer
        self.params = params
        self.logger = logger
        self.args = args
        self.grads = None
        self.fixed_grads = None
        self.grad_key = None

    def set_grads(self, grads, key=None):
        """
            设置多任务某次从损失函数中获得的梯度
        """
        self.grads = grads
        self.grad_key = key

    @abstractmethod
    def fix_grads(self):
        """
            修正梯度
        """
        pass

    def get_grads(self):
        """
            返回修正的梯度
        """
        return self.fixed_grads

    @abstractmethod
    def log_info(self, t_env):
        """
            记录必要的信息
        """
        pass
