from abc import ABC, abstractmethod


class AbstractFixer(ABC):
    def __init__(self, mac, mixer, params, logger, args):
        self.mac = mac
        self.mixer = mixer
        self.params = params
        self.logger = logger
        self.args = args
        self.grads = None
        self.fixed_grads = None
        self.grad_key = None

    def set_grads(self, grads, key=None):
        self.grads = grads
        self.grad_key = key

    @abstractmethod
    def fix_grads(self):
        pass

    def get_grads(self):
        return self.fixed_grads

    def get_info(self):
        return {}

    @abstractmethod
    def log_info(self, t_env):
        pass
