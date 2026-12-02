from .ca_grad import CaGrad
from .config import Config
from .famo import Famo
from .gcond import GCond
from .pc_grad import PcGrad

REGISTRY = {
    "ca_grad": CaGrad,
    "cagrad": CaGrad,
    "config": Config,
    "famo": Famo,
    "g_cond": GCond,
    "gcond": GCond,
    "pc_grad": PcGrad,
}
