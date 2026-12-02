from .ca_grad import CaGrad
from .config import Config
from .famo import Famo
from .gcond import GCond
from .pc_grad import PcGrad

REGISTRY = {
    "ca_grad": CaGrad,
    "cagrad": CaGrad,
    "al_cagrad": CaGrad,
    "config": Config,
    "con_fig": Config,
    "al_config": Config,
    "famo": Famo,
    "al_famo": Famo,
    "g_cond": GCond,
    "gcond": GCond,
    "al_gcond": GCond,
    "pc_grad": PcGrad,
    "pcgrad": PcGrad,
    "al_pcgrad": PcGrad,
}
