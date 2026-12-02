REGISTRY = {}

from .rnn_agent import RNNAgent
from .rnn_agent import RNNnAgent
REGISTRY["rnn"] = RNNAgent
REGISTRY["rnnn"] = RNNnAgent
