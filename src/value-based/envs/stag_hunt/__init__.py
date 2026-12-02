from pathlib import Path

import yaml

from .stag_hunt import StagHunt


def load_config(benchmark):
    filename = benchmark.replace("-", "_") + ".yaml"
    return yaml.safe_load(Path(__file__).with_name(filename).read_text())
