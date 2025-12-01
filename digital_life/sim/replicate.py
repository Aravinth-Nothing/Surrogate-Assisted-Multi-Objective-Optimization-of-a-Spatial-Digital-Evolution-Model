from digital_life.sim.api import run_case
from digital_life.sim.config import SimulationConfig

def run_replicates(config: SimulationConfig, k: int):
    """
    Run the same config for k independent seeds.
    Return list of output dicts.
    """
    outputs = []
    for i in range(k):
        seed = 1000 + i  # or any reproducible scheme
        result = run_case(config, seed)
        outputs.append(result)
    return outputs
