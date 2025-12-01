from digital_life.sim.api import run_case
from digital_life.sim.config import SimulationConfig, PatchConfig
from digital_life.sim.replicate import run_replicates
import numpy as np

def test_replication_consistency():
    config = SimulationConfig(
        timesteps=50,
        init_pop=10,
        sigma_frac=0.05,
        patch_params=[PatchConfig() for _ in range(2)],
        trait_values={'R':1.0,'D':0.1,'MU':0.01,'E':1.0},
        movement_params={}
    )
    outs_1 = run_replicates(config, 2)
    outs_2 = run_replicates(config, 10)
    std_1 = np.std([o['final_population_size'] for o in outs_1])
    std_2 = np.std([o['final_population_size'] for o in outs_2])
    assert std_2 < std_1 or std_2 == 0, 'Replication consistency test failed: noise did not decrease with replicates'
