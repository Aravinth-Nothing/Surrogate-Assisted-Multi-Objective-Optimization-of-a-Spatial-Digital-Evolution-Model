from digital_life.sim.api import run_case
from digital_life.sim.config import SimulationConfig, PatchConfig
from digital_life.models.replicator import Replicator

def test_uid_reset():
    config = SimulationConfig(
        timesteps=10,
        init_pop=5,
        sigma_frac=0.05,
        patch_params=[PatchConfig() for _ in range(2)],
        trait_values={'R':1.0,'D':0.1,'MU':0.01,'E':1.0},
        movement_params={}
    )
    run_case(config, seed=1)
    run_case(config, seed=2)
    uids = Replicator.get_all_uids()
    assert len(set(uids)) == len(uids), 'UID reset test failed: duplicate UIDs found'
