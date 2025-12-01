from digital_life.sim.api import run_case
from digital_life.sim.config import SimulationConfig, PatchConfig

def test_determinism():
    config = SimulationConfig(
        timesteps=50,
        init_pop=10,
        sigma_frac=0.05,
        patch_params=[PatchConfig() for _ in range(2)],
        trait_values={'R':1.0,'D':0.1,'MU':0.01,'E':1.0},
        movement_params={}
    )
    out1 = run_case(config, seed=123)
    out2 = run_case(config, seed=123)
    assert out1 == out2, 'Determinism test failed: outputs differ for same seed'
