from digital_life.sim.api import run_case
from digital_life.sim.config import SimulationConfig, PatchConfig

def test_api_shape():
    config = SimulationConfig(
        timesteps=10,
        init_pop=5,
        sigma_frac=0.05,
        patch_params=[PatchConfig() for _ in range(2)],
        trait_values={'R':1.0,'D':0.1,'MU':0.01,'E':1.0},
        movement_params={}
    )
    out = run_case(config, seed=42)
    required_keys = ['final_population_size','species_richness','top_species','mean_traits','patch_stats','total_migrations','survival_flag']
    for k in required_keys:
        assert k in out, f'API shape test failed: missing key {k}'
