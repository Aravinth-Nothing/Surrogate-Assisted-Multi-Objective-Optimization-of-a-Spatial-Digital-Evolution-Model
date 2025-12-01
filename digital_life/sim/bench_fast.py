"""Benchmark comparing original run_case and fast_run implementations."""
import time
from statistics import mean

from digital_life.sim.config import SimulationConfig
from digital_life.sim.api import run_case
from digital_life.sim.fast import fast_run


def make_simple_config():
    cfg = SimulationConfig(
        timesteps=200,
        init_pop=50,
        sigma_frac=0.05,
        patch_params=[{"R_replenish": 100.0, "loss_rate": 0.01}],
        trait_values={"R": 0.12, "D": 0.03, "MU": 0.001, "E": 0.6},
        movement_params={},
    )
    return cfg


def bench():
    cfg = make_simple_config()

    # Run original run_case
    t0 = time.time()
    out = run_case(cfg, seed=1)
    t1 = time.time()
    orig_time = t1 - t0

    print("Original run_case results:")
    print(f"  runtime = {orig_time:.3f} sec")
    print(f"  timesteps = {cfg.timesteps}")
    print(f"  final_population_size = {out['final_population_size']}")
    print(f"  species_richness = {out['species_richness']}")
    print()

    # Run fast_run
    env_params = {"R_replenish": 100.0, "loss_rate": 0.01, "crowd_capacity": 1000}
    t0 = time.time()
    fast_out = fast_run(
        timesteps=cfg.timesteps,
        init_pop=cfg.init_pop,
        sigma_frac=cfg.sigma_frac,
        trait_values=cfg.trait_values,
        env_params=env_params,
        seed=1,
    )
    t1 = time.time()
    fast_time = t1 - t0

    print("Fast run results:")
    print(f"  runtime = {fast_time:.3f} sec")
    print(f"  final_population_size = {fast_out['final_population_size']}")
    print(f"  mean_traits = {fast_out['mean_traits']}")
    print()

    ratio = orig_time / fast_time if fast_time > 0 else float('inf')
    print(f"Speedup ratio: {ratio:.1f}x")


if __name__ == '__main__':
    bench()
