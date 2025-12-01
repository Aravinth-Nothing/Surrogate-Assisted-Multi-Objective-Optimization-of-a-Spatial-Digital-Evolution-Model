from digital_life.sim.config import SimulationConfig
from digital_life.sim.engine import run as engine_run
from digital_life.sim.fast_engine import run as fast_engine_run
from digital_life.sim.fast import fast_run
from digital_life.models.replicator import Replicator
from digital_life.sim.run import make_initial_population
import numpy as np
import random

def run_case(config: SimulationConfig, seed: int) -> dict:
    """
    Run one simulation with given configuration and seed.
    
    DETERMINISTIC and SIDE-EFFECT-FREE:
    - Same config + seed always produces identical output
    - UID counter must be reset externally before calling
    - Returns only aggregated metrics, no population state
    
    Returns:
        dict with keys:
        - final_population_size: number of survivors
        - species_richness: number of species
        - top_species: [(species_id, count), ...]
        - mean_traits: {trait_name: mean_value, ...}
        - patch_stats: {patch_id: count, ...}
        - total_migrations: count of parent-child migrations
        - survival_flag: bool (final_population_size > 0)
    """
    # Deterministic setup
    random.seed(seed)
    np.random.seed(seed)
    
    # Create initial population (UIDs assigned from current counter)
    init_pop = make_initial_population(size=config.init_pop)
    
    # Override trait values from config (set once)
    for rep in init_pop:
        for trait, val in config.trait_values.items():
            setattr(rep, trait, val)
    
    # Run simulation engine
    final_pop, species, history, lineage = engine_run(
        timesteps=config.timesteps,
        init_pop=init_pop,
        sigma_frac=config.sigma_frac,
        seed=seed,
        num_patches=len(config.patch_params),
        patch_configs={i: p for i, p in enumerate(config.patch_params)},
        record_spatial=False,
        spatial_history=[]
    )
    
    # Collect outputs (aggregated metrics only)
    final_population_size = len(final_pop)
    species_richness = len(species.centroids)
    
    # Top species by final abundance
    top_species = sorted(
        [(sid, sum(1 for rep in final_pop if rep.species_id == sid)) 
         for sid in species.centroids],
        key=lambda x: x[1],
        reverse=True
    )[:5]
    
    # Mean traits in final population
    mean_traits = {
        trait: float(np.mean([getattr(rep, trait) for rep in final_pop])) 
        if final_pop else 0.0
        for trait in ['R', 'D', 'MU', 'E']
    }
    
    # Population distribution by patch
    patch_stats = {
        p: sum(1 for rep in final_pop if rep.patch_id == p)
        for p in range(len(config.patch_params))
    }
    
    # Count migrations: individuals born in different patch than parent
    uid_to_entry = {entry['uid']: entry for entry in lineage}
    total_migrations = 0
    for entry in lineage:
        parent_uid = entry.get('parent_uid')
        if parent_uid is not None and parent_uid in uid_to_entry:
            parent_entry = uid_to_entry[parent_uid]
            child_patch = entry.get('patch_id')
            parent_patch = parent_entry.get('patch_id')
            if child_patch != parent_patch:
                total_migrations += 1
    
    survival_flag = final_population_size > 0
    
    return {
        'final_population_size': final_population_size,
        'species_richness': species_richness,
        'top_species': top_species,
        'mean_traits': mean_traits,
        'patch_stats': patch_stats,
        'total_migrations': total_migrations,
        'survival_flag': survival_flag
    }


def run_case_fast(config: SimulationConfig, seed: int = 1) -> dict:
    """Run a fast (optimized) simulation using the lightweight fast engine.

    This helper sets `config.fast_mode = True` and delegates to the fast engine.
    The returned dict has the same keys/shape as `run_case` but values may differ.
    """
    # Ensure deterministic setup
    random.seed(seed)
    np.random.seed(seed)

    # Make a shallow flag on config so fast_engine can detect it
    setattr(config, 'fast_mode', True)

    # Create initial population (UIDs assigned from current counter)
    init_pop = make_initial_population(size=config.init_pop)

    # Override trait values from config (set once)
    for rep in init_pop:
        for trait, val in config.trait_values.items():
            setattr(rep, trait, val)

    # Run the fast engine
    final_pop, species, history, lineage = fast_engine_run(
        timesteps=config.timesteps,
        init_pop=init_pop,
        sigma_frac=config.sigma_frac,
        seed=seed,
        num_patches=len(config.patch_params),
        patch_configs={i: p for i, p in enumerate(config.patch_params)},
        record_spatial=False,
        spatial_history=[],
        config=config
    )

    # Collect outputs (same shape as run_case)
    final_population_size = len(final_pop)
    species_richness = len(species.centroids)

    top_species = sorted(
        [(sid, sum(1 for rep in final_pop if rep.species_id == sid)) 
         for sid in species.centroids],
        key=lambda x: x[1],
        reverse=True
    )[:5]

    mean_traits = {
        trait: float(np.mean([getattr(rep, trait) for rep in final_pop])) 
        if final_pop else 0.0
        for trait in ['R', 'D', 'MU', 'E']
    }

    patch_stats = {
        p: sum(1 for rep in final_pop if rep.patch_id == p)
        for p in range(len(config.patch_params))
    }

    # lineage may be empty under fast mode
    total_migrations = 0

    survival_flag = final_population_size > 0

    return {
        'final_population_size': final_population_size,
        'species_richness': species_richness,
        'top_species': top_species,
        'mean_traits': mean_traits,
        'patch_stats': patch_stats,
        'total_migrations': total_migrations,
        'survival_flag': survival_flag
    }


def run_fast_case(config: SimulationConfig, seed: int = 1) -> dict:
    """API helper that invokes the simplified fast_run and returns a compatible dict.

    The returned dict will contain keys similar to run_case, but some fields are
    simplified or empty (no species, no lineage).
    """
    # Build env_params from config.patch_params[0] if available
    env = config.patch_params[0] if config.patch_params else {"R_replenish": 100.0, "loss_rate": 0.0}

    fast_out = fast_run(
        timesteps=config.timesteps,
        init_pop=config.init_pop,
        sigma_frac=config.sigma_frac,
        trait_values=config.trait_values,
        env_params={
            "R_replenish": env.get("R_replenish", 100.0),
            "loss_rate": env.get("loss_rate", 0.0),
            "crowd_capacity": env.get("crowd_capacity", 1000),
        },
        seed=seed,
    )

    # Map fast_out to run_case-like dictionary shape where reasonable
    return {
        "final_population_size": int(fast_out["final_population_size"]),
        "species_richness": 1,  # placeholder
        "top_species": [(0, int(fast_out["final_population_size"]))],
        "mean_traits": fast_out["mean_traits"],
        "patch_stats": {0: int(fast_out["final_population_size"])},
        "total_migrations": 0,
        "survival_flag": int(fast_out["final_population_size"]) > 0,
    }
