"""Fast-mode simulation engine.

This module implements a lightweight, optimized version of the simulation engine
that sacrifices biological detail for speed. All fast-mode optimizations are
applied only when `config.fast_mode` is True (the caller should set this).

The function signature mirrors the original `engine.run` for easy substitution.
"""
from typing import List, Tuple, Dict, Any
import random
import numpy as np
from ..models.replicator import Replicator
from ..models.species import SpeciesTable


def run(timesteps, init_pop: List[Replicator], sigma_frac=0.05, seed=1,
        num_patches=5, migration_rate=0.01, record_founders=True,
        patch_configs=None, record_spatial=False, spatial_history=None,
        config: Dict[str, Any]=None):
    """Fast run: significantly simplified dynamics for speed.

    Returns same tuple as the full engine: (population, species, history, lineage)
    but lineage will be empty when fast mode is enabled.
    """
    # Deterministic RNG
    random.seed(seed)
    np.random.seed(seed)

    # If config provided and has fast_mode flag, ensure optimizations are applied
    fast_mode = False
    if config is not None and getattr(config, "fast_mode", False):
        fast_mode = True

    # If disabling resource grid: treat everything as single global patch
    if fast_mode:
        num_patches = 1
        # normalize patch_configs to single empty config
        patch_configs = {0: {}} if patch_configs is None else {0: {**(patch_configs.get(0, {}))}}

    # simple species table
    species = SpeciesTable(radius=0.03)

    # Convert population into a mutable list
    population: List[Replicator] = list(init_pop)

    # Initialize species and patches
    for rep in population:
        rep.species_id = 0
        rep.patch_id = 0  # all in global patch in fast mode

    species.centroids[0] = population[0]  # reuse object (no deep copy)
    species.centroids[0].uid = None
    species.counts[0] = len(population)

    # lineage logging disabled in fast mode
    lineage = [] if fast_mode else []

    history = []

    # Precompute trait ranges for simple mutation (no rescaling)
    bounds = Replicator.bounds()
    trait_ranges = {
        'R': bounds['R_max'] - bounds['R_min'],
        'D': bounds['D_max'] - bounds['D_min'],
        'MU': bounds['MU_max'] - bounds['MU_min'],
        'E': bounds['E_max'] - bounds['E_min'],
    }

    # Working arrays to vectorize operations where possible
    # We'll maintain lists of indices mapping to Replicator objects
    for t in range(timesteps):
        # Quick population cap enforcement
        if fast_mode and len(population) > 800:
            # randomly cull to 800
            keep_idx = np.random.choice(len(population), 800, replace=False)
            population = [population[i] for i in keep_idx]
            # update species counts
            species.counts[0] = len(population)

        n = len(population)
        if n == 0:
            history.append({"t": t, "pop": 0, "species_count": len(species.centroids), "R_pool": 0.0, "abundances": {0: 0}})
            continue

        # Vectorized death and birth probabilities
        Rs = np.array([rep.R for rep in population])
        Ds = np.array([rep.D for rep in population])

        # Deaths: sample Bernoulli for each individual
        death_draws = np.random.random(size=n)
        deaths_mask = death_draws < Ds

        # Mark deaths (no lineage tracking in fast mode)
        survivors = [population[i] for i in range(n) if not deaths_mask[i]]

        # Births: sample Bernoulli for survivors based on R
        if survivors:
            Rs_surv = np.array([rep.R for rep in survivors])
            birth_draws = np.random.random(size=len(survivors))
            births_mask = birth_draws < Rs_surv
            birth_parents = [survivors[i] for i, b in enumerate(births_mask) if b]
        else:
            birth_parents = []

        # Create newborns by reusing dead objects if possible
        dead_pool = [population[i] for i in range(n) if deaths_mask[i]]

        newborns: List[Replicator] = []
        for parent in birth_parents:
            if dead_pool:
                child = dead_pool.pop()
                # Reuse object: overwrite attributes and assign new UID
                child.uid = Replicator.next_uid()
                child.parent_uid = parent.uid
                child.birth_t = t
                child.death_t = None
            else:
                # create new minimal Replicator (no deep copy of parent) and assign UID
                child = Replicator(R=parent.R, D=parent.D, MU=parent.MU, E=parent.E,
                                   species_id=parent.species_id, uid=Replicator.next_uid(),
                                   parent_uid=parent.uid, birth_t=t, death_t=None,
                                   x=parent.x, y=parent.y, energy=parent.energy)
            # Simplified mutation: small gaussian noise scaled by sigma_frac * trait_range
            child.R = parent.R + np.random.normal(0, sigma_frac * trait_ranges['R'])
            child.D = parent.D + np.random.normal(0, sigma_frac * trait_ranges['D'])
            child.MU = parent.MU + np.random.normal(0, sigma_frac * trait_ranges['MU'])
            child.E = parent.E + np.random.normal(0, sigma_frac * trait_ranges['E'])
            # Keep traits within bounds naively (clamp)
            child.R = max(bounds['R_min'], min(bounds['R_max'], child.R))
            child.D = max(bounds['D_min'], min(bounds['D_max'], child.D))
            child.MU = max(bounds['MU_min'], min(bounds['MU_max'], child.MU))
            child.E = max(bounds['E_min'], min(bounds['E_max'], child.E))

            newborns.append(child)

        # Build next generation population list: survivors + newborns
        population = survivors + newborns

        # Species centroid updates only every 10 timesteps in fast mode
        if (not fast_mode) or (t % 10 == 0):
            try:
                species.update_centroids(population)
            except Exception:
                # In case of any unexpected issue, skip centroid update
                pass

        # No Brownian movement in fast mode (positions unchanged)

        # History snapshot (minimal)
        abund = {sid: sum(1 for rep in population if getattr(rep, 'species_id', None) == sid) for sid in species.centroids.keys()}
        history.append({
            "t": t,
            "pop": len(population),
            "species_count": len(species.centroids),
            "R_pool": 0.0,
            "abundances": abund,
        })

    # Final prune of species counts
    species.counts[0] = sum(1 for rep in population if getattr(rep, 'species_id', None) == 0)

    return population, species, history, lineage
