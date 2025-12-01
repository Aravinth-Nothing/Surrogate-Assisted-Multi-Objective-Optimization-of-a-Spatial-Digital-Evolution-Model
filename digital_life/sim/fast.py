"""Lightweight fast-mode simulation for surrogate data generation.

Designed to be minimal and fast: no spatial structure, no species, no lineage,
no deep copies. Preserves birth/death/mutation/resource dynamics in a
computationally cheap way.
"""
from typing import Dict
import random
import numpy as np
from ..models.replicator import Replicator


def fast_run(
    timesteps: int,
    init_pop: int,
    sigma_frac: float,
    trait_values: Dict[str, float],
    env_params: Dict[str, float],
    seed: int = 1,
    record_early: bool = False,
) -> Dict:
    """Run the simplified fast simulation.

    Args:
        timesteps: number of timesteps to run
        init_pop: initial population size (int)
        sigma_frac: mutation strength (fraction of trait range)
        trait_values: dict with initial trait values for R, D, MU, E
        env_params: dict with keys: R_replenish (float), loss_rate (float), crowd_capacity (int)
        seed: RNG seed
        record_early: if True, capture population stats at t=5 and t=10

    Returns:
        dict with keys: final_population_size, mean_traits, timesteps, early_features
    """
    # Seed RNGs
    random.seed(seed)
    np.random.seed(seed)

    # Local copies for speed
    R_init = float(trait_values.get('R', 0.1))
    D_init = float(trait_values.get('D', 0.01))
    MU_init = float(trait_values.get('MU', 1e-3))
    E_init = float(trait_values.get('E', 0.5))

    R_replenish = float(env_params.get('R_replenish', 100.0))
    loss_rate = float(env_params.get('loss_rate', 0.0))
    crowd_capacity = int(env_params.get('crowd_capacity', 1000))

    # Trait bounds
    bounds = Replicator.bounds()
    R_min, R_max = bounds['R_min'], bounds['R_max']
    D_min, D_max = bounds['D_min'], bounds['D_max']
    MU_min, MU_max = bounds['MU_min'], bounds['MU_max']
    E_min, E_max = bounds['E_min'], bounds['E_max']

    # Pre-allocate population as lists of trait floats for speed
    # Each individual is represented as a tuple of (R,D,MU,E,energy)
    pop_R = [R_init] * init_pop
    pop_D = [D_init] * init_pop
    pop_MU = [MU_init] * init_pop
    pop_E = [E_init] * init_pop
    pop_energy = [10.0] * init_pop

    # Resource pool
    R_pool = R_replenish * 1.0

    # Early features tracking
    early_features = {}

    # Base reproduction cost (resource units)
    base_cost = 1.0

    for t in range(timesteps):
        n = len(pop_R)
        if n == 0:
            # replenish resources and continue
            R_pool = max(0.0, R_pool + R_replenish - loss_rate * R_pool)
            continue

        # ===== CAPTURE EARLY FEATURES AT t=5 and t=10 =====
        if record_early and t in [5, 10]:
            early_key = f"t_{t}"
            if n > 0:
                mean_R = float(np.mean(pop_R))
                mean_D = float(np.mean(pop_D))
                mean_MU = float(np.mean(pop_MU))
                mean_E = float(np.mean(pop_E))
            else:
                mean_R = mean_D = mean_MU = mean_E = 0.0
            
            early_features[early_key] = {
                "pop": n,
                "mean_R": mean_R,
                "mean_D": mean_D,
                "mean_MU": mean_MU,
                "mean_E": mean_E,
            }

        # Crowd modifier
        crowd_mod = max(0.0, 1.0 - float(n) / float(crowd_capacity))

        # Resource modifier: simple scaling of R_pool per-capita
        per_capita_resource = R_pool / max(1.0, n)
        resource_mod = min(1.0, per_capita_resource / 10.0)

        # Compute birth probabilities and death probabilities
        births_idx = []
        deaths_idx = []

        # Local references for speed
        local_pop_R = pop_R
        local_pop_D = pop_D
        local_pop_MU = pop_MU
        local_pop_E = pop_E
        local_pop_energy = pop_energy

        for i in range(n):
            R_i = local_pop_R[i]
            D_i = local_pop_D[i]
            E_i = local_pop_E[i]

            # birth prob
            p_birth = R_i * crowd_mod * resource_mod
            if random.random() < p_birth:
                births_idx.append(i)

            # starvation penalty when resource per capita is low
            starvation_penalty = 0.0
            if per_capita_resource < 0.5:
                starvation_penalty = (0.5 - per_capita_resource) * 0.1

            p_death = D_i + starvation_penalty
            if random.random() < p_death:
                deaths_idx.append(i)

        # Process deaths: remove by creating new lists
        if deaths_idx:
            deaths_set = set(deaths_idx)
            pop_R = [local_pop_R[i] for i in range(n) if i not in deaths_set]
            pop_D = [local_pop_D[i] for i in range(n) if i not in deaths_set]
            pop_MU = [local_pop_MU[i] for i in range(n) if i not in deaths_set]
            pop_E = [local_pop_E[i] for i in range(n) if i not in deaths_set]
            pop_energy = [local_pop_energy[i] for i in range(n) if i not in deaths_set]
        else:
            # no deaths
            pop_R = local_pop_R
            pop_D = local_pop_D
            pop_MU = local_pop_MU
            pop_E = local_pop_E
            pop_energy = local_pop_energy

        # Process births: for each birth, attempt to consume resource and create child
        n_after_death = len(pop_R)
        if births_idx and R_pool > 0.0:
            # cap newborns if resource insufficient
            newborns = []
            for parent_idx in births_idx:
                # compute cost scaled by parent's efficiency
                parent_E = trait_values.get('E', E_init) if parent_idx >= n_after_death else pop_E[parent_idx]
                birth_cost = base_cost / max(1e-6, parent_E)
                if R_pool >= birth_cost:
                    R_pool -= birth_cost
                    # create child traits based on parent (or random if parent_idx out of bounds)
                    if parent_idx < n_after_death:
                        pR = pop_R[parent_idx]
                        pD = pop_D[parent_idx]
                        pMU = pop_MU[parent_idx]
                        pE = pop_E[parent_idx]
                    else:
                        pR, pD, pMU, pE = R_init, D_init, MU_init, E_init

                    # Mutation: gaussian perturbation scaled by sigma_frac and trait range
                    # R
                    child_R = pR + np.random.normal(0, sigma_frac * (R_max - R_min))
                    child_R = max(R_min, min(R_max, child_R))
                    # D
                    child_D = pD + np.random.normal(0, sigma_frac * (D_max - D_min))
                    child_D = max(D_min, min(D_max, child_D))
                    # MU
                    child_MU = pMU + np.random.normal(0, sigma_frac * (MU_max - MU_min))
                    child_MU = max(MU_min, min(MU_max, child_MU))
                    # E
                    child_E = pE + np.random.normal(0, sigma_frac * (E_max - E_min))
                    child_E = max(E_min, min(E_max, child_E))

                    newborns.append((child_R, child_D, child_MU, child_E, 10.0))
                # else not enough resource for this birth

            # Append newborns
            if newborns:
                for (cR, cD, cMU, cE, cEn) in newborns:
                    pop_R.append(cR)
                    pop_D.append(cD)
                    pop_MU.append(cMU)
                    pop_E.append(cE)
                    pop_energy.append(cEn)

        # Resource replenishment at end of timestep
        R_pool = max(0.0, R_pool + R_replenish - loss_rate * R_pool)

        # Enforce small population cap for fast mode speed
        cap = 10000
        if len(pop_R) > cap:
            # random cull to cap
            keep_idx = np.random.choice(len(pop_R), cap, replace=False)
            pop_R = [pop_R[i] for i in keep_idx]
            pop_D = [pop_D[i] for i in keep_idx]
            pop_MU = [pop_MU[i] for i in keep_idx]
            pop_E = [pop_E[i] for i in keep_idx]
            pop_energy = [pop_energy[i] for i in keep_idx]

    # Final summary
    final_population_size = len(pop_R)
    if final_population_size > 0:
        mean_R = float(np.mean(pop_R))
        mean_D = float(np.mean(pop_D))
        mean_MU = float(np.mean(pop_MU))
        mean_E = float(np.mean(pop_E))
    else:
        mean_R = mean_D = mean_MU = mean_E = 0.0

    return {
        "final_population_size": final_population_size,
        "mean_traits": {"R": mean_R, "D": mean_D, "MU": mean_MU, "E": mean_E},
        "timesteps": timesteps,
        "early_features": early_features,
    }
