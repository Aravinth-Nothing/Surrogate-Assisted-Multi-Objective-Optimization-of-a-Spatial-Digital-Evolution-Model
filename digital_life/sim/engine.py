# sim/engine.py

import random
from copy import deepcopy
from ..models.environment import Environment
from ..models.species import SpeciesTable
from ..models.replicator import Replicator
from .lifecycle import timestep


def run(timesteps, init_pop, sigma_frac=0.05, seed=1, num_patches=5, migration_rate=0.01, record_founders=True, patch_configs=None, record_spatial=False, spatial_history=None, record_early=False):
    """
    Run a full evolutionary simulation with spatial structure.

    Args:
        timesteps: number of simulation steps
        init_pop: initial population
        sigma_frac: mutation strength
        seed: random seed
        num_patches: number of spatial patches
        migration_rate: per-capita migration probability
        record_founders: whether to log founder entries
        patch_configs: dict mapping patch_id to Environment kwargs
                      e.g., {0: {"R_replenish": 50}, 1: {"R_replenish": 200}}
                      If None, all patches use default Environment values.
        record_spatial: if True, record per-timestep spatial states to spatial_history
        spatial_history: list to store spatial frames (required if record_spatial=True)
        record_early: if True, capture early dynamic features at t=5 and t=10

    Returns:
        final_population
        species_table
        history (per timestep ecosystem summary)
        lineage_log (all births + all deaths exactly once)
        early_features (dict with keys for t=5 and t=10, or empty dict if not recorded)

    Example:
        patch_configs = {
            0: {"R_replenish": 50,  "starvation_scale": 0.2},   # dry island
            1: {"R_replenish": 200, "starvation_scale": 0.8},   # lush island
            2: {"loss_rate": 0.05},                             # decaying island
            3: {"crowd_capacity": 500},                         # crowded island
            4: {"R_replenish": 120, "loss_rate": 0.02},         # balanced island
        }
        final_pop, species, history, lineage, early = run(
            timesteps=500,
            init_pop=init_pop,
            patch_configs=patch_configs,
            record_spatial=True,
            spatial_history=[],
            record_early=True
        )
    """

    # NOTE: UID counter is NOT reset here to allow
    # sequential population creation in notebooks.
    # Call Replicator.reset_uid_counter() explicitly before creating populations.

    rng = random.Random(seed)
    
    # Create environments with optional per-patch configurations
    if patch_configs is None:
        patch_configs = {pid: {} for pid in range(num_patches)}
    
    envs = {
        pid: Environment(**patch_configs.get(pid, {}))
        for pid in range(num_patches)
    }

    # Initialize species table with species 0
    species = SpeciesTable(radius=0.03)

    for rep in init_pop:
        rep.species_id = 0
        rep.patch_id = rng.randint(0, num_patches - 1)

    # centroid is deep copy of founder
    species.centroids[0] = deepcopy(init_pop[0])
    species.centroids[0].uid = None
    species.counts[0] = len(init_pop)

    species._last_dead_this_step = []

    population = init_pop
    history = []
    lineage_log = []
    lineage_by_uid = {}  # Map UID -> lineage entry for easy updates
    early_features = {}  # Store early snapshots at t=5 and t=10

    # Log founders at t=0 (before simulation loop)
    if record_founders:
        for rep in init_pop:
            entry = {
                "uid": rep.uid,
                "parent_uid": rep.parent_uid,
                "birth_t": rep.birth_t,
                "death_t": rep.death_t,
                "species_id": rep.species_id,
                "patch_id": rep.patch_id,
                "R": rep.R,
                "D": rep.D,
                "MU": rep.MU,
                "E": rep.E,
            }
            lineage_log.append(entry)
            lineage_by_uid[rep.uid] = entry

    # Simulation loop
    for t in range(timesteps):

        species._last_dead_this_step = []

        for env in envs.values():
            env.update(t)

        population, births = timestep(
            population=population,
            species=species,
            envs=envs,
            rng=rng,
            sigma_frac=sigma_frac,
            t=t,
            migration_rate=migration_rate,
            num_patches=num_patches
        )

        # ===== CAPTURE EARLY FEATURES AT t=5 and t=10 =====
        if record_early and t in [5, 10]:
            early_key = f"t_{t}"
            pop_size = len(population)
            
            # Compute population-level stats: O(N)
            if pop_size > 0:
                mean_R = sum(rep.R for rep in population) / pop_size
                mean_D = sum(rep.D for rep in population) / pop_size
                mean_MU = sum(rep.MU for rep in population) / pop_size
                mean_E = sum(rep.E for rep in population) / pop_size
            else:
                mean_R = mean_D = mean_MU = mean_E = 0.0
            
            # Per-patch counts: O(N)
            patch_counts = {}
            for pid in range(num_patches):
                patch_counts[pid] = sum(1 for rep in population if rep.patch_id == pid)
            
            # Store snapshot
            early_features[early_key] = {
                "pop": pop_size,
                "species_count": len(species.centroids),
                "mean_R": mean_R,
                "mean_D": mean_D,
                "mean_MU": mean_MU,
                "mean_E": mean_E,
                "patch_counts": patch_counts,
            }

        # OPTIONAL: Record spatial state for animation
        if record_spatial and spatial_history is not None:
            from ..animation.capture import record_frame
            record_frame(spatial_history, t, population)

        # Birth logging (only for individuals not yet logged)
        for rep in population:
            if rep.uid not in lineage_by_uid:
                entry = {
                    "uid": rep.uid,
                    "parent_uid": rep.parent_uid,
                    "birth_t": rep.birth_t,
                    "death_t": rep.death_t,
                    "species_id": rep.species_id,
                    "patch_id": rep.patch_id,
                    "R": rep.R,
                    "D": rep.D,
                    "MU": rep.MU,
                    "E": rep.E,
                }
                lineage_log.append(entry)
                lineage_by_uid[rep.uid] = entry

        # Death logging: update existing entries with death time
        for rep in species._last_dead_this_step:
            if rep.uid in lineage_by_uid:
                # Update existing entry
                lineage_by_uid[rep.uid]["death_t"] = rep.death_t
            else:
                # Should not happen, but log as new entry just in case
                entry = {
                    "uid": rep.uid,
                    "parent_uid": rep.parent_uid,
                    "birth_t": rep.birth_t,
                    "death_t": rep.death_t,
                    "species_id": rep.species_id,
                    "patch_id": rep.patch_id,
                    "R": rep.R,
                    "D": rep.D,
                    "MU": rep.MU,
                    "E": rep.E,
                }
                lineage_log.append(entry)
                lineage_by_uid[rep.uid] = entry

        # History snapshot
        abund = {sid: species.counts.get(sid, 0)
                 for sid in species.centroids.keys()}
        total_R_pool = sum(env.R_pool for env in envs.values())

        history.append({
            "t": t,
            "pop": len(population),
            "species_count": len(species.centroids),
            "R_pool": total_R_pool,
            "abundances": abund,
        })

    return population, species, history, lineage_log, early_features
