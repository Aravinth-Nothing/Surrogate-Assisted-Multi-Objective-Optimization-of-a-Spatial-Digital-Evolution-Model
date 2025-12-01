# sim/lifecycle.py

from copy import deepcopy
from ..models.replicator import Replicator as _Rep


def timestep(population, species, envs, rng, sigma_frac, t, migration_rate, num_patches):
    """
    Executes one timestep of evolutionary dynamics:
        - starvation + baseline death
        - reproduction (resource-limited)
        - mutation
        - species assignment
        - centroid updating & pruning
        - migration (spatial)

    Returns:
        (new_population, births_count)
    """

    # Get environments by patch
    # (envs is a dict: patch_id -> Environment)

    # Compute per-patch population sizes
    pop_by_patch = {}
    for rep in population:
        if rep.patch_id not in pop_by_patch:
            pop_by_patch[rep.patch_id] = 0
        pop_by_patch[rep.patch_id] += 1

    # Compute per-patch resource per capita
    R_per_capita_by_patch = {}
    for pid, env in envs.items():
        patch_size = pop_by_patch.get(pid, 0)
        R_per_capita_by_patch[pid] = env.R_pool / max(1, patch_size)

    # ============================================================
    # 1. MOVEMENT PHASE (Trait-driven movement)
    # ============================================================
    from ..sim.movement import move, assign_patch_from_xy

    for rep in population:
        env = envs.get(rep.patch_id)
        # Apply trait-driven movement when env and population are available
        move(rep, rng, population=population, env=env, step_size=0.02, num_patches=num_patches)

        # Detect patch changes (migration events)
        old_patch = rep.patch_id
        new_patch = assign_patch_from_xy(rep, num_patches)

    # Recompute per-patch populations after movement
    pop_by_patch = {}
    for rep in population:
        if rep.patch_id not in pop_by_patch:
            pop_by_patch[rep.patch_id] = 0
        pop_by_patch[rep.patch_id] += 1

    # Recompute per-patch resource per capita
    R_per_capita_by_patch = {}
    for pid, env in envs.items():
        patch_size = pop_by_patch.get(pid, 0)
        R_per_capita_by_patch[pid] = env.R_pool / max(1, patch_size)

    # ============================================================
    # 2. HARVEST + METABOLISM + INTERACTIONS
    # ============================================================
    survivors = []
    births = 0

    # Interaction bookkeeping: mark dead uids to avoid double processing
    dead_uids = set()

    for rep in population:
        env = envs[rep.patch_id]

        # Harvest local resources into energy
        try:
            # request scaled by efficiency
            request = max(0.0, 1.0 * rep.E)
            gained = env.harvest_from_cell(rep.x, rep.y, request)
            rep.energy = getattr(rep, "energy", 0.0) + gained
        except Exception:
            pass

    # Simple local interactions (predation/parasitism)
    for attacker in list(population):
        if attacker.uid in dead_uids:
            continue
        if attacker.AGG <= 0.0:
            continue
        # only aggressive individuals above a high threshold actively attack
        # (raised to 0.6 to prevent early population collapse from predation)
        if attacker.AGG < 0.6:
            continue

        # find neighbors within sense radius
        targets = []
        for other in population:
            if other is attacker or other.uid in dead_uids:
                continue
            dx = other.x - attacker.x
            dy = other.y - attacker.y
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= attacker.SENSE:
                targets.append(other)

        if not targets:
            continue

        # choose a random target
        target = rng.choice(targets)

        # success probability
        a = max(0.0, attacker.AGG)
        d = max(0.0, target.DEF)
        p_success = 0.0
        if a + d > 0:
            p_success = a / (a + d)

        if rng.random() < p_success:
            # successful attack: transfer some energy and kill target
            gained = getattr(target, "energy", 0.0) * 0.5
            attacker.energy = getattr(attacker, "energy", 0.0) + gained
            # mark target as dead
            target.death_t = t
            dead_uids.add(target.uid)
            try:
                species.counts[target.species_id] -= 1
            except Exception:
                pass
            species._last_dead_this_step.append(target)

    # Apply metabolic cost and filter deaths (starvation or baseline death)
    for rep in population:
        # skip already killed by interaction
        if rep.uid in dead_uids:
            continue

        env = envs[rep.patch_id]

        # Base metabolic cost
        mcost = getattr(env, "metabolic_base_cost", 0.1)
        rep.energy = getattr(rep, "energy", 0.0) - mcost

        # Starvation + baseline death
        R_per_capita = R_per_capita_by_patch[rep.patch_id]
        starv = env.starvation(R_per_capita)
        p_death = max(0.0, min(1.0, rep.D + starv))

        if rep.energy <= 0 or rng.random() < p_death:
            rep.death_t = t
            try:
                species.counts[rep.species_id] -= 1
            except Exception:
                pass
            species._last_dead_this_step.append(rep)
            continue

        survivors.append(rep)

    population = survivors

    # Update per-patch populations after death
    pop_by_patch = {}
    for rep in population:
        if rep.patch_id not in pop_by_patch:
            pop_by_patch[rep.patch_id] = 0
        pop_by_patch[rep.patch_id] += 1

    # Recompute per-patch resource per capita
    R_per_capita_by_patch = {}
    for pid, env in envs.items():
        patch_size = pop_by_patch.get(pid, 0)
        R_per_capita_by_patch[pid] = env.R_pool / max(1, patch_size)

    # ============================================================
    # 3. REPLICATION PHASE (energy-based reproduction)
    newborns = []

    for parent in population:
        env = envs[parent.patch_id]
        patch_size = pop_by_patch.get(parent.patch_id, 0)
        R_per_capita = R_per_capita_by_patch[parent.patch_id]

        crowd_mod = env.crowding(patch_size)

        p_rep = parent.R * crowd_mod * env.resource_modifier(R_per_capita)
        p_rep = max(0.0, min(1.0, p_rep))

        if rng.random() < p_rep:
            cost = env.birth_cost(parent)
            # reproduction consumes parent's energy instead of env.R_pool
            if getattr(parent, "energy", 0.0) >= cost:
                parent.energy = parent.energy - cost

                # --- CREATE CHILD SAFELY ---
                child = deepcopy(parent)
                child.uid = _Rep.next_uid()         # << deterministic unique UID
                child.parent_uid = parent.uid
                child.birth_t = t
                child.death_t = None
                child.patch_id = parent.patch_id    # inherits parent's patch (before migration)

                # Child inherits parent's location with small Gaussian jitter
                child.x = max(0.0, min(1.0, parent.x + rng.gauss(0, 0.02)))
                child.y = max(0.0, min(1.0, parent.y + rng.gauss(0, 0.02)))

                # Child initial energy: split remaining energy
                child.energy = parent.energy * 0.5
                parent.energy = parent.energy * 0.5

                # mutation
                if rng.random() < child.MU:
                    child.mutate(env.bounds, sigma_frac, rng)
                    child.species_id = None

                # species assignment
                species.assign(child)

                newborns.append(child)
                births += 1

    # ============================================================
    # 4. APPLY NEWBORNS
    population = population + newborns

    # ============================================================
    # 5. UPDATE CENTROIDS + PRUNE EXTINCT SPECIES
    # ============================================================
    species.update_centroids(population)
    species.prune()

    return population, births
