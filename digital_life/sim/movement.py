"""
movement.py — Trait-driven spatial movement and helpers.

Provides a `move` function that is backwards-compatible: called as
    move(rep, rng, step_size=0.02)
it performs simple Brownian motion. When called with population and env
it will apply trait-driven movement using MOB, SENSE, AGG, DEF and
resource gradients from the environment's ResourceGrid.
"""

import math


def move(rep, rng, *args, **kwargs):
    """
    Move a replicator. Backwards-compatible interface:
        move(rep, rng, step_size=0.02)

    Enhanced interface (used by `lifecycle`):
        move(rep, rng, population=population, env=env, step_size=0.02, num_patches=5)

    When `population` and `env` are provided, movement is trait-driven:
        - senses local resources via `env.resource_grid`
        - avoids crowding and strong aggressive neighbors
        - moves by magnitude ~ MOB plus jitter
        - subtracts movement energy cost from `rep.energy` via `env.movement_cost_per_unit`
    """

    # Parse positional/kw args for backward compat
    step_size = kwargs.get("step_size", None)
    population = kwargs.get("population", None)
    env = kwargs.get("env", None)
    num_patches = kwargs.get("num_patches", None)

    # Support legacy call: move(rep, rng, step_size)
    if step_size is None and len(args) >= 1:
        step_size = args[0]

    if step_size is None:
        step_size = 0.02

    # If no population or env provided, fallback to Brownian motion
    if population is None or env is None:
        dx = rng.gauss(0, step_size)
        dy = rng.gauss(0, step_size)
        rep.x = max(0.0, min(1.0, rep.x + dx))
        rep.y = max(0.0, min(1.0, rep.y + dy))
        return

    # Trait-driven movement
    # 1) Resource attraction vector
    try:
        rx, ry = env.resource_grid.get_local_resource_vector(rep.x, rep.y, radius=rep.SENSE)
    except Exception:
        rx, ry = 0.0, 0.0

    # 2) Crowding repulsion: compute center of mass of nearby individuals
    neighs = []
    for other in population:
        if other is rep:
            continue
        dxo = other.x - rep.x
        dyo = other.y - rep.y
        dist = math.hypot(dxo, dyo)
        if dist <= rep.SENSE and dist > 1e-12:
            neighs.append((other, dxo, dyo, dist))

    # crowding vector (repel from local center)
    crowd_x = 0.0
    crowd_y = 0.0
    if neighs:
        # center of mass
        cx = sum(o.x for (o, _, _, _) in neighs) / len(neighs)
        cy = sum(o.y for (o, _, _, _) in neighs) / len(neighs)
        crowd_x = rep.x - cx
        crowd_y = rep.y - cy

    # 3) Threat vector: repel from stronger aggressive neighbors
    threat_x = 0.0
    threat_y = 0.0
    for (other, dxo, dyo, dist) in neighs:
        if getattr(other, "AGG", 0.0) > getattr(rep, "AGG", 0.0):
            # weighted by aggressor strength and inverse distance
            weight = max(0.0, other.AGG - rep.AGG) / (dist + 1e-6)
            threat_x += -dxo * weight
            threat_y += -dyo * weight

    # Aggregate vectors with weights
    # Resource attraction should be positive; crowding and threat repel
    vx = 0.0
    vy = 0.0

    vx += rx * 1.0
    vy += ry * 1.0

    vx += crowd_x * 0.5
    vy += crowd_y * 0.5

    vx += threat_x * 1.0
    vy += threat_y * 1.0

    # Add jitter
    vx += rng.gauss(0, step_size)
    vy += rng.gauss(0, step_size)

    # Normalize vector and scale by MOB
    norm = math.hypot(vx, vy)
    if norm > 1e-12:
        ux = vx / norm
        uy = vy / norm
        move_dist = rep.MOB * (0.5 + rng.random() * 0.5)  # some stochasticity
        dx = ux * move_dist
        dy = uy * move_dist
    else:
        # fallback small random step
        dx = rng.gauss(0, step_size) * rep.MOB
        dy = rng.gauss(0, step_size) * rep.MOB

    # Apply movement and clamp
    new_x = max(0.0, min(1.0, rep.x + dx))
    new_y = max(0.0, min(1.0, rep.y + dy))

    # Movement cost proportional to movement distance
    moved_dist = math.hypot(new_x - rep.x, new_y - rep.y)
    move_cost = getattr(env, "movement_cost_per_unit", 0.5) * moved_dist
    rep.energy = getattr(rep, "energy", 0.0) - move_cost

    rep.x = new_x
    rep.y = new_y


def assign_patch_from_xy(rep, num_patches=5):
    """
    Assign patch_id based on (x, y) position.

    Uses horizontal stripe layout:
    - Divide world into num_patches horizontal stripes
    - Each stripe is [y_min, y_max)
    - patch_id = floor(y * num_patches)

    Args:
        rep: Replicator object
        num_patches: number of patches (default 5)

    Returns:
        new patch_id (also sets rep.patch_id)
    """
    stripe_height = 1.0 / num_patches
    patch_id = int(rep.y / stripe_height)
    patch_id = min(patch_id, num_patches - 1)  # handle edge case y=1.0
    rep.patch_id = patch_id
    return patch_id
