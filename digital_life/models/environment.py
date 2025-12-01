# models/environment.py

from dataclasses import dataclass

@dataclass
class Environment:
    """
    Resource-based environment with crowding and starvation effects.
    Compatible with lifecycle.py and engine.py.
    """

    # Resource pool
    R_pool: float = 50_000.0  # Much higher initial resource pool
    R_replenish: float = 500.0  # Aggressive replenishment to sustain population
    loss_rate: float = 0.0   # fraction lost each timestep

    # Crowding parameter
    crowd_capacity: int = 1000   # used in (1 - n/capacity)

    # Starvation parameters
    starvation_threshold: float = 5.0  # Much higher threshold before starvation kicks in
    starvation_scale: float = 0.1  # Reduced death penalty from starvation

    # Cost of birth (base_cost / E)
    base_cost: float = 1.0

    # Trait bounds reference (Replicator owns the official bounds)
    bounds: dict = None
    
    # 2D Spatial layout
    num_patches: int = 5
    patch_layout: str = "horizontal_stripes"  # "horizontal_stripes" or "grid"

    def __post_init__(self):
        # Late import avoids circular references
        from .replicator import Replicator
        if self.bounds is None:
            self.bounds = Replicator.bounds()
        # Initialize local 2D resource grid for this environment (patch)
        from .resource_grid import ResourceGrid
        self.resource_grid = ResourceGrid()

        # Metabolic & movement energy cost parameters
        self.metabolic_base_cost = 0.01  # Very low baseline cost to prevent starvation
        self.movement_cost_per_unit = 0.05  # Low movement cost to encourage exploration

    # ========================================================
    # 2D SPATIAL HELPERS
    # ========================================================
    
    def patch_for_xy(self, x, y):
        """
        Determine patch_id from (x, y) coordinates.
        
        Uses horizontal stripe layout:
        - num_patches equal-height stripes
        - patch_id = floor(y * num_patches)
        
        Args:
            x: x-coordinate [0, 1]
            y: y-coordinate [0, 1]
        
        Returns:
            patch_id in [0, num_patches-1]
        """
        stripe_height = 1.0 / self.num_patches
        patch_id = int(y / stripe_height)
        return min(patch_id, self.num_patches - 1)

    # ------------------------------------------------------------
    # 1) Environment Update
    # ------------------------------------------------------------
    def update(self, t):
        """Replenish & apply decay at each timestep."""
        self.R_pool += self.R_replenish
        if self.loss_rate > 0:
            self.R_pool *= (1 - self.loss_rate)
        if self.R_pool < 0:
            self.R_pool = 0.0

        # Update the spatial resource grid as well
        try:
            self.resource_grid.update()
        except Exception:
            # if resource_grid missing or broken, ignore to preserve backward compatibility
            pass

    # ------------------------------------------------------------
    # 2) Starvation Modifier
    # ------------------------------------------------------------
    def starvation(self, rpc):
        """
        rpc = R_pool / pop_size
        Returns additional death probability in [0, starvation_scale].
        """
        if rpc >= self.starvation_threshold:
            return 0.0

        frac = 1 - (rpc / max(1e-12, self.starvation_threshold))
        return self.starvation_scale * max(0.0, min(1.0, frac))

    # ------------------------------------------------------------
    # 3) Crowding Modifier
    # ------------------------------------------------------------
    def crowding(self, pop_size):
        """
        Returns multiplier in [0,1] for replication probability.
        = max(0, 1 - n/capacity)
        """
        if pop_size <= 0:
            return 1.0
        mod = 1 - (pop_size / max(1, self.crowd_capacity))
        return max(0.0, min(1.0, mod))

    # ------------------------------------------------------------
    # 4) Resource Modifier
    # ------------------------------------------------------------
    def resource_modifier(self, rpc):
        """
        Reduction in replication probability based on resource scarcity.
        = min(1, rpc / base_cost)
        """
        if self.base_cost <= 0:
            return 1.0
        return max(0.0, min(1.0, rpc / self.base_cost))

    # ------------------------------------------------------------
    # 5) Birth Cost
    # ------------------------------------------------------------
    def birth_cost(self, rep):
        """
        Cost = base_cost / E (more efficient => cheaper reproduction)
        """
        eff = max(rep.E, 1e-9)
        return self.base_cost / eff

    def harvest_from_cell(self, x, y, amount):
        """Harvest `amount` from the local resource grid at continuous coords (x,y).
        Returns the amount actually taken.
        """
        try:
            return self.resource_grid.harvest(x, y, amount)
        except Exception:
            # Fallback: deduct from R_pool evenly if resource grid missing
            taken = min(self.R_pool, amount)
            self.R_pool -= taken
            return taken
