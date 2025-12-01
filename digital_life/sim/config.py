from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class SimulationConfig:
    """Configuration for a single simulation run.
    
    Args:
        timesteps: number of simulation steps to run
        init_pop: initial population size
        sigma_frac: mutation strength (fraction of trait range)
        patch_params: list of dicts with patch configuration (e.g., {"R_replenish": 100})
        trait_values: dict mapping trait names to initial values (e.g., {"R": 0.12, "D": 0.03, ...})
        movement_params: dict with movement configuration (optional, for API completeness)
    """
    timesteps: int
    init_pop: int
    sigma_frac: float
    patch_params: List[Dict[str, Any]]
    trait_values: Dict[str, float]
    movement_params: Dict[str, Any] = field(default_factory=dict)
