# sim/run.py

from ..models.replicator import Replicator
from ..sim.engine import run


def make_initial_population(size=1, species_id=0):
    """
    Create the initial population of founder replicators.
    
    DETERMINISM:
    - Uses UID counter starting from current value (caller must reset if needed)
    - Spatial coordinates use Python's random module (seeded externally)
    - Trait values use default midpoints from Replicator.bounds()
    
    Args:
        size: number of individuals to create
        species_id: species assignment for all founders (default 0)
    
    Returns:
        list of Replicator instances
    """
    import random
    
    bounds = Replicator.bounds()
    default_traits = {
        'R': (bounds["R_min"] + bounds["R_max"]) / 2,
        'D': (bounds["D_min"] + bounds["D_max"]) / 2,
        'MU': (bounds["MU_min"] + bounds["MU_max"]) / 2,
        'E': (bounds["E_min"] + bounds["E_max"]) / 2,
        'MOB': (bounds["MOB_min"] + bounds["MOB_max"]) / 2,
        'SENSE': (bounds["SENSE_min"] + bounds["SENSE_max"]) / 2,
        'AGG': (bounds["AGG_min"] + bounds["AGG_max"]) / 2,
        'DEF': (bounds["DEF_min"] + bounds["DEF_max"]) / 2,
    }

    pop = []
    for _ in range(size):
        # Each founder gets unique monotonic UID
        uid = Replicator.next_uid()
        
        # Random spatial position
        x = random.random()
        y = random.random()
        
        rep = Replicator(
            R=default_traits['R'],
            D=default_traits['D'],
            MU=default_traits['MU'],
            E=default_traits['E'],
            MOB=default_traits['MOB'],
            SENSE=default_traits['SENSE'],
            AGG=default_traits['AGG'],
            DEF=default_traits['DEF'],
            species_id=species_id,
            uid=uid,
            parent_uid=None,
            birth_t=0,
            death_t=None,
            x=x,
            y=y,
            energy=100.0,  # High starting energy for survival
        )
        pop.append(rep)

    return pop


if __name__ == "__main__":
    # reset UID counter for reproducible main execution
    Replicator.reset_uid_counter(0)

    pop0 = make_initial_population(size=100)
    final_pop, species, hist, lineage = run(
        timesteps=2000,
        init_pop=pop0,
        sigma_frac=0.05,
        seed=42
    )
    print("Final population:", len(final_pop))
    print("Final species:", len(species.centroids))
