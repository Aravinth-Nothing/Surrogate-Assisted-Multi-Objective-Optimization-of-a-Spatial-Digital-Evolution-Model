# models/replicator.py

from dataclasses import dataclass


@dataclass
class Replicator:
    """
    Core evolutionary agent. Each replicator has four evolvable traits:

        R  = replication rate (prob. of reproducing each timestep)
        D  = death rate       (baseline probability of death)
        MU = mutation rate    (prob. of mutating when born)
        E  = efficiency       (affects resource cost of reproduction)

    Lineage fields:
        uid        = globally unique identifier
        parent_uid = UID of parent (None if founder)
        birth_t    = timestep of birth
        death_t    = timestep of death (None if alive)
    
    Spatial fields:
        x         = x-coordinate in [0, 1]
        y         = y-coordinate in [0, 1]
        patch_id  = current patch based on (x, y)
    """
    R: float
    D: float
    MU: float
    E: float
    species_id: int
    uid: int
    parent_uid: int = None
    birth_t: int = None
    death_t: int = None
    patch_id: int = 0
    x: float = 0.5
    y: float = 0.5
    # New evolving spatial / interaction traits
    MOB: float = 0.02    # movement step size
    SENSE: float = 0.05  # sensing radius
    AGG: float = 0.10    # aggression tendency
    DEF: float = 0.10    # defense effectiveness

    # Energy for metabolism, movement, reproduction, and interactions
    energy: float = 10.0

    # ------------------------------------------------------------
    # CLASS-LEVEL UID GENERATOR (guarantees uniqueness)
    # ------------------------------------------------------------
    _uid_counter = 0   # shared among all replicators

    @classmethod
    def next_uid(cls):
        """
        Produce a globally unique integer UID for every replicator.
        No collisions, no randomness, monotonic sequence.
        """
        cls._uid_counter += 1
        return cls._uid_counter

    @classmethod
    def reset_uid_counter(cls, start=0):
        """
        Reset UID counter (used when running many simulations
        inside a single Python session such as a Jupyter notebook).
        """
        cls._uid_counter = start

    # ------------------------------------------------------------
    # TRAIT LIMITS
    # ------------------------------------------------------------
    @staticmethod
    def bounds():
        """
        Trait bounds used across the simulation.
        """
        return {
            "R_min": 0.01,  "R_max": 0.20,
            "D_min": 0.005, "D_max": 0.10,
            "MU_min": 1e-4, "MU_max": 1e-2,
            "E_min": 0.10,  "E_max": 1.00,
            # Spatial / interaction traits
            "MOB_min": 0.005, "MOB_max": 0.08,
            "SENSE_min": 0.01, "SENSE_max": 0.20,
            "AGG_min": 0.0,   "AGG_max": 1.0,
            "DEF_min": 0.0,   "DEF_max": 1.0,
        }

    # ------------------------------------------------------------
    # MUTATION OPERATOR
    # ------------------------------------------------------------
    def mutate(self, bounds, sigma_frac, rng):
        """
        Gaussian mutation on each trait. Mutation is trait-wise:
            trait += Normal(0, sigma_frac * trait_range)
        All traits are clamped to allowed bounds.
        """

        def clamp(x, lo, hi):
            return max(lo, min(hi, x))

        # R
        R_range = bounds["R_max"] - bounds["R_min"]
        self.R = clamp(
            self.R + rng.gauss(0, sigma_frac * R_range),
            bounds["R_min"], bounds["R_max"],
        )

        # D
        D_range = bounds["D_max"] - bounds["D_min"]
        self.D = clamp(
            self.D + rng.gauss(0, sigma_frac * D_range),
            bounds["D_min"], bounds["D_max"],
        )

        # MU
        MU_range = bounds["MU_max"] - bounds["MU_min"]
        self.MU = clamp(
            self.MU + rng.gauss(0, sigma_frac * MU_range),
            bounds["MU_min"], bounds["MU_max"],
        )

        # E
        E_range = bounds["E_max"] - bounds["E_min"]
        self.E = clamp(
            self.E + rng.gauss(0, sigma_frac * E_range),
            bounds["E_min"], bounds["E_max"],
        )

        # MOB
        MOB_range = bounds["MOB_max"] - bounds["MOB_min"]
        self.MOB = clamp(
            self.MOB + rng.gauss(0, sigma_frac * MOB_range),
            bounds["MOB_min"], bounds["MOB_max"],
        )

        # SENSE
        SENSE_range = bounds["SENSE_max"] - bounds["SENSE_min"]
        self.SENSE = clamp(
            self.SENSE + rng.gauss(0, sigma_frac * SENSE_range),
            bounds["SENSE_min"], bounds["SENSE_max"],
        )

        # AGG
        AGG_range = bounds["AGG_max"] - bounds["AGG_min"]
        self.AGG = clamp(
            self.AGG + rng.gauss(0, sigma_frac * AGG_range),
            bounds["AGG_min"], bounds["AGG_max"],
        )

        # DEF
        DEF_range = bounds["DEF_max"] - bounds["DEF_min"]
        self.DEF = clamp(
            self.DEF + rng.gauss(0, sigma_frac * DEF_range),
            bounds["DEF_min"], bounds["DEF_max"],
        )
