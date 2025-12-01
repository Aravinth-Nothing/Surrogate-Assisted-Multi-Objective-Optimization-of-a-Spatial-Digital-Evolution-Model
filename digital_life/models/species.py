# models/species.py

from dataclasses import dataclass, field
from copy import deepcopy
from math import sqrt

@dataclass
class SpeciesTable:
    radius: float = 0.05
    next_species_id: int = 1
    centroids: dict = field(default_factory=dict)   # sid -> Replicator (centroid, uid ignored)
    counts: dict = field(default_factory=dict)      # sid -> int

    def _norm_dist(self, rep, centroid, bounds):
        def norm(val, mn, mx): return (val - mn) / (mx - mn)
        r1 = norm(rep.R,  bounds["R_min"],  bounds["R_max"])
        r2 = norm(centroid.R, bounds["R_min"], bounds["R_max"])
        d1 = norm(rep.D,  bounds["D_min"],  bounds["D_max"])
        d2 = norm(centroid.D, bounds["D_min"], bounds["D_max"])
        m1 = norm(rep.MU, bounds["MU_min"], bounds["MU_max"])
        m2 = norm(centroid.MU, bounds["MU_min"], bounds["MU_max"])
        e1 = norm(rep.E,  bounds["E_min"],  bounds["E_max"])
        e2 = norm(centroid.E, bounds["E_min"], bounds["E_max"])
        return sqrt((r1-r2)**2 + (d1-d2)**2 + (m1-m2)**2 + (e1-e2)**2)

    def assign(self, rep, env_bounds=None, rng=None):
        """
        Assign rep.species_id. Maintain counts. Centroids are never references
        to live population objects (always deep copies).
        """
        if env_bounds is None:
            from .replicator import Replicator
            env_bounds = Replicator.bounds()

        # If no species exist -> create species 0
        if not self.centroids:
            rep.species_id = 0
            # store a deep copy as centroid (uid not relevant)
            self.centroids[0] = deepcopy(rep)
            self.centroids[0].uid = None
            self.counts[0] = 1
            self.next_species_id = 1
            return

        # find nearest centroid
        best_sid = None
        best_dist = float("inf")
        for sid, ctr in self.centroids.items():
            d = self._norm_dist(rep, ctr, env_bounds)
            if d < best_dist:
                best_dist = d
                best_sid = sid

        if best_dist <= self.radius:
            rep.species_id = best_sid
            self.counts[best_sid] = self.counts.get(best_sid, 0) + 1
            return

        # new species
        new_sid = self.next_species_id
        rep.species_id = new_sid
        self.centroids[new_sid] = deepcopy(rep)
        self.centroids[new_sid].uid = None
        self.counts[new_sid] = 1
        self.next_species_id += 1

    def update_centroids(self, population):
        """
        Recompute centroids from scratch and replace centroid objects with fresh deep copies.
        This avoids aliasing between centroid objects and living replicators.
        """
        from collections import defaultdict
        buckets = defaultdict(list)
        for rep in population:
            # only consider members with assigned species_id
            sid = rep.species_id
            if sid is None:
                continue
            buckets[sid].append(rep)

        # For each species with members compute mean and replace centroid with a NEW object
        for sid, members in buckets.items():
            if not members:
                continue
            mean_R  = sum(r.R  for r in members) / len(members)
            mean_D  = sum(r.D  for r in members) / len(members)
            mean_MU = sum(r.MU for r in members) / len(members)
            mean_E  = sum(r.E  for r in members) / len(members)

            # create a fresh centroid replicator (uid None)
            from .replicator import Replicator
            ctr = Replicator(R=mean_R, D=mean_D, MU=mean_MU, E=mean_E,
                              species_id=sid, uid=None, parent_uid=None, birth_t=None, death_t=None)
            self.centroids[sid] = ctr

    def prune(self):
        dead = [sid for sid, c in list(self.counts.items()) if c <= 0]
        for sid in dead:
            self.counts.pop(sid, None)
            self.centroids.pop(sid, None)
