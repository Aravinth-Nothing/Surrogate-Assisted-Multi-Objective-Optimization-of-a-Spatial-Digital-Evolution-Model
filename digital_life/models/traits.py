# models/traits.py

import math
import random

TRAIT_BOUNDS = {
    "R": (0.01, 0.20),
    "D": (0.005, 0.10),
    "MU": (1e-4, 1e-2),
    "E": (0.10, 1.00),
}

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def normalize_trait(value, trait):
    lo, hi = TRAIT_BOUNDS[trait]
    return (value - lo) / (hi - lo)

def trait_distance(a, b):
    return math.sqrt(sum(
        (normalize_trait(getattr(a, t), t) - normalize_trait(getattr(b, t), t)) ** 2
        for t in ("R", "D", "MU", "E")
    ))

def mutate(rep, sigma_frac, rng):
    for t in ("R", "D", "MU", "E"):
        lo, hi = TRAIT_BOUNDS[t]
        sigma = (hi - lo) * sigma_frac
        new_val = getattr(rep, t) + rng.gauss(0, sigma)
        setattr(rep, t, clamp(new_val, lo, hi))
