"""Minimal evaluation metrics: diversity, traits, fitness, spatial specialization."""

import math
from collections import Counter, defaultdict


def shannon_diversity(population):
    """Shannon diversity: H = -Σ(pi * log(pi))."""
    if not population:
        return 0
    species = Counter([rep.species_id for rep in population])
    n = len(population)
    return -sum((c/n) * math.log(c/n) for c in species.values() if c > 0)


def mean_trait(population, trait_name):
    """Mean trait value."""
    if not population:
        return 0
    return sum(getattr(rep, trait_name) for rep in population) / len(population)


def fitness_proxy(population):
    """Intrinsic growth rate: (1-D) * R * E."""
    if not population:
        return 0
    return sum((1 - rep.D) * rep.R * rep.E for rep in population) / len(population)


def specialization_index(population, num_patches=5):
    """Mean patch specialization for top 5 species: max_patch_count / total per species."""
    species_patch = defaultdict(Counter)
    for rep in population:
        species_patch[rep.species_id][rep.patch_id] += 1
    
    specs = []
    for sid in sorted(species_patch.keys(), 
                     key=lambda s: sum(species_patch[s].values()), 
                     reverse=True)[:5]:
        total = sum(species_patch[sid].values())
        max_p = max(species_patch[sid].values())
        specs.append(max_p / total if total > 0 else 0)
    
    return sum(specs) / len(specs) if specs else 0


def top_species_summary(population):
    """Top 5 species: [{'species_id', 'abundance', 'R', 'D', 'MU', 'E', 'fitness', 'spec'}]."""
    species_count = Counter([rep.species_id for rep in population])
    results = []
    
    for sid in sorted(species_count.keys(), key=lambda s: species_count[s], reverse=True)[:5]:
        members = [rep for rep in population if rep.species_id == sid]
        species_patch = Counter([r.patch_id for r in members])
        spec = max(species_patch.values()) / len(members) if members else 0
        
        results.append({
            'species_id': sid,
            'abundance': len(members),
            'R': mean_trait(members, 'R'),
            'D': mean_trait(members, 'D'),
            'MU': mean_trait(members, 'MU'),
            'E': mean_trait(members, 'E'),
            'fitness': fitness_proxy(members),
            'specialization': spec,
        })
    
    return results


def evaluate_run(population):
    """Return dict: {n_species, n_individuals, shannon, fitness, traits (R/D/MU/E), spec, top_5}."""
    return {
        'n_species': len(set(rep.species_id for rep in population)),
        'n_individuals': len(population),
        'shannon': shannon_diversity(population),
        'fitness': fitness_proxy(population),
        'R': mean_trait(population, 'R'),
        'D': mean_trait(population, 'D'),
        'MU': mean_trait(population, 'MU'),
        'E': mean_trait(population, 'E'),
        'specialization': specialization_index(population),
        'top_5': top_species_summary(population),
    }
