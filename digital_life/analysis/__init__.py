from .plots import plot_population
from .metrics import (
	shannon_diversity,
	mean_trait,
	fitness_proxy,
	specialization_index,
	top_species_summary,
	evaluate_run,
)

# Backwards compatibility: some notebooks expect `species_richness`
# map it to the Shannon diversity implementation
species_richness = shannon_diversity

__all__ = [
	"plot_population",
	"shannon_diversity",
	"mean_trait",
	"fitness_proxy",
	"specialization_index",
	"top_species_summary",
	"evaluate_run",
	"species_richness",
]
