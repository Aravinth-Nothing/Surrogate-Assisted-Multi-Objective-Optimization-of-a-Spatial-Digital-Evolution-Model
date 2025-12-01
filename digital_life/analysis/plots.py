# analysis/plots.py

import matplotlib.pyplot as plt

def plot_population(history):
    ts = [h["t"] for h in history]
    pop = [h["pop"] for h in history]
    plt.plot(ts, pop)
    plt.xlabel("t")
    plt.ylabel("Population")
    plt.show()


def plot_species_populations(history):
    # Collect all species IDs across time
    species_ids = set()
    for h in history:
        species_ids.update(h["abundances"].keys())
    species_ids = sorted(species_ids)

    # Build time series for each species
    times = [h["t"] for h in history]
    species_series = {sid: [] for sid in species_ids}

    for h in history:
        abund = h["abundances"]
        for sid in species_ids:
            species_series[sid].append(abund.get(sid, 0))

    # Plot each species line
    plt.figure(figsize=(12, 6))
    for sid in species_ids:
        plt.plot(times, species_series[sid], label=f"Species {sid}")

    plt.xlabel("Time")
    plt.ylabel("Population")
    plt.title("Species population dynamics over time")
    plt.legend()
    plt.tight_layout()
    plt.show()
