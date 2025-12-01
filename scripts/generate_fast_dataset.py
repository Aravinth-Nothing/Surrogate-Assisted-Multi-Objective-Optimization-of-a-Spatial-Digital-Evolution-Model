"""Command-line script to generate fast-mode datasets.

Default behavior:
- n_runs = 5000
- base_seed = 1
- output_path = "datasets/fast_dataset/"

Usage:
    python scripts/generate_fast_dataset.py
"""
import os
import time
from pathlib import Path
from digital_life.sim.data_gen import generate_dataset


def main():
    n_runs = 5000
    base_seed = 1
    output_path = Path("datasets") / "fast_dataset"
    os.makedirs(output_path, exist_ok=True)

    print(f"Generating {n_runs} fast-mode samples to {output_path}")
    est_per_run = 0.05  # conservative estimate; fast_run is optimized
    est_total_min = (n_runs * est_per_run) / 60.0
    print(f"Estimated total time: {est_total_min:.1f} minutes")

    start = time.time()
    generate_dataset(n_runs=n_runs, base_seed=base_seed, output_path=str(output_path))
    total = time.time() - start

    print(f"Finished dataset generation in {total/60.0:.2f} minutes")


if __name__ == '__main__':
    main()
