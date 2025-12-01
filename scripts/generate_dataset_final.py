#!/usr/bin/env python
"""CLI to generate large fast-mode dataset using digital_life.sim.data_gen.generate_dataset_parallel

Usage:
    python scripts/generate_dataset_final.py --n_runs 50000

Defaults to 50000 runs if no argument provided.
"""
import argparse
import os
import sys


# Ensure project root is on sys.path so `digital_life` package is importable
# when running the script from the repository working directory.
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# Avoid importing heavy modules at top-level; import inside main

def main():
    parser = argparse.ArgumentParser(description="Generate large fast-mode dataset (parallel)")
    parser.add_argument("--n_runs", type=int, default=50000, help="Number of samples to generate (default: 50000)")
    parser.add_argument("--base_seed", type=int, default=0, help="Base seed (default: 0). Seeds used: base_seed .. base_seed + n_runs -1")
    parser.add_argument("--output", type=str, default="data", help="Output folder (default: data)")
    parser.add_argument("--n_jobs", type=int, default=-1, help="Number of parallel jobs for joblib (default: -1 -> all cores)")
    parser.add_argument("--chunk_size", type=int, default=500, help="Chunk size for progress/ETA prints (default: 500)")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.output)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Generating dataset: n_runs={args.n_runs}, base_seed={args.base_seed}, output={out_dir}")

    try:
        from digital_life.sim.data_gen import generate_dataset_parallel
    except Exception as e:
        print("Failed to import data_gen.generate_dataset_parallel:", e)
        print(f"sys.path: {sys.path}")
        sys.exit(2)

    metadata, summary = generate_dataset_parallel(n_runs=args.n_runs, base_seed=args.base_seed, output_path=out_dir, n_jobs=args.n_jobs, chunk_size=args.chunk_size)

    print("Done.")
    print(metadata)
    print(summary)

if __name__ == "__main__":
    main()
