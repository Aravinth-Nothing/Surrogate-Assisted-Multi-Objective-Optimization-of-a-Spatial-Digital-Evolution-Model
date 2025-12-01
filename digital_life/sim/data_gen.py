"""Data generation utilities for fast-mode simulation.

Functions:
- sample_random_config_fast(seed=None) -> SimulationConfig (with .env_params)
- run_single_fast_case(config, seed) -> dict (summary)
- generate_dataset(n_runs, base_seed, output_path) -> list of dicts

Design goals:
- Deterministic with seeds
- Fast (no spatial/species/lineage)
- Output written to CSV and JSONL
"""
import os
import time
import json
import csv
import random
from typing import Dict, Any, List
import numpy as np

from digital_life.sim.config import SimulationConfig
from digital_life.sim.fast import fast_run


def sample_random_config_fast(seed: int = None) -> SimulationConfig:
    """Generate a random SimulationConfig optimized for fast_run.

    Returns a SimulationConfig instance with an added attribute `env_params` (dict)
    used by the fast runner.
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    R = float(np.random.uniform(0.05, 0.2))
    D = float(np.random.uniform(0.01, 0.08))
    MU = float(np.random.uniform(1e-4, 0.01))
    E = float(np.random.uniform(0.2, 1.0))

    init_pop = int(np.random.randint(20, 201))
    timesteps = int(np.random.randint(100, 301))
    sigma_frac = float(np.random.uniform(0.01, 0.1))

    # fast-mode has no spatial patches; use a single patch config for env params
    env_params = {
        "R_replenish": float(np.random.uniform(50.0, 200.0)),
        "loss_rate": float(np.random.uniform(0.0, 0.05)),
        "crowd_capacity": int(np.random.randint(200, 2000)),
    }

    trait_values = {"R": R, "D": D, "MU": MU, "E": E}

    cfg = SimulationConfig(
        timesteps=timesteps,
        init_pop=init_pop,
        sigma_frac=sigma_frac,
        patch_params=[env_params],
        trait_values=trait_values,
        movement_params={},
    )
    # attach env_params for fast_run convenience
    setattr(cfg, "env_params", env_params)
    setattr(cfg, "record_early", True)  # Enable early feature capture
    return cfg


def run_single_fast_case(config: SimulationConfig, seed: int) -> Dict[str, Any]:
    """Run fast_run on a single config and return a structured result dict."""
    # Ensure seeds deterministic
    np.random.seed(seed)
    random.seed(seed)

    env = getattr(config, "env_params", config.patch_params[0] if config.patch_params else {"R_replenish": 100.0, "loss_rate": 0.0, "crowd_capacity": 1000})
    record_early = getattr(config, "record_early", False)

    result = fast_run(
        timesteps=config.timesteps,
        init_pop=config.init_pop,
        sigma_frac=config.sigma_frac,
        trait_values=config.trait_values,
        env_params=env,
        seed=seed,
        record_early=record_early,
    )

    output = {
        "seed": seed,
        "init_pop": config.init_pop,
        "timesteps": config.timesteps,
        "sigma_frac": config.sigma_frac,
        "traits": config.trait_values,
        "env_params": env,
        "final_population_size": int(result["final_population_size"]),
        "mean_traits": result["mean_traits"],
        "early_features": result.get("early_features", {}),
    }
    return output


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def generate_dataset(n_runs: int, base_seed: int, output_path: str) -> List[Dict[str, Any]]:
    """Generate n_runs samples using fast_run and save CSV and JSONL to output_path.

    CSV columns:
    seed, init_pop, timesteps, sigma_frac,
    R_init,D_init,MU_init,E_init,
    R_final,D_final,MU_final,E_final,
    final_population_size
    """
    _ensure_dir(output_path)
    results = []

    csv_path = os.path.join(output_path, f"data_{n_runs}.csv")
    jsonl_path = os.path.join(output_path, f"data_{n_runs}.jsonl")
    metadata_path = os.path.join(output_path, "metadata.json")

    start_time = time.time()

    # Open CSV writer
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile, open(jsonl_path, "w", encoding="utf-8") as jsonlfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "seed",
            "init_pop",
            "timesteps",
            "sigma_frac",
            "R_init",
            "D_init",
            "MU_init",
            "E_init",
            "R_final",
            "D_final",
            "MU_final",
            "E_final",
            "final_population_size",
        ])

        for i in range(n_runs):
            seed = base_seed + i
            cfg = sample_random_config_fast(seed)
            out = run_single_fast_case(cfg, seed)

            results.append(out)

            # CSV row
            row = [
                out["seed"],
                out["init_pop"],
                out["timesteps"],
                out["sigma_frac"],
                out["traits"]["R"],
                out["traits"]["D"],
                out["traits"]["MU"],
                out["traits"]["E"],
                out["mean_traits"]["R"],
                out["mean_traits"]["D"],
                out["mean_traits"]["MU"],
                out["mean_traits"]["E"],
                out["final_population_size"],
            ]
            writer.writerow(row)

            # JSONL
            jsonlfile.write(json.dumps(out) + "\n")

            if (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Generated {i+1}/{n_runs} samples — elapsed: {elapsed:.1f}s")

    total_time = time.time() - start_time
    metadata = {
        "n_runs": n_runs,
        "base_seed": base_seed,
        "total_time_sec": total_time,
        "csv": csv_path,
        "jsonl": jsonl_path,
    }
    with open(metadata_path, "w", encoding="utf-8") as mf:
        json.dump(metadata, mf, indent=2)

    print(f"Dataset generation complete: {n_runs} samples in {total_time:.1f}s")
    return results


# --- Parallel dataset generation -------------------------------------------------
fast_row = [
    "seed",
    "init_pop",
    "timesteps",
    "sigma_frac",
    "R_init",
    "D_init",
    "MU_init",
    "E_init",
    "R_final",
    "D_final",
    "MU_final",
    "E_final",
    "final_population_size",
    # Early features at t=5
    "early_pop_5",
    "early_mean_R_5",
    "early_mean_D_5",
    "early_mean_MU_5",
    "early_mean_E_5",
    # Early features at t=10
    "early_pop_10",
    "early_mean_R_10",
    "early_mean_D_10",
    "early_mean_MU_10",
    "early_mean_E_10",
]


def _row_from_result(out: Dict[str, Any]):
    """Convert result dict to CSV row, including early features."""
    early_features = out.get("early_features", {})
    
    # Extract early feature values, default to 0 if not present
    early_pop_5 = early_features.get("t_5", {}).get("pop", 0)
    early_mean_R_5 = early_features.get("t_5", {}).get("mean_R", 0.0)
    early_mean_D_5 = early_features.get("t_5", {}).get("mean_D", 0.0)
    early_mean_MU_5 = early_features.get("t_5", {}).get("mean_MU", 0.0)
    early_mean_E_5 = early_features.get("t_5", {}).get("mean_E", 0.0)
    
    early_pop_10 = early_features.get("t_10", {}).get("pop", 0)
    early_mean_R_10 = early_features.get("t_10", {}).get("mean_R", 0.0)
    early_mean_D_10 = early_features.get("t_10", {}).get("mean_D", 0.0)
    early_mean_MU_10 = early_features.get("t_10", {}).get("mean_MU", 0.0)
    early_mean_E_10 = early_features.get("t_10", {}).get("mean_E", 0.0)
    
    return [
        out["seed"],
        out["init_pop"],
        out["timesteps"],
        out["sigma_frac"],
        out["traits"]["R"],
        out["traits"]["D"],
        out["traits"]["MU"],
        out["traits"]["E"],
        out["mean_traits"]["R"],
        out["mean_traits"]["D"],
        out["mean_traits"]["MU"],
        out["mean_traits"]["E"],
        out["final_population_size"],
        early_pop_5,
        early_mean_R_5,
        early_mean_D_5,
        early_mean_MU_5,
        early_mean_E_5,
        early_pop_10,
        early_mean_R_10,
        early_mean_D_10,
        early_mean_MU_10,
        early_mean_E_10,
    ]


def _worker_run(args):
    """Top-level worker to allow multiprocessing pickling.

    args: tuple(seed_index, base_seed)
    """
    seed_index, base_seed = args
    seed = base_seed + seed_index
    try:
        cfg = sample_random_config_fast(seed)
        out = run_single_fast_case(cfg, seed)
        return out
    except Exception as e:
        return {"_error": True, "seed": seed, "error": str(e)}


def generate_dataset_parallel(n_runs: int, base_seed: int, output_path: str, n_jobs: int = -1, chunk_size: int = 500):
    """Generate dataset in parallel using joblib (or multiprocessing fallback).

    - Seeds used: base_seed .. base_seed + n_runs - 1
    - Progress printed every chunk_size samples (default 500)
    - Writes CSV and JSONL incrementally to avoid high memory usage
    """
    _ensure_dir(output_path)
    csv_path = os.path.join(output_path, f"dataset_final_{n_runs}.csv")
    jsonl_path = os.path.join(output_path, f"dataset_final_{n_runs}.jsonl")
    metadata_path = os.path.join(output_path, "metadata.json")

    # Prepare CSV header
    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(fast_row)

    # We'll use the top-level _worker_run which accepts a tuple (seed_index, base_seed)

    # Try to use joblib if available
    try:
        from joblib import Parallel, delayed
        use_joblib = True
    except Exception:
        use_joblib = False

    start_time = time.time()
    total_completed = 0
    runtimes = []

    # Process in chunks to control memory and provide ETA
    for chunk_start in range(0, n_runs, chunk_size):
        chunk_end = min(n_runs, chunk_start + chunk_size)
        indices = list(range(chunk_start, chunk_end))

        if use_joblib:
            # joblib can handle pickling nested closures; pass a tuple for consistency
            results = Parallel(n_jobs=n_jobs)(delayed(_worker_run)((i, base_seed)) for i in indices)
        else:
            # fallback to simple multiprocessing Pool; map tuples to top-level worker
            from multiprocessing import Pool
            args = [(i, base_seed) for i in indices]
            with Pool(processes=None) as pool:
                results = pool.map(_worker_run, args)

        # Append results to files and update progress
        good = 0
        with open(csv_path, "a", newline="", encoding="utf-8") as csvfile, open(jsonl_path, "a", encoding="utf-8") as jsonlfile:
            writer = csv.writer(csvfile)
            for res in results:
                if isinstance(res, dict) and res.get("_error"):
                    print(f"[WARN] seed={res.get('seed')} failed: {res.get('error')}")
                    continue
                row = _row_from_result(res)
                writer.writerow(row)
                jsonlfile.write(json.dumps(res) + "\n")
                good += 1

        total_completed += (chunk_end - chunk_start)
        elapsed = time.time() - start_time
        avg_per_sample = elapsed / max(1, total_completed)
        remaining = n_runs - total_completed
        eta_sec = remaining * avg_per_sample
        print(f"Progress: {total_completed}/{n_runs} — chunk completed ({good} successful). ETA: {eta_sec/60:.2f} min")

    total_time = time.time() - start_time
    metadata = {
        "n_runs": n_runs,
        "base_seed": base_seed,
        "total_time_sec": total_time,
        "csv": csv_path,
        "jsonl": jsonl_path,
    }
    with open(metadata_path, "w", encoding="utf-8") as mf:
        json.dump(metadata, mf, indent=2)

    # Compute summary statistics quickly by scanning CSV (lightweight)
    import statistics as stats
    final_pops = []
    with open(csv_path, "r", encoding="utf-8") as csvfile:
        rdr = csv.DictReader(csvfile)
        for r in rdr:
            try:
                final_pops.append(int(r["final_population_size"]))
            except Exception:
                pass

    if final_pops:
        summary = {
            "min_final_pop": min(final_pops),
            "max_final_pop": max(final_pops),
            "mean_final_pop": stats.mean(final_pops),
            "extinction_rate": sum(1 for v in final_pops if v == 0) / len(final_pops),
        }
    else:
        summary = {}

    print(f"Finished {n_runs} samples in {total_time/60.0:.2f} minutes")
    print("Summary:", summary)
    return metadata, summary
