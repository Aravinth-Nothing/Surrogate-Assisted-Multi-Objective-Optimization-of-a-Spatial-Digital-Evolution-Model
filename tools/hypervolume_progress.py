"""
Hypervolume progress tracking for DMOO optimization iterations.

Automatically finds all iteration CSV files, computes non-dominated fronts,
calculates 2D dominated hypervolume, and plots convergence curves.

Usage:
    python tools/hypervolume_progress.py
"""

import os
import sys
import glob
from pathlib import Path
from typing import List, Tuple, Optional
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# Ensure imports work
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


# ============================================================================
# CONFIGURATION
# ============================================================================

DMOO_DIR = 'results/dmoo_demo'  # Path to DMOO output directory
MARGIN_FACTOR = 0.1  # Margin for reference point (% of absolute value)


# ============================================================================
# FILE DISCOVERY
# ============================================================================

def find_iteration_files(dmoo_dir: str) -> List[Tuple[int, str]]:
    """
    Find all iteration CSV files in DMOO directory.
    Returns list of (iteration_number, file_path) sorted by iteration.
    """
    if not os.path.exists(dmoo_dir):
        raise FileNotFoundError(f"DMOO directory not found: {dmoo_dir}")
    
    # Search for evaluations_iter_*.csv files
    pattern = os.path.join(dmoo_dir, 'evaluations_iter_*.csv')
    files = glob.glob(pattern)
    
    if not files:
        # Try current directory or nested search
        pattern_alt = 'results/**/evaluations_iter_*.csv'
        files = glob.glob(pattern_alt, recursive=True)
    
    if not files:
        raise FileNotFoundError(f"No iteration files found matching '{pattern}'")
    
    # Extract iteration numbers from filenames
    iter_files = []
    for fpath in files:
        match = re.search(r'iter_(\d+)', fpath)
        if match:
            iter_num = int(match.group(1))
            iter_files.append((iter_num, fpath))
    
    # Sort by iteration number
    iter_files.sort(key=lambda x: x[0])
    
    print(f"✓ Found {len(iter_files)} iteration files")
    return iter_files


# ============================================================================
# PARETO FRONT COMPUTATION
# ============================================================================

def compute_pareto_front(objectives: np.ndarray) -> np.ndarray:
    """
    Compute the non-dominated (Pareto) front from objective vectors.
    
    Arguments:
        objectives: (n_samples, 2) array with columns [f1, f2]
    
    Returns:
        indices of non-dominated solutions
    """
    n = objectives.shape[0]
    is_dominated = np.zeros(n, dtype=bool)
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # Solution j dominates i if j is better or equal in all objectives
            # and strictly better in at least one
            f1_better = objectives[j, 0] <= objectives[i, 0]  # f1: minimize
            f2_better = objectives[j, 1] <= objectives[i, 1]  # f2: minimize
            
            if f1_better and f2_better:
                if objectives[j, 0] < objectives[i, 0] or objectives[j, 1] < objectives[i, 1]:
                    is_dominated[i] = True
                    break
    
    return np.where(~is_dominated)[0]


# ============================================================================
# HYPERVOLUME COMPUTATION
# ============================================================================

def compute_hypervolume_2d(front: np.ndarray, ref_point: np.ndarray) -> float:
    """
    Compute 2D dominated hypervolume using the reference point method.
    
    The hypervolume is the area dominated by the Pareto front relative to
    the reference point. This assumes minimization of both objectives.
    
    Arguments:
        front: (n_solutions, 2) array of Pareto front points
        ref_point: (2,) reference point
    
    Returns:
        dominated hypervolume value
    """
    if len(front) == 0:
        return 0.0
    
    # Sort front by first objective (ascending for minimization)
    sorted_front = front[np.argsort(front[:, 0])]
    
    # Compute hypervolume by integrating under the front
    hv = 0.0
    prev_f2 = ref_point[1]
    
    for f1, f2 in sorted_front:
        # Width: distance from this point to reference in f1
        width = ref_point[0] - f1
        # Height: distance from previous f2 to current f2
        height = prev_f2 - f2
        
        if width > 0 and height > 0:
            hv += width * height
        
        prev_f2 = f2
    
    return max(0.0, hv)


# ============================================================================
# DATA LOADING AND PROCESSING
# ============================================================================

def load_objectives(csv_path: str) -> np.ndarray:
    """Load objectives from CSV file."""
    df = pd.read_csv(csv_path)
    
    # Find objective columns
    obj_cols = [c for c in df.columns if c.startswith('obj')]
    
    if len(obj_cols) < 2:
        raise ValueError(f"Expected at least 2 objective columns, found: {obj_cols}")
    
    # Use first two objectives
    objectives = df[[obj_cols[0], obj_cols[1]]].values.astype(float)
    
    return objectives


def process_iterations(iter_files: List[Tuple[int, str]]) -> Tuple[List[int], List[float], np.ndarray]:
    """
    Process all iterations, compute Pareto fronts and hypervolumes.
    
    Returns:
        (iteration_numbers, hypervolumes, reference_point)
    """
    iteration_numbers = []
    hypervolumes = []
    all_objectives = []
    
    print("\n[1/3] Loading iteration files...")
    
    # First pass: collect all objectives to compute reference point
    for iter_num, fpath in iter_files:
        objectives = load_objectives(fpath)
        all_objectives.append(objectives)
    
    # Concatenate all objectives
    all_obj_combined = np.vstack(all_objectives)
    
    # Compute reference point
    # For minimization, reference point should be slightly worse than worst observed
    f1_max = all_obj_combined[:, 0].max()
    f2_max = all_obj_combined[:, 1].max()
    
    margin_f1 = MARGIN_FACTOR * np.abs(f1_max) if f1_max != 0 else 0.1
    margin_f2 = MARGIN_FACTOR * np.abs(f2_max) if f2_max != 0 else 0.1
    
    ref_point = np.array([f1_max + margin_f1, f2_max + margin_f2])
    
    print(f"✓ Reference point: ({ref_point[0]:.4f}, {ref_point[1]:.4f})")
    print(f"✓ Objective ranges:")
    print(f"  f1: [{all_obj_combined[:, 0].min():.4f}, {f1_max:.4f}]")
    print(f"  f2: [{all_obj_combined[:, 1].min():.4f}, {f2_max:.4f}]")
    
    # Second pass: compute Pareto fronts and hypervolumes
    print("\n[2/3] Computing Pareto fronts and hypervolumes...")
    
    for iter_num, fpath in iter_files:
        objectives = load_objectives(fpath)
        
        # Compute Pareto front
        pareto_indices = compute_pareto_front(objectives)
        pareto_front = objectives[pareto_indices]
        
        # Compute hypervolume
        hv = compute_hypervolume_2d(pareto_front, ref_point)
        
        iteration_numbers.append(iter_num)
        hypervolumes.append(hv)
        
        print(f"  Iter {iter_num:2d}: Pareto={len(pareto_front):3d}, HV={hv:10.2f}")
    
    return iteration_numbers, hypervolumes, ref_point


# ============================================================================
# PLOTTING
# ============================================================================

def plot_hypervolume_progress(iteration_numbers: List[int], hypervolumes: List[float],
                             outpath: str = 'hypervolume_progress.png'):
    """
    Generate publication-quality hypervolume convergence plot.
    """
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    
    print("\n[3/3] Generating plot...")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    
    # Plot hypervolume progression
    ax.plot(iteration_numbers, hypervolumes, 
           color='#1f77b4', linewidth=2.0, marker='o', markersize=6,
           markerfacecolor='#1f77b4', markeredgecolor='white', markeredgewidth=0.5,
           label='Hypervolume', zorder=3)
    
    # Styling
    ax.set_xlabel('Iteration', fontsize=12, fontweight='normal')
    ax.set_ylabel('Dominated Hypervolume', fontsize=12, fontweight='normal')
    ax.set_title('DMOO Convergence: Hypervolume Progress', fontsize=13, fontweight='normal', pad=12)
    
    # Grid
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5, color='gray')
    ax.set_axisbelow(True)
    
    # Spine styling
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color('black')
    
    # Tick styling
    ax.tick_params(axis='both', labelsize=10, length=4, width=0.8)
    
    # X-axis: integer ticks for iterations
    if len(iteration_numbers) > 1:
        step = max(1, len(iteration_numbers) // 10)
        ax.set_xticks(iteration_numbers[::step])
    
    # Y-axis formatting
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0f}'))
    
    # Legend
    ax.legend(loc='lower right', fontsize=11, frameon=False)
    
    # Add statistics box
    hv_initial = hypervolumes[0] if hypervolumes else 0
    hv_final = hypervolumes[-1] if hypervolumes else 0
    hv_improvement = hv_final - hv_initial
    hv_improvement_pct = 100 * hv_improvement / hv_initial if hv_initial > 0 else 0
    
    stats_text = (
        f'Initial HV: {hv_initial:.2f}\n'
        f'Final HV: {hv_final:.2f}\n'
        f'Improvement: {hv_improvement_pct:+.1f}%'
    )
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, pad=0.6))
    
    fig.tight_layout(pad=0.5)
    
    # High-quality save
    fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=0.1, facecolor='white')
    print(f"✓ Saved plot: {outpath}")
    
    # File size
    fsize_kb = os.path.getsize(outpath) / 1024
    print(f"✓ File size: {fsize_kb:.1f} KB")
    
    plt.close(fig)


# ============================================================================
# SUMMARY AND EXPORT
# ============================================================================

def print_summary(iteration_numbers: List[int], hypervolumes: List[float], ref_point: np.ndarray):
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("HYPERVOLUME CONVERGENCE SUMMARY")
    print("=" * 70)
    
    print(f"\nReference point: ({ref_point[0]:.4f}, {ref_point[1]:.4f})")
    print(f"Total iterations: {len(iteration_numbers)}")
    print(f"\nHypervolume statistics:")
    print(f"  Initial (Iter {iteration_numbers[0]}): {hypervolumes[0]:10.2f}")
    print(f"  Final   (Iter {iteration_numbers[-1]}): {hypervolumes[-1]:10.2f}")
    print(f"  Mean:                       {np.mean(hypervolumes):10.2f}")
    print(f"  Std Dev:                    {np.std(hypervolumes):10.2f}")
    print(f"  Max:                        {np.max(hypervolumes):10.2f}")
    print(f"  Min:                        {np.min(hypervolumes):10.2f}")
    
    improvement = hypervolumes[-1] - hypervolumes[0]
    improvement_pct = 100 * improvement / hypervolumes[0] if hypervolumes[0] > 0 else 0
    print(f"\nTotal improvement: {improvement:+.2f} ({improvement_pct:+.1f}%)")
    
    # Rate of improvement per iteration
    if len(hypervolumes) > 1:
        rate = improvement / (len(hypervolumes) - 1)
        print(f"Average per iteration: {rate:+.2f}")
    
    print("=" * 70)


def save_results(iteration_numbers: List[int], hypervolumes: List[float], ref_point: np.ndarray,
                outpath: str = 'hypervolume_results.csv'):
    """Save hypervolume results to CSV."""
    df = pd.DataFrame({
        'iteration': iteration_numbers,
        'hypervolume': hypervolumes
    })
    
    df.to_csv(outpath, index=False)
    print(f"✓ Saved results: {outpath}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("DMOO HYPERVOLUME PROGRESS TRACKING")
    print("=" * 70)
    
    # Find iteration files
    print(f"\nSearching for iteration files in: {DMOO_DIR}")
    iter_files = find_iteration_files(DMOO_DIR)
    
    # Process iterations
    iteration_numbers, hypervolumes, ref_point = process_iterations(iter_files)
    
    # Generate plot
    plot_hypervolume_progress(iteration_numbers, hypervolumes)
    
    # Save results
    save_results(iteration_numbers, hypervolumes, ref_point)
    
    # Print summary
    print_summary(iteration_numbers, hypervolumes, ref_point)
    
    print("\n✓ Hypervolume progress analysis complete!")


if __name__ == '__main__':
    main()
