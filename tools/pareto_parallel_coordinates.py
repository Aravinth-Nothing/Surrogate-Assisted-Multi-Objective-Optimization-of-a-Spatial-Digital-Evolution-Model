"""
Parallel coordinates plot for DMOO Pareto front decision variable patterns.

Visualizes decision variable relationships colored by objective performance groups.
Generates IEEE-quality publication figure with proper scaling and minimal aesthetics.

Usage:
    python tools/pareto_parallel_coordinates.py
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import warnings

warnings.filterwarnings('ignore')

# Ensure imports work
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


# ============================================================================
# DATA LOADING
# ============================================================================

def find_pareto_file() -> str:
    """Recursively search for Pareto front file."""
    candidates_names = ['pareto_front.csv', 'evaluations_all.csv', 'pareto.csv']
    
    for root, dirs, files in os.walk('.'):
        for fname in files:
            if fname in candidates_names:
                fpath = os.path.join(root, fname)
                return fpath
    
    # Fallback to known locations
    fallbacks = [
        'results/dmoo_demo/pareto_front.csv',
        'paper_assets/data/pareto_front.csv',
        'data/pareto_front.csv',
    ]
    for path in fallbacks:
        if os.path.exists(path):
            return path
    
    raise FileNotFoundError("No Pareto front CSV found")


def load_pareto_data() -> pd.DataFrame:
    """Load and prepare Pareto front data."""
    fpath = find_pareto_file()
    print(f"✓ Loading Pareto front from: {fpath}")
    
    df = pd.read_csv(fpath)
    print(f"✓ Loaded {len(df)} Pareto solutions")
    print(f"✓ Columns: {df.columns.tolist()}")
    
    return df, fpath


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract decision variables and objectives."""
    
    # Try full decision variables first
    decision_vars = ['init_pop', 'timesteps', 'sigma_frac', 'R_init', 'D_init', 'MU_init', 'E_init']
    available_vars = [v for v in decision_vars if v in df.columns]
    
    # If not found, use x1, x2 (DMOO optimization variables)
    if not available_vars:
        available_vars = [v for v in ['x1', 'x2', 'x3', 'x4', 'x5'] if v in df.columns]
        if not available_vars:
            raise ValueError(f"No decision variables found. Columns: {df.columns.tolist()}")
        print(f"✓ Using DMOO decision variables: {available_vars}")
    else:
        print(f"✓ Decision variables found: {available_vars}")
    
    # Find objective columns
    obj_cols = [c for c in df.columns if c.startswith('obj') or c in ['f1', 'f2', 'predicted_pop', 'predictive_var']]
    print(f"✓ Objective columns: {obj_cols}")
    
    # Select features
    feature_cols = available_vars + obj_cols
    df_subset = df[feature_cols].copy()
    
    return df_subset, available_vars, obj_cols


def classify_solutions(df: pd.DataFrame, obj_cols: list) -> pd.Series:
    """Classify solutions as high_mean, low_variance, or other."""
    
    groups = ['other'] * len(df)
    
    # obj1 = predicted population (higher is better)
    # obj2 = uncertainty (less negative / closer to 0 is better)
    
    if 'obj1' in df.columns:
        threshold_obj1 = df['obj1'].quantile(0.75)
        high_obj1_mask = df['obj1'] >= threshold_obj1
        for i in np.where(high_obj1_mask)[0]:
            groups[i] = 'high_mean'
        print(f"✓ High mean (obj1 >= {threshold_obj1:.3f}): {high_obj1_mask.sum()}")
    
    if 'obj2' in df.columns:
        threshold_obj2 = df['obj2'].quantile(0.25)  # Lower is better for obj2
        low_var_mask = df['obj2'] <= threshold_obj2
        for i in np.where(low_var_mask)[0]:
            if groups[i] == 'other':  # Don't override high_mean
                groups[i] = 'low_variance'
        print(f"✓ Low variance (obj2 <= {threshold_obj2:.3f}): {low_var_mask.sum()}")
    
    return pd.Series(groups, index=df.index)


# ============================================================================
# NORMALIZATION
# ============================================================================

def normalize_data(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Normalize columns to [0, 1] range."""
    df_norm = df.copy()
    for col in cols:
        if col in df_norm.columns:
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            if max_val > min_val:
                df_norm[col] = (df_norm[col] - min_val) / (max_val - min_val)
            else:
                df_norm[col] = 0.5
    return df_norm


# ============================================================================
# PLOTTING
# ============================================================================

def plot_parallel_coordinates(df: pd.DataFrame, var_cols: list, groups: pd.Series, outpath: str = 'parallel_coordinates.png'):
    """
    Generate parallel coordinates plot with group coloring.
    IEEE publication quality with perfect alignment.
    """
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    
    # Normalize data
    df_norm = normalize_data(df, var_cols)
    
    # Professional color scheme
    colors = {
        'high_mean': '#1f77b4',      # Blue
        'low_variance': '#d62728',   # Red
        'other': '#d3d3d3'           # Light gray
    }
    
    line_alphas = {
        'high_mean': 0.9,
        'low_variance': 0.9,
        'other': 0.25
    }
    
    line_widths = {
        'high_mean': 1.5,
        'low_variance': 1.5,
        'other': 0.5
    }
    
    # Create figure with IEEE single-column width
    fig, ax = plt.subplots(figsize=(8.5, 4), dpi=150)
    
    # X positions for axes
    x_positions = np.arange(len(var_cols))
    
    # Plot each group (background to foreground)
    group_order = ['other', 'low_variance', 'high_mean']
    
    for group in group_order:
        mask = groups == group
        group_data = df_norm.loc[mask, var_cols]
        
        for idx in group_data.index:
            row = group_data.loc[idx].values
            ax.plot(x_positions, row, 
                   color=colors[group],
                   alpha=line_alphas[group],
                   linewidth=line_widths[group],
                   zorder=2 if group != 'other' else 1)
    
    # Clean axis styling
    ax.set_xticks(x_positions)
    ax.set_xticklabels(var_cols, rotation=35, ha='right', fontsize=11, fontweight='normal')
    ax.set_ylabel('Normalized Value', fontsize=12, fontweight='normal')
    ax.set_ylim(-0.08, 1.12)
    ax.set_xlim(-0.4, len(var_cols) - 0.6)
    
    # Minimal grid
    ax.grid(True, axis='y', alpha=0.25, linestyle='-', linewidth=0.4, color='gray')
    ax.set_axisbelow(True)
    
    # Spine styling
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color('black')
    
    # Tick styling
    ax.tick_params(axis='y', labelsize=10, length=4, width=0.8)
    ax.tick_params(axis='x', labelsize=10, length=4, width=0.8)
    
    # Legend - compact, positioned
    from matplotlib.lines import Line2D
    n_high = (groups == 'high_mean').sum()
    n_low = (groups == 'low_variance').sum()
    
    legend_labels = []
    if n_high > 0:
        legend_labels.append(Line2D([0], [0], color=colors['high_mean'], lw=2.5, label=f'High Population (n={n_high})'))
    if n_low > 0:
        legend_labels.append(Line2D([0], [0], color=colors['low_variance'], lw=2.5, label=f'Low Uncertainty (n={n_low})'))
    legend_labels.append(Line2D([0], [0], color=colors['other'], lw=1, alpha=0.5, label=f'Other (n={(groups == "other").sum()})'))
    
    ax.legend(handles=legend_labels, loc='upper right', fontsize=10, frameon=True, fancybox=False, 
             edgecolor='black', framealpha=0.95, borderpad=0.8)
    
    # Remove padding and ensure tight layout
    fig.tight_layout(pad=0.3)
    
    # High-quality save
    fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white', edgecolor='none')
    print(f"✓ Saved plot: {outpath}")
    
    # Get file size
    import os as os_module
    fsize_kb = os_module.path.getsize(outpath) / 1024
    print(f"✓ File size: {fsize_kb:.1f} KB")
    
    plt.close(fig)


# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

def print_summary(df: pd.DataFrame, var_cols: list, groups: pd.Series):
    """Print summary statistics by group."""
    print("\n" + "=" * 70)
    print("PARALLEL COORDINATES SUMMARY")
    print("=" * 70)
    
    for group in ['high_mean', 'low_variance', 'other']:
        mask = groups == group
        n = mask.sum()
        pct = 100 * n / len(df)
        print(f"\n{group.upper()}: {n} solutions ({pct:.1f}%)")
        
        group_df = df[mask]
        for col in var_cols:
            if col in group_df.columns:
                mean_val = group_df[col].mean()
                std_val = group_df[col].std()
                print(f"  {col:15s}: {mean_val:8.2f} ± {std_val:6.2f}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("DMOO Pareto Front Parallel Coordinates Plot")
    print("=" * 70)
    
    # Load data
    print("\n[1/5] Loading Pareto front data...")
    df, fpath = load_pareto_data()
    
    # Extract features
    print("\n[2/5] Extracting decision variables and objectives...")
    df_features, var_cols, obj_cols = extract_features(df)
    
    # Classify solutions
    print("\n[3/5] Classifying solutions...")
    groups = classify_solutions(df_features, obj_cols)
    print(f"✓ High mean: {(groups == 'high_mean').sum()}")
    print(f"✓ Low variance: {(groups == 'low_variance').sum()}")
    print(f"✓ Other: {(groups == 'other').sum()}")
    
    # Generate plot
    print("\n[4/5] Generating parallel coordinates plot...")
    plot_parallel_coordinates(df_features, var_cols, groups)
    
    # Summary
    print("\n[5/5] Summary statistics...")
    print_summary(df_features, var_cols, groups)
    
    print("\n" + "=" * 70)
    print("✓ Parallel coordinates plot generated successfully!")
    print("=" * 70)


if __name__ == '__main__':
    main()
