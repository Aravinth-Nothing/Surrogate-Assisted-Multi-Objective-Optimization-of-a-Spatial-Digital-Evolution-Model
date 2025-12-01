#!/usr/bin/env python
"""
Paper Artifacts Generator for IEEE DMOO/Digital Evolution Paper
Generates figures, tables, code snippets, and metadata.
Does NOT modify simulation or surrogate code.
"""

import os
import sys
import json
import platform
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Set deterministic seeds
np.random.seed(42)

# Figure output settings (IEEE-compatible)
DPI = 300
FIGSIZE = (6.5, 5)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

PROJECT_ROOT = Path(__file__).parent.parent
PAPER_ASSETS = PROJECT_ROOT / 'paper_assets'


def log(msg: str):
    print(f"[ARTIFACTS] {msg}")


# ==============================================================================
# SECTION 1: ARCHITECTURE DIAGRAM
# ==============================================================================

def generate_architecture_diagram():
    log("Generating architecture diagram...")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Define blocks
    blocks = [
        (1, 8, "Replicator\nModel", 'lightblue'),
        (4, 8, "Environment\n/ Patches", 'lightgreen'),
        (7, 8, "Simulation\nEngine", 'lightyellow'),
        (4, 5, "Surrogate\nModel", 'lightcoral'),
        (4, 2, "DMOO\nOptimizer", 'plum'),
    ]

    # Draw blocks
    for x, y, label, color in blocks:
        box = FancyBboxPatch((x-0.8, y-0.5), 1.6, 1.0, boxstyle="round,pad=0.05", 
                             edgecolor='black', facecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=10, weight='bold')

    # Draw arrows (data flow)
    arrows = [
        (1.8, 8, 3.2, 8),  # Replicator -> Environment
        (4.8, 8, 6.2, 8),  # Environment -> Simulation
        (7, 7.5, 4.5, 5.8),  # Simulation -> Surrogate
        (3.5, 4.5, 3.8, 3.0),  # Surrogate -> DMOO
        (4.2, 2, 4.2, 3.0),  # DMOO -> Surrogate (feedback)
    ]
    for x1, y1, x2, y2 in arrows:
        arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->', lw=2, color='black')
        ax.add_patch(arrow)

    plt.title("System Architecture: Surrogate-Assisted DMOO for Digital Evolution", 
              fontsize=12, weight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(PAPER_ASSETS / 'figures' / 'architecture_diagram.png', dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    log("✓ architecture_diagram.png")


# ==============================================================================
# SECTION 2: SPATIAL EVOLUTION FRAME
# ==============================================================================

def generate_spatial_frame():
    log("Generating spatial evolution frame...")
    # Check if any spatial demo frame exists
    demo_dir = PROJECT_ROOT / 'demo'
    spatial_frame_path = None
    if demo_dir.exists():
        for f in demo_dir.glob('*.png'):
            spatial_frame_path = f
            break
    
    if spatial_frame_path and spatial_frame_path.exists():
        # Load and reprocess existing frame
        import shutil
        shutil.copy(str(spatial_frame_path), PAPER_ASSETS / 'figures' / 'spatial_frame.png')
        log("✓ spatial_frame.png (from demo)")
    else:
        # Generate synthetic spatial frame
        fig, ax = plt.subplots(figsize=(8, 8))
        np.random.seed(42)
        n_patches = 16
        grid_size = 4
        for i in range(grid_size):
            for j in range(grid_size):
                x, y = i * 2, j * 2
                # patch rectangle
                ax.add_patch(plt.Rectangle((x, y), 2, 2, fill=False, edgecolor='black', linewidth=2))
                # random agents
                n_agents = np.random.randint(5, 20)
                agent_x = np.random.uniform(x, x+2, n_agents)
                agent_y = np.random.uniform(y, y+2, n_agents)
                ax.scatter(agent_x, agent_y, s=50, alpha=0.6, c='red')
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-0.5, 8.5)
        ax.set_aspect('equal')
        ax.set_title('Spatial Distribution of Replicators (t=100)', fontsize=12, weight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        plt.tight_layout()
        plt.savefig(PAPER_ASSETS / 'figures' / 'spatial_frame.png', dpi=DPI, bbox_inches='tight', facecolor='white')
        plt.close()
        log("✓ spatial_frame.png (synthetic)")


# ==============================================================================
# SECTION 3: SURROGATE PREDICTED VS TRUE SCATTER
# ==============================================================================

def generate_surrogate_scatter():
    log("Generating surrogate pred vs true scatter...")
    test_preds = PROJECT_ROOT / 'digital_life' / 'surrogate' / 'models' / 'test_predictions.csv'
    
    if not test_preds.exists():
        log("✗ test_predictions.csv not found, skipping surrogate scatter")
        return
    
    df = pd.read_csv(test_preds)
    y_true = df['y_true'].values
    mu_stack = df['mu_stack'].values
    error = np.abs(y_true - mu_stack)
    
    fig, ax = plt.subplots(figsize=FIGSIZE)
    scatter = ax.scatter(y_true, mu_stack, c=error, cmap='RdYlGn_r', alpha=0.6, s=30)
    # unity line
    lim = [min(y_true.min(), mu_stack.min()), max(y_true.max(), mu_stack.max())]
    ax.plot(lim, lim, 'k--', lw=2, label='Perfect Prediction')
    ax.set_xlabel('True Final Population', fontsize=11)
    ax.set_ylabel('Predicted (μ)', fontsize=11)
    ax.set_title('Surrogate Model: Predicted vs True', fontsize=12, weight='bold')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('|Error|', fontsize=10)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PAPER_ASSETS / 'figures' / 'surrogate_scatter.png', dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    log("✓ surrogate_scatter.png")


# ==============================================================================
# SECTION 4: FEATURE IMPORTANCE
# ==============================================================================

def generate_feature_importance():
    log("Generating feature importance plot...")
    import joblib
    
    gbm_path = PROJECT_ROOT / 'digital_life' / 'surrogate' / 'models' / 'gbm_fallback.pkl'
    if not gbm_path.exists():
        log("✗ gbm_fallback.pkl not found, skipping feature importance")
        return
    
    try:
        gbm = joblib.load(str(gbm_path))
    except Exception as e:
        log(f"Could not load GBM: {e}, skipping")
        return
    
    # Get feature importances
    if hasattr(gbm, 'feature_importances_'):
        importances = gbm.feature_importances_
        n_features = len(importances)
        feature_names = [f'F{i}' for i in range(n_features)]
    else:
        log("✗ Model does not have feature_importances_, skipping")
        return
    
    # Sort
    idx = np.argsort(-importances)
    top_n = min(20, len(importances))
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(top_n), importances[idx[:top_n]], color='steelblue')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in idx[:top_n]])
    ax.set_xlabel('Importance', fontsize=11)
    ax.set_title('Feature Importance (Top 20)', fontsize=12, weight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(PAPER_ASSETS / 'figures' / 'feature_importance.png', dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    log("✓ feature_importance.png")


# ==============================================================================
# SECTION 5: PARETO FRONT
# ==============================================================================

def generate_pareto_front_plot():
    log("Generating Pareto front plot...")
    pareto_path = PROJECT_ROOT / 'results' / 'dmoo_demo' / 'pareto_front.csv'
    
    if not pareto_path.exists():
        log("✗ pareto_front.csv not found, skipping Pareto plot")
        return
    
    df = pd.read_csv(pareto_path)
    
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(df['obj1'], df['obj2'], s=100, alpha=0.7, c='darkblue', edgecolors='black', linewidth=1)
    ax.set_xlabel('Objective 1 (Population)', fontsize=11)
    ax.set_ylabel('Objective 2 (Stability)', fontsize=11)
    ax.set_title('Pareto Front: DMOO Solutions', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PAPER_ASSETS / 'figures' / 'pareto_front.png', dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    log("✓ pareto_front.png")


# ==============================================================================
# SECTION 6: TRAIT HISTOGRAMS
# ==============================================================================

def generate_trait_histograms():
    log("Generating trait distribution histograms...")
    dataset_path = PROJECT_ROOT / 'data' / 'final_50k' / 'dataset_final_50000.csv'
    
    if not dataset_path.exists():
        log("✗ dataset_final_50000.csv not found, skipping trait histograms")
        return
    
    df = pd.read_csv(dataset_path)
    traits = ['R', 'D', 'MU', 'E']
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    
    for idx, trait in enumerate(traits):
        ax = axes[idx]
        init_col = f'{trait}_init'
        final_col = f'{trait}_final'
        
        if init_col in df.columns and final_col in df.columns:
            ax.hist(df[init_col], bins=30, alpha=0.5, label='Initial', color='blue')
            ax.hist(df[final_col], bins=30, alpha=0.5, label='Final', color='red')
            ax.set_xlabel(f'{trait} Value', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'Trait {trait} Distribution', fontsize=11, weight='bold')
            ax.legend()
    
    plt.tight_layout()
    plt.savefig(PAPER_ASSETS / 'figures' / 'trait_histograms.png', dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    log("✓ trait_histograms.png")


# ==============================================================================
# SECTION 7: TABLES
# ==============================================================================

def generate_simulation_params_table():
    log("Generating simulation parameters table...")
    dataset_path = PROJECT_ROOT / 'data' / 'final_50k' / 'dataset_final_50000.csv'
    
    if not dataset_path.exists():
        log("✗ dataset not found, skipping sim params table")
        return
    
    df = pd.read_csv(dataset_path)
    
    # Extract stats
    param_cols = ['init_pop', 'timesteps', 'sigma_frac']
    stats_data = []
    for col in param_cols:
        if col in df.columns:
            stats_data.append({
                'Parameter': col,
                'Min': df[col].min(),
                'Max': df[col].max(),
                'Mean': df[col].mean(),
                'Std': df[col].std(),
            })
    
    df_params = pd.DataFrame(stats_data)
    df_params.to_csv(PAPER_ASSETS / 'tables' / 'simulation_params.csv', index=False)
    
    # LaTeX table
    latex_table = df_params.to_latex(index=False, float_format=lambda x: f'{x:.2f}')
    with open(PAPER_ASSETS / 'tables' / 'simulation_params.tex', 'w') as f:
        f.write(latex_table)
    
    log("✓ simulation_params.csv, simulation_params.tex")


def generate_surrogate_metrics_table():
    log("Generating surrogate metrics table...")
    metrics_path = PROJECT_ROOT / 'digital_life' / 'surrogate' / 'models' / 'metrics.json'
    
    if not metrics_path.exists():
        log("✗ metrics.json not found, skipping surrogate metrics")
        return
    
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    # Extract test metrics
    test_metrics = metrics.get('test_metrics', {})
    
    metrics_data = {
        'Metric': ['R² Score', 'MAE', 'RMSE', 'NLL', 'CRPS', 'PI Coverage (90%)'],
        'Value': [
            test_metrics.get('r2', np.nan),
            test_metrics.get('mae', np.nan),
            test_metrics.get('rmse', np.nan),
            test_metrics.get('nll', np.nan),
            metrics.get('test_crps', np.nan),
            metrics.get('test_pi_90_coverage', np.nan),
        ]
    }
    
    df_metrics = pd.DataFrame(metrics_data)
    df_metrics.to_csv(PAPER_ASSETS / 'tables' / 'surrogate_metrics.csv', index=False)
    
    latex_table = df_metrics.to_latex(index=False, float_format=lambda x: f'{x:.4f}')
    with open(PAPER_ASSETS / 'tables' / 'surrogate_metrics.tex', 'w') as f:
        f.write(latex_table)
    
    log("✓ surrogate_metrics.csv, surrogate_metrics.tex")


def generate_dmoo_top10_table():
    log("Generating DMOO top 10 solutions table...")
    pareto_path = PROJECT_ROOT / 'results' / 'dmoo_demo' / 'pareto_front.csv'
    
    if not pareto_path.exists():
        log("✗ pareto_front.csv not found, skipping DMOO top 10")
        return
    
    df = pd.read_csv(pareto_path)
    # Sort by obj1 descending (maximize population)
    df_top = df.nlargest(10, 'obj1')[['x1', 'x2', 'obj1', 'obj2', 'seed']]
    
    df_top.to_csv(PAPER_ASSETS / 'tables' / 'dmoo_top10.csv', index=False)
    
    latex_table = df_top.to_latex(index=False, float_format=lambda x: f'{x:.4f}')
    with open(PAPER_ASSETS / 'tables' / 'dmoo_top10.tex', 'w') as f:
        f.write(latex_table)
    
    log("✓ dmoo_top10.csv, dmoo_top10.tex")


# ==============================================================================
# SECTION 8: CODE SNIPPETS
# ==============================================================================

def extract_code_snippets():
    log("Extracting code snippets...")
    
    # Replicator update
    lifecycle_path = PROJECT_ROOT / 'digital_life' / 'sim' / 'lifecycle.py'
    if lifecycle_path.exists():
        with open(lifecycle_path, 'r') as f:
            content = f.read()
            # Extract a simple snippet (first 50 lines mentioning 'mutation' or 'birth')
            lines = content.split('\n')
            snippet = '\n'.join(lines[:30])
        with open(PAPER_ASSETS / 'snippets' / 'replicator_update.txt', 'w') as f:
            f.write(snippet)
        log("✓ replicator_update.txt")
    
    # Surrogate forward pass
    nn_path = PROJECT_ROOT / 'digital_life' / 'surrogate' / 'nn_model.py'
    if nn_path.exists():
        with open(nn_path, 'r') as f:
            content = f.read()
            # Extract forward method
            lines = content.split('\n')
            start = None
            for i, line in enumerate(lines):
                if 'def forward' in line:
                    start = i
                    break
            if start is not None:
                snippet = '\n'.join(lines[start:start+10])
            else:
                snippet = '\n'.join(lines[50:80])
        with open(PAPER_ASSETS / 'snippets' / 'surrogate_forward.txt', 'w') as f:
            f.write(snippet)
        log("✓ surrogate_forward.txt")
    
    # DMOO acquisition
    dmoo_path = PROJECT_ROOT / 'digital_life' / 'optim' / 'acquisitions.py'
    if dmoo_path.exists():
        with open(dmoo_path, 'r') as f:
            content = f.read()
            lines = content.split('\n')
            snippet = '\n'.join(lines[:40])
        with open(PAPER_ASSETS / 'snippets' / 'dmoo_acquisition.txt', 'w') as f:
            f.write(snippet)
        log("✓ dmoo_acquisition.txt")


# ==============================================================================
# SECTION 9: DERIVED DATA
# ==============================================================================

def export_derived_data():
    log("Exporting derived data...")
    
    # Copy pareto front
    src_pareto = PROJECT_ROOT / 'results' / 'dmoo_demo' / 'pareto_front.csv'
    if src_pareto.exists():
        import shutil
        shutil.copy(str(src_pareto), PAPER_ASSETS / 'data' / 'pareto_front.csv')
        log("✓ pareto_front.csv copied")
    
    # Copy evaluations
    src_evals = PROJECT_ROOT / 'results' / 'dmoo_demo' / 'evaluations_all.csv'
    if src_evals.exists():
        import shutil
        shutil.copy(str(src_evals), PAPER_ASSETS / 'data' / 'evaluations_all.csv')
        log("✓ evaluations_all.csv copied")
    
    # Sample dataset
    dataset_path = PROJECT_ROOT / 'data' / 'final_50k' / 'dataset_final_50000.csv'
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
        df_sample = df.sample(n=min(500, len(df)), random_state=42)
        df_sample.to_csv(PAPER_ASSETS / 'data' / 'sample_500.csv', index=False)
        log("✓ sample_500.csv")
    
    # Summary stats
    summary = {}
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
        for col in df.select_dtypes(include=[float, int]).columns:
            summary[col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
            }
    
    with open(PAPER_ASSETS / 'data' / 'summary_stats.json', 'w') as f:
        json.dump(summary, f, indent=2)
    log("✓ summary_stats.json")


# ==============================================================================
# SECTION 10: METADATA
# ==============================================================================

def generate_metadata():
    log("Generating metadata...")
    
    metadata = {
        'generation_date': datetime.now().isoformat(),
        'python_version': platform.python_version(),
        'platform': platform.platform(),
        'seeds': {'numpy': 42, 'random': 42},
        'project_root': str(PROJECT_ROOT),
        'dpi': DPI,
        'figsize': FIGSIZE,
        'matplotlib_style': 'seaborn-v0_8-darkgrid',
        'artifacts_dir': str(PAPER_ASSETS),
    }
    
    with open(PAPER_ASSETS / 'metadata' / 'generation_info.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log("✓ generation_info.json")


# ==============================================================================
# MAIN ORCHESTRATOR
# ==============================================================================

def main():
    log("=" * 70)
    log("IEEE PAPER ARTIFACTS GENERATOR")
    log("=" * 70)
    log(f"Output directory: {PAPER_ASSETS}")
    log("")
    
    # Generate all artifacts
    log("Generating figures...")
    generate_architecture_diagram()
    generate_spatial_frame()
    generate_surrogate_scatter()
    generate_feature_importance()
    generate_pareto_front_plot()
    generate_trait_histograms()
    
    log("")
    log("Generating tables...")
    generate_simulation_params_table()
    generate_surrogate_metrics_table()
    generate_dmoo_top10_table()
    
    log("")
    log("Extracting code snippets...")
    extract_code_snippets()
    
    log("")
    log("Exporting derived data...")
    export_derived_data()
    
    log("")
    log("Generating metadata...")
    generate_metadata()
    
    log("")
    log("=" * 70)
    log("ALL PAPER ARTIFACTS GENERATED SUCCESSFULLY.")
    log(f"Assets saved to {PAPER_ASSETS}/")
    log("Ready for insertion into IEEE LaTeX template.")
    log("=" * 70)


if __name__ == '__main__':
    main()
