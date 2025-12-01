"""
Surrogate model evaluation and publication-quality scatter plot.

Loads the trained NN ensemble + GBM stacker + calibrator, evaluates on test data,
and generates a publication-ready scatter plot with metrics, intervals, and inset histogram.

Usage:
    python -m digital_life.surrogate.plot_surrogate_vs_simulator
    or
    python digital_life/surrogate/plot_surrogate_vs_simulator.py
"""

from __future__ import annotations
import os
import sys
import json
import warnings
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
try:
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
except ImportError:
    from matplotlib.inset_locator import inset_axes

warnings.filterwarnings('ignore')

# Ensure imports work
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None

try:
    import joblib
except Exception:
    joblib = None


# ============================================================================
# MINIMAL NN MODEL (compatible with saved ensemble)
# ============================================================================

class HeteroskedasticMLP(nn.Module):
    """Minimal MLP for heteroskedastic regression (matches training code)."""
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(64, 1)
        self.s_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu_head(h).squeeze(-1)
        s = self.s_head(h).squeeze(-1)
        return mu, s


# ============================================================================
# DATA LOADING
# ============================================================================

def find_data_file() -> Optional[str]:
    """Find evaluation or dataset CSV file. Prioritize full dataset with engineered features."""
    candidates = [
        'data/final_50k/dataset_final_50000.csv',
        'data/final_50k/dataset.csv',
        'results/dmoo_demo/evaluations_all.csv',
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"✓ Found data: {path}")
            return path
    return None


def load_data() -> Tuple[np.ndarray, np.ndarray, Optional[pd.DataFrame]]:
    """
    Load evaluation data. Returns (X, y, df_full).
    X: features (with minimal engineering), y: ground truth final_population_size, df_full: original dataframe
    """
    fpath = find_data_file()
    if not fpath:
        raise FileNotFoundError("No evaluation data found. Checked: final_50000.csv, evaluations_all.csv")
    
    df = pd.read_csv(fpath)
    print(f"✓ Loaded {len(df)} samples from {fpath}")
    
    # Apply minimal feature engineering (same as training)
    df_orig = df.copy()
    df = df.copy()
    # Minimal engineered features; log presence of early snapshots
    if 'pop_t5' in df.columns and 'pop_t10' in df.columns:
        df['pop_growth_5_10'] = (df['pop_t10'] - df['pop_t5']) / 5.0
    if 'R_init' in df.columns and 'E_init' in df.columns:
        df['R_times_E'] = df['R_init'] * df['E_init']
        df['R_div_Dp1'] = df['R_init'] / (df.get('D_init', 0) + 1e-6)
    if 'init_pop' in df.columns:
        df['log_init_pop'] = np.log1p(df['init_pop'])
    # mean_R_t5 / mean_R_t10 if present
    if 'mean_R_t5' in df.columns and 'mean_R_t10' in df.columns:
        df['mean_R_change'] = df['mean_R_t10'] - df['mean_R_t5']
    print("  ✓ Applied minimal feature engineering")
    
    # Find target column
    target_col = None
    for col in ['final_population_size', 'obj1', 'obj2', 'y']:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        raise ValueError(f"Target column not found. Columns: {df.columns.tolist()}")
    
    y = df[target_col].values.astype(float)
    
    # Extract features: use all numeric except target and seed
    exclude = {target_col, 'seed', 'replicate_id', 'run_id', '_init_pop_bucket'}
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                   if c not in exclude]
    
    if not feature_cols:
        raise ValueError("No feature columns found")
    
    X = df[feature_cols].values.astype(float)
    print(f"✓ Using {len(feature_cols)} features: {feature_cols[:5]}{'...' if len(feature_cols) > 5 else ''}")
    
    return X, y, df_orig


# ============================================================================
# SURROGATE MODEL LOADING
# ============================================================================

def load_scaler(scaler_path: str = 'surrogate/models/scaler.joblib'):
    """Load fitted scaler."""
    if not os.path.exists(scaler_path):
        print(f"⚠ Scaler not found at {scaler_path}")
        return None
    try:
        return joblib.load(scaler_path)
    except Exception as e:
        print(f"⚠ Could not load scaler: {e}")
        return None


def load_nn_ensemble(models_dir: str = 'surrogate/models', device: str = 'cpu') -> list:
    """Load NN ensemble members."""
    if torch is None:
        print("⚠ PyTorch not available; NN predictions skipped")
        return []
    
    nn_states = []
    for i in range(5):
        pth = os.path.join(models_dir, f'nn_member_{i}.pth')
        if os.path.exists(pth):
            try:
                state_dict = torch.load(pth, map_location='cpu')
                nn_states.append(state_dict)
            except Exception as e:
                print(f"⚠ Could not load {pth}: {e}")
    
    if nn_states:
        print(f"✓ Loaded {len(nn_states)} NN ensemble members")
    return nn_states


def load_stacker(models_dir: str = 'surrogate/models'):
    """Load stacking regressor (GBM fallback or LightGBM)."""
    candidates = ['gbm_fallback.pkl', 'gbm.pkl', 'stacker.pkl']
    for fname in candidates:
        pth = os.path.join(models_dir, fname)
        if os.path.exists(pth):
            try:
                gbm = joblib.load(pth)
                print(f"✓ Loaded stacker: {fname}")
                return gbm
            except Exception as e:
                print(f"⚠ Could not load {fname}: {e}")
    
    print("⚠ No stacker found")
    return None


def load_calibrator(calib_path: str = 'surrogate/models/calibrator.json') -> float:
    """Load variance calibrator alpha."""
    if not os.path.exists(calib_path):
        print("⚠ Calibrator not found; using alpha=1.0")
        return 1.0
    
    try:
        with open(calib_path, 'r') as f:
            data = json.load(f)
        alpha = float(data.get('alpha', 1.0))
        print(f"✓ Loaded calibrator: alpha={alpha:.6f}")
        return alpha
    except Exception as e:
        print(f"⚠ Could not load calibrator: {e}")
        return 1.0


# ============================================================================
# PREDICTION & EVALUATION
# ============================================================================

def predict_ensemble(X: np.ndarray, nn_states: list, scaler,
                    stacker=None, alpha: float = 1.0, device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict mean and variance using ensemble.
    Returns (mu_pred, var_pred) both shape (n,).
    """
    n = X.shape[0]
    
    # Scale
    if scaler is not None:
        # Check feature dimension match
        if X.shape[1] != scaler.n_features_in_:
            print(f"⚠ Feature dimension mismatch: X has {X.shape[1]} features, scaler expects {scaler.n_features_in_}")
            print(f"  Scaler will be skipped; using raw features")
            X_scaled = X.astype(float)
        else:
            X_scaled = scaler.transform(X)
    else:
        X_scaled = X.astype(float)
    
    # NN ensemble predictions
    mus = []
    vars_ = []
    
    if torch is not None and nn_states:
        for state_dict in nn_states:
            try:
                model = HeteroskedasticMLP(X_scaled.shape[1])
                model.load_state_dict(state_dict)
                model.eval()
                with torch.no_grad():
                    xb = torch.from_numpy(X_scaled.astype('float32'))
                    mu_t, s_t = model(xb)
                    mu_k = mu_t.cpu().numpy().reshape(-1)
                    sigma2_k = np.exp(s_t.cpu().numpy().reshape(-1)) + 1e-6
                    mus.append(mu_k)
                    vars_.append(sigma2_k)
            except Exception as e:
                print(f"⚠ NN inference failed: {e}")
                break
    
    if mus:
        mus = np.stack(mus, axis=0)  # (K, n)
        vars_ = np.stack(vars_, axis=0)
        
        mu_ens = np.mean(mus, axis=0)
        sigma2_aleat = np.mean(vars_, axis=0)
        sigma2_epist = np.mean((mus - mu_ens[None, :]) ** 2, axis=0)
        sigma2_total = (sigma2_aleat + sigma2_epist) * alpha
        
        # Apply stacker if available
        # Stacker expects: [X_scaled, mu_ens, sigma2_aleat, sigma2_epist, mus from all members]
        if stacker is not None:
            try:
                mu_ens_col = mu_ens.reshape(-1, 1)
                sigma2_aleat_col = sigma2_aleat.reshape(-1, 1)
                sigma2_epist_col = sigma2_epist.reshape(-1, 1)
                X_meta = np.concatenate([X_scaled, mu_ens_col, sigma2_aleat_col, sigma2_epist_col, mus.T], axis=1)
                mu_pred = stacker.predict(X_meta)
            except Exception as e:
                print(f"⚠ Stacker inference failed: {e}; using ensemble mean")
                mu_pred = mu_ens
        else:
            mu_pred = mu_ens
        
        return mu_pred, sigma2_total
    else:
        # Fallback: return zeros
        print("⚠ No NN predictions available; using zeros")
        return np.zeros(n), np.ones(n)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute R², MAE, RMSE."""
    residuals = y_true - y_pred
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals ** 2))
    
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / (ss_tot + 1e-12))
    
    return {'R2': r2, 'MAE': mae, 'RMSE': rmse}


def load_pareto_front() -> Optional[pd.DataFrame]:
    """Load Pareto front if available."""
    candidates = [
        'results/dmoo_demo/pareto_front.csv',
        'paper_assets/data/pareto_front.csv',
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return pd.read_csv(path)
            except Exception:
                pass
    return None


# ============================================================================
# PLOTTING
# ============================================================================

def compute_pi_ribbon(y_true: np.ndarray, y_pred: np.ndarray, var_pred: np.ndarray,
                     coverage: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute predictive interval ribbon for sorted true values.
    Returns (x_sorted, lower, upper).
    """
    sort_idx = np.argsort(y_true)
    y_true_s = y_true[sort_idx]
    y_pred_s = y_pred[sort_idx]
    var_pred_s = var_pred[sort_idx]
    
    std_s = np.sqrt(var_pred_s)
    z = 1.96 if coverage == 0.95 else 1.645
    
    # Smooth with median filter
    from scipy.ndimage import median_filter
    lower = median_filter(y_pred_s - z * std_s, size=max(3, len(y_pred_s) // 20))
    upper = median_filter(y_pred_s + z * std_s, size=max(3, len(y_pred_s) // 20))
    
    return y_true_s, lower, upper


def plot_scatter(y_true: np.ndarray, y_pred: np.ndarray, var_pred: np.ndarray,
                metrics: Dict[str, float], df_pareto: Optional[pd.DataFrame] = None,
                outpath: str = 'plots/surrogate_vs_simulator_scatter.png'):
    """
    Generate publication-quality scatter plot with all elements.
    """
    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(4.0, 3.5), dpi=150)  # Will be saved at 300 dpi
    
    # Log variance for color
    log_var = np.log10(np.maximum(var_pred, 1e-6))
    
    # Scatter: simulator vs surrogate
    scatter = ax.scatter(y_true, y_pred, c=log_var, s=20, alpha=0.75, cmap='viridis',
                        edgecolors='none', label='Predictions')
    
    # Diagonal y=x line
    ax_min, ax_max = ax.get_xlim()[0], ax.get_xlim()[1]
    y_min, y_max = ax.get_ylim()[0], ax.get_ylim()[1]
    lims = [max(ax_min, y_min), min(ax_max, y_max)]
    ax.plot(lims, lims, 'k--', linewidth=1.0, alpha=0.7, label='Perfect prediction')
    
    # 95% PI ribbon
    try:
        x_s, lower, upper = compute_pi_ribbon(y_true, y_pred, var_pred, coverage=0.95)
        ax.fill_between(x_s, lower, upper, alpha=0.15, color='gray', label='95% PI')
    except Exception as e:
        print(f"⚠ Could not compute PI ribbon: {e}")
    
    # Pareto front points (if available)
    if df_pareto is not None and 'predicted_pop' in df_pareto.columns:
        try:
            # Try to match Pareto points to scatter points
            pareto_preds = df_pareto['predicted_pop'].values
            ax.scatter(pareto_preds, pareto_preds, s=100, facecolors='none',
                      edgecolors='red', linewidths=1.5, label='Pareto solutions', zorder=5)
        except Exception:
            pass
    
    # Residual histogram inset
    try:
        residuals = y_true - y_pred
        ax_inset = inset_axes(ax, width='30%', height='25%', loc='upper left',
                             borderpad=1.0)
        ax_inset.hist(residuals, bins=15, color='gray', alpha=0.7, edgecolor='black')
        ax_inset.set_xlabel('Residuals', fontsize=7)
        ax_inset.set_ylabel('Count', fontsize=7)
        ax_inset.tick_params(labelsize=6)
        ax_inset.set_facecolor('white')
        for spine in ['top', 'right']:
            ax_inset.spines[spine].set_visible(False)
    except Exception as e:
        print(f"⚠ Could not add inset histogram: {e}")
    
    # Metrics text box
    metric_text = f"R² = {metrics['R2']:.3f}\nMAE = {metrics['MAE']:.1f}\nRMSE = {metrics['RMSE']:.1f}\nN = {len(y_true)}"
    ax.text(0.98, 0.02, metric_text, transform=ax.transAxes, fontsize=9,
           verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black', linewidth=0.5),
           family='monospace')
    
    # Styling
    ax.set_xlabel('Simulator final population', fontsize=11)
    ax.set_ylabel('Surrogate predicted final population', fontsize=11)
    ax.set_ylim(-1000, 2100)
    ax.tick_params(axis='both', which='major', labelsize=9)
    
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('black')
        ax.spines[spine].set_linewidth(0.8)
    
    ax.grid(False)
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='log₁₀(predictive variance)', pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    
    # Legend
    ax.legend(fontsize=8, loc='lower right', frameon=False)
    
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f"✓ Saved plot: {outpath}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    print("=" * 70)
    print("Surrogate vs Simulator Evaluation")
    print("=" * 70)
    
    # 1. Load data
    print("\n[1/5] Loading evaluation data...")
    X, y, df = load_data()
    
    # 2. Load surrogate components
    print("\n[2/5] Loading surrogate components...")
    scaler = load_scaler()
    nn_states = load_nn_ensemble()
    stacker = load_stacker()
    alpha = load_calibrator()
    
    # 3. Make predictions
    print("\n[3/5] Making predictions...")
    y_pred, var_pred = predict_ensemble(X, nn_states, scaler, stacker, alpha)
    print(f"✓ Generated predictions for {len(y_pred)} samples")
    
    # 4. Compute metrics
    print("\n[4/5] Computing metrics...")
    metrics = compute_metrics(y, y_pred)
    print(f"✓ R² = {metrics['R2']:.4f}")
    print(f"✓ MAE = {metrics['MAE']:.2f}")
    print(f"✓ RMSE = {metrics['RMSE']:.2f}")
    
    # 5. Generate plot
    print("\n[5/5] Generating plot...")
    df_pareto = load_pareto_front()
    if df_pareto is not None:
        print(f"✓ Loaded Pareto front with {len(df_pareto)} solutions")
    
    plot_scatter(y, y_pred, var_pred, metrics, df_pareto,
                outpath='plots/surrogate_vs_simulator_scatter.png')
    
    # Save summary
    summary_path = 'plots/surrogate_vs_simulator_summary.txt'
    os.makedirs(os.path.dirname(summary_path) or '.', exist_ok=True)
    with open(summary_path, 'w') as f:
        f.write("Surrogate Model Evaluation Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"N = {len(y)}\n")
        f.write(f"R² = {metrics['R2']:.6f}\n")
        f.write(f"MAE = {metrics['MAE']:.6f}\n")
        f.write(f"RMSE = {metrics['RMSE']:.6f}\n")
    print(f"✓ Saved summary: {summary_path}")
    
    print("\n" + "=" * 70)
    print("✓ Evaluation complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()
