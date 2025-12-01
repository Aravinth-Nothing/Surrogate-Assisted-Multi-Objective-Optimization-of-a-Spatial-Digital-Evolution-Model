"""Plot training diagnostics produced by the ensemble training script.

Provides `plot_all_training_diagnostics(model_dir, out_dir)` which reads
`training_curves.pkl` and `ensemble_disagreement.npy` from `model_dir` and
writes plots into `out_dir`.

Style: IEEE-friendly per request.
"""
from __future__ import annotations
import os
from typing import Dict, Any
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def moving_average(x, window=50):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    if window <= 1:
        return x
    cumsum = np.cumsum(np.insert(x, 0, 0.0))
    ma = (cumsum[window:] - cumsum[:-window]) / float(window)
    # pad to same length: pre-pad with NaNs to align
    pad = np.full(window - 1, np.nan)
    return np.concatenate([pad, ma])


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def plot_all_training_diagnostics(model_dir: str = 'surrogate/models', out_dir: str = None):
    if out_dir is None:
        out_dir = os.path.join(model_dir, 'plots')
    _ensure_dir(out_dir)

    # load curves
    pkl_path = os.path.join(model_dir, 'training_curves.pkl')
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f'training_curves.pkl not found in {model_dir}')
    with open(pkl_path, 'rb') as f:
        curves: Dict[str, Any] = pickle.load(f)

    disc_path = os.path.join(model_dir, 'ensemble_disagreement.npy')
    ensemble_disagreement = None
    if os.path.exists(disc_path):
        ensemble_disagreement = np.load(disc_path)

    plt.style.use('seaborn-v0_8-whitegrid')
    fontsize = 10
    lw = 1.5
    colors = plt.get_cmap('tab10')

    # Plot 1: Training NLL per epoch
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    for i, key in enumerate(sorted(curves.keys())):
        train_epochs = np.asarray(curves[key].get('train_epochs', []) or [])
        if train_epochs.size:
            epochs = np.arange(1, train_epochs.size + 1)
            ax1.plot(epochs, train_epochs, label=f'Net {i+1}', linewidth=lw, color=colors(i))
    ax1.set_title('Training NLL per Ensemble Member', fontsize=fontsize)
    ax1.set_xlabel('Epoch', fontsize=fontsize)
    ax1.set_ylabel('Negative Log Likelihood (NLL)', fontsize=fontsize)
    ax1.legend(frameon=False, fontsize=9)
    fig1.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'train_nll.png'), dpi=300)
    fig1.savefig(os.path.join(out_dir, 'train_nll.pdf'))
    plt.close(fig1)

    # Plot 2: Validation NLL per epoch
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for i, key in enumerate(sorted(curves.keys())):
        val_epochs = np.asarray(curves[key].get('val_epochs', []) or [])
        if val_epochs.size:
            epochs = np.arange(1, val_epochs.size + 1)
            ax2.plot(epochs, val_epochs, label=f'Net {i+1}', linewidth=lw, color=colors(i))
    ax2.set_title('Validation NLL per Ensemble Member', fontsize=fontsize)
    ax2.set_xlabel('Epoch', fontsize=fontsize)
    ax2.set_ylabel('Negative Log Likelihood (NLL)', fontsize=fontsize)
    ax2.legend(frameon=False, fontsize=9)
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'val_nll.png'), dpi=300)
    fig2.savefig(os.path.join(out_dir, 'val_nll.pdf'))
    plt.close(fig2)

    # Plot 3: Smoothed mini-batch loss
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    # plot one representative or all if available
    plotted = False
    for i, key in enumerate(sorted(curves.keys())):
        batch_losses = np.asarray(curves[key].get('batch_losses', []) or [])
        if batch_losses.size:
            sm = moving_average(batch_losses, window=50)
            ax3.plot(np.arange(1, sm.size + 1), sm, label=f'Net {i+1}', linewidth=lw, alpha=0.9, color=colors(i))
            plotted = True
    if not plotted:
        ax3.text(0.5, 0.5, 'No batch loss data available', ha='center', va='center')
    ax3.set_title('Smoothed Mini-batch NLL (window=50)', fontsize=fontsize)
    ax3.set_xlabel('Batch index', fontsize=fontsize)
    ax3.set_ylabel('Smoothed NLL', fontsize=fontsize)
    ax3.legend(frameon=False, fontsize=9)
    fig3.tight_layout()
    fig3.savefig(os.path.join(out_dir, 'batch_loss_smoothed.png'), dpi=300)
    plt.close(fig3)

    # Plot 4: Ensemble disagreement
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    if ensemble_disagreement is not None and ensemble_disagreement.size:
        epochs = np.arange(1, ensemble_disagreement.size + 1)
        ax4.plot(epochs, ensemble_disagreement, linewidth=lw, color=colors(0))
        ax4.set_xlabel('Epoch', fontsize=fontsize)
        ax4.set_ylabel('Mean variance of mu across members', fontsize=fontsize)
        ax4.set_title('Ensemble disagreement (validation)', fontsize=fontsize)
    else:
        ax4.text(0.5, 0.5, 'No ensemble disagreement data available', ha='center', va='center')
    fig4.tight_layout()
    fig4.savefig(os.path.join(out_dir, 'ensemble_disagreement.png'), dpi=300)
    plt.close(fig4)

    # Plot 5: 2x2 panel
    figp, axs = plt.subplots(2, 2, figsize=(10, 8))
    ax = axs[0, 0]
    for i, key in enumerate(sorted(curves.keys())):
        train_epochs = np.asarray(curves[key].get('train_epochs', []) or [])
        if train_epochs.size:
            ax.plot(np.arange(1, train_epochs.size + 1), train_epochs, linewidth=lw, color=colors(i))
    ax.set_title('Train NLL', fontsize=fontsize)

    ax = axs[0, 1]
    for i, key in enumerate(sorted(curves.keys())):
        val_epochs = np.asarray(curves[key].get('val_epochs', []) or [])
        if val_epochs.size:
            ax.plot(np.arange(1, val_epochs.size + 1), val_epochs, linewidth=lw, color=colors(i))
    ax.set_title('Val NLL', fontsize=fontsize)

    ax = axs[1, 0]
    plotted_any = False
    for i, key in enumerate(sorted(curves.keys())):
        batch_losses = np.asarray(curves[key].get('batch_losses', []) or [])
        if batch_losses.size:
            sm = moving_average(batch_losses, window=50)
            ax.plot(np.arange(1, sm.size + 1), sm, linewidth=lw, color=colors(i))
            plotted_any = True
    if not plotted_any:
        ax.text(0.5, 0.5, 'No batch loss', ha='center', va='center')
    ax.set_title('Batch loss (smoothed)', fontsize=fontsize)

    ax = axs[1, 1]
    if ensemble_disagreement is not None and ensemble_disagreement.size:
        ax.plot(np.arange(1, ensemble_disagreement.size + 1), ensemble_disagreement, linewidth=lw, color=colors(0))
    else:
        ax.text(0.5, 0.5, 'No disagreement', ha='center', va='center')
    ax.set_title('Ensemble disagreement', fontsize=fontsize)

    figp.tight_layout()
    figp.savefig(os.path.join(out_dir, 'surrogate_diagnostics_panel.png'), dpi=300)
    plt.close(figp)


if __name__ == '__main__':
    # convenience CLI when run directly
    plot_all_training_diagnostics('surrogate/models', os.path.join('surrogate', 'models', 'plots'))
