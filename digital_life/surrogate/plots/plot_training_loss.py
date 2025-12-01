"""Plot training / validation NLL curves for the heteroskedastic ensemble.

Searches for model state files written by the training script (each member
is expected to save a state dict with a 'loss_curve' key containing the
per-epoch validation NLL). Produces IEEE-friendly figures in `figures/`.

Files created:
 - figures/surrogate_train_loss.png
 - figures/surrogate_train_loss.pdf
 - figures/surrogate_train_loss_tight.png

Usage: run this script from the repository root. It will auto-create the
output folder and print friendly messages if files are missing.
"""

from __future__ import annotations
import os
import sys
import math
from typing import List, Dict, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
except Exception:
    torch = None


MODEL_DIR = os.path.join('surrogate', 'models')
OUT_DIR = 'figures'
os.makedirs(OUT_DIR, exist_ok=True)


def load_member_state(path: str) -> Dict[str, Any]:
    """Load a .pth state file robustly and return the dict inside.

    If PyTorch is available we use `torch.load`; otherwise try `pickle` as a
    fallback (the state dicts are usually torch-saved Python dicts).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f'Model state file not found: {path}')

    if torch is not None:
        try:
            state = torch.load(path, map_location='cpu')
            if isinstance(state, dict):
                return state
        except Exception:
            pass

    # Fallback: try pickle
    import pickle
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        return obj
    raise ValueError(f'Unexpected file content in {path} (not a dict)')


def gather_curves(k: int = 5) -> List[Dict[str, Any]]:
    """Load up to k ensemble member state dicts.

    Returns a list of dicts with keys: 'loss_curve', 'train_curve' (optional),
    'best_epoch', 'best_val_nll' where present.
    """
    members = []
    missing = []
    for i in range(k):
        pth = os.path.join(MODEL_DIR, f'nn_member_{i}.pth')
        if not os.path.exists(pth):
            missing.append(pth)
            continue
        try:
            s = load_member_state(pth)
            members.append({'path': pth, 'state': s})
        except Exception as e:
            print(f'[ERROR] Could not load {pth}: {e}', file=sys.stderr)
    if missing:
        raise FileNotFoundError('Missing model state files; expected 5 members. Missing:\n' + '\n'.join(missing))
    return members


def plot_losses(members: List[Dict[str, Any]]):
    """Assemble and save the training-loss figure.

    The figure is designed to be clean and IEEE-friendly: white background,
    thin lines, muted colors, light gridlines, and a standard one-column
    figure size.
    """
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(6, 4))

    colors = plt.get_cmap('tab10')
    meta = []

    # First pass: inspect whether per-epoch curves are available
    any_curves = False
    parsed = []
    for i, m in enumerate(members):
        st = m['state']
        label = f'Net {i+1}'
        val = st.get('loss_curve') or st.get('val_curve') or st.get('val_loss')
        train = st.get('train_curve')
        item: Dict[str, Any] = {'label': label, 'path': m['path'], 'val': val, 'train': train, 'state': st}
        if isinstance(val, (list, tuple, np.ndarray)):
            any_curves = True
        parsed.append(item)

    if any_curves:
        # Plot the real per-epoch curves
        for i, item in enumerate(parsed):
            val = item['val']
            if not isinstance(val, (list, tuple, np.ndarray)):
                # skip member without curve
                print(f"[WARN] Member {i+1} has no per-epoch curve; skipping line plot")
                info = {'member': i+1, 'path': item['path'], 'val_length': 0,
                        'best_epoch': item['state'].get('best_epoch'), 'best_val_nll': item['state'].get('best_val_nll')}
                if item['train'] is not None:
                    info['train_length'] = len(item['train'])
                meta.append(info)
                continue
            epochs = list(range(1, len(val) + 1))
            ax.plot(epochs, val, label=item['label'], linewidth=1.0, color=colors(i), alpha=0.9)
            info = {'member': i+1, 'path': item['path'], 'val_length': len(val),
                    'best_epoch': item['state'].get('best_epoch'), 'best_val_nll': item['state'].get('best_val_nll')}
            if item['train'] is not None:
                info['train_length'] = len(item['train'])
            meta.append(info)
    else:
        # Fallback: per-epoch curves were not saved. Use `metrics.json` summary
        metrics_path = os.path.join('surrogate', 'models', 'metrics.json')
        if not os.path.exists(metrics_path):
            raise FileNotFoundError('Per-epoch curves not found and metrics.json missing; cannot plot training curves')
        import json
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
        nn_stats = metrics.get('nn_stats', [])
        if not nn_stats:
            raise ValueError('metrics.json does not contain nn_stats; cannot produce fallback plot')
        # Determine epoch range
        max_epoch = max((s.get('best_epoch', 0) or 0) for s in nn_stats)
        if max_epoch < 1:
            max_epoch = 200
        epochs = list(range(1, max_epoch + 1))
        for i, s in enumerate(nn_stats):
            best_epoch = s.get('best_epoch', None)
            best_val = s.get('best_val_nll', None)
            y = best_val if best_val is not None else float('nan')
            # plot a horizontal line at the best validation NLL to indicate level
            ax.plot(epochs, [y] * len(epochs), label=f'Net {i+1}', linewidth=1.0, color=colors(i), alpha=0.9)
            # mark best epoch location if present
            if best_epoch is not None:
                ax.scatter([best_epoch], [y], color=colors(i), s=18)
            meta.append({'member': i+1, 'path': item.get('path') if (item:=parsed[i]) else None,
                         'val_length': 0, 'best_epoch': best_epoch, 'best_val_nll': best_val})
        # add an explanatory subtitle
        ax.set_title('Best validation NLL per member (per-epoch curves not saved)', fontsize=10)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Negative Log Likelihood (NLL)')
    ax.set_title('Training–validation NLL per ensemble member', fontsize=10)
    ax.grid(True, color='#dddddd', linewidth=0.8)
    ax.legend(frameon=False, fontsize=9)
    ax.set_facecolor('white')

    # Save standard and tight versions
    out_png = os.path.join(OUT_DIR, 'surrogate_train_loss.png')
    out_pdf = os.path.join(OUT_DIR, 'surrogate_train_loss.pdf')
    out_png_tight = os.path.join(OUT_DIR, 'surrogate_train_loss_tight.png')

    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf, bbox_inches='tight')
    # tight PNG with tight bbox for LaTeX inclusion
    fig.savefig(out_png_tight, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_png, out_pdf, out_png_tight, meta


def main():
    try:
        members = gather_curves(k=5)
    except FileNotFoundError as e:
        print('[ERROR] Missing files:', e)
        sys.exit(2)

    out_png, out_pdf, out_png_tight, meta = plot_losses(members)

    print('Wrote:', out_png)
    print('Wrote:', out_pdf)
    print('Wrote:', out_png_tight)
    print('\nPer-member metadata:')
    for m in meta:
        print(f"- Net {m['member']}: val_len={m['val_length']}, best_epoch={m.get('best_epoch')}, best_val_nll={m.get('best_val_nll')}")


if __name__ == '__main__':
    main()
