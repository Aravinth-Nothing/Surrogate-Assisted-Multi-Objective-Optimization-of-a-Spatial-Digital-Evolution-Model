#!/usr/bin/env python3
"""Generate surrogate architecture figures and hyperparameter table.

Creates vector PDFs and PNGs under `paper_assets/`:
- fig_surrogate_architecture.pdf/png
- fig_loss_block.pdf/png
- fig_ensemble_aggregation.pdf/png
- table_surrogate_hparams.tex

This script uses matplotlib for vector output (PDF) and saves PNG copies.
"""
import os
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import rcParams
from matplotlib.lines import Line2D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT_DIR = os.path.join(ROOT, 'paper_assets')
os.makedirs(OUT_DIR, exist_ok=True)


def draw_box(ax, xy, w, h, text, fontsize=10, edgecolor='#2b6fb6'):
    rect = Rectangle(xy, w, h, linewidth=1.4, edgecolor=edgecolor, facecolor='white')
    ax.add_patch(rect)
    cx = xy[0] + w / 2
    cy = xy[1] + h / 2
    # support multi-line text; prefer serif font for IEEE-style
    ax.text(cx, cy, text, va='center', ha='center', fontsize=fontsize, family='serif')


def save_fig_and_png(fig, name, dpi=300):
    pdf_path = os.path.join(OUT_DIR, name + '.pdf')
    png_path = os.path.join(OUT_DIR, name + '.png')
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight')
    print(f'Wrote {pdf_path} and {png_path}')


def make_architecture_diagram(input_dim_approx=35):
    # Improve typography and layout for IEEE-style diagram
    rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 10,
    })
    fig, ax = plt.subplots(figsize=(8.0, 2.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis('off')

    # coordinates and sizes
    x0 = 0.3
    y_mid = 1.05
    box_w = 1.4
    box_h = 0.9

    # Input
    draw_box(ax, (x0, y_mid - box_h / 2), box_w, box_h, f'Input features\n(≈{input_dim_approx} dims)')

    # FC layers positions
    gap = 1.1
    x1 = x0 + box_w + gap
    draw_box(ax, (x1, y_mid - box_h / 2), box_w, box_h, 'FC\n256\\nReLU')
    x2 = x1 + box_w + gap
    draw_box(ax, (x2, y_mid - box_h / 2), box_w, box_h, 'FC\n128\\nReLU')
    x3 = x2 + box_w + gap
    draw_box(ax, (x3, y_mid - box_h / 2), box_w, box_h, 'FC\n64\\nReLU')

    # Heads to the right, stacked
    head_w = 1.2
    head_h = 0.6
    hx = x3 + box_w + 0.7
    hy_top = y_mid + 0.3
    hy_bot = y_mid - 0.9
    draw_box(ax, (hx, hy_top), head_w, head_h, r'$\mu(x)$\n(mean)')
    draw_box(ax, (hx, hy_bot), head_w, head_h, r'$\log\ \sigma^2(x)$\n(log-variance)')

    # arrows between boxes
    def arrow_patch(xa, ya, xb, yb):
        arr = FancyArrowPatch((xa, ya), (xb, yb), arrowstyle='->', mutation_scale=12, linewidth=1.1, color='black')
        ax.add_patch(arr)

    # horizontal arrows between main blocks (center-to-center)
    arrow_patch(x0 + box_w, y_mid, x1, y_mid)
    arrow_patch(x1 + box_w, y_mid, x2, y_mid)
    arrow_patch(x2 + box_w, y_mid, x3, y_mid)
    # split arrows to heads
    arrow_patch(x3 + box_w, y_mid, hx, hy_top + head_h / 2)
    arrow_patch(x3 + box_w, y_mid, hx, hy_bot + head_h / 2)

    # Title
    ax.text(6.0, 2.6, 'Surrogate Network Architecture', ha='center', fontsize=12, weight='bold', family='serif')

    save_fig_and_png(fig, 'fig_surrogate_architecture')
    plt.close(fig)


def make_loss_block():
    rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 10,
    })
    fig, ax = plt.subplots(figsize=(6.5, 2.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    ax.axis('off')

    # Inputs on left
    draw_box(ax, (0.6, 1.4), 1.2, 0.6, r'$\mu(x)$')
    draw_box(ax, (0.6, 0.6), 1.2, 0.6, r'$\sigma^2(x)$')
    draw_box(ax, (0.6, -0.2 + 1.0), 1.2, 0.6, 'y')

    # Central block
    draw_box(ax, (3.0, 0.7), 5.0, 1.1, 'Heteroskedastic NLL\\$0.5\\log\\sigma^2 + (y-\\mu)^2/(2\\sigma^2)$', fontsize=10)

    # arrows
    arr1 = FancyArrowPatch((1.8, 1.7), (3.0, 1.9), arrowstyle='->', mutation_scale=12, linewidth=1.1)
    arr2 = FancyArrowPatch((1.8, 1.0), (3.0, 1.4), arrowstyle='->', mutation_scale=12, linewidth=1.1)
    arr3 = FancyArrowPatch((1.8, 0.6), (3.0, 1.0), arrowstyle='->', mutation_scale=12, linewidth=1.1)
    ax.add_patch(arr1)
    ax.add_patch(arr2)
    ax.add_patch(arr3)

    ax.text(5.5, 2.6, 'Heteroskedastic NLL Loss Block', ha='center', fontsize=12, weight='bold', family='serif')

    save_fig_and_png(fig, 'fig_loss_block')
    plt.close(fig)


def make_ensemble_aggregation(K=5):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Draw K small NN boxes
    xs = [0.5 + i * 1.8 for i in range(K)]
    for i, x in enumerate(xs):
        draw_box(ax, (x, 3.2), 1.2, 1.0, f'NN$_{{{i+1}}}$\\$\mu_{{{i+1}}}(x),\\\sigma^2_{{{i+1}}}(x)$', fontsize=8)
        # arrows toward aggregation
        ax.annotate('', xy=(x + 0.6, 3.2), xytext=(6.0, 3.9), arrowprops=dict(arrowstyle='->', lw=0.9))

    # Aggregation box
    draw_box(ax, (6.2, 2.6), 2.6, 1.4, '$\bar{\mu}=\frac{1}{K}\sum\mu_i\\\n\mathrm{Var}_\mu=\mathrm{Var}(\mu_i)$', fontsize=9)

    # Stacking regressor box
    draw_box(ax, (9.2, 2.6), 2.0, 1.4, 'Stacking\\Regressor\\(GBM)', fontsize=9)

    # final output arrow
    ax.annotate('', xy=(11.2, 3.35), xytext=(11.9, 3.35), arrowprops=dict(arrowstyle='->', lw=1.2))
    ax.text(12.1, 3.35, '$\hat{y}$', va='center', fontsize=11)

    ax.text(6.6, 4.1, 'Ensemble aggregation', ha='center', fontsize=12, weight='bold')

    save_fig_and_png(fig, 'fig_ensemble_aggregation')
    plt.close(fig)


def write_table(hparams: dict):
    tex_path = os.path.join(OUT_DIR, 'table_surrogate_hparams.tex')
    lines = []
    lines.append('% Auto-generated hyperparameter table for surrogate ensemble')
    lines.append('\begin{table}[ht]')
    lines.append('\caption{Hyperparameters used for training the heteroskedastic ensemble surrogate.}')
    lines.append('\label{tab:surrogate_hparams}')
    lines.append('\centering')
    lines.append('\scriptsize')
    lines.append('\begin{tabular}{ll}')
    lines.append('\hline')
    lines.append('Parameter & Value \\')
    lines.append('\hline')
    for k, v in hparams.items():
        lines.append(f'{k} & {v} \\')
    lines.append('\hline')
    lines.append('\end{tabular}')
    lines.append('\end{table}')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Wrote {tex_path}')


def main():
    # Parameters extracted from codebase
    hparams = {
        'Ensemble members': '5 (default K)',
        'Hidden layers': '3 (FC layers)',
        'Hidden widths': '256, 128, 64',
        'Activation': 'ReLU',
        'Output heads': '$\mu(x)$ and $\log\sigma^2(x)$',
        'Loss': 'Heteroskedastic Gaussian NLL',
        'Optimizer': 'AdamW',
        'Learning rate': '1e-3',
        'Weight decay': '1e-5',
        'Batch size': '512',
        'Epochs': '200',
        'Normalization': 'StandardScaler on numeric features',
    }

    make_architecture_diagram(input_dim_approx=35)
    make_loss_block()
    make_ensemble_aggregation(K=5)
    write_table(hparams)


if __name__ == '__main__':
    main()
