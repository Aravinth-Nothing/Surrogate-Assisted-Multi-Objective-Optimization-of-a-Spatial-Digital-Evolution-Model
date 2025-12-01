# draw_surrogate_diagrams.py
# Generates three IEEE-style diagrams for the surrogate-methods section:
# 1) Network architecture (MLP with mean and log-variance heads)
# 2) Heteroskedastic NLL loss block
# 3) Ensemble aggregation schematic
#
# Outputs:
#   paper_assets/fig_surrogate_architecture.png/pdf
#   paper_assets/fig_loss_block.png/pdf
#   paper_assets/fig_ensemble_aggregation.png/pdf

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import matplotlib as mpl

mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['mathtext.fontset'] = 'dejavusans'
mpl.rcParams['font.size'] = 10

OUT_DIR = "paper_assets"
os.makedirs(OUT_DIR, exist_ok=True)


def rounded_box(ax, xy, width, height, text, fontsize=10, pad=4, linewidth=0.9):
    x, y = xy
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle="round,pad=%s,rounding_size=6" % (pad/10),
                         linewidth=linewidth, edgecolor="black", facecolor="white")
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text, ha="center", va="center", fontsize=fontsize)


def arrow_between(ax, start, end, lw=1.0):
    # start, end are (x,y) in axis data coordinates; draw arrow with ConnectionPatch
    con = ConnectionPatch(start, end, "data", "data", arrowstyle="-|>", linewidth=lw, shrinkA=5, shrinkB=5, mutation_scale=12, color="black")
    ax.add_artist(con)


# -------------------------
# Figure 1: Network architecture
# -------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Positions and sizes
    in_x, in_y, in_w, in_h = 4, 40, 14, 20
    layer_w, layer_h = 18, 14
    gap_x = 18

    # Input
    rounded_box(ax, (in_x, in_y), in_w, in_h, "Input features\n(35 dims)", fontsize=9)

    # Hidden layers (forward left->right)
    h1_x = in_x + in_w + gap_x
    rounded_box(ax, (h1_x, 46), layer_w, layer_h, "Hidden layer 1\n(FC, ReLU)", fontsize=9)
    rounded_box(ax, (h1_x + layer_w + 6, 46), layer_w, layer_h, "Hidden layer 2\n(FC, ReLU)", fontsize=9)
    rounded_box(ax, (h1_x + 2*(layer_w + 6), 46), layer_w, layer_h, "Hidden layer 3\n(FC, ReLU)", fontsize=9)

    # Output heads
    out_x = h1_x + 3*(layer_w + 6) + 8
    out_w, out_h = 18, 14
    rounded_box(ax, (out_x, 60), out_w, out_h, r"$\mu(x)$" + "\n(Mean head)", fontsize=10)
    rounded_box(ax, (out_x, 22), out_w, out_h, r"$\log\sigma^2(x)$" + "\n(Log-variance)", fontsize=9)

    # Arrows: input -> h1
    arrow_between(ax, (in_x + in_w, in_y + in_h/2), (h1_x, 53))
    # h1 -> h2 -> h3
    arrow_between(ax, (h1_x + layer_w, 53), (h1_x + layer_w + 6, 53))
    arrow_between(ax, (h1_x + layer_w + 6 + layer_w, 53), (h1_x + 2*(layer_w + 6), 53))
    # split to two heads
    arrow_between(ax, (h1_x + 2*(layer_w + 6) + layer_w, 53), (out_x, 60 + out_h/2))
    arrow_between(ax, (h1_x + 2*(layer_w + 6) + layer_w, 53), (out_x, 22 + out_h/2))

    # Title
    ax.text(50, 95, "Surrogate Network Architecture", ha="center", va="center", fontsize=12, fontweight='bold')
    fig.savefig(os.path.join(OUT_DIR, "fig_surrogate_architecture.png"), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(OUT_DIR, "fig_surrogate_architecture.pdf"), bbox_inches='tight')
    plt.close(fig)


# -------------------------
# Figure 2: Loss block
# -------------------------
def fig_loss_block():
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    left_x = 6
    left_w = 28
    left_h = 18
    rounded_box(ax, (left_x, 60), left_w, left_h, r"$\mu(x)$", fontsize=11)
    rounded_box(ax, (left_x, 32), left_w, left_h, r"$\sigma^2(x)$", fontsize=11)

    # Equation box (large)
    eq_x = 50
    eq_w = 44
    eq_h = 60
    eq_text = r"$\mathcal{L}(x,y) = \frac{1}{2}\log\sigma^2(x) + \frac{(y-\mu(x))^2}{2\sigma^2(x)}$"
    rounded_box(ax, (eq_x, 20), eq_w, eq_h, eq_text, fontsize=11, pad=4)

    # Arrows
    arrow_between(ax, (left_x + left_w, 60 + left_h/2), (eq_x, 20 + eq_h - 8))
    arrow_between(ax, (left_x + left_w, 32 + left_h/2), (eq_x, 20 + 8))

    ax.text(50, 92, "Heteroskedastic NLL Loss Block", ha="center", va="center", fontsize=12, fontweight='bold')
    fig.savefig(os.path.join(OUT_DIR, "fig_loss_block.png"), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(OUT_DIR, "fig_loss_block.pdf"), bbox_inches='tight')
    plt.close(fig)


# -------------------------
# Figure 3: Ensemble aggregation
# -------------------------
def fig_ensemble_aggregation():
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Left: five networks vertically
    net_x = 4
    net_w = 20
    net_h = 12
    y_start = 72
    gap = 13
    for i in range(5):
        yy = y_start - i*gap
        rounded_box(ax, (net_x, yy - net_h/2), net_w, net_h, fr"Network {i+1}\n$\mu_{{{i+1}}}$, $\sigma^2_{{{i+1}}}$", fontsize=9)

    # Aggregation box (center)
    agg_x = 42
    agg_w = 26
    agg_h = 26
    agg_text = "Ensemble Aggregation\nMean($\\mu_i$)\nVar($\\mu_i$)\nVar($\\sigma^2_i$)"
    rounded_box(ax, (agg_x, 37), agg_w, agg_h, agg_text, fontsize=9)

    # Boosted correction (right)
    boost_x = 76
    boost_w = 20
    boost_h = 16
    rounded_box(ax, (boost_x, 42), boost_w, boost_h, "Boosted\nCorrection\nLayer (GBM)", fontsize=9)

    # Arrows from networks to aggregation
    for i in range(5):
        yy = y_start - i*gap + net_h/2
        arrow_between(ax, (net_x + net_w, yy - net_h/2), (agg_x, 37 + agg_h*(0.8 - i*0.12)), lw=0.9)

    # Arrow from aggregation to boost
    arrow_between(ax, (agg_x + agg_w, 37 + agg_h/2), (boost_x, 42 + boost_h/2), lw=1.2)

    ax.text(50, 92, "Ensemble Aggregation and Stacking", ha="center", va="center", fontsize=12, fontweight='bold')
    fig.savefig(os.path.join(OUT_DIR, "fig_ensemble_aggregation.png"), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(OUT_DIR, "fig_ensemble_aggregation.pdf"), bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_loss_block()
    fig_ensemble_aggregation()
    print("Generated diagrams in", OUT_DIR)
