"""Generate a conceptual 2-objective space schematic and save as PNG.

Requirements:
- Matplotlib only (no seaborn)
- White background, IEEE-style minimalism
- Width 3.45in x Height 2.4in, 300 DPI
- Save as `objectives_space.png` with bbox_inches='tight' and pad_inches=0.05
"""
from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch


def make_objectives_space(path: str = 'objectives_space.png'):
    # Figure size for one IEEE column
    width_in, height_in = 3.45, 2.4
    fig, ax = plt.subplots(figsize=(width_in, height_in))

    # Axes limits and ticks
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.2, 1.1)
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    # Axis labels with proper padding
    ax.set_xlabel('Predictive uncertainty', fontsize=10, labelpad=8)
    ax.set_ylabel('Expected final population', fontsize=10, labelpad=8)
    ax.tick_params(axis='both', which='major', labelsize=8)

    # Minimal white background
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Thin black axis lines: keep bottom and left only for a clean 2D system
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('black')
        ax.spines[spine].set_linewidth(0.8)

    # Preferred region: upper-left rectangle x in [0,0.3], y in [0.7,1.0]
    rect = Rectangle((0.0, 0.7), 0.3, 0.3,
                     facecolor='lightgray', alpha=0.3,
                     edgecolor='gray', linestyle='--', linewidth=0.8)
    ax.add_patch(rect)

    # Annotation pointing to rectangle with improved positioning
    ax.annotate('preferred region', xy=(0.15, 0.85), xytext=(0.5, 0.98),
                fontsize=9, ha='center', va='bottom',
                arrowprops=dict(arrowstyle='->', lw=0.8, color='black', 
                               connectionstyle='arc3,rad=0.3'))

    # Direction indicator: minimise (pointing left)
    ax.annotate('', xy=(-0.02, -0.08), xytext=(0.05, -0.08),
                xycoords='data', textcoords='data',
                arrowprops=dict(arrowstyle='<-', lw=1.0, color='black'))
    ax.text(0.015, -0.13, 'minimise', fontsize=8, ha='center', style='italic')

    # Direction indicator: maximise (pointing up)
    ax.annotate('', xy=(-0.02, -0.02), xytext=(-0.02, 0.08),
                xycoords='data', textcoords='data',
                arrowprops=dict(arrowstyle='->', lw=1.0, color='black'))
    ax.text(-0.08, 0.03, 'maximise', fontsize=8, ha='center', rotation=90, style='italic')

    # Remove grid and spines clutter (already minimal)
    ax.grid(False)

    # Tight layout and save
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f'✓ Saved: {path}')
    plt.close(fig)


if __name__ == '__main__':
    make_objectives_space('objectives_space.png')

