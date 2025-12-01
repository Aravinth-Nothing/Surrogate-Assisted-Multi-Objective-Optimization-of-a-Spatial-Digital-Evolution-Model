"""
Draw module: render a single frame to matplotlib axes.
"""

import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize


def draw_frame(ax, frame_data, xlim=(0, 1), ylim=(0, 1), 
               color_by="species", patch_boundaries=None, 
               num_patches=5):
    """
    Render a single frame to a matplotlib axes.
    
    Args:
        ax (matplotlib.axes.Axes): Target axes.
        frame_data (dict): Frame with format {"t": int, "agents": [...]}.
        xlim (tuple): X-axis limits.
        ylim (tuple): Y-axis limits.
        color_by (str): Coloring scheme ("species" or "patch").
        patch_boundaries (list): Optional list of patch boundary rectangles.
        num_patches (int): Number of patches (for color mapping).
    
    Returns:
        scatter: Scatter plot collection.
    """
    ax.clear()
    
    if not frame_data["agents"]:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f"Timestep {frame_data['t']}: Empty")
        return None
    
    agents = frame_data["agents"]
    xs = np.array([a["x"] for a in agents])
    ys = np.array([a["y"] for a in agents])
    
    if color_by == "species":
        colors = np.array([a["species_id"] for a in agents])
        cmap = cm.get_cmap("tab20" if len(set(colors)) <= 20 else "hsv")
        norm = Normalize(vmin=0, vmax=max(colors) + 1)
        scatter = ax.scatter(xs, ys, c=colors, cmap=cmap, norm=norm, 
                           s=20, alpha=0.6, edgecolors='black', linewidth=0.3)
        cbar_label = "Species ID"
    
    elif color_by == "patch":
        colors = np.array([a["patch_id"] for a in agents])
        cmap = cm.get_cmap("tab10")
        norm = Normalize(vmin=0, vmax=num_patches - 1)
        scatter = ax.scatter(xs, ys, c=colors, cmap=cmap, norm=norm,
                           s=20, alpha=0.6, edgecolors='black', linewidth=0.3)
        cbar_label = "Patch ID"
    
    else:
        raise ValueError(f"Unknown color_by: {color_by}")
    
    # Draw patch boundaries if provided
    if patch_boundaries:
        for boundary in patch_boundaries:
            ax.add_patch(boundary)
    
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Timestep {frame_data['t']} | "
                 f"Pop: {len(agents)} | Color: {color_by}")
    ax.set_aspect('equal')
    
    return scatter
