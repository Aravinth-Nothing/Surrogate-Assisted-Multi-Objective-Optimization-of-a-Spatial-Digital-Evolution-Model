"""
Animate module: build MP4/video from frame sequence using matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from .draw import draw_frame


def animate_spatial_history(spatial_history, outfile="evo.mp4",
                            xlim=(0, 1), ylim=(0, 1),
                            color_by="species",
                            fps=30,
                            patch_boundaries=None,
                            num_patches=5,
                            figsize=(10, 8),
                            dpi=100):
    """
    Animate spatial history and save as MP4.
    
    Args:
        spatial_history (list): List of frame dicts from capture.record_frame().
        outfile (str): Output MP4 filename.
        xlim (tuple): X-axis limits (e.g., (0, 1)).
        ylim (tuple): Y-axis limits (e.g., (0, 1)).
        color_by (str): "species" or "patch".
        fps (int): Frames per second in output video.
        patch_boundaries (list): Optional list of patch boundary rectangles.
        num_patches (int): Number of patches (for color mapping).
        figsize (tuple): Figure size in inches.
        dpi (int): DPI for output.
    
    Returns:
        animation: FuncAnimation object (saved as side effect).
    
    Example:
        >>> spatial_history = []
        >>> pop0 = make_initial_population(size=200)
        >>> final, species, hist, lineage = run(
        ...     timesteps=500,
        ...     init_pop=pop0,
        ...     record_spatial=True,
        ...     spatial_history=spatial_history
        ... )
        >>> animate_spatial_history(spatial_history, "demo.mp4")
    """
    if not spatial_history:
        raise ValueError("spatial_history is empty. Did you run with record_spatial=True?")
    
    print(f"🎬 Building animation: {len(spatial_history)} frames @ {fps} fps")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    def update_frame(frame_idx):
        """Update function for FuncAnimation."""
        frame_data = spatial_history[frame_idx]
        draw_frame(ax, frame_data, xlim=xlim, ylim=ylim,
                   color_by=color_by, patch_boundaries=patch_boundaries,
                   num_patches=num_patches)
        return []
    
    # Create animation
    anim = FuncAnimation(
        fig, update_frame,
        frames=len(spatial_history),
        interval=1000 / fps,  # Convert fps to milliseconds
        blit=False,
        repeat=False
    )
    
    # Save as MP4
    print(f"  Saving to: {outfile}")
    ext = outfile.lower().split('.')[-1]
    try:
        if ext == 'mp4':
            Writer = _get_writer_class()
            writer = Writer(fps=fps)
            anim.save(outfile, writer=writer, dpi=dpi)
            print(f"✅ Animation saved: {outfile}")
        elif ext == 'gif':
            anim.save(outfile, writer='pillow', fps=fps)
            print(f"✅ Animation saved as GIF: {outfile}")
        else:
            raise ValueError(f"Unknown file extension: {outfile}. Use .mp4 (ffmpeg) or .gif (Pillow)")
    except Exception as e:
        print(f"❌ Failed to save animation: {e}")
        if ext == 'mp4':
            print("   Make sure ffmpeg is installed and on your PATH.")
        elif ext == 'gif':
            print("   Make sure Pillow is installed.")
        else:
            print("   Supported formats: .mp4 (ffmpeg), .gif (Pillow)")
        raise
    
    plt.close(fig)
    return anim


def _get_writer_class():
    """
    Detect available writer (ffmpeg preferred).
    
    Returns:
        Writer class for matplotlib animation.
    """
    try:
        from matplotlib.animation import FFMpegWriter
        return FFMpegWriter
    except Exception:
        try:
            from matplotlib.animation import PillowWriter
            return PillowWriter
        except Exception:
            raise ImportError(
                "Neither FFMpegWriter nor PillowWriter available. "
                "Install ffmpeg or Pillow."
            )


def create_patch_rectangles(num_patches=5, xlim=(0, 1), ylim=(0, 1)):
    """
    Create patch boundary rectangles for visualization.
    
    Args:
        num_patches (int): Number of patches (assumes grid layout).
        xlim (tuple): X-axis limits.
        ylim (tuple): Y-axis limits.
    
    Returns:
        list: List of matplotlib Rectangle objects.
    
    Example:
        >>> rects = create_patch_rectangles(num_patches=5, xlim=(0,1), ylim=(0,1))
        >>> animate_spatial_history(history, patch_boundaries=rects)
    """
    rectangles = []
    cols = int(np.ceil(np.sqrt(num_patches)))
    
    patch_width = (xlim[1] - xlim[0]) / cols
    patch_height = (ylim[1] - ylim[0]) / cols
    
    for p in range(num_patches):
        row = p // cols
        col = p % cols
        x = xlim[0] + col * patch_width
        y = ylim[0] + row * patch_height
        
        rect = Rectangle(
            (x, y), patch_width, patch_height,
            linewidth=2, edgecolor='gray', facecolor='none', alpha=0.5
        )
        rectangles.append(rect)
    
    return rectangles
