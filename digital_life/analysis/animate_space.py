"""
analyze/animate_space.py — 2D spatial animation of evolutionary dynamics.

Creates Matplotlib FuncAnimation showing replicators moving in 2D space,
colored by species or patch, with patch boundaries visualized.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colormaps
from matplotlib.animation import FuncAnimation, FFMpegWriter


def get_patch_boundaries(num_patches=5):
    """
    Get patch boundary rectangles for horizontal stripe layout.
    
    Args:
        num_patches: number of patches
    
    Returns:
        list of matplotlib Rectangle objects
    """
    rects = []
    stripe_height = 1.0 / num_patches
    for i in range(num_patches):
        y_min = i * stripe_height
        rect = patches.Rectangle(
            (0, y_min), 1, stripe_height,
            linewidth=2, edgecolor='gray', facecolor='none', alpha=0.3
        )
        rects.append(rect)
    return rects


def animate_spatial(history_populations, outfile="spatial.mp4", color_by="species",
                    figsize=(10, 8), fps=15, dpi=100, interp_steps=1):
    """
    Create 2D spatial animation from history of population snapshots.
    
    Args:
        history_populations: list of population lists (one per timestep)
        outfile: output MP4 filename
        color_by: "species" or "patch"
        figsize: figure size in inches
        fps: frames per second
        dpi: output resolution
    
    Returns:
        FuncAnimation object (saves as side effect)
    """
    if not history_populations or len(history_populations) == 0:
        raise ValueError("history_populations is empty")
    
    # Setup figure
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Draw patch boundaries
    patch_rects = get_patch_boundaries(num_patches=5)
    for rect in patch_rects:
        ax.add_patch(rect)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Spatial Evolution')
    
    cmap_species = colormaps['tab20']
    cmap_patch = colormaps['tab10']
    
    scatter = None
    
    def update_frame(t):
        nonlocal scatter
        
        if t >= len(history_populations):
            return
        frame = history_populations[t]

        # Support two frame formats:
        # 1) list of Replicator objects (legacy demo usage)
        # 2) dict frame with "agents" list of lightweight dicts
        if isinstance(frame, dict) and "agents" in frame:
            agents = frame["agents"]
        else:
            agents = frame

        if scatter is not None:
            scatter.remove()

        if not agents:
            scatter = ax.scatter([], [], s=30)
            ax.set_title(f't={t}: Population=0')
            return

        # Extract coordinates and colors handling both object and dict agents
        xs = []
        ys = []
        colors = []
        for a in agents:
            if isinstance(a, dict):
                x = a.get('x')
                y = a.get('y')
                sid = a.get('species_id', 0)
                pid = a.get('patch_id', 0)
            else:
                x = getattr(a, 'x', None)
                y = getattr(a, 'y', None)
                sid = getattr(a, 'species_id', 0)
                pid = getattr(a, 'patch_id', 0)

            xs.append(x)
            ys.append(y)

            if color_by == "species":
                colors.append(cmap_species(int(sid) % 20))
            elif color_by == "patch":
                colors.append(cmap_patch(int(pid) % 10))
            else:
                colors.append('blue')

        scatter = ax.scatter(xs, ys, c=colors, s=30, alpha=0.7, edgecolors='black', linewidth=0.5)
        ax.set_title(f't={t}: Population={len(agents)}')
    
    def _expand_frames(frames, steps):
        if steps <= 1:
            return frames
        expanded = []
        total = len(frames)
        for i in range(total - 1):
            f0 = frames[i]
            f1 = frames[i + 1]

            def _agents_dict(frame):
                if isinstance(frame, dict) and "agents" in frame:
                    return {a["uid"]: a for a in frame["agents"]}
                else:
                    return {getattr(a, 'uid'): {'uid': getattr(a, 'uid'), 'x': getattr(a, 'x'), 'y': getattr(a, 'y'), 'species_id': getattr(a, 'species_id', 0), 'patch_id': getattr(a, 'patch_id', 0)} for a in frame}

            d0 = _agents_dict(f0)
            d1 = _agents_dict(f1)

            # Create intermediate frames including the start frame
            expanded.append(f0)
            for s in range(1, steps):
                alpha = s / steps
                agents_interp = []
                # For each uid present in either frame, interpolate if possible
                uids = set(d0.keys()) | set(d1.keys())
                for uid in uids:
                    a0 = d0.get(uid)
                    a1 = d1.get(uid)
                    if a0 and a1:
                        x = a0['x'] * (1 - alpha) + a1['x'] * alpha
                        y = a0['y'] * (1 - alpha) + a1['y'] * alpha
                        sid = a1.get('species_id', a0.get('species_id'))
                        pid = a1.get('patch_id', a0.get('patch_id'))
                    elif a0 and not a1:
                        # dying individual: hold position then disappear
                        x = a0['x']
                        y = a0['y']
                        sid = a0.get('species_id')
                        pid = a0.get('patch_id')
                    else:
                        # new individual: appear at its initial location
                        x = a1['x']
                        y = a1['y']
                        sid = a1.get('species_id')
                        pid = a1.get('patch_id')

                    agents_interp.append({'uid': uid, 'x': x, 'y': y, 'species_id': sid, 'patch_id': pid})

                expanded.append({'t': None, 'agents': agents_interp})

        # append last frame
        expanded.append(frames[-1])
        return expanded

    frames_to_render = _expand_frames(history_populations, interp_steps)
    print(f"🎬 Building animation: {len(frames_to_render)} frames @ {fps} fps")
    anim = FuncAnimation(fig, update_frame, frames=len(frames_to_render),
                        interval=1000 / fps, blit=False, repeat=False)
    
    try:
        writer = FFMpegWriter(fps=fps)
        anim.save(outfile, writer=writer, dpi=dpi)
        print(f"✅ Saved: {outfile}")
    except Exception as e:
        try:
            out_lower = outfile.lower()
            if out_lower.endswith(('.mp4', '.mkv')):
                gif_out = outfile.rsplit('.', 1)[0] + '.gif'
                anim.save(gif_out, writer='pillow', dpi=dpi)
                print(f"✅ Saved (GIF): {gif_out}")
            else:
                anim.save(outfile, writer='pillow', dpi=dpi)
                print(f"✅ Saved: {outfile}")
        except Exception as e2:
            raise RuntimeError(f"Animation save failed: {e2}") from e2
    
    plt.close(fig)
    return anim
