"""
Capture module: records per-timestep spatial states.
Lightweight and decoupled from simulation internals.
"""


def start_spatial_capture():
    """Initialize an empty spatial history list."""
    return []


def record_frame(spatial_history, t, population):
    """
    Record a snapshot of the population at timestep t.
    
    Args:
        spatial_history (list): List to append frame data to.
        t (int): Current timestep.
        population (list): List of Replicator objects.
    """
    frame_data = {"t": t, "agents": []}
    
    for rep in population:
        frame_data["agents"].append({
            "uid": rep.uid,
            "x": float(rep.x),
            "y": float(rep.y),
            "species_id": rep.species_id,
            "patch_id": rep.patch_id,
        })
    
    spatial_history.append(frame_data)
