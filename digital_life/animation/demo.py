"""
Demo script: example usage of the spatial animation system.

Run this from the notebook or command line to generate an MP4 animation.
"""


def demo_basic_animation():
    """
    Minimal example: capture and animate a simple simulation.
    """
    from digital_life.sim.run import make_initial_population
    from digital_life.sim.engine import run
    from digital_life.animation.animate import animate_spatial_history
    
    print("=" * 70)
    print("DEMO: Basic Spatial Animation")
    print("=" * 70)
    
    # Initialize population
    spatial_history = []
    init_pop = make_initial_population(size=150)
    
    print(f"\n1. Running simulation (200 timesteps, 150 agents)...")
    final_pop, species, history, lineage = run(
        timesteps=200,
        init_pop=init_pop,
        sigma_frac=0.06,
        seed=42,
        record_spatial=True,
        spatial_history=spatial_history
    )
    
    print(f"   ✓ Final population: {len(final_pop)}")
    print(f"   ✓ Species: {len(species.centroids)}")
    print(f"   ✓ Captured frames: {len(spatial_history)}")
    
    print(f"\n2. Creating animation...")
    animate_spatial_history(
        spatial_history,
        outfile="demo_basic.mp4",
        xlim=(0, 1),
        ylim=(0, 1),
        color_by="species",
        fps=10
    )
    
    print("=" * 70)


def demo_patch_animation():
    """
    Advanced example: capture patches with configuration and visualize by patch.
    """
    from digital_life.sim.run import make_initial_population
    from digital_life.sim.engine import run
    from digital_life.animation.animate import (
        animate_spatial_history,
        create_patch_rectangles
    )
    
    print("=" * 70)
    print("DEMO: Patch-Based Spatial Animation")
    print("=" * 70)
    
    # Define patch configurations
    patch_configs = {
        0: {"R_replenish": 50,  "starvation_scale": 0.2},   # dry
        1: {"R_replenish": 200, "starvation_scale": 0.8},   # lush
        2: {"loss_rate": 0.05},                             # decaying
        3: {"crowd_capacity": 300},                         # crowded
        4: {"R_replenish": 120, "loss_rate": 0.02},         # balanced
    }
    
    # Initialize population
    spatial_history = []
    init_pop = make_initial_population(size=200)
    
    print(f"\n1. Running simulation with 5 heterogeneous patches...")
    print(f"   Patch 0: Dry island (R_replenish=50)")
    print(f"   Patch 1: Lush island (R_replenish=200)")
    print(f"   Patch 2: Decaying island (loss_rate=0.05)")
    print(f"   Patch 3: Crowded island (capacity=300)")
    print(f"   Patch 4: Balanced island (R_replenish=120)")
    
    final_pop, species, history, lineage = run(
        timesteps=300,
        init_pop=init_pop,
        sigma_frac=0.06,
        seed=2,
        num_patches=5,
        migration_rate=0.01,
        patch_configs=patch_configs,
        record_spatial=True,
        spatial_history=spatial_history
    )
    
    print(f"   ✓ Final population: {len(final_pop)}")
    print(f"   ✓ Species: {len(species.centroids)}")
    print(f"   ✓ Captured frames: {len(spatial_history)}")
    
    # Create patch boundaries
    patch_rects = create_patch_rectangles(num_patches=5, xlim=(0, 1), ylim=(0, 1))
    
    print(f"\n2. Creating animation colored by PATCH...")
    animate_spatial_history(
        spatial_history,
        outfile="demo_patches_by_patch.mp4",
        xlim=(0, 1),
        ylim=(0, 1),
        color_by="patch",
        patch_boundaries=patch_rects,
        num_patches=5,
        fps=10
    )
    
    print(f"\n3. Creating animation colored by SPECIES...")
    animate_spatial_history(
        spatial_history,
        outfile="demo_patches_by_species.mp4",
        xlim=(0, 1),
        ylim=(0, 1),
        color_by="species",
        patch_boundaries=patch_rects,
        num_patches=5,
        fps=10
    )
    
    print("=" * 70)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "patch":
        demo_patch_animation()
    else:
        demo_basic_animation()
