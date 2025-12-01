#!/usr/bin/env python
"""Run complete surrogate ML training with 50k dataset."""

import sys
from pathlib import Path
import time

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print(f"Project root: {project_root}")
print(f"Python version: {sys.version}")
print()

# Import training function
from digital_life.surrogate import train_surrogate

# Run training
dataset_path = str(project_root / "data" / "final_50k" / "dataset_final_50000.csv")
output_dir = str(project_root / "digital_life" / "surrogate" / "models")

print(f"Dataset: {dataset_path}")
print(f"Output directory: {output_dir}")
print()

start_time = time.time()

try:
    results = train_surrogate(
        dataset_path=dataset_path,
        output_dir=output_dir,
        verbose=True
    )
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"Total time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    print(f"Best model: {results['best_model']['name']}")
    print(f"Validation R²: {results['best_val_r2']:.4f}")
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
