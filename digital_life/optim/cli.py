import argparse
import json
from pathlib import Path
from .dmoo import run_dmoo, DMOOConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget', type=int, required=True)
    parser.add_argument('--init_design', type=int, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--outdir', type=str, default='results/run1')
    parser.add_argument('--acq', type=str, default='UCB')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--surrogate_dir', type=str, default=None)
    args = parser.parse_args()

    # Minimal example param space
    param_space = {'x1': (0.0, 1.0), 'x2': (0.0, 1.0)}
    cfg = DMOOConfig(objective_names=['obj1', 'obj2'], objective_modes=['max', 'max'], param_space=param_space,
                     budget=args.budget, init_design=args.init_design, batch_size=args.batch_size,
                     acq=args.acq, seed=args.seed, outdir=args.outdir)

    res = run_dmoo(cfg, surrogate_dir=Path(args.surrogate_dir) if args.surrogate_dir else None)
    print('Run complete. Outputs:')
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
