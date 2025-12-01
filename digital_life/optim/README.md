digital_life.optim — Surrogate-assisted DMOO

Usage (CLI):

python -m digital_life.optim.cli --budget 20 --init_design 8 --batch_size 4 --outdir results/dmoo_test

Programmatic:

from digital_life.optim import DMOOConfig, run_dmoo
cfg = DMOOConfig(objective_names=['obj1','obj2'], objective_modes=['max','max'], param_space={'x1':(0,1),'x2':(0,1)}, budget=20, init_design=8, batch_size=4)
run_dmoo(cfg, surrogate_dir='surrogate/models')

Outputs
- evaluations_all.csv: all evaluated parameters and objectives
- fast_surrogate.pkl: trained fast surrogate
- pareto_front.csv: nondominated set (if multi-objective)
