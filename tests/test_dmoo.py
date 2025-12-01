import time
from pathlib import Path
import numpy as np

from digital_life.optim.dmoo import DMOOConfig, run_dmoo


def test_dmoo_smoke(tmp_path):
    cfg = DMOOConfig(objective_names=['obj1','obj2'], objective_modes=['max','max'],
                     param_space={'x1': (0.0, 1.0), 'x2': (0.0, 1.0)},
                     budget=10, init_design=4, batch_size=2, pool_size=2000, n_jobs=1, seed=1,
                     outdir=str(tmp_path / 'dmoo_out'))
    start = time.time()
    res = run_dmoo(cfg, surrogate_dir=Path('surrogate/models'))
    elapsed = time.time() - start
    # checks
    # load evaluations
    evals = Path(res['evaluations_csv'])
    df = None
    import pandas as pd
    df = pd.read_csv(evals)
    assert len(df) == cfg.init_design + cfg.budget
    # no NaNs in numeric columns
    assert not df.select_dtypes(include=[float, int]).isnull().values.any()
    # surrogate predict on small held-out set
    from digital_life.optim.load_surrogate import load_surrogate
    sw = load_surrogate(Path('surrogate/models'))
    X_hold = np.random.RandomState(0).uniform(0, 1, size=(10, 2))
    mu, var = sw.predict_mean_var(X_hold)
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(var))
    assert elapsed < 20.0
