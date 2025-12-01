import os
import time
import argparse
import json
import numpy as np
import pandas as pd
import traceback
import sys
from pathlib import Path

# Ensure project root is on sys.path so absolute imports work when running as a script
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

try:
    # when imported as a package
    from . import utils
    from . import nn_model
    from . import stacking
    from . import calibrate
except Exception:
    # when run as a script
    from digital_life.surrogate import utils
    from digital_life.surrogate import nn_model
    from digital_life.surrogate import stacking
    from digital_life.surrogate import calibrate


def main(args):
    start_all = time.time()
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Loading data from {args.data}")
    df = utils.load_data(args.data)
    print(f"Data shape: {df.shape}")
    df = utils.feature_engineer(df)

    if args.target not in df.columns:
        raise ValueError(f"Target column {args.target} not found in data")

    train_df, val_df, test_df = utils.train_val_test_split(df, target_col=args.target, seed=args.seed)
    print(f"Split sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Select numeric features excluding target and any non-feature columns
    exclude = {args.target}
    possible_drop = {'seed', 'replicate_id', 'run_id'}
    exclude.update(c for c in df.columns if c in possible_drop)
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
    if len(feature_cols) == 0:
        raise ValueError('No numeric features found for training')
    print(f"Using {len(feature_cols)} numeric features")

    X_train = train_df[feature_cols].values
    X_val = val_df[feature_cols].values
    X_test = test_df[feature_cols].values
    y_train = train_df[args.target].values
    y_val = val_df[args.target].values
    y_test = test_df[args.target].values

    # Fit scaler on train
    scaler = utils.fit_scaler(pd.DataFrame(X_train, columns=feature_cols))
    utils.save_scaler(scaler, os.path.join(args.outdir, 'scaler.joblib'))
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # device
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('WARNING: GPU not available. Training may be slow on CPU.')
    else:
        print('Using GPU for training')

    # Train ensemble of K NNs
    K = args.K
    model_state_paths = []
    nn_stats = []
    for k in range(K):
        seed_k = args.seed + k
        nn_model.set_seed(seed_k)
        input_dim = X_train_s.shape[1]
        model = nn_model.HeteroskedasticMLP(input_dim)
        out_path = os.path.join(args.outdir, f'nn_member_{k}.pth')
        print(f"Training NN member {k} seed={seed_k}")
        stats = nn_model.train_single(model, X_train_s, y_train, X_val_s, y_val,
                                      batch_size=args.batch_size, epochs=args.epochs,
                                      lr=1e-3, weight_decay=1e-5, patience=10,
                                      device=device, out_path=out_path)
        model_state_paths.append(out_path)
        nn_stats.append(stats)
        print(f"Member {k} done: best_val_nll={stats['best_val_nll']:.6f}, epoch={stats['best_epoch']}, time={stats['train_time']:.1f}s")

    # --- Collect per-member training curves and prepare disagreement diagnostics ---
    training_curves = {}
    val_preds_per_member = []  # list of lists: per-member list of val mu predictions per epoch
    for k, s in enumerate(nn_stats):
        member_key = f'member_{k}'
        training_curves[member_key] = {
            'train_epochs': s.get('train_curve', []),
            'val_epochs': s.get('val_curve', []),
            'batch_losses': s.get('batch_losses', [])
        }
        val_preds_per_member.append(s.get('val_preds_per_epoch', []))

    # Save training curves (pickle and CSV summary)
    curves_pkl = os.path.join(args.outdir, 'training_curves.pkl')
    curves_csv = os.path.join(args.outdir, 'training_curves.csv')
    import pickle as _pickle
    os.makedirs(os.path.dirname(curves_pkl), exist_ok=True)
    with open(curves_pkl, 'wb') as _f:
        _pickle.dump(training_curves, _f)

    # Write per-epoch CSV with columns: member, epoch, train_nll, val_nll
    rows = []
    for k, s in enumerate(nn_stats):
        train_c = s.get('train_curve', []) or []
        val_c = s.get('val_curve', []) or []
        max_e = max(len(train_c), len(val_c)) if (len(train_c) or len(val_c)) else 0
        for e in range(max_e):
            rows.append({'member': k, 'epoch': e + 1,
                         'train_nll': float(train_c[e]) if e < len(train_c) else None,
                         'val_nll': float(val_c[e]) if e < len(val_c) else None})
    import pandas as _pd
    if rows:
        _pd.DataFrame(rows).to_csv(curves_csv, index=False)
    else:
        # write empty CSV with headers
        _pd.DataFrame(columns=['member', 'epoch', 'train_nll', 'val_nll']).to_csv(curves_csv, index=False)

    # Compute ensemble disagreement per epoch using validation predictions saved per-epoch by each member
    # disagreement per epoch is the mean across validation samples of the variance across members' predicted means
    ensemble_disagreement = []
    # determine maximum number of epochs recorded among members
    max_epochs = 0
    for vp in val_preds_per_member:
        if vp:
            max_epochs = max(max_epochs, len(vp))
    if max_epochs > 0:
        n_val = X_val_s.shape[0]
        # for each epoch, collect mu predictions for each member (pad with last available if shorter)
        for e in range(max_epochs):
            mus = []
            for m_vp in val_preds_per_member:
                if not m_vp:
                    # member provided no preds, fall back to NaNs
                    mus.append(np.full(n_val, np.nan))
                else:
                    if e < len(m_vp):
                        mus.append(np.asarray(m_vp[e]))
                    else:
                        mus.append(np.asarray(m_vp[-1]))
            mus = np.stack(mus, axis=0)  # shape (K, n_val)
            per_sample_var = np.nanvar(mus, axis=0)
            disagreement_t = float(np.nanmean(per_sample_var))
            ensemble_disagreement.append(disagreement_t)
    # save disagreement
    disc_path = os.path.join(args.outdir, 'ensemble_disagreement.npy')
    np.save(disc_path, np.asarray(ensemble_disagreement))


    # Ensemble predictions
    def ensemble_preds(paths, X_s):
        mus = []
        sigma2s = []
        for p in paths:
            state = torch_load_state(p)
            mu_k, sigma2_k = nn_model.predict_model_state_dict(state, X_s, device=device)
            mus.append(mu_k)
            sigma2s.append(sigma2_k)
        mus = np.stack(mus, axis=0)
        sigma2s = np.stack(sigma2s, axis=0)
        mu_ens = np.mean(mus, axis=0)
        sigma2_aleat = np.mean(sigma2s, axis=0)
        sigma2_epist = np.mean((mus - mu_ens[None, :]) ** 2, axis=0)
        sigma2_total = sigma2_aleat + sigma2_epist
        return {'mus': mus, 'sigma2s': sigma2s, 'mu_ens': mu_ens, 'sigma2_aleat': sigma2_aleat,
                'sigma2_epist': sigma2_epist, 'sigma2_total': sigma2_total}

    import torch

    def torch_load_state(path):
        # returns state dict loaded to CPU
        sd = torch.load(path, map_location='cpu')
        return sd

    print('Computing ensemble outputs on train/val/test')
    ens_train = ensemble_preds(model_state_paths, X_train_s)
    ens_val = ensemble_preds(model_state_paths, X_val_s)
    ens_test = ensemble_preds(model_state_paths, X_test_s)

    # Build meta-features: scaled X + ensemble stats + individual mus
    def build_meta(X_s, ens):
        parts = [X_s, ens['mu_ens'][:, None] if ens['mu_ens'].ndim==1 else ens['mu_ens']]
        # ensure shapes
        mu_ens_col = ens['mu_ens'].reshape(-1, 1)
        sigma2_aleat_col = ens['sigma2_aleat'].reshape(-1, 1)
        sigma2_epist_col = ens['sigma2_epist'].reshape(-1, 1)
        parts = [X_s, mu_ens_col, sigma2_aleat_col, sigma2_epist_col]
        # add individual mus
        parts.append(ens['mus'].T)
        return np.concatenate(parts, axis=1)

    X_train_meta = build_meta(X_train_s, ens_train)
    X_val_meta = build_meta(X_val_s, ens_val)
    X_test_meta = build_meta(X_test_s, ens_test)

    # Train stacking model
    print('Training stacking regressor (LightGBM or fallback)')
    try:
        stack_res = stacking.train_lightgbm(X_train_meta, y_train, X_val_meta, y_val,
                                           out_path=os.path.join(args.outdir, 'gbm.txt'), seed=args.seed)
        gbm_model = stack_res['model']
        gbm_best_iter = stack_res['best_iteration']
    except Exception as e:
        print('LightGBM unavailable or failed; using sklearn HistGradientBoostingRegressor fallback')
        from sklearn.ensemble import HistGradientBoostingRegressor
        gbm = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=1000, early_stopping=True, random_state=args.seed)
        gbm.fit(X_train_meta, y_train)
        gbm_model = gbm
        gbm_best_iter = getattr(gbm, 'n_iter_', None)
        # save via pickle
        utils.save_pickle(gbm_model, os.path.join(args.outdir, 'gbm_fallback.pkl'))

    # Predict with stacking model using validation
    if hasattr(gbm_model, 'predict'):
        mu_stack_val = gbm_model.predict(X_val_meta)
        mu_stack_test = gbm_model.predict(X_test_meta)
        mu_stack_train = gbm_model.predict(X_train_meta)
    else:
        mu_stack_val = gbm_model.predict(X_val_meta)
        mu_stack_test = gbm_model.predict(X_test_meta)
        mu_stack_train = gbm_model.predict(X_train_meta)

    # Calibrate variance alpha on validation
    print('Calibrating variance scalar alpha on validation set')
    alpha, calib_info = calibrate.calibrate_alpha(y_val, mu_stack_val, ens_val['sigma2_total'])
    calibrate.save_calibrator(alpha, os.path.join(args.outdir, 'calibrator.json'))
    print(f'Calibrator alpha: {alpha:.6g}, best_val_nll: {calib_info["best_nll"]:.6f}')

    # Compute test metrics
    sigma2_test_cal = ens_test['sigma2_total'] * alpha
    sigma_test_cal = np.sqrt(sigma2_test_cal)

    test_metrics = utils.regression_metrics(y_test, mu_stack_test, sigma2=sigma2_test_cal)
    # CRPS approx
    try:
        crps = utils.crps_gaussian(y_test, mu_stack_test, sigma_test_cal)
    except Exception:
        crps = None
    # PI coverage 90%
    z = 1.645
    lower = mu_stack_test - z * sigma_test_cal
    upper = mu_stack_test + z * sigma_test_cal
    pi_coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))

    # Save metrics and predictions
    # nn_stats may contain numpy arrays (val_preds_per_epoch) which are not JSON-serializable;
    # create a JSON-safe summary
    safe_nn_stats = []
    for s in nn_stats:
        safe = {
            'best_val_nll': float(s.get('best_val_nll')) if s.get('best_val_nll') is not None else None,
            'best_epoch': int(s.get('best_epoch')) if s.get('best_epoch') is not None else None,
            'train_time': float(s.get('train_time')) if s.get('train_time') is not None else None,
            'train_curve_len': len(s.get('train_curve') or []),
            'val_curve_len': len(s.get('val_curve') or []),
            'batch_losses_len': len(s.get('batch_losses') or [])
        }
        # Optionally include the actual curves (they should be lists of floats)
        if s.get('train_curve'):
            try:
                safe['train_curve'] = [float(x) for x in s.get('train_curve')]
            except Exception:
                safe['train_curve'] = None
        if s.get('val_curve'):
            try:
                safe['val_curve'] = [float(x) for x in s.get('val_curve')]
            except Exception:
                safe['val_curve'] = None
        # do NOT include val_preds_per_epoch (may contain ndarrays)
        safe_nn_stats.append(safe)

    metrics = {
        'nn_stats': safe_nn_stats,
        'gbm_best_iter': gbm_best_iter,
        'calibrator': {'alpha': float(alpha)},
        'test_metrics': test_metrics,
        'test_crps': crps,
        'test_pi_90_coverage': pi_coverage,
        'total_time_sec': time.time() - start_all
    }
    utils.save_json(metrics, os.path.join(args.outdir, 'metrics.json'))

    preds_df = pd.DataFrame({
        'y_true': y_test,
        'mu_ens': ens_test['mu_ens'],
        'mu_stack': mu_stack_test,
        'sigma2_aleat': ens_test['sigma2_aleat'],
        'sigma2_epist': ens_test['sigma2_epist'],
        'sigma2_total_cal': sigma2_test_cal,
        'lower_90': lower,
        'upper_90': upper,
    })
    preds_df.to_csv(os.path.join(args.outdir, 'test_predictions.csv'), index=False)

    # Unit checks
    assert len(preds_df) == len(test_df), 'test predictions length mismatch'
    assert 0.0 <= pi_coverage <= 1.0, 'PI coverage out of range'
    assert not np.any(np.isnan(ens_test['mu_ens'])), 'NaNs in mu_ens'
    assert not np.any(np.isnan(ens_test['sigma2_total'])), 'NaNs in sigma2_total'

    # Save list of artifacts
    artifacts = {
        'scaler': os.path.join(args.outdir, 'scaler.joblib'),
        'nn_members': model_state_paths,
        'gbm': os.path.join(args.outdir, 'gbm.txt') if os.path.exists(os.path.join(args.outdir, 'gbm.txt')) else os.path.join(args.outdir, 'gbm_fallback.pkl'),
        'calibrator': os.path.join(args.outdir, 'calibrator.json'),
        'metrics': os.path.join(args.outdir, 'metrics.json'),
        'training_curves': os.path.join(args.outdir, 'training_curves.pkl'),
        'ensemble_disagreement': os.path.join(args.outdir, 'ensemble_disagreement.npy'),
        'predictions': os.path.join(args.outdir, 'test_predictions.csv')
    }
    utils.save_json(artifacts, os.path.join(args.outdir, 'artifacts.json'))

    # Print summary
    print('--- Training complete ---')
    print(f"Total training time: {metrics['total_time_sec']:.1f}s")
    for i, s in enumerate(nn_stats):
        print(f"NN member {i}: best_val_nll={s['best_val_nll']:.6f}, epoch={s['best_epoch']}")
    print(f"GBM best iter: {gbm_best_iter}")
    print(f"Calibrator alpha: {alpha:.6g}")
    print('Test metrics:')
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")
    print(f"Test CRPS (approx): {crps}")
    print(f"90% PI coverage: {pi_coverage:.3f}")
    print('Saved artifacts:')
    for k, v in artifacts.items():
        print(f"  {k}: {v}")

    # Attempt to generate diagnostic plots (non-fatal)
    try:
        from digital_life.surrogate.plot_training_diagnostics import plot_all_training_diagnostics
        plots_out = os.path.join(args.outdir, 'plots')
        plot_all_training_diagnostics(args.outdir, plots_out)
        print(f'Generated diagnostic plots in {plots_out}')
    except Exception as e:
        print(f'[WARN] Could not generate diagnostic plots: {e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/final_50k/dataset_final_50000.csv')
    parser.add_argument('--outdir', type=str, default='surrogate/models')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--K', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--target', type=str, default='final_population_size')
    args = parser.parse_args()
    try:
        main(args)
    except Exception as e:
        print('Fatal error during training:')
        traceback.print_exc()
        raise
