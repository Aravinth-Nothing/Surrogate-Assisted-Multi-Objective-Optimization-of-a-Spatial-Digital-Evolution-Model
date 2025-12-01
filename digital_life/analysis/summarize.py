import numpy as np

def summarize_outputs(rep_outputs):
    """
    Compute:
    - mean ± std of summary metrics
    - variance decomposition
    - noise profiles
    """
    summary = {}
    keys = [k for k in rep_outputs[0] if isinstance(rep_outputs[0][k], (int, float))]
    for key in keys:
        vals = np.array([r[key] for r in rep_outputs])
        summary[key] = {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals)),
            'var': float(np.var(vals)),
            'min': float(np.min(vals)),
            'max': float(np.max(vals))
        }
    # Noise profile: std/mean ratio
    summary['noise_profile'] = {key: summary[key]['std']/summary[key]['mean'] if summary[key]['mean'] else 0.0 for key in keys}
    return summary
