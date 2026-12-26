import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import average_precision_score, roc_auc_score

@njit(cache=False)
def kernel(W, g, pg, begin, end, edges):
    n = len(g)
    r = np.empty((len(W), 4))
    prefix = np.zeros(n + 1, np.int32)
    pc = np.zeros(len(pg) + 1, np.int32)
    for j in range(len(W)):
        w = W[j]
        for k in range(n):
            prefix[k + 1] = prefix[k] + w[g[k]]
        for k in range(len(pg)):
            pc[k + 1] = pc[k] + w[pg[k]]
        total = prefix[n]
        p = pc[-1]
        neg = total - p
        slots = (total + 99) // 100
        if p == 0 or neg == 0:
            r[j, :] = np.nan
            continue
        direct = 0.0
        area = 0.0
        hits = 0.0
        for k in range(len(end)):
            tp = pc[edges[k + 1]]
            inc = tp - pc[edges[k]]
            if not inc:
                continue
            left = prefix[begin[k]]
            right = prefix[end[k]]
            direct += inc * (tp / right)
            if right <= slots:
                hits += inc
            elif left < slots:
                hits += inc * (slots - left) / (right - left)
            area += inc * (neg - right + tp + 0.5 * (right - left - inc))
        r[j, 0] = direct / p
        r[j, 1] = hits
        r[j, 2] = area / (p * neg)
        r[j, 3] = hits * total / (slots * p)
    return r

def counts(W, y, v, g):
    idx = np.argsort(-v, kind='stable')
    seq = -v[idx]
    gg = g[idx].astype('i')
    loc = np.flatnonzero(y[idx])
    if len(loc):
        levels, low = np.unique(seq[loc], return_index=True)
    else:
        levels, low = (np.array([]), np.array([], dtype=int))
    return kernel(
        W, gg, gg[loc], np.searchsorted(seq, levels, 'left').astype('i'),
        np.searchsorted(seq, levels, 'right').astype('i'), np.r_[low, len(loc)].astype('i'),
    )

def compare(frame, n_groups, draws=5000):
    y = frame.active.to_numpy(dtype=int)
    groups = frame.scaffold.to_numpy(dtype=int)
    if not 0 <= groups.min() <= groups.max() < n_groups or np.unique(y).size != 2:
        raise ValueError('Both outcomes and valid scaffold indices are required.')
    weights = np.empty((draws + 1, n_groups), dtype=np.uint8)
    weights[0] = 1
    rng = np.random.default_rng(20261219)
    for i in range(1, len(weights)):
        sample = rng.integers(0, n_groups, n_groups, dtype=np.int32)
        weights[i] = np.bincount(sample, minlength=n_groups)
    estimates = {}
    for label in ('inhibition', 'prediction'):
        s = frame[label].to_numpy()
        r = counts(weights, y, s, groups)
        np.testing.assert_allclose(r[0, [0, 2]], [average_precision_score(y, s), roc_auc_score(y, s)], atol=1e-10, rtol=0)
        estimates[label] = r
    estimates['difference'] = estimates['prediction'] - estimates['inhibition']
    rows = []
    for name, values in estimates.items():
        for j, metric in enumerate(('AP', 'hits_at_1pct', 'AUROC', 'EF_at_1pct')):
            row = dict(ranking=name, metric=metric, estimate=values[0, j], n=len(y), positives=y.sum())
            if draws:
                valid = values[1:, j]
                valid = valid[np.isfinite(valid)]
                row['valid_draws'] = len(valid)
                row['lower'], row['upper'] = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)
