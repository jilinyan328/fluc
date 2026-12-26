import argparse
import itertools
import os
import warnings
from pathlib import Path
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler
from evaluation import compare
SEED = 20261219
GRID = [dict(min_data_in_leaf=a, num_leaves=b, feature_fraction=c, lambda_l1=d, lambda_l2=e) for a, b, c, (d, e) in itertools.product((5, 10, 20, 55), (7, 15, 31), (0.45, 1.0), ((0.0, 2.0), (0.5, 20.0)))]
BASE = dict(min_data_in_leaf=55, num_leaves=12, feature_fraction=1.0, lambda_l1=0.0, lambda_l2=2.0)
PEN = [0.001, 0.01, 0.1, 1.0, 10.0]
settings = dict(learning_rate=0.04, force_col_wise=True, deterministic=True, verbosity=-1, num_threads=1, objective='binary', metric='None')
CCONT = np.array([*range(15), 28, 29, 38, 39, 40])
KCONT = np.array([*range(17), 19, 20, 21, 22, 23, 25])

def split(g, k, seed):
    unique, idx, n = np.unique(g, return_counts=True, return_inverse=True)
    fold = np.full(len(n), -1, 'i1')
    load = np.zeros(k, dtype='i')
    for j in np.random.default_rng(seed).permutation(len(n)):
        h = np.argmin(load)
        load[h] += n[j]
        fold[j] = h
    return fold[idx]

def design(panel, structures, features, algorithm, source, drop_grid):
    dense, scale = ([], [])
    if 'dose' in features or 'curve' in features:
        curve = panel['curve' if source is None else 'curve_' + source]
        if 'dose' in features:
            dense.append(curve[:, :1])
            scale.append(0)
        elif algorithm == 'logistic':
            numeric = np.setdiff1d(KCONT, [3, 4, 5, 6]) if drop_grid else KCONT
            category = np.eye(5, dtype='f')[curve[:, 18].astype(int)]
            dense.extend([curve[:, numeric], curve[:, [17, 24]], category])
            scale.extend(range(len(numeric)))
        else:
            dense.append(np.delete(curve, [3, 4, 5, 6], axis=1) if drop_grid else curve)
    indices = panel['structure']
    if 'descriptors' in features:
        scale.extend(sum((a.shape[1] for a in dense)) + CCONT)
        dense.append(structures['descriptors'][indices])
    matrix = np.column_stack(dense) if dense else None
    fingerprints = None
    if 'fingerprint' in features:
        packed = structures['fingerprints']
        fingerprints = sparse.vstack([sparse.csr_matrix(np.unpackbits(packed[indices[i:i + 4096]], axis=1), dtype='f') for i in range(0, len(indices), 4096)], format='csr')
    if algorithm == 'logistic':
        return ((matrix, fingerprints), np.asarray(scale, dtype=int))
    if fingerprints is not None:
        matrix = sparse.hstack([sparse.csr_matrix(matrix), fingerprints], format='csr') if dense else fingerprints
    return (matrix, None)

def logistic_matrices(X, scale, a, b):
    A, F = X
    tr = []
    te = []
    if A is not None:
        p = A[a].astype('d')
        q = A[b].astype('d')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            med = np.nan_to_num(np.nanmedian(p, axis=0), nan=0.0)
        nans = np.where(~np.isfinite(p))
        p[nans] = med[nans[1]]
        nans = np.where(~np.isfinite(q))
        q[nans] = med[nans[1]]
        s = StandardScaler().fit(p[:, scale])
        p[:, scale] = s.transform(p[:, scale])
        q[:, scale] = s.transform(q[:, scale])
        tr.append(p)
        te.append(q)
    if F is not None:
        tr.append(F[a].astype('d'))
        te.append(F[b].astype('d'))

    def stack(arr):
        if len(arr) == 1:
            return arr[0]
        return sparse.hstack([sparse.csr_matrix(arr[0]), arr[1]], format='csr')
    return (stack(tr), stack(te))

def logit_path(x, y, v, cs, seed):
    model = LogisticRegression(solver='lbfgs', tol=1e-08, max_iter=2500, random_state=seed, warm_start=True)
    for c in cs:
        model.set_params(C=c)
        for steps in [2500, 10000]:
            model.set_params(max_iter=steps)
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter('always', category=ConvergenceWarning)
                model.fit(x, y)
            if not any((issubclass(w.category, ConvergenceWarning) for w in notices)):
                break
        else:
            raise ArithmeticError(('Unconverged logit fit', c, seed))
        yield model.predict_proba(v)[:, 1]

def trees(x, y, v, grid, seed, mono, filter_off):
    args = {**settings, 'seed': seed, 'feature_pre_filter': not filter_off}
    if mono:
        args.update(monotone_constraints=[1])
    ds = lgb.Dataset(x, label=y, params={**args, **grid[0]}, free_raw_data=True)
    ds.construct()
    for kw in grid:
        bst = lgb.train({**args, **kw}, ds, num_boost_round=150, keep_training_booster=True)
        pred = bst.predict(v, num_threads=1)
        if mono:
            assert (np.diff(pred[np.argsort(v[:, 0])]) >= -1e-12).all()
        yield pred
        bst.free_dataset()
        del bst

def train(panel, structures, features, algorithm, seed, monotone=False, donor=None, apply_to=None, drop_grid=False):
    x, scale = design(panel, structures, features, algorithm, donor, drop_grid)
    test_x = x if donor == apply_to else design(panel, structures, features, algorithm, apply_to, drop_grid)[0]
    y = panel['y']
    group = panel['group']
    outer = panel['fold'] if seed == SEED else split(group, 5, seed)
    grid = GRID if algorithm == 'tuned' else PEN if algorithm == 'logistic' else [BASE]
    scores = np.full(len(y), np.nan)

    def predict(a, b, choices, random_state, outer_test=False):
        target = test_x if outer_test else x
        if algorithm == 'logistic':
            train_x, valid_x = logistic_matrices(x, scale, a, b)
            return logit_path(train_x, y[a], valid_x, choices, random_state)
        return trees(x[a], y[a], target[b], choices, random_state, monotone, algorithm == 'tuned')
    for fold in range(5):
        tr, te = (np.flatnonzero(outer != fold), np.flatnonzero(outer == fold))
        if np.intersect1d(group[tr], group[te]).size or np.intersect1d(panel['parent'][tr], panel['parent'][te]).size:
            raise ValueError('A molecular parent or scaffold crossed folds.')
        chosen = 0
        if len(grid) > 1:
            inner = split(group[tr], 3, seed + fold + 7901)
            validation = np.full((len(grid), len(tr)), np.nan)
            for j in range(3):
                a, b = (tr[inner != j], tr[inner == j])
                for i, p in enumerate(predict(a, b, grid, seed + fold + 977 * (j + 1))):
                    validation[i, inner == j] = p
            chosen = int(np.argmax([ap(y[tr], v) for v in validation]))
        scores[te] = next(predict(tr, te, [grid[chosen]], seed + fold, True))
    if not np.isfinite(scores).all():
        raise ValueError('Missing out-of-fold predictions.')
    return (scores, outer)

def main():
    parser = argparse.ArgumentParser(description='Rank FLuc inhibitors with held-out chemical scaffolds.')
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--source', choices=('588342', '411'), default='588342')
    parser.add_argument('--target', choices=('1006', '411', '1379'), default='1006')
    parser.add_argument('--cohort', choices=('pair', 'three', 'four'), default='pair')
    parser.add_argument('--model', choices=('lightgbm', 'tuned', 'logistic'), default='lightgbm')
    parser.add_argument(
        '--features', nargs='+', choices=('dose', 'curve', 'descriptors', 'fingerprint'),
        default=['curve', 'descriptors', 'fingerprint'],
    )
    parser.add_argument('--monotone', action='store_true')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--source-positive', action='store_true')
    parser.add_argument('--train-source', choices=('588342', '411', '1379'))
    parser.add_argument('--test-source', choices=('588342', '411', '1379'))
    parser.add_argument('--drop-grid', action='store_true')
    args = parser.parse_args()
    name = args.source + '_' + args.target if args.cohort == 'pair' else args.cohort
    if name not in ('588342_1006', '588342_411', '411_1379', 'three', 'four'):
        parser.error('Use 588342 to 1006, 588342 to 411 or 411 to 1379 for pairwise datasets.')
    if args.cohort != 'pair' and (args.source != '588342' or (args.cohort == 'three' and args.target == '1379')):
        parser.error('The common cohorts use 588342 as source. The three-assay cohort excludes 1379.')
    if 'dose' in args.features and 'curve' in args.features:
        parser.error('The curve already includes the single dose.')
    if args.monotone and (args.model == 'logistic' or args.features != ['dose']):
        parser.error('Monotone fitting requires a single-dose tree.')
    if args.bootstrap < 0:
        parser.error('Use a nonnegative bootstrap count.')
    if args.train_source or args.test_source:
        if args.cohort != 'four' or args.target != '1006' or args.model != 'lightgbm' or ('curve' not in args.features):
            parser.error('Switch source curves with four assays, ATPLite as target and fixed LightGBM.')
    if len(set(args.features)) != len(args.features):
        parser.error('Choose each feature set once.')
    if args.drop_grid and 'curve' not in args.features:
        parser.error('Removing dose-grid variables requires curve features.')
    if not (args.data / f'{name}.npz').is_file():
        parser.error('Prepare the public assays with src/preprocessing.py first.')
    with np.load(args.data / f'{name}.npz', allow_pickle=False) as f:
        panel = {k: f[k] for k in f.files}
    panel['y'] = panel['hit_' + args.target].astype(np.int32)
    donor = None if args.train_source in (None, '588342') else args.train_source
    applied = None if args.test_source in (None, '588342') else args.test_source
    with np.load(args.data / 'structures.npz', allow_pickle=False) as structures:
        scores, folds = train(panel, structures, args.features, args.model, args.seed, args.monotone, donor, applied, args.drop_grid)
    source = '588342' if args.cohort != 'pair' else args.source
    assay = applied or source
    baseline = panel['inhibition' if applied is None else 'inhibition_' + applied]
    mask = baseline > 50 if args.source_positive else np.ones(len(scores), bool)
    frame = pd.DataFrame(dict(
        parent=panel['parent'], scaffold=panel['group'], fold=folds,
        source_sid=panel['source_sid' if applied is None else 'sid_' + applied],
        target_sid=panel['sid_' + args.target], active=panel['y'], inhibition=baseline,
        prediction=scores,
    )).loc[mask]
    result = compare(frame, int(panel['n_groups']), args.bootstrap)
    parts = [args.cohort, assay, args.target, args.model, *args.features, str(args.seed)]
    if (donor or source) != assay:
        parts.append('trained_on_' + (donor or source))
    if args.monotone:
        parts.append('monotone')
    if args.bootstrap != 5000:
        parts.append(str(args.bootstrap) + '_draws')
    if args.source_positive:
        parts.append('positive')
    if args.drop_grid:
        parts.append('reduced')
    dest = args.output / '_'.join(parts)
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest / 'predictions.csv', index=False)
    result.to_csv(dest / 'metrics.csv', index=False)
    print(result.to_string(index=False))
if __name__ == '__main__':
    main()
