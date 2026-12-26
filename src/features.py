import itertools
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from rdkit import Chem
from rdkit.Chem import FilterCatalog, rdMolDescriptors as D, Descriptors, rdFingerprintGenerator
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)
REL = np.array([1.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 2.0, 3.0, 5.0])
SLOTS = 32

@njit(cache=False)
def within(t, y, v):
    if len(t) == 0 or v < t[0] or v > t[-1]:
        return np.nan
    j = np.searchsorted(t, v)
    if t[j] == v:
        return y[j]
    w = np.log(v / t[j - 1]) / np.log(t[j] / t[j - 1])
    return y[j - 1] + w * (y[j] - y[j - 1])

@njit(cache=False)
def process(n, ptr, r, t, y, d, rel, slots):
    w = 2 + len(rel) + 2 * slots
    z = np.full((n, w), np.nan, dtype=np.float64)
    nvalid = np.zeros(n, np.int32)
    ndirect = np.zeros(n, np.int32)
    counts = np.zeros(n, np.int32)
    for i in range(n):
        start = ptr[i]
        end = ptr[i + 1]
        if start == end:
            continue
        left = start
        reps = 1
        for j in range(start + 1, end):
            if r[j] != r[j - 1]:
                reps += 1
        v = np.full((reps, len(rel) + 1), np.nan)
        for a in range(reps):
            hi = left + 1
            while hi < end and r[hi] == r[left]:
                hi += 1
            ti = t[left:hi]
            yi = y[left:hi]
            for b in range(len(rel)):
                v[a, b] = within(ti, yi, d * rel[b])
            v[a, -1] = yi[np.argmin(np.abs(ti - d))]
            if np.isfinite(v[a, 0]):
                nvalid[i] += 1
            if np.any(ti == d):
                ndirect[i] += 1
            left = hi
        z[i, 0] = np.nanmedian(v[:, 0])
        z[i, 1] = np.nanmedian(v[:, -1])
        z[i, 2] = np.log10(d)
        for b in range(1, len(rel)):
            z[i, b + 2] = np.nanmedian(v[:, b])
        if reps == 1:
            tt = t[start:end]
            yy = y[start:end]
        else:
            all_t = t[start:end]
            all_y = y[start:end]
            tt = np.unique(all_t)
            yy = np.empty(len(tt))
            for h in range(len(tt)):
                yy[h] = np.median(all_y[all_t == tt[h]])
        counts[i] = len(tt)
        assert len(tt) <= slots
        for j in range(len(tt)):
            z[i, len(rel) + 2 + 2 * j] = np.log10(tt[j])
            z[i, len(rel) + 3 + 2 * j] = yy[j]
    return (z, nvalid, ndirect, counts)
HGRID = np.array([0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0])
NAMES = [
    'interp', 'nearest', 'margin', 'log_high_margin', 'bracket_width', 'n_doses', 'log_span',
    'low_dose', 'high_dose', 'maximum', 'minimum', 'response_sd', 'log_auc', 'local_slope',
    'terminal_slope', 'backtrack', 'hook_drop', 'hook_flag', 'quality_class', 'fit_r2', 'fit_rmse',
    'fit_top', 'hill', 'log_midpoint', 'fit_boundary', 'repeat_sd',
]

@njit(cache=False)
def loss(b, u, bb, tt, bt, by, ty, yy):
    return max(0.0, yy - 2 * (b * by + u * ty) + b * b * bb + u * u * tt + 2 * b * u * bt)

@njit(cache=False)
def fitgrid(x, grid, f):
    n = len(x)
    g = np.empty((len(grid), n + 3))
    for j in range(len(grid)):
        c, h = grid[j]
        tt = 0.0
        w = 0.0
        for i in range(n):
            v = 1 / (1 + 10.0 ** (-h * (x[i] - c)))
            g[j, i] = v
            tt += v * v
            w += v
        g[j, n] = n - 2 * w + tt
        g[j, n + 1] = tt
        g[j, n + 2] = w - tt
    out = np.empty((len(f), 5))
    for k in range(len(f)):
        y = f[k]
        sy = y.sum()
        yy = (y * y).sum()
        b = min(35.0, max(-35.0, sy / n))
        bb0 = b
        uu0 = b
        best = max(0.0, yy - 2 * b * sy + n * b * b)
        chosen = 0
        for j in range(len(grid)):
            bb = g[j, n]
            tt = g[j, n + 1]
            bt = g[j, n + 2]
            ty = 0.0
            for i in range(n):
                ty += g[j, i] * y[i]
            by = sy - ty
            den = bb * tt - bt * bt
            if den <= 1e-12:
                continue
            b = (by * tt - ty * bt) / den
            u = (ty * bb - by * bt) / den
            if -35.0 <= b <= 35.0 and b <= u <= 135.0:
                val = loss(b, u, bb, tt, bt, by, ty, yy)
                if val < best:
                    best = val
                    bb0 = b
                    uu0 = u
                    chosen = j
            else:
                for bb1 in (-35.0, 35.0):
                    uu1 = min(135.0, max(bb1, (ty - bb1 * bt) / tt))
                    val = loss(bb1, uu1, bb, tt, bt, by, ty, yy)
                    if val < best:
                        best = val
                        bb0 = bb1
                        uu0 = uu1
                        chosen = j
                bb1 = min(35.0, max(-35.0, (by - 135.0 * bt) / bb))
                val = loss(bb1, 135.0, bb, tt, bt, by, ty, yy)
                if val < best:
                    best = val
                    bb0 = bb1
                    uu0 = 135.0
                    chosen = j
        out[k, 0] = bb0
        out[k, 1] = uu0
        out[k, 2] = grid[chosen, 0]
        out[k, 3] = grid[chosen, 1]
        out[k, 4] = best
    return out

def grid_for(x):
    points = np.linspace(x[0], x[-1], int(np.ceil(10 * (x[-1] - x[0]))) + 1)
    return np.array(list(itertools.product(points, HGRID)))

def source_features(data):
    xd = np.ascontiguousarray(data[:, 15::2])
    yd = data[:, 16::2]
    assert np.array_equal(np.isnan(xd), np.isnan(yd))
    keys = np.nan_to_num(xd, nan=500.0)
    unique, ind = np.unique(keys, axis=0, return_inverse=True)
    ind = ind.reshape(-1)
    order = np.argsort(ind, kind='stable')
    starts = np.r_[0, np.cumsum(np.bincount(ind))]
    w = np.full((len(data), len(NAMES)), np.nan)
    extra = np.full(len(data), np.nan)
    for k, t in enumerate(unique):
        x = t[t != 500.0]
        where = order[starts[k]:starts[k + 1]]
        n = len(x)
        y = np.ascontiguousarray(yd[where, :n])
        m = len(y)
        s = data[where, 0]
        d = data[where, 2]
        assert n >= 3 and np.all(np.diff(x) > 0) and np.isfinite(y).all()
        assert (d >= x[0] - 1e-12).all() and (d <= x[-1] + 1e-12).all()
        upper = np.clip(np.searchsorted(x, d), 1, n - 1)
        lower = upper - 1
        width = x[upper] - x[lower]
        ix = np.arange(m)
        slope = (y[ix, upper] - y[ix, lower]) / width
        delta = np.diff(y, axis=1)
        lo = y.min(1)
        hi = y.max(1)
        drop = hi - y[:, -1]
        hook = (hi >= 25.0) & (drop >= 15.0)
        area = ((y[:, 1:] + y[:, :-1]) * np.diff(x) * 0.5).sum(1) / (x[-1] - x[0])
        terminal = delta[:, -1] / (x[-1] - x[-2])
        g = grid_for(x)
        v = fitgrid(x, g, y)
        b, top, c, h, ss = v.T
        total = np.sum((y - y.mean(1, keepdims=True)) ** 2, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            r2 = np.where(total > 1e-10, 1.0 - ss / total, np.nan)
        assert np.nanmax(np.nan_to_num(r2)) < 1.000001
        good = (n >= 4) & (hi - lo >= 20.0) & (r2 >= 0.5) & (top - b >= 20.0)
        boundary = (c == x[0]) | (c == x[-1]) | (h == HGRID[0]) | (h == HGRID[-1])
        half = 0.5 * (top + b)
        reliable = good & (c > x[0]) & (c < x[-1]) & (lo < half) & (hi > half)
        cls = np.select([hook, hi - lo < 20.0, ~good, hi >= top - 5.0], [4, 0, 1, 3], default=2)
        w[where] = np.column_stack([
            s, data[where, 1], abs(s - 50.0), x[-1] - d, width, np.full(m, n),
            np.full(m, x[-1] - x[0]), y[:, 0], y[:, -1], hi, lo, y.std(1), area, slope, terminal,
            np.maximum(-delta, 0).sum(1), drop, hook, cls, r2, np.sqrt(ss / n),
            np.where(good, top, np.nan), np.where(reliable, h, np.nan), np.where(reliable, c, np.nan),
            np.where(good, boundary, np.nan), extra[where],
        ])
    return w.astype(np.float32)
PHYS = [
    ('mw', 'Average molecular weight in Da, implicit hydrogens included', 'Descriptors.MolWt'),
    ('heavy_atoms', 'Heavy atom count', 'Mol.GetNumHeavyAtoms'),
    ('clogp', 'Wildman–Crippen octanol/water logP estimate', 'CalcCrippenDescriptors[0]'),
    ('mr', 'Wildman–Crippen molar refractivity estimate', 'CalcCrippenDescriptors[1]'),
    ('tpsa', 'N/O topological polar surface area in square angstroms', 'CalcTPSA(includeSandP=False)'),
    ('hba', 'Hydrogen bond acceptor count', 'CalcNumHBA'),
    ('hbd', 'Hydrogen bond donor count', 'CalcNumHBD'),
    ('rotatable_bonds', 'Rotatable bonds under RDKit default strict definition', 'CalcNumRotatableBonds'),
    ('rings', 'Ring count', 'CalcNumRings'),
    ('aromatic_rings', 'Aromatic ring count', 'CalcNumAromaticRings'),
    ('hetero_atoms', 'Heteroatom count', 'CalcNumHeteroatoms'),
    ('fraction_csp3', 'Fraction of carbon atoms with sp3 hybridization', 'CalcFractionCSP3'),
    ('aromatic_fraction', 'Aromatic atoms divided by heavy atoms', 'aromatic atom count / GetNumHeavyAtoms'),
    ('formal_charge', 'Net formal charge after neutralization', 'Chem.GetFormalCharge'),
    ('absolute_charge', 'Sum of absolute atomic formal charges, including internal charge separation', 'sum(abs(atom.GetFormalCharge()))'),
]

def amine(h):
    return f'[$([N;X3;+0;H{h}]),$([N;X4;+1;H{h + 1}]);!$([N]-[!#6;!#1]);!$([N]-[C,S,P]=[O,N,S])]-[#6]'
ION = [
    ('carboxyl', 'Carbon-attached carboxylic acid or carboxylate', '[#6]-[CX3](=[OX1])-[OX2H1,OX1-]'),
    ('sulfonic_acid', 'Sulfonic acid or sulfonate with C-S bond', '[#6]-[SX4](=[OX1])(=[OX1])-[OX2H1,OX1-]'),
    ('phosphorus_acid', 'Phosphoric or phosphonic acid motif with free P-OH or P-O minus', '[PX4](=[OX1])-[OX2H1,OX1-]'),
    ('primary_amine', 'Primary carbon-bound amine including arylamines', amine(2)),
    ('secondary_amine', 'Secondary carbon-bound amine including ring nitrogens', amine(1)),
    ('tertiary_amine', 'Tertiary carbon-bound amine', amine(0)),
    ('aryl_amine', 'Amine directly attached to aromatic carbon, excludes amide-like N', '[N;X3;+0;!$(N-[!#6;!#1]);!$(N-[C,S,P]=[O,N,S])]-[c]'),
    ('amidine_guanidine', 'Amidine or guanidine C(=N)-N motif', '[CX3](=[N;X2,X3])-[N;X3,X4]'),
    ('aromatic_acceptor_n', 'Neutral pyridine-like aromatic nitrogen', '[nH0;+0;X2]'),
    ('phenol', 'Aromatic hydroxyl or phenolate', '[c]-[OX2H1,OX1-]'),
    ('tetrazole', 'Aromatic tetrazole ring, including substituted and ionic forms', 'c1nnnn1'),
    ('thiol', 'Thiol or thiolate attached to carbon', '[#6]-[SX2H1,SX1-]'),
    ('sulfonamide', 'Carbon-linked sulfonamide', '[#6]-[SX4](=[OX1])(=[OX1])-[N]'),
]
ALERT = [(
    'pains_count', 'Distinct matching PAINS entries across A, B and C', 'FilterCatalog.PAINS',
), ('brenk_count', 'Distinct matching Brenk entries', 'FilterCatalog.BRENK')]
FAMILY = [
    ('benzothiazole', 'Benzothiazole ring system', 'c1ccc2scnc2c1'),
    ('benzoxazole', 'Benzoxazole ring system', 'c1ccc2ocnc2c1'),
    ('benzimidazole', 'Benzimidazole ring system', 'c1ccc2ncnc2c1'),
    ('quinoline', 'Quinoline ring system', 'c1ccc2ncccc2c1'),
    ('diaryl_oxadiazole', '3,5-diaryl-1,2,4-oxadiazole, heteroaryl included', 'a-c1noc(-a)n1'),
    ('meta_aryl_benzoate', 'Benzoic acid or benzoate bearing a directly attached aromatic ring at meta', 'a-c1cc(C(=O)[OX2H1,OX1-])ccc1'),
    ('hydrazine_hydrazone', 'Nonaromatic N-N bond with a tricoordinate nitrogen, includes hydrazides', '[NX3]-[N;X2,X3]'),
    (
        'atp_like', 'Purine, quinazoline or 2-/4-aminopyrimidine-like substructure',
        '[$(c1ncnc2ncnc12),$(c1ccc2ncncc2c1),$([N]-c1ncccn1),$([N]-c1ccncn1)]',
    ),
]
OTHER = [
    ('hydrophobic_vsa', 'Sum of Labute atomic surface areas for atomic Crippen logP contributions >= 0.2 in square angstroms', 'sum(SlogP_VSA_[6:])'),
    ('max_fused_aromatic_rings', 'Largest cluster of aromatic rings connected by shared edges', 'connected components of aromatic bond rings'),
    ('esol_logs', 'Predicted log10 aqueous solubility in mol/L, Walters RDKit refit', '0.26121066137801696 -0.0066138847738667125*mw -0.7416739523408995*clogp +0.003451545565957996*rotatable_bonds -0.42624840441316975*aromatic_atom_fraction'),
]
LOW = PHYS + ION + ALERT + FAMILY + OTHER
CHEMISTRY = [v[0] for v in LOW]
CUSTOM = [Chem.MolFromSmarts(s) for _, _, s in ION + FAMILY]

def make_catalog(name):
    opts = FilterCatalog.FilterCatalogParams()
    opts.AddCatalog(getattr(opts.FilterCatalogs, name))
    return FilterCatalog.FilterCatalog(opts)
PAINS = make_catalog('PAINS')
BRENK = make_catalog('BRENK')
assert PAINS.GetNumEntries() == 480 and BRENK.GetNumEntries() == 105

def largest_fused(m, n):
    if n < 2:
        return n
    ar = {b.GetIdx() for b in m.GetBonds() if b.GetIsAromatic()}
    clusters = []
    for ring in m.GetRingInfo().BondRings():
        edges = set(ring)
        if not edges <= ar:
            continue
        size = 1
        for j in reversed(range(len(clusters))):
            sub, c = clusters[j]
            if not edges.isdisjoint(sub):
                edges |= sub
                size += c
                del clusters[j]
        clusters.append((edges, size))
    return max((n for _, n in clusters), default=0)

def esol(mw, logp, rot, ap):
    return 0.26121066137801696 - 0.0066138847738667125 * mw - 0.7416739523408995 * logp + 0.003451545565957996 * rot - 0.42624840441316975 * ap

def measure(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        raise ValueError(f'Cannot parse standardized parent {s!r}')
    heavy = m.GetNumHeavyAtoms()
    if not heavy:
        raise ValueError(f'No heavy atom in {s!r}')
    mw = Descriptors.MolWt(m)
    logp, mr = D.CalcCrippenDescriptors(m)
    rot = D.CalcNumRotatableBonds(m)
    arom = D.CalcNumAromaticRings(m)
    atoms = list(m.GetAtoms())
    na = sum((a.GetIsAromatic() for a in atoms))
    charges = [a.GetFormalCharge() for a in atoms]
    props = [
        mw, heavy, logp, mr, D.CalcTPSA(m), D.CalcNumHBA(m), D.CalcNumHBD(m), rot, D.CalcNumRings(m),
        arom, D.CalcNumHeteroatoms(m), D.CalcFractionCSP3(m), na / heavy, sum(charges),
        sum(map(abs, charges)),
    ]
    flags = [int(m.HasSubstructMatch(q)) for q in CUSTOM]
    alerts = [len(PAINS.GetMatches(m)), len(BRENK.GetMatches(m))]
    extra = [sum(D.SlogP_VSA_(m)[6:]), largest_fused(m, arom), esol(mw, logp, rot, na / len(atoms))]
    values = props + flags[:len(ION)] + alerts + flags[len(ION):] + extra
    if len(values) != 41 or not all(map(math.isfinite, values)):
        raise ValueError('Invalid chemical descriptors')
    return (np.asarray(values, np.float32), np.packbits(MORGAN.GetFingerprintAsNumPy(m)))

def chemistry(smiles, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(measure, smiles, chunksize=200))
    return (np.stack([v[0] for v in values]), np.stack([v[1] for v in values]))
