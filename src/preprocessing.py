import csv
import gzip
import io
import os
import argparse
import itertools
import re
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from features import REL, SLOTS, process, source_features, chemistry
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
PAIRS = {
    '411': ('588342', '1006', '1379', '624030'),
    '1224835': ('624030',),
    '588342': ('1006', '1379', '1847', '1891', '720522', '624030', '1745846', '1508640', '651597'),
    '1006': ('1379', '1891', '720522', '1745846', '651597'),
    '1379': ('1847', '1891', '720522', '624030', '1745846', '651597'),
    '1347043': ('1347047', '1963320'),
    'EOS300064': ('EOS300231',),
}
ASSAYS = sorted(set(PAIRS).union(*PAIRS.values()))
STRUCTURE_ASSAYS = sorted(ASSAYS + ['1141', '652016', '488919', '1845220', '1919978', '2283767', '2283867'])
SEED = 20261219
ECBD = 'https://ecbd.eu/download/dumps/ecbd_dump_public.zip'
BIOASSAY = 'https://ftp.ncbi.nlm.nih.gov/pubchem/Bioassay/CSV/Data/'

class RemoteArchive(io.RawIOBase):

    def __init__(self, url):
        self.url = url
        self.i = 0
        self.size = None
        self.beg = 0
        self.buf = b''
        self.get(0, 1)

    def get(self, a, b):
        for k in range(4):
            try:
                rq = urllib.request.Request(self.url, headers={'Range': f'bytes={a}-{b - 1}', 'User-Agent': 'FLuc-assay-study'})
                with urllib.request.urlopen(rq, timeout=150) as f:
                    assert f.status == 206, 'Remote endpoint does not advertise ranges'
                    rng = f.headers['Content-Range']
                    assert rng.startswith(f'bytes {a}-{b - 1}/'), rng
                    size = int(rng.split('/')[-1])
                    assert self.size is None or self.size == size
                    self.size = size
                    x = f.read()
                    assert len(x) == b - a
                    return x
            except Exception as e:
                if k >= 3:
                    raise
                time.sleep(1.5 ** (k + 1))

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, pos, whence=0):
        self.i = [0, self.i, self.size][whence] + pos
        if self.i < 0:
            raise OSError()
        return self.i

    def tell(self):
        return self.i

    def read(self, n=-1):
        a = self.i
        b = self.size if n < 0 else min(self.size, a + n)
        if b <= a:
            return b''
        if a >= self.beg and b <= self.beg + len(self.buf):
            self.i = b
            return self.buf[a - self.beg:b - self.beg]
        if a > self.size - 220000:
            self.beg = max(0, self.size - 220000)
            self.buf = self.get(self.beg, self.size)
            return self.read(n)
        if b - a <= 2048:
            self.beg = a
            self.buf = self.get(a, min(self.size, a + 2048))
            return self.read(n)
        block = 512 * 1024
        self.i = b
        return b''.join((self.get(i, min(b, i + block)) for i in range(a, b, block)))

def fetch(directory):
    directory.mkdir(exist_ok=True, parents=True)
    by_archive = {}
    for aid in STRUCTURE_ASSAYS:
        if not aid.isdigit() or pubchem_path(directory, aid).is_file():
            continue
        start = (int(aid) - 1) // 1000 * 1000
        by_archive.setdefault(f'{start + 1:07d}_{start + 1000:07d}.zip', []).append(aid)
    for batch, aids in by_archive.items():
        with RemoteArchive(BIOASSAY + batch) as stream, zipfile.ZipFile(stream) as archive:
            for aid in aids:
                member, = [name for name in archive.namelist() if re.fullmatch(f'(?:.*/)?0*{aid}\\.csv\\.gz', name)]
                data = archive.read(member)
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as fp:
                    if not fp.readline().startswith(b'PUBCHEM_RESULT_TAG,PUBCHEM_SID'):
                        raise ValueError(f'Unexpected format for AID {aid}')
                target = directory / f'{aid}.csv.gz'
                temp = target.with_suffix('.part')
                temp.write_bytes(data)
                temp.replace(target)
                print('Downloaded PubChem AID', aid, flush=True)
    path = directory / 'ecbd_dump_public.zip'
    if not path.is_file():
        tmp = path.with_suffix('.part')
        for attempt in range(3):
            try:
                with urllib.request.urlopen(ECBD, timeout=240) as src, tmp.open('wb') as out:
                    shutil.copyfileobj(src, out, 1048576)
                with zipfile.ZipFile(tmp) as z:
                    z.getinfo('ecbd_dump_public.sql')
                tmp.replace(path)
                break
            except (OSError, zipfile.BadZipFile):
                tmp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        print('Downloaded ECBD', flush=True)

def pubchem_path(directory, aid):
    path = directory / f'{aid}.csv'
    return path if path.exists() else path.with_suffix('.csv.gz')

def csv_stream(path):
    return (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8-sig', newline='')

def ecbd_tables(path):
    compounds, molecules, assays, results, observations = ({}, {}, {}, {}, [])
    keep = {b'assay', b'compound', b'structure', b'result', b'resultvalue'}
    with zipfile.ZipFile(path) as z, z.open('ecbd_dump_public.sql') as raw, io.BufferedReader(raw, 2 ** 20) as stream:
        table = None
        for line in stream:
            if table is None:
                if line.startswith(b'COPY public.core_'):
                    name = line[17:].split(b' ', 1)[0]
                    if name in keep:
                        table = name
                continue
            if line == b'\\.\n':
                table = None
                continue
            if table == b'resultvalue' and line.rsplit(b'\t', 3)[-2] not in results:
                continue
            a = line[:-1].split(b'\t')
            if table == b'assay' and a[7] in (b'300064', b'300231') and (a[10] == b'\\N'):
                assays[a[0]] = 'EOS' + a[7].decode()
            elif table == b'compound':
                compounds[a[0]] = a[2]
            elif table == b'structure':
                molecules[a[0]] = a[2].decode().replace('\\\\', '\\')
            elif table == b'result' and a[4] in assays and (a[3] == b'\\N'):
                results[a[0]] = (assays[a[4]], int(a[5]), 'Unspecified' if a[1] == b'error' else a[1].decode().capitalize())
            elif table == b'resultvalue' and a[3] != b'\\N' and (a[2] == b'EQ'):
                assay, cid, label = results[a[-2]]
                observations.append((assay, cid, int(a[0]), label, float(a[3]), float(a[1])))
    if set(assays.values()) != {'EOS300064', 'EOS300231'} or not observations:
        raise ValueError('ECBD must contain both Bio05FFL screens.')
    frame = pd.DataFrame(observations, columns=['assay', 'sid', 'order', 'label', 'dose', 'value'])
    frame = frame.sort_values(['sid', 'order'], kind='stable')
    frame['smiles'] = frame.sid.map({i: molecules[compounds[str(i).encode()]] for i in frame.sid.unique()})
    frame['rep'] = frame.groupby(['assay', 'sid', 'dose'], sort=False).cumcount() + 1
    return {k: d.reset_index(drop=True) for k, d in frame.groupby('assay')}

def standardize(s):
    try:
        return parent_and_scaffold(s)
    except (RuntimeError, ValueError):
        return None

def parent_and_scaffold(s):
    mol = Chem.MolFromSmiles(s)
    if not mol or not mol.GetNumAtoms():
        return None
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    if '.' in s:
        mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda x: (any((a.GetAtomicNum() == 6 for a in x.GetAtoms())), x.GetNumHeavyAtoms()))
    if '+' in s or '-' in s:
        mol = UNCHARGER.uncharge(mol)
    key = Chem.MolToInchiKey(mol)[:14]
    if not key:
        return None
    return (canonical, key, Chem.MolToSmiles(mol), MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or key)
UNCHARGER = rdMolStandardize.Uncharger()
RDLogger.DisableLog('rdApp.*')

def structures(directory, ecbd, workers):
    unique = set()
    for aid in STRUCTURE_ASSAYS:
        if aid.startswith('EOS'):
            unique.update(ecbd[aid].smiles)
            continue
        with csv_stream(pubchem_path(directory, aid)) as fp:
            rd = csv.reader(fp)
            head = next(rd)
            if head[3] != 'PUBCHEM_EXT_DATASOURCE_SMILES':
                raise ValueError(f'Missing structure column in AID {aid}')
            unique.update((r[3] for r in rd if r and r[1].isdigit() and r[3]))
    ordered = sorted(unique)
    print('Distinct input structures', len(ordered), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(standardize, ordered, chunksize=500))
    df = pd.DataFrame.from_records([r or ('', '', '', '') for r in values], columns=['exact', 'parent', 'smiles', 'scaffold'], index=ordered)
    print('Unresolved structures', int((df.parent == '').sum()), flush=True)
    df = df.loc[df.parent != ''].copy()
    distinct = df[['parent', 'scaffold']].drop_duplicates()
    alias = {}

    def resolve(s):
        while s in alias:
            s = alias[s]
        return s
    for key, part in distinct.loc[distinct.duplicated('parent', keep=False)].groupby('parent'):
        nodes = sorted(set(map(resolve, part.scaffold)))
        for node in nodes[1:]:
            alias[node] = nodes[0]
    df['scaffold'] = df.scaffold.map(resolve)
    return df

def pubchem_readings(directory, aid):
    sign = 1.0 if aid in ('1006', '1847') else -1.0
    with csv_stream(pubchem_path(directory, aid)) as fp:
        rows = csv.reader(fp)
        header = next(rows)
        metadata = {}
        while True:
            first = next(rows)
            if not first[0].startswith('RESULT_'):
                break
            metadata[first[0]] = first
        nominal = metadata.get('RESULT_ATTR_CONC_MICROMOL', [''] * len(header))
        fields = []
        for i, label in enumerate(header):
            if not (label.startswith('Activity at ') or (aid == '1006' and label.startswith('%Inhibition')) or (aid == '1847' and label == 'Inhibition')):
                continue
            match = re.search('at\\s*([0-9.eE+-]+)\\s*(?:u|µ)M', label)
            dose = float(nominal[i]) if nominal[i] else float(match[1]) if match else 5.9 if aid == '1847' else None
            if dose is None or not dose > 0:
                raise ValueError(f'Unknown dose in AID {aid}')
            rep = re.search('Replicate_(\\d+)', label)
            fields.append((i, int(rep[1]) if rep else 1, dose))
        if not fields:
            raise ValueError(f'No quantitative measurements for AID {aid}')
        stream = itertools.chain([first], rows)
        samples, indices, replicates, doses, responses = ([], [], [], [], [])
        for j, row in enumerate(stream):
            samples.append((int(row[1]), row[3], row[4]))
            for i, rep, dose in fields:
                if row[i]:
                    indices.append(j)
                    replicates.append(rep)
                    doses.append(dose)
                    responses.append(sign * float(row[i]))
    frame = pd.DataFrame(samples, columns=['sid', 'structure', 'label'])
    return (frame, np.asarray(indices, np.int32), np.asarray(replicates, np.int16), np.array(doses), np.array(responses))

def readings(directory, aid, ecbd):
    if aid.isdigit():
        return pubchem_readings(directory, aid)
    v = ecbd[aid].sort_values(['sid', 'rep', 'dose'])
    idx, unique = pd.factorize(v.sid, sort=True)
    frame = v.drop_duplicates('sid')[['sid', 'smiles', 'label']].reset_index(drop=True)
    frame.columns = ['sid', 'structure', 'label']
    return (frame, idx.astype(np.int32), v.rep.to_numpy(np.int16), v.dose.to_numpy(float), v.value.to_numpy(float))

def summarize(directory, structures, ecbd, aid):
    frame, index, reps, doses, values = readings(directory, aid, ecbd)
    ptr = np.r_[0, np.bincount(index, minlength=len(frame)).cumsum()]
    if np.any(np.diff(index) < 0) or np.any((np.diff(index) == 0) & (np.diff(reps) == 0) & (np.diff(doses) <= 0)):
        raise ValueError(f'Unordered concentrations for {aid}')
    frame['record'] = np.arange(len(frame))
    frame['binary'] = frame.label.map({'Active': 1, 'Inactive': 0}).fillna(-1).astype('int8')
    frame = frame.join(structures, on='structure', how='inner').sort_values(['sid', 'record'])
    panels = {}
    curves = None
    for dose in [10.0, 5.9] if aid in ('588342', '1379') else [5.9] if aid == '1847' else [10.0]:
        full = dose == 10 and aid in ('588342', '411', '1379')
        x = process(len(ptr) - 1, ptr, reps, doses, values, dose, REL, SLOTS)[0]
        z = frame[['sid', 'record', 'exact', 'parent', 'scaffold', 'smiles', 'binary']].copy()
        z['inhibition'] = x[z.record.to_numpy(), 0]
        z = z[np.isfinite(z.inhibition)]
        if aid.isdigit():
            z = z.drop_duplicates('exact')
        panels[aid, dose] = z
        if full:
            curves = x
    return (panels, curves)

def match(panels, a, b):
    dose = 5.9 if '1847' in (a, b) else 10.0
    x, y = (panels[a, dose], panels[b, dose])
    keys = ['exact', 'parent', 'scaffold']
    if a.startswith('EOS'):
        keys.append('sid')
    pair = x.merge(y, on=keys, suffixes=('_a', '_b'), validate='1:1')
    if a.startswith('EOS'):
        pair = pair.sort_values('sid').drop_duplicates('exact')
    return pair.sort_values('exact', kind='stable').reset_index(drop=True)

def cohort(panels, assays):
    frames = []
    for aid in assays:
        x = panels[aid, 10.0].set_index('exact')
        fields = ['sid', 'record', 'inhibition']
        frame = x[fields].add_suffix('_' + aid)
        if not frames:
            frame = frame.join(x[['parent', 'scaffold', 'smiles']])
        frames.append(frame)
    return pd.concat(frames, axis=1, join='inner').sort_index().drop_duplicates('parent').reset_index()

def build_cohorts(directory, structures, ecbd):
    panels, curves = ({}, {})
    for aid in ASSAYS:
        source, curve = summarize(directory, structures, ecbd, aid)
        panels.update(source)
        if curve is not None:
            curves[aid] = curve
    base, groups = (set(), set())
    records = []
    for a, targets in PAIRS.items():
        for b in targets:
            members = match(panels, a, b)
            groups.update(members.scaffold)
            if '651597' not in (a, b):
                base.update(members.scaffold)
            valid = members.drop_duplicates('parent')
            both = valid[(valid.binary_a >= 0) & (valid.binary_b >= 0)]
            before = both.binary_a != both.binary_b
            after = (both.inhibition_a > 50) != (both.inhibition_b > 50)
            records.append(dict(
                assay_a=a,
                assay_b=b,
                n_pairs=len(valid),
                n_binary=len(both),
                deposited_disagreements=int(before.sum()),
                matched_disagreements=int(after.sum()),
                deposited_hits=int(((both.binary_a == 1) & (both.binary_b == 1)).sum()),
                matched_hits=int(((both.inhibition_a > 50) & (both.inhibition_b > 50)).sum()),
            ))
    rng = np.random.default_rng(SEED)
    ordered = sorted(groups)
    indices = {name: i for i, name in enumerate(ordered)}
    folds = np.empty(len(groups), np.int8)
    for subset in (base, groups - base):
        ids = np.array([indices[g] for g in sorted(subset)], int)
        folds[rng.permutation(ids)] = np.arange(len(ids)) % 5
    sets = {}
    for group, assays in COHORTS.items():
        x = cohort(panels, assays)
        x['group'] = x.scaffold.map(indices)
        x['fold'] = folds[x.group]
        sets[group] = x
    print('Pairs', len(records), 'scaffold groups', len(groups), flush=True)
    return (sets, curves, pd.DataFrame(records), len(groups))
COHORTS = {
    '588342_1006': ('588342', '1006'), '588342_411': ('588342', '411'), '411_1379': ('411', '1379'),
    'three': ('588342', '1006', '411'), 'four': ('588342', '1006', '411', '1379'),
}

def prepare(sets, curves, summary, n_groups, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / 'alignment.csv', index=False)
    print('Computing curve and molecular features', flush=True)
    strings = pd.Index(sorted(set().union(*(set(t.smiles) for t in sets.values()))))
    chemical, fingerprint = chemistry(strings, workers)
    np.savez(out / 'structures.npz', descriptors=chemical, fingerprints=fingerprint)
    for name, frame in sets.items():
        aid, *targets = COHORTS[name]
        x = curves[aid][frame['record_' + aid].to_numpy()]
        data = dict(
            group=frame.group.to_numpy(), fold=frame.fold.to_numpy(), n_groups=n_groups,
            parent=frame.parent.to_numpy(dtype=str), structure=strings.get_indexer(frame.smiles),
            source_sid=frame['sid_' + aid].to_numpy(), inhibition=x[:, 0], curve=source_features(x),
        )
        for t in targets:
            data['sid_' + t] = frame['sid_' + t].to_numpy()
            data['hit_' + t] = frame['inhibition_' + t].to_numpy() > 50
        if name == 'four':
            for donor in ('411', '1379'):
                donor_curves = curves[donor][frame['record_' + donor].to_numpy()]
                data['inhibition_' + donor] = donor_curves[:, 0]
                data['curve_' + donor] = source_features(donor_curves)
        np.savez(out / f'{name}.npz', **data)
        print(name, len(frame), 'compounds', flush=True)

def main():
    parser = argparse.ArgumentParser(description='Build paired FLuc assays from the public records.')
    parser.add_argument('--raw', type=Path, default=Path('raw'))
    parser.add_argument('--output', type=Path, default=Path('data'))
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('The worker count must be positive.')
    fetch(args.raw)
    ecbd = ecbd_tables(args.raw / 'ecbd_dump_public.zip')
    keys = structures(args.raw, ecbd, args.workers)
    prepare(*build_cohorts(args.raw, keys, ecbd), args.output, args.workers)
if __name__ == '__main__':
    main()
