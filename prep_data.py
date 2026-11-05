"""Convert raw public stream files into npz (X float32, y int32). Parses numbers/categories only.
Usage: python prep_data.py <raw_dir> <out_dir>"""
import sys, os
import numpy as np

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def save(name, X, y, note=''):
    X = np.asarray(X, dtype=np.float64)
    _, y = np.unique(np.asarray(y), return_inverse=True)
    # z-score with the first 1000 instances only (no look-ahead); categorical codes kept as numbers
    np.savez_compressed(os.path.join(OUT, name + '.npz'), X=X.astype(np.float32), y=y.astype(np.int32))
    cls, cnt = np.unique(y, return_counts=True)
    print(f'{name}: n={len(y)} d={X.shape[1]} C={len(cls)} maj={cnt.max()/len(y):.3f} {note}', flush=True)


def load_arff(path, max_rows=None):
    attrs, rows, in_data = [], [], False
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('%'):
                continue
            if not in_data:
                low = s.lower()
                if low.startswith('@attribute'):
                    rest = s[len('@attribute'):].strip()
                    name, typ = rest.split(None, 1)
                    typ = typ.strip()
                    cats = None
                    if typ.startswith('{'):
                        cats = [c.strip().strip("'\"") for c in typ.strip('{}').split(',')]
                    attrs.append((name, cats))
                elif low.startswith('@data'):
                    in_data = True
                continue
            rows.append([v.strip().strip("'\"") for v in s.split(',')])
            if max_rows and len(rows) >= max_rows:
                break
    cols = list(zip(*rows))
    out = []
    for (name, cats), col in zip(attrs, cols):
        if cats is not None:
            idx = {c: i for i, c in enumerate(cats)}
            out.append(np.array([idx[v] for v in col], dtype=np.float64))
        else:
            out.append(np.array([float(v) for v in col], dtype=np.float64))
    M = np.stack(out, 1)
    return M[:, :-1], M[:, -1].astype(int)


DD = os.path.join(RAW, 'driftDatasets', 'realWorld')
X = np.loadtxt(os.path.join(DD, 'Elec2', 'elec2_data.dat'))
y = np.loadtxt(os.path.join(DD, 'Elec2', 'elec2_label.dat')).astype(int)
save('elec2', X[:, [1, 2, 4, 5, 6, 7]], y, '(date and nswprice dropped)')
X = np.loadtxt(os.path.join(DD, 'weather', 'NEweather_data.csv'), delimiter=',')
y = np.loadtxt(os.path.join(DD, 'weather', 'NEweather_class.csv')).astype(int)
save('weather', X, y)
X = np.loadtxt(os.path.join(DD, 'rialto', 'rialto.data'))
y = np.loadtxt(os.path.join(DD, 'rialto', 'rialto.labels')).astype(int)
save('rialto', X, y)
X = np.loadtxt(os.path.join(DD, 'outdoor', 'outdoorStream.data'))
y = np.loadtxt(os.path.join(DD, 'outdoor', 'outdoorStream.labels')).astype(int)
save('outdoor', X, y)
X, y = load_arff(os.path.join(DD, 'covType', 'covType.arff'), max_rows=100000)
save('covtype', X, y, '(first 100k)')
X, y = load_arff(os.path.join(DD, 'airlines', 'airlines.arff'), max_rows=100000)
save('airlines', X, y, '(first 100k, nominal->codes)')
INS = os.path.join(RAW, 'OnlineLearning_ML')
for v in ['abrupt', 'incremental', 'gradual']:
    Xs, ys = [], []
    with open(os.path.join(INS, f'INSECTS-{v}_balanced_norm.csv')) as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 2:
                continue
            Xs.append([float(a) for a in parts[:-1]]); ys.append(parts[-1])
    save('insects_' + v, Xs, ys)
