"""Measures of every method on the streams with natural delays. Usage: python natural_streams.py [seeds]"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_results import R
from rare_metrics import measures, precision_at
from runner import DATA
SEEDS = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [1, 2, 3]
rows = []
for ds in ('drives_a', 'drives_b', 'drives_c', 'lendingclub'):
    z = np.load(os.path.join(DATA, ds + '.npz')); k = int(np.searchsorted(z['day'], 30)) if 'day' in z else None
    for f in sorted(glob.glob(f'{R}/runs/{ds}__real__s*__*.npz')):
        if int(f.split('__s')[1][0]) not in SEEDS:
            continue
        q = np.load(f); r = dict(ds=ds, name=f.split('__')[-1][:-4], **measures(z['y'], q['P'], q['pred']), top10=precision_at(z['y'], q['P'], 0.1))
        if k:
            r['ap_30'] = measures(z['y'], q['P'], q['pred'], skip=k)['ap']                     # after the first 30 days
            m = (z['day'] < 30) & (z['y'] == 0); r['alarms_30'] = 100 * (q['pred'][m] == 1).mean()  # healthy readings with an alarm before
        rows.append(r)
print(pd.DataFrame(rows).groupby(['ds', 'name']).mean(numeric_only=True).round(1).to_string())
