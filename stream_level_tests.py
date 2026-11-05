"""Robustness of the main comparison to the dependence between tasks of the same stream: one-sided Wilcoxon tests
over the nine stream means (each the mean of R0, R1, R2), Holm over the 17 baselines. Saves results/test/stream_level.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_util import wilcoxon_greater, holm, wtl
D = np.load('results/test/experiment_data.npy', allow_pickle=True).item()
a = D['main_acc']; M = a['M']; meth = a['methods']; cells = a['cells']
streams = sorted({c[0] for c in cells})
S = np.array([[M[[i for i, c in enumerate(cells) if c[0] == s], j].mean() for j in range(len(meth))] for s in streams])
p = [wilcoxon_greater(S[:, 0], S[:, j]) for j in range(1, len(meth))]; ph = holm(p)
out = {meth[j]: dict(wtl=wtl(S[:, 0], S[:, j]), p=p[j - 1], p_holm=float(ph[j - 1]),
                     d=float(100 * (S[:, 0] - S[:, j]).mean())) for j in range(1, len(meth))}
pl = D['plugin']; pp = [wilcoxon_greater(pl[L]['herald'], pl[L]['naive']) for L in pl]
out['plugin_holm'] = dict(zip(list(pl), [float(x) for x in holm(pp)]))
json.dump(out, open('results/test/stream_level.json', 'w'), indent=1)
print('saved')
