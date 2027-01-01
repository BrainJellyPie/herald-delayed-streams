"""Statistics of the main comparison with the stream as the unit: average ranks and Friedman test over the stream means, mean difference
with a 95% bootstrap interval, median, range when one stream is left out, and one-sided Wilcoxon tests with the Holm correction.
Usage: python stream_statistics.py <results_dir>   (after analyze.py)"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_util import avg_ranks, friedman, holm
from test_results import wil, ci
RD = sys.argv[1] if len(sys.argv) > 1 else 'results/test'
a = np.load(os.path.join(RD, 'results.npy'), allow_pickle=True).item()['HERALD_main_acc']; M, meth, cells = 100 * a['M'], a['methods'], a['cells']
streams = sorted({c[0] for c in cells}); S = np.array([M[[i for i, c in enumerate(cells) if c[0] == s]].mean(0) for s in streams])
unit = ['insects' if s.startswith('insects') else s for s in streams]; U = np.array([S[[i for i, u in enumerate(unit) if u == v]].mean(0) for v in sorted(set(unit))])
FAM = ['ARF', 'ARF-st', 'ARF-esdfm', 'ARF-defer', 'ARF-dfm']; rk, _ = avg_ranks(S); print('Friedman', friedman(S)); d = S[:, :1] - S; e = U[:, :1] - U
fam = [meth.index(m) for m in FAM]; p = [wil(d[:, j]) for j in range(len(meth))]; p5 = dict(zip(fam, holm([p[j] for j in fam]))); q5 = dict(zip(fam, holm([wil(e[:, j]) for j in fam]))); pa = np.r_[np.nan, holm(p[1:])]
out = {}
for j, m in enumerate(meth):
    loo = [np.delete(d[:, j], i).mean() for i in range(len(S))]; out[m] = dict(rank=float(rk[j]), mean=float(d[:, j].mean()), ci=ci(d[:, j]), median=float(np.median(d[:, j])), leave_one_out=[float(min(loo)), float(max(loo))],
                                                                              p=p[j], p_five=p5.get(j), p_all=float(pa[j]), p_seven_units=q5.get(j))
    print(f"{m:24s} rank {rk[j]:5.2f}  mean {out[m]['mean']:+6.2f} [{out[m]['ci'][0]:+.2f}, {out[m]['ci'][1]:+.2f}]  median {out[m]['median']:+6.2f}  p {p[j]:.3f}  five {p5.get(j, float('nan')):.3f}  all {pa[j]:.3f}")
json.dump(out, open(os.path.join(RD, 'stream_statistics.json'), 'w'), indent=1, default=float)
