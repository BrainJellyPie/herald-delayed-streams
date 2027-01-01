"""Behavior of the components from the saved results: early labels, effective delay, survival error, class mix, accuracy estimate."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_results import *
from mechanism import true_S, window_bias
from delays import make_delays
import runner


def mech(seeds=(1,), regs=('R0', 'R1', 'R2'), tv=True):
    rows = []
    for ds in TEST:
        X, y = runner.load(ds); K = int(y.max()) + 1; T = len(y)
        for reg in regs:
            for s in seeds:
                z = npz(ds, reg, s, 'HERALD'); D, info = make_delays(y, K, reg, s, X=X); mu = np.array(info['mu']); M = info['M']
                rt = z['rel_time']; rel = rt >= 0; good = rel & (z['rel_label'] == y)
                eff = np.minimum(D, np.where(good, rt - np.arange(T), np.iinfo(np.int64).max)); spd = np.argsort(np.argsort(mu))[y] / max(K - 1, 1)
                e3 = [float(eff[m].mean() / D[m].mean()) if m.any() else np.nan for m in ((spd >= lo) & (spd < hi) for lo, hi in ((0, .34), (.34, .67), (.67, 1.01)))]
                ed = z['edges']; St = true_S(D, y, K, ed); b = np.searchsorted(ed, 2 * M) - 1; pri = np.bincount(y, minlength=K) / T
                r = dict(ds=ds, reg=reg, seed=s, rel=100 * rel.mean(), prec=100 * good.sum() / max(rel.sum(), 1), eff=eff.mean() / D.mean(), e1=e3[0], e2=e3[1], e3=e3[2],
                         s_err=100 * float((pri[:, None] * np.abs(z['S_final'][:, :b] - St[:, :b])).sum(0).mean()), n_corr=int((rel & ~good & (np.arange(T) + D < T)).sum()))
                if tv:
                    r['tv'], r['tvw'] = window_bias(D, y, K, M)
                rows.append(r)
    return pd.DataFrame(rows)


def ipw(seeds=(1,), name='HERALD', regs=('R0', 'R1', 'R2')):
    rows = []
    for ds in TEST:
        for r in regs:
            for s in seeds:
                try:
                    z = npz(ds, r, s, name)
                except FileNotFoundError:
                    continue
                M = 0.06 * len(z['pred']); k = z['tr_t'] >= M
                e, p, a, v, w = [z['tr_' + q][k] for q in ('est', 'est_plain', 'true_all', 'true_vis', 'w')]; d = np.abs(a[:, 0] - a[:, 1]) > 0.01
                ok = lambda q: 100 * ((q[:, 0] - q[:, 1]) * (a[:, 0] - a[:, 1]) > 0)[d].mean() if d.any() else np.nan
                rows.append(dict(ds=ds, reg=r, seed=s, err_w=100 * np.abs(e - a).mean(), err_p=100 * np.abs(p - a).mean(), err_vis=100 * np.abs(e - v).mean(),
                                 err_visp=100 * np.abs(p - v).mean(), ord_w=ok(e), ord_p=ok(p), loss=100 * (a.max(1) - (w * a).sum(1)).mean(), cov=100 * z['tr_cov'][k].mean()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    m = mech(); print(m.round(3).to_string()); print(m.groupby('reg').mean(numeric_only=True).round(3).to_string())
    i = ipw(); print(i.groupby('reg').mean(numeric_only=True).round(2).to_string())
