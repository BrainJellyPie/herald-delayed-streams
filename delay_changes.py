"""Changes of the delay laws: error of the survival estimate over time, recovery time, and accuracy around the change."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_results import *
from scipy.stats import norm
import runner, delay_laws
from delays import SIG
MEM = [('mem2.5', 2.5), ('mem5.0', 5.0), ('HERALD', 10.0), ('mem1000000.0', np.inf)]
WID = [0, 2, 5]


def law(mu, a):
    """survival of a log-normal delay with mean mu, rounded up to integers, just before age a"""
    m = np.log(mu)[:, None] - 0.5 * SIG ** 2; return 1 - norm.cdf((np.log(np.maximum(a - 1, 1e-9))[None, :] - m) / SIG)


def track(ds, w, s, name):
    """time since the change in delay scales, and error of the estimate against the law of the instances born at that time (points)"""
    X, y = runner.load(ds); K = int(y.max()) + 1; T = len(y); D, info = delay_laws.make('drift', X, y, K, s, width=w); M = info['M']; mu, mu2 = np.array(info['mu']), np.array(info['mu2'])
    z = npz(ds, f'drift{w}', s, name); ed = z['edges']; b = np.searchsorted(ed, 2 * M) - 1; e = ed[1:b + 1].astype(float); pri = np.bincount(y, minlength=K) / T; A, B = law(mu, e), law(mu2, e); E = []
    for t, S in zip(z['tr_t'], z['tr_S']):
        p = float(t >= T // 2) if w == 0 else np.clip((t - T // 2) / (w * M), 0, 1); E.append(100 * (pri[:, None] * np.abs(S[:, :b] - ((1 - p) * A + p * B))).sum(0).mean())
    return (z['tr_t'] - T // 2) / M, np.array(E)


def recovery(x, e, w, thr=5.0):
    """time after the start of the change until the error stays below thr points (delay scales); nan if this does not happen"""
    k = np.where((x > 0) & (e > thr))[0]
    if not len(k):
        return 0.0
    return x[k[-1] + 1] if k[-1] + 1 < len(x) else np.nan


def acc_track(ds, w, s, name, base, W=1.0):
    X, y = runner.load(ds); T = len(y); M = 0.06 * T; a = npz(ds, f'drift{w}', s, name)['pred'] == y; b = npz(ds, f'drift{w}', s, base)['pred'] == y; c = np.r_[0, np.cumsum(a.astype(float) - b)]; x = np.arange(-7, 8.01, 0.25); o = []
    for v in x:
        hi = min(int(T // 2 + v * M), T); lo = max(hi - int(W * M), 0); o.append(100 * (c[hi] - c[lo]) / max(hi - lo, 1))
    return x, np.array(o)


if __name__ == '__main__':
    for ds in [d for d in TEST if os.path.exists(f'{R}/runs/{d}__drift0__s1__mem1000000.0.npz')]:
        for w in WID:
            r = {}
            for n, m in MEM:
                try: x, e = track(ds, w, 1, n)
                except FileNotFoundError: continue
                r[n] = (round(e[(x > -2) & (x <= 0)].mean(), 2), round(e[x > 0].max(), 1), round(recovery(x, e, w), 2), round(e[-5:].mean(), 2))
            print(ds, w, r)
