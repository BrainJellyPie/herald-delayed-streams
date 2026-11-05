"""Mechanism analyses from saved HERALD runs (seed 1): release rate/precision, effective delay by class speed,
survival-estimate error, and the class-composition bias of the revealed part of the recent birth window.
Usage: python mechanism.py <results_dir>"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import load
from delays import make_delays, SurvivalTracker

RD = sys.argv[1] if len(sys.argv) > 1 else 'results/test'
TEST = ['elec2', 'weather', 'outdoor', 'rialto', 'covtype', 'airlines', 'insects_abrupt', 'insects_incremental',
        'insects_gradual']
REG = ['R0', 'R1', 'R2']


def true_S(D, y, K, edges):
    S = np.zeros((K, len(edges) - 1))
    for k in range(K):
        d = np.sort(D[y == k])
        if len(d) == 0:
            continue
        S[k] = 1 - np.searchsorted(d, edges[1:] - 1, side='right') / len(d)   # P(D >= e_{b+1}) ~ P(D > e_{b+1}-1)
    return S


def window_bias(D, y, K, M, n_chk=60, info=None):
    """TV distance between the class mix of revealed recent births and of all recent births, raw and IPW-corrected
    with the TRUE revelation probabilities F_y(a) (oracle weights; HERALD uses its online estimate).
    Window = last M births, the window HERALD's weighting uses."""
    T = len(y); A = np.arange(T) + D
    W = int(M)
    srt = [np.sort(D[y == k]) for k in range(K)]
    tv_raw, tv_ipw = [], []
    for t in np.linspace(2 * W, T - 1, n_chk).astype(int):
        jj = np.arange(t - W, t + 1)
        full = np.bincount(y[jj], minlength=K) / len(jj)
        rev = jj[A[jj] <= t]
        if len(rev) < 20:
            continue
        raw = np.bincount(y[rev], minlength=K) / len(rev)
        a = t - rev
        F = np.array([np.searchsorted(srt[y[j]], aa, side='right') / max(len(srt[y[j]]), 1) for j, aa in zip(rev, a)])
        w = 1 / np.maximum(F, 0.1)
        ipw = np.bincount(y[rev], weights=w, minlength=K) / w.sum()
        tv_raw.append(0.5 * np.abs(raw - full).sum()); tv_ipw.append(0.5 * np.abs(ipw - full).sum())
    return float(np.mean(tv_raw)), float(np.mean(tv_ipw))


def main():
    out = {}
    lines = []
    for reg in REG:
        rows = []
        for ds in TEST:
            f = os.path.join(RD, 'runs', f'{ds}__{reg}__s1__HERALD.npz')
            if not os.path.exists(f):
                continue
            z = np.load(f)
            X, y = load(ds); K = int(y.max()) + 1; T = len(y)
            D, info = make_delays(y, K, reg, 1, X=X)
            mu = np.array(info['mu'])
            rt = z['rel_time']; rel = rt >= 0
            # only CORRECT releases shorten the delay; a wrong release does not count
            good = rel & (z['rel_label'] == y)
            age_rel = np.where(good, rt - np.arange(T), np.iinfo(np.int64).max)
            eff = np.minimum(D, age_rel)
            prec = float((z['rel_label'][rel] == y[rel]).mean()) if rel.any() else np.nan
            # class speed rank: 0 = fastest ... 1 = slowest (normalised)
            rk = np.argsort(np.argsort(mu))
            spd = rk[y] / max(K - 1, 1)
            eff_ratio = []
            for lo, hi in [(0, 0.34), (0.34, 0.67), (0.67, 1.01)]:
                m = (spd >= lo) & (spd < hi)
                eff_ratio.append(float(eff[m].mean() / D[m].mean()) if m.any() else np.nan)
            edges = z['edges']; Sf = z['S_final']
            St = true_S(D, y, K, edges)
            # error over ages up to 2M, weighted by class prior
            bmax = np.searchsorted(edges, 2 * info['M']) - 1
            pri = np.bincount(y, minlength=K) / T
            s_err = float((pri[:, None] * np.abs(Sf[:, :bmax] - St[:, :bmax])).sum(0).mean())
            tvr, tvi = window_bias(D, y, K, info['M'])
            rows.append(dict(ds=ds, rel=float(rel.mean()), prec=prec, eff=float(eff.mean() / D.mean()),
                             eff_by_speed=eff_ratio, s_err=s_err, tv_raw=tvr, tv_ipw=tvi))
            lines.append(f'{reg} {ds:20s} release {100*rel.mean():5.1f}%  precision {100*prec:5.1f}%  '
                         f'eff.delay/delay {eff.mean()/D.mean():.3f}  by speed {np.round(eff_ratio, 3)}  '
                         f'S-MAE {s_err:.3f}  TV revealed-window raw {tvr:.3f} ipw {tvi:.3f}')
        out[reg] = rows
    for reg in REG:
        r = out[reg]
        if r:
            lines.append(f'{reg} MEAN release {100*np.mean([x["rel"] for x in r]):.1f}%  precision '
                         f'{100*np.nanmean([x["prec"] for x in r]):.1f}%  eff/delay {np.mean([x["eff"] for x in r]):.3f}'
                         f'  S-MAE {np.mean([x["s_err"] for x in r]):.3f}  TV raw {np.mean([x["tv_raw"] for x in r]):.3f}'
                         f'  ipw {np.mean([x["tv_ipw"] for x in r]):.3f}')
    open(os.path.join(RD, 'mechanism.txt'), 'w').write('\n'.join(lines) + '\n')
    np.save(os.path.join(RD, 'mechanism.npy'), out, allow_pickle=True)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
