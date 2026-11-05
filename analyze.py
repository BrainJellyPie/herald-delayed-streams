"""Aggregate the test grid: tables (tables.txt) and figure data (experiment_data.npy).
Usage: python analyze.py <results_dir>"""
import os, sys, json, glob, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_util import avg_ranks, friedman, nemenyi_cd, wilcoxon_greater, holm, wtl, boot_ci
from runner import load, metrics
from delays import make_delays, scale_M
from pools import pool_dh

RD = sys.argv[1] if len(sys.argv) > 1 else 'results/test'
TEST = ['elec2', 'weather', 'outdoor', 'rialto', 'covtype', 'airlines', 'insects_abrupt', 'insects_incremental',
        'insects_gradual']
DSN = {'elec2': 'Elec2', 'weather': 'Weather', 'outdoor': 'Outdoor', 'rialto': 'Rialto', 'covtype': 'Covtype',
       'airlines': 'Airlines', 'insects_abrupt': 'INS-Abr', 'insects_incremental': 'INS-Inc',
       'insects_gradual': 'INS-Grd'}
REG = ['R0', 'R1', 'R2']
SEEDS = [int(s) for s in os.environ.get('HERALD_SEEDS', '1,2,3').split(',')]
OURS = 'HERALD'
# main comparison set; the further adaptations FN, FNC, FNW, and MLLS are reported separately (BASE_SUPP).
BASE = ['ARF', 'NB', 'HT', 'HAT', 'EFDT', 'SRP', 'LB', 'KNN', 'SAMkNN', 'DWM', 'AMF',
        'ARF-st', 'ARF-esdfm', 'ARF-defer', 'ARF-dfm', 'Pool{ARF,KNN}', 'Pool{ARF,SAMkNN,AMF}']
BASE_SUPP = ['ARF-MLLS', 'ARF-fn', 'ARF-fnc', 'ARF-fnw']
DISPLAY = {'ARF': 'ARF', 'ARF-MLLS': 'ARF+MLLS', 'ARF-st': 'ARF+ST', 'ARF-fn': 'ARF+FN', 'ARF-fnc': 'ARF+FNC',
           'ARF-fnw': 'ARF+FNW', 'ARF-esdfm': 'ARF+ES-DFM', 'ARF-defer': 'ARF+DEFER', 'ARF-dfm': 'ARF+DFM'}


def load_summary(rd):
    S = {}
    f = os.path.join(rd, 'summary.jsonl')
    if not os.path.exists(f):
        return S
    for l in open(f):
        r = json.loads(l)
        k = (r['ds'], r['regime'], r['seed'], r['name'])
        S[k] = r
        if 'alt' in r:
            alt = {'ARF': 'ARF-MLLS', 'ARF-fn': 'ARF-fnc'}.get(r['name'])
            if alt:
                S[(r['ds'], r['regime'], r['seed'], alt)] = dict(r, name=alt, **r['alt'])
    return S


def add_pools(S, rd, regimes=REG, datasets=TEST, seeds=SEEDS):
    cache = os.path.join(rd, 'pools.json')
    P = json.load(open(cache)) if os.path.exists(cache) else {}
    for ds in datasets:
        X = y = None
        for reg in regimes:
            for s in seeds:
                pools = [('Pool{ARF,KNN}', ['ARF', 'KNN']), ('Pool{ARF,SAMkNN,AMF}', ['ARF', 'SAMkNN', 'AMF'])]
                if s == 1:   # plug-in controls: every plug-in learner pooled with kNN (seed 1 only)
                    pools += [(f'Pool{{{L},KNN}}', [L, 'KNN']) for L in ('NB', 'HT', 'SRP', 'LB', 'SAMkNN', 'AMF')]
                for name, mem in pools:
                    key = f'{ds}|{reg}|{s}|{name}'
                    if key not in P:
                        fs = [os.path.join(rd, 'runs', f'{ds}__{reg}__s{s}__{m}.npz') for m in mem]
                        if not all(os.path.exists(f) for f in fs):
                            continue
                        if X is None:
                            X, y = load(ds)
                        K = int(y.max()) + 1
                        D, info = make_delays(y, K, reg, s, X=X)
                        pr = pool_dh([np.load(f)['pred'].astype(np.int64) for f in fs], y, D, K, info['M'])
                        P[key] = metrics(y, pr, K)
                    S[(ds, reg, s, name)] = dict(name=name, **P[key])
    json.dump(P, open(cache, 'w'))
    return S


def cell_table(S, methods, metric='acc', regimes=REG, datasets=TEST, seeds=SEEDS):
    """returns cells list and matrix (cells x methods) of seed-mean metric, plus mask of completeness"""
    cells, M = [], []
    for ds in datasets:
        for reg in regimes:
            row = []
            for m in methods:
                v = [S[(ds, reg, s, m)][metric] for s in seeds if (ds, reg, s, m) in S]
                row.append(np.mean(v) if len(v) == len(seeds) else np.nan)
            cells.append((ds, reg)); M.append(row)
    return cells, np.array(M, dtype=float)


def main_stats(S, metric='acc', regimes=REG, tag='', ours=None, extra=()):
    methods = [ours or OURS] + list(extra) + BASE
    cells, M = cell_table(S, methods, metric, regimes)
    ok = ~np.isnan(M).any(1)
    Mc = M[ok]
    lines = []
    if len(Mc) == 0:
        return lines, {}
    ranks, R = avg_ranks(Mc)
    chi, pf = friedman(Mc)
    cd = nemenyi_cd(len(methods), len(Mc))
    p_raw = [wilcoxon_greater(Mc[:, 0], Mc[:, j]) for j in range(1, len(methods))]
    p_adj = holm(p_raw)
    lines.append(f'== {tag} metric={metric} cells={len(Mc)}/{len(M)} regimes={regimes}')
    lines.append(f'Friedman chi2={chi:.1f} p={pf:.2e}  Nemenyi CD={cd:.2f} (k={len(methods)}, n={len(Mc)})')
    order = np.argsort(-Mc.mean(0))
    lines.append(f"{'method':24s} {'mean':>7s} {'rank':>6s} {'d_vs_ours':>9s} {'W/T/L':>9s} {'p_raw':>9s} {'p_holm':>9s}")
    for j in order:
        m = methods[j]
        if j == 0:
            lines.append(f"{m:24s} {100*Mc[:, j].mean():7.2f} {ranks[j]:6.2f}")
        else:
            w, t, l = wtl(Mc[:, 0], Mc[:, j])
            lines.append(f"{DISPLAY.get(m, m):24s} {100*Mc[:, j].mean():7.2f} {ranks[j]:6.2f} "
                         f"{100*(Mc[:, 0]-Mc[:, j]).mean():+9.2f} {f'{w}/{t}/{l}':>9s} {p_raw[j-1]:9.2e} {p_adj[j-1]:9.2e}")
    data = dict(methods=methods, cells=[c for c, o in zip(cells, ok) if o], M=Mc, ranks=ranks, cd=cd, friedman_p=pf,
                p_raw=np.array(p_raw), p_holm=p_adj)
    return lines, data


def per_cell_lines(S, methods, metric='acc'):
    cells, M = cell_table(S, methods, metric)
    lines = [f"{'cell':18s}" + ''.join(f'{DISPLAY.get(m, m)[:10]:>11s}' for m in methods)]
    for c, row in zip(cells, M):
        best = np.nanargmax(row) if not np.isnan(row).all() else -1
        lines.append(f'{DSN[c[0]]+"-"+c[1]:18s}' + ''.join(
            (f'{100*v:10.2f}' + ('*' if j == best else ' ')) if not np.isnan(v) else f'{"-":>10s} '
            for j, v in enumerate(row)))
    return lines, cells, M


# ------------------------------------------------------------------ extra analyses
ABL = ['HERALD', 'HERALD-noS', 'HERALD-revweight', 'HERALD-loglin-rev', 'HERALD-norelease', 'ARF-release',
       'CLP-only', 'CLP-noS', 'HERALD-trueS', 'ARF', 'Pool{ARF,KNN}']
PLUG = ['NB', 'HT', 'SRP', 'LB', 'KNN', 'SAMkNN', 'AMF', 'ARF']


def seed1_matrix(S, names, metric='acc', regimes=REG):
    cells, M = [], []
    for ds in TEST:
        for reg in regimes:
            cells.append((ds, reg))
            M.append([S.get((ds, reg, 1, n), {}).get(metric, np.nan) for n in names])
    return cells, np.array(M, dtype=float)


def ablation_lines(S):
    cells, M = seed1_matrix(S, ABL)
    out = ['== ablation (seed 1, 27 cells; delta vs HERALD, one-sided Wilcoxon HERALD > variant)']
    ok = ~np.isnan(M).any(1)
    if ok.sum() < 5:
        return out, {}
    Mo = M[ok]
    for j, n in enumerate(ABL):
        d = Mo[:, 0] - Mo[:, j]
        p = wilcoxon_greater(Mo[:, 0], Mo[:, j]) if j else np.nan
        w, t, l = wtl(Mo[:, 0], Mo[:, j])
        reg_means = []
        for reg in REG:
            m = np.array([c[1] == reg for c, o in zip(cells, ok) if o])
            reg_means.append(100 * Mo[m, j].mean())
        out.append(f'{n:22s} {100*Mo[:, j].mean():7.2f}  R0/R1/R2 {reg_means[0]:6.2f}/{reg_means[1]:6.2f}/'
                   f'{reg_means[2]:6.2f}  delta {100*d.mean():+6.2f}  W/T/L {w}/{t}/{l}  p {p:.2e}')
    return out, dict(names=ABL, cells=[c for c, o in zip(cells, ok) if o], M=Mo)


def plugin_lines(S):
    out = ['== plug-in (seed 1): naive learner L vs Pool{L,KNN} (matched naive control) vs HERALD[L]']
    data = {}
    for L in PLUG:
        hn = 'HERALD' if L == 'ARF' else f'HERALD[{L}]'
        pn = f'Pool{{{L},KNN}}' if L != 'KNN' else None
        names = [L, hn] + ([pn] if pn else [])
        cells, M = seed1_matrix(S, names)
        ok = ~np.isnan(M).any(1)
        if ok.sum() < 5:
            continue
        Mo = M[ok]
        p = wilcoxon_greater(Mo[:, 1], Mo[:, 0])
        w, t, l = wtl(Mo[:, 1], Mo[:, 0])
        rr = []
        for reg in REG:
            m = np.array([c[1] == reg for c, o in zip(cells, ok) if o])
            rr.append(100 * (Mo[m, 1] - Mo[m, 0]).mean())
        line = (f'{L:8s} naive {100*Mo[:, 0].mean():6.2f} -> HERALD {100*Mo[:, 1].mean():6.2f}  '
                f'delta {100*(Mo[:, 1]-Mo[:, 0]).mean():+5.2f} (R0 {rr[0]:+5.2f} R1 {rr[1]:+5.2f} R2 {rr[2]:+5.2f})'
                f'  W/T/L {w}/{t}/{l}  p {p:.2e}  n={ok.sum()}')
        rec = dict(cells=[c for c, o in zip(cells, ok) if o], naive=Mo[:, 0], herald=Mo[:, 1])
        if pn:
            pp = wilcoxon_greater(Mo[:, 1], Mo[:, 2]); w2, t2, l2 = wtl(Mo[:, 1], Mo[:, 2])
            line += (f' | Pool{{{L},KNN}} {100*Mo[:, 2].mean():6.2f}  HERALD-pool {100*(Mo[:, 1]-Mo[:, 2]).mean():+5.2f}'
                     f' W/T/L {w2}/{t2}/{l2} p {pp:.2e}')
            rec['pool'] = Mo[:, 2]
        out.append(line)
        data[L] = rec
    return out, data


def bestof_lines(S):
    """(C) per cell, seed 1: best learner wrapped by HERALD vs best naive learner and vs best ARF delay strategy"""
    naive = ['ARF', 'NB', 'HT', 'HAT', 'EFDT', 'SRP', 'LB', 'KNN', 'SAMkNN', 'DWM', 'AMF']
    strat = ['ARF-st', 'ARF-fn', 'ARF-fnc', 'ARF-fnw', 'ARF-esdfm', 'ARF-defer', 'ARF-dfm', 'ARF-MLLS']
    herald = ['HERALD'] + [f'HERALD[{L}]' for L in PLUG if L != 'ARF']
    rows = []
    for ds in TEST:
        for reg in REG:
            g = lambda names: [S[(ds, reg, 1, n)]['acc'] for n in names if (ds, reg, 1, n) in S]
            h, nv, st = g(herald), g(naive), g(strat)
            if len(h) < len(herald) or len(nv) < len(naive):
                continue
            rows.append(((ds, reg), max(h), max(nv), max(st) if st else np.nan,
                         herald[int(np.argmax(h))], naive[int(np.argmax(nv))]))
    out = ['== (C) best-of per cell (seed 1): best HERALD[learner] vs best naive learner vs best ARF delay strategy']
    if not rows:
        return out, {}
    H = np.array([r[1] for r in rows]); N = np.array([r[2] for r in rows]); Sx = np.array([r[3] for r in rows])
    for reg in REG + ['all']:
        m = np.array([(r[0][1] == reg) or reg == 'all' for r in rows])
        w, t, l = wtl(H[m], N[m])
        out.append(f'{reg:4s} best HERALD {100*H[m].mean():6.2f}  best naive {100*N[m].mean():6.2f}  '
                   f'best ARF-strategy {100*np.nanmean(Sx[m]):6.2f}  delta vs naive {100*(H[m]-N[m]).mean():+5.2f} '
                   f'W/T/L {w}/{t}/{l}  p {wilcoxon_greater(H[m], N[m]):.2e}  n={m.sum()}')
    for r in rows:
        out.append(f'  {DSN[r[0][0]]:8s} {r[0][1]}  {100*r[1]:6.2f} ({r[4]})  naive {100*r[2]:6.2f} ({r[5]})')
    return out, dict(rows=rows)


def main():
    S = load_summary(RD)
    S = add_pools(S, RD)
    out = []
    data = {}
    for ours, extra, tag in [(OURS, (), 'HERALD (ARF)')]:
        for metric in ['acc', 'bal', 'kappa']:
            L, d = main_stats(S, metric, REG, f'{tag} ALL regimes', ours=ours, extra=extra)
            out += L + ['']
            data[f'{ours}_main_{metric}'] = d
        for regs, rt in [(['R0'], 'control R0'), (['R1', 'R2'], 'informative R1+R2'), (['R1'], 'R1'), (['R2'], 'R2')]:
            L, d = main_stats(S, 'acc', regs, f'{tag} {rt}', ours=ours, extra=extra)
            out += L + ['']
            data[f'{ours}_main_acc_{"_".join(regs)}'] = d
    L, d = main_stats(S, 'acc', REG, 'SUPPLEMENTARY incl. collapsed adaptations', extra=BASE_SUPP)
    out += L + ['']
    data['main_acc_supp'] = d
    meths = [OURS, 'ARF-oracle'] + BASE + BASE_SUPP
    L, cells, M = per_cell_lines(S, meths)
    out += ['== per-cell accuracy (seed mean)'] + L
    data['per_cell'] = dict(cells=cells, methods=meths, M=M)
    L, d = ablation_lines(S); out += [''] + L; data['ablation'] = d
    L, d = plugin_lines(S); out += [''] + L; data['plugin'] = d
    L, d = bestof_lines(S); out += [''] + L; data['bestof'] = d
    open(os.path.join(RD, 'tables.txt'), 'w').write('\n'.join(out) + '\n')
    np.save(os.path.join(RD, 'experiment_data_main.npy'), data, allow_pickle=True)
    print('\n'.join(out[:70]))


if __name__ == '__main__':
    main()
