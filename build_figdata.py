"""Collect everything the result figures need into results_dir/experiment_data.npy.
Usage: python build_figdata.py <results_dir>"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
from runner import load, metrics
from delays import make_delays

RD = sys.argv[1] if len(sys.argv) > 1 else 'results/test'


def rolling(y, pred, w=1000):
    c = np.cumsum((pred == y).astype(float))
    c = np.concatenate([[0], c])
    idx = np.arange(w, len(y) + 1, max(1, len(y) // 300))
    return idx, (c[idx] - c[idx - w]) / w


def sweeps(S):
    out = {}
    for ds in ['elec2', 'insects_abrupt', 'insects_incremental', 'covtype']:
        for name in ['HERALD', 'ARF', 'ARF-esdfm', 'ARF-st', 'HERALD-noS', 'KNN']:
            for tag, vals, default in [('ratio', (1.0, 3.0, 10.0, 30.0, 100.0), 10.0),
                                       ('scale', (0.25, 0.5, 1.0, 2.0, 4.0), 1.0)]:
                for v in vals:
                    if v == default:
                        r = S.get((ds, 'R1', 1, name))
                    else:
                        r = S.get((ds, 'R1', 1, f'{name}@{tag}={v}'))
                    if r is not None:
                        out[(ds, name, tag, v)] = r['acc']
            for reg, tag in [('R3', 'beta=0.5'), ('R3', 'beta=1.0'), ('R4', 'swap')]:
                r = S.get((ds, reg, 1, f'{name}@{tag}'))
                if r is not None:
                    out[(ds, name, 'robust', tag)] = r['acc']
    return out


def mi_class_delay(y, D, nb=20):
    """mutual information (nats) between the class and the quantile-binned log delay, normalised by H(Y)"""
    q = np.quantile(np.log(D), np.linspace(0, 1, nb + 1)[1:-1])
    b = np.searchsorted(q, np.log(D))
    K = int(y.max()) + 1
    J = np.zeros((K, nb))
    np.add.at(J, (y, b), 1.0)
    J /= J.sum()
    py = J.sum(1, keepdims=True); pb = J.sum(0, keepdims=True)
    m = J > 0
    mi = float((J[m] * np.log(J[m] / (py @ pb)[m])).sum())
    hy = float(-(py[py > 0] * np.log(py[py > 0])).sum())
    return mi / hy


def gain_vs_mi(S):
    rows = []
    cache = {}
    for (ds, reg, s, n), r in S.items():
        if s != 1 or ds not in A.TEST or not n.startswith('HERALD'):
            continue
        if n == 'HERALD':
            base, kw, tag = 'ARF', None, 'main'
        elif n.startswith('HERALD@') :
            t = n.split('@')[1]
            base = 'ARF@' + t
            if '=' in t and reg == 'R1':
                k, v = t.split('='); kw = {k: float(v)}; tag = 'sweep'
            elif reg == 'R3':
                kw = {'beta': float(t.split('=')[1])}; tag = 'robust'
            elif reg == 'R4':
                kw = None; tag = 'robust'
            else:
                continue
        else:
            continue
        b = S.get((ds, reg, s, base))
        if b is None:
            continue
        if ds not in cache:
            cache[ds] = load(ds)
        X, y = cache[ds]; K = int(y.max()) + 1
        D, _ = make_delays(y, K, reg, s, X=X, **(kw or {}))
        rows.append(dict(ds=ds, reg=reg, tag=tag, mi=mi_class_delay(y, D), gain=100 * (r['acc'] - b['acc'])))
    return rows


def real_case(S):
    """Lending Club: balanced accuracy / AUROC per method (seed means) and rolling balanced accuracy curves"""
    from sklearn.metrics import roc_auc_score
    z = np.load(os.path.join(A.DATA if hasattr(A, 'DATA') else 'data/npz', 'lendingclub.npz'))
    y = z['y'].astype(int); dm = z['delay_months']; D = z['D']
    res = {}
    curves = {}
    names = sorted({k[3] for k in S if k[0] == 'lendingclub'})
    for n in names:
        accs, bals, aucs = [], [], []
        for s in (1, 2, 3):
            f = os.path.join(RD, 'runs', f'lendingclub__real__s{s}__{n}.npz')
            if not os.path.exists(f):
                continue
            q = np.load(f)
            pr = q['pred'].astype(int)
            m = metrics(y, pr, 2)
            accs.append(m['acc']); bals.append(m['bal'])
            if 'P' in q:
                P = q['P'][:, 1].astype(float)
                if np.isfinite(P).all() and P.std() > 0:
                    aucs.append(roc_auc_score(y, P))
            if s == 1:
                # rolling balanced accuracy, window 4000
                w = 4000; idx = np.arange(w, len(y) + 1, 200)
                br = []
                for i in idx:
                    yy, pp = y[i - w:i], pr[i - w:i]
                    br.append(0.5 * ((pp[yy == 1] == 1).mean() + (pp[yy == 0] == 0).mean()))
                curves[n] = (idx, np.array(br))
        if accs:
            res[n] = dict(acc=np.mean(accs), bal=np.mean(bals), auc=np.mean(aucs) if aucs else np.nan, n=len(accs))
    sv = {}
    f = os.path.join(RD, 'runs', 'lendingclub__real__s1__HERALD.npz')
    if os.path.exists(f):
        q = np.load(f)
        edges = q['edges']
        emp = np.zeros((2, len(edges) - 1))
        for k in (0, 1):
            d = np.sort(D[y == k])
            emp[k] = 1 - np.searchsorted(d, edges[1:] - 1, side='right') / len(d)
        sv = dict(edges=edges, S_est=q['S_final'], S_emp=emp, ipm=float(z['inst_per_month']))
    return dict(res=res, curves=curves, delay_months=dm, y=y, D=D, issue_month=z['issue_month'], surv=sv)


def main():
    S = A.load_summary(RD)
    S = A.add_pools(S, RD)
    data = {}
    for metric in ['acc', 'bal']:
        L, d = A.main_stats(S, metric, A.REG, 'all')
        data[f'main_{metric}'] = d
    for regs in (['R0'], ['R1'], ['R2'], ['R1', 'R2']):
        L, d = A.main_stats(S, 'acc', regs, '')
        data['main_acc_' + '_'.join(regs)] = d
    meths = [A.OURS, 'ARF-oracle'] + A.BASE + A.BASE_SUPP
    cells, M = A.cell_table(S, meths, 'acc')
    data['per_cell'] = dict(cells=cells, methods=meths, M=M)
    L, d = A.ablation_lines(S); data['ablation'] = d
    L, d = A.plugin_lines(S); data['plugin'] = d
    L, d = A.bestof_lines(S); data['bestof'] = d
    # runtimes (seconds per 1,000 instances, seed 1)
    rt = {}
    for (ds, reg, s, n), r in S.items():
        if s == 1 and ds in A.TEST and 'time' in r and 'T' in r:
            rt.setdefault(n, []).append(1000 * r['time'] / r['T'])
    data['runtime'] = {k: float(np.median(v)) for k, v in rt.items()}
    # rolling accuracy curves for selected cells (seed 1)
    curves = {}
    for ds, reg in [('insects_abrupt', 'R1'), ('insects_incremental', 'R2'), ('elec2', 'R1'), ('airlines', 'R1'), ('covtype', 'R2')]:
        X, y = load(ds)
        for n in ['HERALD', 'ARF', 'ARF-oracle', 'ARF-esdfm', 'ARF-st', 'KNN', 'AMF']:
            f = os.path.join(RD, 'runs', f'{ds}__{reg}__s1__{n}.npz')
            if os.path.exists(f):
                curves[(ds, reg, n)] = rolling(y, np.load(f)['pred'].astype(int))
    data['curves'] = curves
    mf = os.path.join(RD, 'mechanism.npy')
    if os.path.exists(mf):
        data['mechanism'] = np.load(mf, allow_pickle=True).item()
    # survival curves example (estimated vs true) for one cell
    ex = {}
    for ds, reg in [('insects_abrupt', 'R1'), ('elec2', 'R2'), ('insects_incremental', 'R1')]:
        f = os.path.join(RD, 'runs', f'{ds}__{reg}__s1__HERALD.npz')
        if os.path.exists(f):
            z = np.load(f); X, y = load(ds); K = int(y.max()) + 1
            D, info = make_delays(y, K, reg, 1, X=X)
            import mechanism as Mm
            ex[(ds, reg)] = dict(edges=z['edges'], S_est=z['S_final'], S_true=Mm.true_S(D, y, K, z['edges']),
                                 mu=np.array(info['mu']), M=info['M'], prior=np.bincount(y, minlength=K) / len(y),
                                 rel_time=z['rel_time'], rel_label=z['rel_label'], y=y, D=D)
    data['surv_examples'] = ex
    data['n_seeds'] = len(A.SEEDS)
    data['sweeps'] = sweeps(S)
    data['gain_mi'] = gain_vs_mi(S)
    if any(k[0] == 'lendingclub' for k in S):
        data['real'] = real_case(S)
    np.save(os.path.join(RD, 'experiment_data.npy'), data, allow_pickle=True)
    print('saved', list(data))


if __name__ == '__main__':
    main()
