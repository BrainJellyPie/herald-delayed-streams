"""Helpers to read the results of run_tests.py, statistics over the streams, and text tables of the sensitivity tests.
Usage: python test_results.py <table> [seeds]   with table: ablation | early | laws | features | tails | changes
The folder of the results is set with the environment variable HERALD_TESTS (default results/tests)."""
import os, sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_util import holm
R = os.environ.get('HERALD_TESTS', 'results/tests')
TEST = ['elec2', 'weather', 'outdoor', 'rialto', 'covtype', 'airlines', 'insects_abrupt', 'insects_incremental', 'insects_gradual']


def summary():
    rows = [json.loads(l) for f in glob.glob(R + '/summary_*.jsonl') for l in open(f)]
    return pd.DataFrame(rows).drop_duplicates(['ds', 'law', 'seed', 'name'], keep='last').reset_index(drop=True)


def npz(ds, law, seed, name):
    return np.load(f'{R}/runs/{ds}__{law}__s{seed}__{name}.npz')


def wil(d):
    """one-sided Wilcoxon signed-rank test, H1: positive differences"""
    from scipy import stats
    d = np.asarray(d, float)
    return 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, alternative='greater', zero_method='zsplit').pvalue)


def ci(d, B=10000, seed=2027):
    """95% percentile bootstrap interval of the mean over streams"""
    d = np.sort(np.asarray(d, float)); rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pivot(C, laws, seeds):
    c = C[C.law.isin(laws) & C.seed.isin(seeds) & C.ds.isin(TEST)]
    return 100 * c.pivot_table(index=['ds', 'law', 'seed'], columns='name', values='acc')


def diff(a, name, base):
    """difference in accuracy per stream (points)"""
    return (a[name] - a[base]).dropna().groupby('ds').mean().reindex(TEST)


def show(rows, p):
    for (label, d), q in zip(rows, p):
        l, h = ci(d); print(f'{label:28s} {np.mean(d):+6.2f} [{l:+.2f}, {h:+.2f}]  p {q:.3f}  ' + ' '.join(f'{v:+6.1f}' for v in d))


def variants(C, groups, laws, seeds):
    """change with respect to HERALD, Holm correction within each group"""
    a = pivot(C, laws, seeds)
    for g in groups:
        rows = [(n, diff(a, n, 'HERALD').to_numpy()) for n in g if n in a]; show(rows, holm([wil(-d) for _, d in rows])); print()


def arrival_expert(names, laws, seeds):
    """change of the accuracy of the arrival expert alone with respect to HERALD with its standard settings"""
    import runner
    y = {d: runner.load(d)[1] for d in TEST}
    acc = lambda n: np.array([np.mean([100 * (npz(d, l, s, n)['pred_e'][:, 0] == y[d]).mean() for l in laws for s in seeds]) for d in TEST])
    ref = acc('HERALD')
    for n in names:
        d = acc(n) - ref; l, h = ci(d); print(f'{n:28s} {d.mean():+6.2f} [{l:+.2f}, {h:+.2f}]')


def gains(C, laws, seeds, name='HERALD'):
    """gain over ARF per delay law, Holm correction over the laws"""
    rows = [(l, diff(pivot(C, [l], seeds), name, 'ARF').to_numpy()) for l in laws]; show(rows, holm([wil(d) for _, d in rows]))


if __name__ == '__main__':
    t = sys.argv[1]; S = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1]; C = summary()
    if t == 'ablation':
        variants(C, [['noS', 'unweighted', 'equal', 'loglinear', 'norelease', 'arrival', 'fresh', 'fresh-noS', 'ARF'], ['truelaws', 'ideal']], ['R0', 'R1', 'R2'], S)
    elif t == 'early':
        variants(C, [['correct', 'nocorr', 'norelease', 'flip10', 'flip10-nocorr', 'flip30', 'flip30-nocorr'], ['tau0.8', 'tau0.9', 'tau0.99', 'omega0.0', 'omega0.25', 'omega0.75'],
                     ['speed2', 'speed0.5', 'class2', 'class4', 'blur0.5', 'noS']], ['R1', 'R2'], S)
        print('arrival expert alone'); arrival_expert(['correct', 'nocorr', 'norelease', 'flip10', 'flip10-nocorr', 'flip30', 'flip30-nocorr'], ['R1', 'R2'], S)
    elif t == 'laws':
        gains(C, ['ratio1.0', 'ratio3.0', 'R1', 'ratio30.0', 'ratio100.0', 'scale0.25', 'scale0.5', 'scale2.0', 'scale4.0', 'reassigned'], S)
    elif t == 'features':
        gains(C, ['proj0.5', 'proj1.0', 'proj2.0', 'severity1.0', 'severity2.0', 'opposite1.0', 'reversed0.1', 'reversed0.25', 'reversed0.5'], S)
    elif t == 'tails':
        for n in ('HERALD', 'win1.0', 'win2.0', 'win8.0'):
            print(n); gains(C, ['R1', 'heavy', 'never-equal', 'never-class'], S, n)
        print('known share of missing labels'); gains(C, ['never-equal', 'never-class'], S, 'known')
    elif t == 'changes':
        for n in ('HERALD', 'mem2.5', 'mem5.0', 'mem1000000.0'):
            print(n); gains(C, ['R1', 'drift0', 'drift2', 'drift5'], S, n)
