"""Job lists for the test grid. Usage: python make_jobs.py <which> <out.json>
which: main | ablation | plugin | robust | sweep | real"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herald_config import FINAL

TEST = ['elec2', 'weather', 'outdoor', 'rialto', 'covtype', 'airlines', 'insects_abrupt', 'insects_incremental',
        'insects_gradual']
REG = ['R0', 'R1', 'R2']
SEEDS = [1, 2, 3]
NAIVE = ['NB', 'HT', 'HAT', 'EFDT', 'ARF', 'SRP', 'LB', 'KNN', 'SAMkNN', 'DWM']
ARF_STRAT = ['immediate', 'st', 'fn', 'fnw', 'esdfm', 'defer', 'dfm']


def main_jobs(datasets=TEST, regimes=REG, seeds=SEEDS, delay_kw=None, tag=''):
    J = []
    for ds in datasets:
        for reg in regimes:
            for s in seeds:
                b = dict(ds=ds, regime=reg + tag, seed=s, delay_kw=delay_kw)
                if delay_kw is None:
                    b['regime'] = reg
                J.append(dict(b, name='HERALD', kind='herald', learner='ARF', hp=FINAL))
                for L in NAIVE:
                    J.append(dict(b, name=f'{L}', kind='naive', learner=L))
                J.append(dict(b, name='AMF', kind='river', learner='AMF'))
                for st in ARF_STRAT:
                    J.append(dict(b, name=f'ARF-{st}', kind=st, learner='ARF'))
    return J


def ablation_jobs(datasets=TEST, regimes=REG, seeds=SEEDS):
    V = {'CLP-only': dict(experts=['clp']), 'CLP-noS': dict(experts=['clp'], use_S=False),
         'ARF-release': dict(experts=['base']), 'HERALD-norelease': dict(release=False),
         'HERALD-revweight': dict(stack='ipw_off'), 'HERALD-noS': dict(use_S=False),
         'HERALD-trueS': dict(clp_S='true'), 'HERALD-loglin-rev': dict(stack='revealed')}
    J = []
    for ds in datasets:
        for reg in regimes:
            for s in seeds:
                for n, hp in V.items():
                    J.append(dict(ds=ds, regime=reg, seed=s, name=n, kind='herald', learner='ARF', hp=dict(FINAL, **hp)))
    return J


def plugin_jobs(datasets=TEST, regimes=REG, seeds=SEEDS, learners=('HT', 'SRP', 'SAMkNN', 'NB')):
    J = []
    for ds in datasets:
        for reg in regimes:
            for s in seeds:
                for L in learners:
                    J.append(dict(ds=ds, regime=reg, seed=s, name=f'HERALD[{L}]', kind='herald', learner=L, hp=FINAL))
    return J




def sweep_jobs(datasets=('elec2', 'insects_abrupt', 'insects_incremental', 'covtype'), seed=1):
    """sensitivity tests on R1: ratio of class mean delays and delay scale; feature-dependent (R3) and reassigned (R4) laws"""
    meth = [('HERALD', 'herald', 'ARF', FINAL), ('ARF', 'naive', 'ARF', None), ('ARF-esdfm', 'esdfm', 'ARF', None),
            ('ARF-st', 'st', 'ARF', None), ('HERALD-noS', 'herald', 'ARF', dict(FINAL, use_S=False)),
            ('KNN', 'naive', 'KNN', None)]
    J = []
    grid = [('ratio', v, dict(ratio=v)) for v in (1.0, 3.0, 30.0, 100.0)] + \
           [('scale', v, dict(scale=v)) for v in (0.25, 0.5, 2.0, 4.0)]
    for ds in datasets:
        for (tag, v, kw) in grid:
            for n, kind, L, hp in meth:
                J.append(dict(ds=ds, regime='R1', seed=seed, name=f'{n}@{tag}={v}', kind=kind, learner=L, hp=hp,
                              delay_kw=kw))
        for reg, kw, tag in [('R3', dict(beta=0.5), 'beta=0.5'), ('R3', dict(beta=1.0), 'beta=1.0'), ('R4', None, 'swap')]:
            for n, kind, L, hp in meth:
                J.append(dict(ds=ds, regime=reg, seed=seed, name=f'{n}@{tag}', kind=kind, learner=L, hp=hp,
                              delay_kw=kw))
    return J


def real_jobs(seeds=(1, 2, 3)):
    J = []
    for s in seeds:
        b = dict(ds='lendingclub', regime='real', seed=s, delay_kw=None)
        J.append(dict(b, name='HERALD', kind='herald', learner='ARF', hp=FINAL))
        for L in NAIVE:
            J.append(dict(b, name=L, kind='naive', learner=L))
        J.append(dict(b, name='AMF', kind='river', learner='AMF'))
        for st in ARF_STRAT:
            J.append(dict(b, name=f'ARF-{st}', kind=st, learner='ARF'))
        for L in ('HT', 'NB', 'KNN', 'SAMkNN', 'AMF'):
            J.append(dict(b, name=f'HERALD[{L}]', kind='herald', learner=L, hp=FINAL))
        for n, hp in [('HERALD-noS', dict(FINAL, use_S=False)), ('HERALD-norelease', dict(FINAL, release=False)),
                      ('CLP-only', dict(FINAL, experts=['clp']))]:
            J.append(dict(b, name=n, kind='herald', learner='ARF', hp=hp))
    return J


def extra_jobs():
    """ablation and wrapper study on all 27 tasks"""
    J = ablation_jobs(seeds=[1]) + plugin_jobs(seeds=[1], learners=('NB', 'HT', 'SRP', 'LB', 'KNN', 'SAMkNN', 'AMF'))
    return J


if __name__ == '__main__':
    which, out = sys.argv[1], sys.argv[2]
    J = {'main': main_jobs, 'ablation': ablation_jobs, 'plugin': plugin_jobs, 'sweep': sweep_jobs, 'real': real_jobs,
         'extra': extra_jobs}[which]()
    json.dump(J, open(out, 'w'))
    print(which, len(J))
