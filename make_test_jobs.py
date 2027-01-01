"""Job lists of the ablation, the sensitivity tests, the wrapper study, and the streams with natural delays.
Usage: python make_test_jobs.py <which> <out.json> [seeds] [streams]
which: core | early | thresholds | laws | features | tails | changes | wrapper | natural"""
import sys, json

TEST = ['insects_abrupt', 'elec2', 'covtype', 'weather', 'insects_incremental', 'airlines', 'rialto', 'insects_gradual', 'outdoor']
which, out = sys.argv[1], sys.argv[2]
seeds = [int(s) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1]

ARF = dict(name='ARF', kind='naive', keep=1)
HER = dict(name='HERALD', kind='herald', trace=5, keep=1)
NOS = dict(name='noS', kind='herald', use='ARF', hp=dict(use_S=False, release=False))


def H(name, hp=None, **kw):
    return dict(name=name, kind='herald', hp=hp or {}, **kw)


J = []


def add(ds, law, seed, methods, kind='reg', kw=None, real=False):
    J.append(dict(ds=ds, law=law, seed=seed, kind=kind, kw=kw or {}, methods=methods, real=real))


REG = ['R1', 'R2', 'R0']
EW = [H('equal', dict(release=False, stack='fixed'), use='HERALD'), H('ideal', dict(release=False, stack='ideal'), use='HERALD')]
if which == 'core':            # HERALD and ARF with traces, ablation, expert weights
    M = [ARF, HER, NOS, H('norelease', dict(release=False), use='ARF', trace=5),
         H('unweighted', dict(release=False, stack='ipw_off'), use='HERALD'),
         H('loglinear', dict(release=False, stack='revealed'), use='HERALD'),
         H('fresh', dict(experts=['clp'], release=False)), H('fresh-noS', dict(experts=['clp'], release=False, use_S=False)),
         H('truelaws', dict(clp_S='true')), H('arrival', dict(experts=['base']))]
    for s in seeds:
        for ds in TEST:
            for r in REG:
                add(ds, r, s, M + EW, kw=dict(regime=r))
elif which == 'early':       # wrong early labels, correction, thresholds, errors in the survival estimate
    M = [H('correct', only_correct=True), H('nocorr', dict(w_corr=0.0)),
         H('flip10', wrong_share=0.1), H('flip30', wrong_share=0.3),
         H('flip10-nocorr', dict(w_corr=0.0), wrong_share=0.1), H('flip30-nocorr', dict(w_corr=0.0), wrong_share=0.3)]
    for s in seeds:
        for ds in TEST:
            for r in ('R1', 'R2'):
                add(ds, r, s, M, kw=dict(regime=r))
elif which == 'thresholds':
    M = [H(f'tau{v}', dict(tau=v)) for v in (0.8, 0.9, 0.99)] + [H(f'omega{v}', dict(omega=v)) for v in (0.0, 0.25, 0.75)] + \
        [H('speed0.5', S_error=['speed', 0.5]), H('speed2', S_error=['speed', 2.0]), H('class2', S_error=['class', 2.0]),
         H('class4', S_error=['class', 4.0]), H('blur0.5', S_error=['blur', 0.5])]
    for s in seeds:
        for ds in TEST:
            for r in ('R1', 'R2'):
                add(ds, r, s, M, kw=dict(regime=r))
elif which == 'laws':          # delay ratio, delay scale, reassigned laws
    M = [ARF, HER, NOS, dict(name='ES-DFM', kind='esdfm')]
    grid = [(f'ratio{v}', dict(regime='R1', ratio=v)) for v in (1.0, 3.0, 30.0, 100.0)] + \
           [(f'scale{v}', dict(regime='R1', scale=v)) for v in (0.25, 0.5, 2.0, 4.0)] + [('reassigned', dict(regime='R4'))]
    for s in seeds:
        for ds in TEST:
            add(ds, 'R1', s, [dict(name='ES-DFM', kind='esdfm')], kw=dict(regime='R1'))
            for law, kw in grid:
                add(ds, law, s, M, kw=kw)
elif which == 'features':       # delays that depend on the features
    M = [ARF, HER, NOS]
    grid = [(f'proj{b}', 'reg', dict(regime='R3', beta=b)) for b in (0.5, 1.0, 2.0)] + \
           [(f'severity{b}', 'severity', dict(beta=b)) for b in (1.0, 2.0)] + [('opposite1.0', 'opposite', dict(beta=1.0))] + \
           [(f'reversed{p}', 'reversed', dict(phi=p)) for p in (0.1, 0.25, 0.5)]
    for s in seeds:
        for ds in TEST:
            for law, kind, kw in grid:
                m = M + ([dict(name='ES-DFM', kind='esdfm')] if law in ('proj0.5', 'proj1.0') else [])
                add(ds, law, s, m, kind=kind, kw=kw)
elif which == 'tails':          # long tails, labels that never arrive, observation window
    win = [H(f'win{a}', amax=a) for a in (1.0, 2.0, 8.0)]
    for s in seeds:
        for ds in TEST:
            add(ds, 'R1', s, win, kw=dict(regime='R1'))
            for law, kw in (('heavy', dict(sigma=1.5)), ('never-equal', dict(never='equal', q=0.2)),
                            ('never-class', dict(never='class', q=0.4))):
                add(ds, law, s, [ARF, HER, NOS] + win + ([H('known', S_error=['share', 0])] if 'never' in kw else []), kind='tail', kw=kw)
elif which == 'changes':         # changes of the delay laws at different speeds, memory of the tracker
    mem = [H(f'mem{v}', dict(trk_tau_mult=v), trace=5) for v in (2.5, 5.0, 1e6)]
    for s in seeds:
        for ds in TEST:
            for w in (0, 2, 5):
                add(ds, f'drift{w}', s, [ARF, HER, NOS] + mem, kind='drift', kw=dict(width=w))
            add(ds, 'R1', s, mem, kw=dict(regime='R1'))
elif which == 'wrapper':
    for s in seeds:
        for ds in TEST:
            for r in REG:
                m = []
                for L in ('KNN', 'NB', 'HT', 'SAMkNN', 'LB', 'SRP', 'AMF'):
                    m += [dict(name=L, kind='naive', L=L), dict(name=f'HERALD[{L}]', kind='herald', L=L)]
                add(ds, r, s, m, kw=dict(regime=r))
elif which == 'natural':
    names = sys.argv[4].split(',') if len(sys.argv) > 4 else ['drives_a', 'drives_b', 'drives_c', 'lendingclub']
    m = [ARF, dict(name='HERALD', kind='herald', trace=5, keep=1), NOS, H('norelease', dict(release=False), use='ARF'),
         H('fresh', dict(experts=['clp'], release=False))]
    for L in ('NB', 'HT', 'KNN', 'SAMkNN', 'AMF'):
        m += [dict(name=L, kind='naive', L=L), dict(name=f'HERALD[{L}]', kind='herald', L=L)]
    m += [dict(name=L, kind='naive', L=L) for L in ('HAT', 'EFDT', 'SRP', 'LB', 'DWM')]
    m += [dict(name=n, kind=k) for n, k in (('Self-training', 'st'), ('ES-DFM', 'esdfm'), ('DEFER', 'defer'), ('DFM', 'dfm'),
                                            ('FN', 'fn'), ('FNW', 'fnw'), ('immediate', 'immediate'))]
    for s in seeds:
        for ds in names:
            add(ds, 'real', s, m, real=True)
json.dump(J, open(out, 'w'))
print(which, 'jobs', len(J), 'method runs', sum(len(j['methods']) for j in J))
