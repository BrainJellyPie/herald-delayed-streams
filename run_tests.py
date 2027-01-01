"""Driver of the job lists of make_test_jobs.py. One job = one stream, one delay law, one seed, and a list of methods.
Results: one npz file per method and one json line per method in <outdir>/summary.jsonl.
Usage: python run_tests.py <jobs.json> <outdir> <worker> <n_workers>"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import run, metrics, load, Base, RiverBase
from herald import run_herald
from herald_config import FINAL
import delay_laws

DATA = os.environ.get('HERALD_DATA', 'data/npz')


def naive_pass(L, X, y, K, D, seed):
    """learner trained on each label when it arrives; returns the posterior of every instance at birth"""
    T = len(y); A = np.arange(T) + D
    order = np.argsort(A, kind='stable'); As = A[order]; ptr = 0
    m = (RiverBase if L == 'AMF' else Base)(L, X, y, K, seed)
    P = np.zeros((T, K))
    for t in range(T):
        P[t] = m.proba(t)
        while ptr < T and As[ptr] == t:
            s = order[ptr]; ptr += 1
            m.train(s, int(y[s]))
    return P


def survival_error(spec, K, seed, info=None):
    """errors in the survival estimate used by the method"""
    kind, v = spec
    if kind == 'speed':                    # all delays judged v times shorter
        return lambda a, S: S(np.asarray(a) * v)
    if kind == 'class':                    # each class misjudged by its own factor between 1/v and v
        f = np.exp(np.random.default_rng(500 + seed).uniform(-np.log(v), np.log(v), K))
        def g(a, S):
            a = np.asarray(a, dtype=float)
            return np.stack([S(a * f[k])[:, k] for k in range(K)], 1)
        return g
    if kind == 'blur':                     # class differences shrunk by the share v
        def g(a, S):
            s = S(a); return (1 - v) * s + v * s.mean(1, keepdims=True)
        return g
    if kind == 'share':                    # share of labels that never arrive, known per class
        k_ = np.asarray(info['q'], dtype=float)
        return lambda a, S: k_ + (1 - k_) * S(a)
    raise ValueError(kind)


def job_key(j):
    return f"{j['ds']}__{j['law']}__s{j['seed']}"


def main():
    jobs = json.load(open(sys.argv[1])); out = sys.argv[2]; wid, nw = int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(out + '/runs', exist_ok=True)
    summ = f'{out}/summary_{wid}.jsonl'
    for i, j in enumerate(jobs):
        if i % nw != wid:
            continue
        key = job_key(j); seed = j['seed']
        todo = [m for m in j['methods'] if not os.path.exists(f"{out}/runs/{key}__{m['name']}.npz")]
        if not todo:
            continue
        t00 = time.time()
        if j.get('real'):
            z = np.load(os.path.join(DATA, j['ds'] + '.npz'))
            X, y, D = z['X'].astype(np.float64), z['y'].astype(np.int64), z['D'].astype(np.int64)
            K = int(y.max()) + 1; info = {'regime': 'real', 'M': float(z['M'])}
        else:
            X, y = load(j['ds']); K = int(y.max()) + 1
            D, info = delay_laws.make(j['kind'], X, y, K, seed, **j.get('kw', {}))
        stored = {}

        def get_stored(name, L):
            """posteriors of a learner (naive) or of the arrival expert of HERALD at birth"""
            if name in stored:
                return stored[name]
            f = f'{out}/runs/{key}__{name}.npz'
            if os.path.exists(f):
                zz = np.load(f)
                if 'Pbase' in zz:
                    stored[name] = zz['Pbase']; return stored[name]
            raise RuntimeError('missing ' + name)

        for m in todo:
            t0 = time.time(); L = m.get('L', 'ARF'); kind = m['kind']; save = {}; rec = {}
            if kind == 'naive':
                P = naive_pass(L, X, y, K, D, seed); pred = P.argmax(1)
                stored[m['name']] = P
                if m.get('keep'):
                    save['Pbase'] = P
                if j.get('real'):
                    save['P'] = P.astype(np.float32)
            elif kind == 'herald':
                hp = dict(FINAL, **m.get('hp', {}))
                bP = get_stored(m['use'], L) if m.get('use') else None
                o = run_herald(j['ds'], j['law'], seed, learner=L, hp=hp, data=(X, y), delays=(D, info), base_P=bP,
                               trace=m.get('trace', 0), S_error=survival_error(m['S_error'], K, seed, info) if m.get('S_error') else None,
                               amax_mult=m.get('amax', 4.0), only_correct=m.get('only_correct', False), wrong_share=m.get('wrong_share', 0.0))
                pred = o['pred']; stored[m['name']] = o['Pbase']
                if m.get('keep'):
                    save['Pbase'] = o['Pbase']
                save['pred_e'] = o['pred_e'].astype(np.int16)
                r = o['released']
                if r.any():
                    save.update(rel_time=np.where(r, o['rel_time'], -1), rel_label=o['rel_label'])
                    rec.update(rel=float(r.mean()), prec=float((o['rel_label'][r] == y[r]).mean()), n_corr=int(o['n_corr']))
                rec['experts'] = [float((o['pred_e'][:, e] == y).mean()) for e in range(o['pred_e'].shape[1])]
                save['S_final'] = np.asarray(o['S_final'], dtype=np.float32); save['edges'] = o['edges']
                for k, v in o['trace'].items():
                    if len(v):
                        save['tr_' + k] = v
                if j.get('real'):
                    save['P'] = o['P'].astype(np.float32)
            else:                                    # delay strategies and the reference with immediate labels
                o = run(j['ds'], j['law'], seed, learner=L, strategy=kind, data=(X, y), delays=(D, info),
                        record_P=bool(j.get('real')))
                pred = o['pred']
                if j.get('real'):
                    save['P'] = o['P'].astype(np.float32)
            q = metrics(y, pred, K)
            save['pred'] = pred.astype(np.int16)
            np.savez_compressed(f"{out}/runs/{key}__{m['name']}.npz", **save)
            rec = dict(ds=j['ds'], law=j['law'], seed=seed, name=m['name'], T=len(y), K=K, **q, **rec,
                       time=round(time.time() - t0, 2), within_share=info.get('within_share'))
            with open(summ, 'a') as fh:
                fh.write(json.dumps(rec) + '\n')
        print(key, len(todo), f'{time.time() - t00:.0f}s', flush=True)


if __name__ == '__main__':
    main()
