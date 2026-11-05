"""Test-grid driver. Each job: dict(ds, regime, seed, name, kind, learner, hp, delay_kw).
Saves per-run predictions to <outdir>/runs/<key>.npz and one json line per run to <outdir>/summary.jsonl.
Usage: python grid_run.py <jobs.json> <outdir> <worker_id> <n_workers>"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runner import run, metrics, DATA, run_river_naive
from herald import run_herald


def load_real(ds):
    z = np.load(os.path.join(DATA, ds + '.npz'))
    X, y, D = z['X'].astype(np.float64), z['y'].astype(np.int64), z['D'].astype(np.int64)
    info = {'regime': 'real', 'M': float(12 * z['inst_per_month'])}
    return (X, y), (D, info)


def key_of(j):
    return f"{j['ds']}__{j['regime']}__s{j['seed']}__{j['name']}"


def main():
    jobs = json.load(open(sys.argv[1])); outdir = sys.argv[2]
    wid, nw = int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(os.path.join(outdir, 'runs'), exist_ok=True)
    for i, j in enumerate(jobs):
        if i % nw != wid:
            continue
        key = key_of(j)
        f = os.path.join(outdir, 'runs', key + '.npz')
        if os.path.exists(f):
            continue
        t0 = time.time()
        kw = {}
        if j['regime'] == 'real':
            kw['data'], kw['delays'] = load_real(j['ds'])
        rec_P = j['regime'] == 'real'
        try:
            if j['kind'] == 'herald':
                o = run_herald(j['ds'], j['regime'], j['seed'], learner=j['learner'], hp=j.get('hp'),
                               delay_kw=j.get('delay_kw'), log=rec_P, **kw)
            elif j['kind'] == 'river':
                o = run_river_naive(j['ds'], j['regime'], j['seed'], model=j['learner'], delay_kw=j.get('delay_kw'),
                                    record_P=rec_P, **kw)
            else:
                o = run(j['ds'], j['regime'], j['seed'], learner=j['learner'], strategy=j['kind'], hp=j.get('hp'),
                        delay_kw=j.get('delay_kw'), record_P=rec_P, **kw)
        except Exception as e:
            print('FAILED', key, repr(e), flush=True)
            continue
        m = metrics(o['y'], o['pred'], o['K'])
        save = dict(pred=o['pred'].astype(np.int16))
        rec = dict(key=key, ds=j['ds'], regime=j['regime'], seed=j['seed'], name=j['name'], T=int(o['T']),
                   K=int(o['K']), **m, time=time.time() - t0)
        if 'pred_alt' in o:
            save['pred_alt'] = o['pred_alt'].astype(np.int16)
            rec['alt'] = metrics(o['y'], o['pred_alt'], o['K'])
        if 'pred_e' in o:
            save['pred_e'] = o['pred_e'].astype(np.int16)
            rec['experts'] = [float((o['pred_e'][:, e] == o['y']).mean()) for e in range(o['pred_e'].shape[1])]
            rec['w_final'] = [float(v) for v in np.ravel(o['w'])]
        if 'released' in o:
            r = o['released']
            save['rel_time'] = np.where(r, o['rel_time'], -1).astype(np.int64)
            save['rel_label'] = o['rel_label'].astype(np.int16)
            rec['rel'] = float(r.mean())
            rec['prec'] = float((o['rel_label'][r] == o['y'][r]).mean()) if r.any() else None
        if 'S_final' in o:
            save['S_final'] = np.asarray(o['S_final'], dtype=np.float32); save['edges'] = o['edges']
        if rec_P:
            if 'P' in o and o['P'] is not None:
                save['P'] = o['P'].astype(np.float32)
            if o.get('LPb') is not None:
                save['LPb'] = o['LPb'].astype(np.float32)
        np.savez_compressed(f, **save)
        with open(os.path.join(outdir, 'summary.jsonl'), 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(key, '%.4f' % m['acc'], '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
