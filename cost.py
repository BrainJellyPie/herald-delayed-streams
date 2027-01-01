"""Processing time and memory per method. One method at a time, labels delayed as in R1, first N instances of each stream.
Usage: python cost.py <out.json> <N>"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner, jpype
from runner import load, RiverBase
from herald import run_herald
from herald_config import FINAL
from delays import make_delays, scale_M
from test_results import TEST
import herald
OUT, N = sys.argv[1], int(sys.argv[2])
KEEP = []


class Tracked(runner.Base):
    def __init__(self, *a):
        super().__init__(*a); KEEP.append(self)


def model_bytes():
    """size of all objects of the learner in memory"""
    A = jpype.JClass('sizeof.agent.SizeOfAgent'); tot = 0
    for b in KEEP:
        m = b.m.moa_learner
        tot += int(A.fullSizeOf(m))
    return tot


def state_bytes(D, T, d, K, M, J=10):
    """memory of HERALD beside the learner: features, neighbor lists, targets and posteriors of the births in the window and of
    the pending instances, predictions and posteriors of the last M births, and the counts of the tracker"""
    A = np.arange(T) + D; t = np.arange(T); pend = np.searchsorted(np.sort(A), t, side='right'); pend = t + 1 - pend
    p = pend[T // 5:].mean(); W = M
    return (W + p) * 4 * d + (W + p) * (8 * J + 4 * K) + p * (4 * K + 8) + M * (8 * K + 8) + 40 * (K + 1) * 8 * 2


def naive(L, X, y, K, D, seed):
    T = len(y); A = np.arange(T) + D; order = np.argsort(A, kind='stable'); As = A[order]; p = 0
    m = (RiverBase if L == 'AMF' else Tracked)(L, X, y, K, seed); acc = 0
    t0 = time.perf_counter()
    for t in range(T):
        acc += int(np.argmax(m.proba(t)) == y[t])
        while p < T and As[p] == t:
            s = order[p]; p += 1; m.train(s, int(y[s]))
    return time.perf_counter() - t0


rows = json.load(open(OUT)) if os.path.exists(OUT) else []
done = {(r['ds'], r['name']) for r in rows}
herald.Base = Tracked
S = [('NB', 'n', 'NB'), ('HT', 'n', 'HT'), ('kNN', 'n', 'KNN'), ('ARF', 'n', 'ARF'), ('SRP', 'n', 'SRP'), ('AMF', 'n', 'AMF'),
     ('HERALD[NB]', 'h', 'NB'), ('HERALD[HT]', 'h', 'HT'), ('HERALD', 'h', 'ARF')]
for ds in TEST:
    X, y = load(ds); T0 = len(y); M = scale_M(T0); K = int(y.max()) + 1
    D, info = make_delays(y, K, 'R1', 1, X=X); n = min(N, T0); X, y, D = X[:n], y[:n], D[:n]; info = dict(info, M=M)
    naive('HT', X[:500], y[:500], K, D[:500], 1); KEEP.clear()        # start-up of the library
    for name, kind, L in S:
        if (ds, name) in done:
            continue
        KEEP.clear()
        if kind == 'n':
            sec = naive(L, X, y, K, D, 1)
        else:
            t0 = time.perf_counter(); run_herald(ds, 'R1', 1, learner=L, hp=dict(FINAL), data=(X, y), delays=(D, info)); sec = time.perf_counter() - t0
        r = dict(ds=ds, name=name, n=n, sec=sec, model=model_bytes() if KEEP else None,
                 state=float(state_bytes(D, n, X.shape[1], K, M)) if kind == 'h' else 0.0)
        rows.append(r); json.dump(rows, open(OUT, 'w')); print(ds, name, f'{1000 * sec / n:.3f} ms per instance', r['model'], round(r['state']), flush=True)
