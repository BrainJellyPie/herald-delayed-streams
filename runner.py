"""Prequential runner for streams with class-conditional label delays.

At time t the learner predicts y_t from x_t (no label of t is known), then the labels whose arrival time
t' = s + D_s equals t become available. A strategy decides what is used for training and when.

Strategies (all share the same base learner and the same delay draws):
  oracle  immediate labels (reference, not a baseline)
  naive   train each label when it arrives (records MLLS prior-corrected predictions too)
  herald  proposed: hazard-based early release of pending instances (censoring posterior, evidence gate)
  st      censoring-blind self-training with the same release/correction machinery (S ignored)
  dfm     same machinery with a parametric (exponential, per-class) delay model, Chapelle-style
  fn      fake 'no-event' label at birth, true event label on arrival (records FNC-calibrated predictions)
  fnw     fake negatives with FNW importance weights (Ktena et al., 2019)
  esdfm   elapsed-time sampling with importance weights (Yang et al., 2021)
  defer   duplicate real 'no-event' labels and delayed events with importance weights (Gu et al., 2021)
For the delayed-feedback family the 'no-event' class is the class with the longest estimated median delay
(from the same survival tracker), which matches its original binary setting in the horizon regime R2.
"""
import os, sys, time, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delays import SurvivalTracker, make_delays, scale_M

DATA = os.environ.get('HERALD_DATA', 'data/npz')
T_CAP = 30000

_JVM = {}


def load(ds):
    z = np.load(os.path.join(DATA, ds + '.npz'))
    X, y = z['X'].astype(np.float64), z['y'].astype(np.int64)
    if len(y) > T_CAP:
        X, y = X[:T_CAP], y[:T_CAP]
    _, y = np.unique(y, return_inverse=True)
    return X, y


def make_learner(name, sch, seed):
    import capymoa.classifier as C
    if name == 'NB':
        return C.NaiveBayes(schema=sch)
    if name == 'HT':
        return C.HoeffdingTree(schema=sch)
    if name == 'HAT':
        return C.HoeffdingAdaptiveTree(schema=sch, random_seed=seed)
    if name == 'EFDT':
        return C.EFDT(schema=sch)
    if name == 'ARF':
        return C.AdaptiveRandomForestClassifier(schema=sch, random_seed=seed, ensemble_size=10)
    if name == 'SRP':
        return C.StreamingRandomPatches(schema=sch, random_seed=seed, ensemble_size=10)
    if name == 'LB':
        return C.LeveragingBagging(schema=sch, random_seed=seed)
    if name == 'OAB':
        return C.OnlineAdwinBagging(schema=sch, random_seed=seed)
    if name == 'KNN':
        return C.KNN(schema=sch)
    if name == 'SAMkNN':
        return C.SAMkNN(schema=sch)
    if name == 'DWM':
        return C.DynamicWeightedMajority(schema=sch)
    if name == 'OzaBoost':
        return C.OzaBoost(schema=sch, random_seed=seed)
    raise ValueError(name)


class Base:
    """CapyMOA learner with weighted training and padded probabilities."""

    def __init__(self, name, X, y, K, seed):
        from capymoa.stream import Schema
        from capymoa.core import LabeledInstance
        # schema with all K classes declared up front
        self.sch = Schema.from_custom(features=[f'a{i}' for i in range(X.shape[1])] + ['class'], target='class',
                                      categories={'class': [str(k) for k in range(K)]}, name='s')
        self.LI = LabeledInstance
        self.X, self.K = X, K
        self.inst = [None] * len(X)
        self.m = make_learner(name, self.sch, seed)
        self.n_pred = 0; self.n_train = 0

    def _get(self, s, label):
        return self.LI.from_array(self.sch, self.X[s], int(label))

    def proba(self, s):
        self.n_pred += 1
        p = self.m.predict_proba(self._get(s, 0))
        out = np.zeros(self.K)
        if p is not None:
            p = np.asarray(p, dtype=np.float64)
            n = min(len(p), self.K)
            out[:n] = p[:n]
        out = np.where(np.isfinite(out), np.maximum(out, 0), 0)
        sm = out.sum()
        return out / sm if sm > 0 else np.full(self.K, 1.0 / self.K)

    def train(self, s, label, w=1.0):
        if w <= 0:
            return
        self.n_train += 1
        inst = self._get(s, label)
        if w != 1.0:
            inst.java_instance.setWeight(float(w))
        self.m.train(inst)


DEFAULT_HERALD = dict(tau=0.95, omega=0.5, dc=None, refresh=True, a_min=1, w_rel=1.0, w_corr=1.0)


def mlls_prior(P, prior_train, iters=30):
    """EM label-shift estimate of the current prior from unlabeled posteriors (Saerens et al., 2002)."""
    pt = prior_train.copy()
    pi = pt.copy()
    for _ in range(iters):
        Q = P * (pi / np.maximum(pt, 1e-6))[None, :]
        Q /= Q.sum(1, keepdims=True) + 1e-12
        new = Q.mean(0)
        if np.abs(new - pi).max() < 1e-6:
            pi = new; break
        pi = new
    return pi


def run(ds, regime, seed, learner='ARF', strategy='naive', hp=None, delay_kw=None, log_every=0,
        record_P=False, data=None, delays=None):
    """Returns dict with predictions and logs. data=(X,y) and delays=(D,info) override loading/generation."""
    t0 = time.time()
    X, y = data if data is not None else load(ds)
    T = len(y); K = int(y.max()) + 1
    if delays is None:
        D, info = make_delays(y, K, regime, seed, X=X, **(delay_kw or {}))
    else:
        D, info = delays
    if strategy == 'oracle':
        D = np.ones(T, dtype=np.int64)
    A = np.arange(T) + D                           # arrival time of the label of instance s
    order = np.argsort(A, kind='stable')
    As = A[order]
    ptr = 0
    hp = dict(DEFAULT_HERALD, **(hp or {}))
    M = info.get('M', scale_M(T))
    a_max = int(4 * M) + 10
    trk = SurvivalTracker(K, a_max, n_bins=40, tau=hp.get('trk_tau', 10 * M), alpha=hp.get('trk_alpha', 5.0))
    base = Base(learner, X, y, K, seed)
    pred = np.zeros(T, dtype=np.int16)
    pred_alt = np.zeros(T, dtype=np.int16) if strategy in ('naive', 'fn') else None
    Pbirth = np.zeros((T, K), dtype=np.float32)    # posterior at birth (and refreshed for pending instances)
    Prec = np.zeros((T, K), dtype=np.float32) if record_P else None   # birth posterior only (for AUROC)
    released = np.zeros(T, dtype=bool)
    rel_label = np.full(T, -1, dtype=np.int16)
    rel_time = np.full(T, -1, dtype=np.int64)
    fake_lab = np.full(T, -1, dtype=np.int16)     # delayed-feedback family: label inserted before arrival
    n_corr = 0
    dc = hp['dc'] or max(5, int(round(M / 300)))
    refresh_ages = set(int(dc * 2 ** j) for j in range(0, 30) if dc * 2 ** j < a_max)
    S_end = trk.curves()
    lo_pend = 0
    arr_count = np.zeros(K)                      # arrivals by class within a recent window (MLLS)
    recent_arr = []
    null_cls = -1
    ev_window = hp.get('es_e', None)
    dfm_rates = None
    mlls_ratio = np.ones(K)
    for t in range(T):
        # ---------------- predict ----------------
        p = base.proba(t)
        Pbirth[t] = p
        if record_P:
            Prec[t] = p
        pt = p
        if strategy == 'fn' and null_cls >= 0:
            # FNC calibration: b(k) = p(k)/(1+pe), b(null) = 1/(1+pe) -> p(k) = b(k)/b(null)
            bn = max(p[null_cls], 1e-6)
            q = p / bn
            q[null_cls] = 0.0
            pe = min(q.sum(), 1.0)
            q = q / max(q.sum(), 1e-12) * pe
            q[null_cls] = 1 - pe
            pred_alt[t] = int(np.argmax(q))
        if strategy == 'naive':
            pred_alt[t] = int(np.argmax(p * mlls_ratio))   # MLLS label-shift corrected prediction
        pred[t] = int(np.argmax(pt))
        if strategy == 'oracle':
            base.train(t, y[t]); continue
        # ---------------- delayed-feedback family: insert at birth ----------------
        if strategy in ('fn', 'fnw') and null_cls >= 0:
            w = 1.0
            if strategy == 'fnw':
                pe = 1 - p[null_cls]
                w = (1 - pe) * (1 + pe)
            base.train(t, null_cls, w); fake_lab[t] = null_cls
        # ---------------- arrivals at time t ----------------
        arr = []
        while ptr < T and As[ptr] == t:
            arr.append(order[ptr]); ptr += 1
        if arr:
            arr = np.array(arr)
            trk.arrive(t, t - arr, y[arr])
            for s in arr:
                ys = int(y[s])
                if strategy in ('herald', 'st', 'dfm'):
                    if released[s]:
                        if rel_label[s] != ys:
                            base.train(s, ys, hp['w_corr']); n_corr += 1
                    else:
                        base.train(s, ys)
                elif strategy in ('fn', 'fnw'):
                    if fake_lab[s] >= 0 and fake_lab[s] == ys:
                        continue
                    w = 1.0
                    if strategy == 'fnw':
                        pe = 1 - (Pbirth[s, null_cls] if null_cls >= 0 else 0.0)
                        w = 1 + pe
                    base.train(s, ys, w)
                elif strategy == 'esdfm':
                    # positives: weight 1+f_dp; negatives observed inside the window: (1+f_dp) f_rn;
                    # a 'no-event' label arriving after it was inserted at age e is not inserted again
                    if fake_lab[s] >= 0 and ys == fake_lab[s]:
                        continue
                    w = 1.0
                    if null_cls >= 0:
                        f = _fdp(Pbirth[s], null_cls, trk, S_end, ev_window)
                        if ys != null_cls:
                            w = 1.0 + f
                        else:
                            pn = Pbirth[s, null_cls]; w = (1 + f) * pn / max(pn + f, 1e-9)
                    base.train(s, ys, w)
                elif strategy == 'defer':
                    w = 1.0
                    if null_cls >= 0:
                        Z, wn = _defer_w(Pbirth[s], null_cls, trk, S_end, ev_window)
                        w = Z if ys != null_cls else wn
                    base.train(s, ys, w)
                else:  # naive
                    base.train(s, ys)
                    recent_arr.append(ys)
        # ---------------- survival bookkeeping ----------------
        trk.survive(t, lambda s: A[s] < t)
        if t % dc != 0:
            continue
        S_end = trk.curves()
        if strategy in ('fn', 'fnw', 'esdfm', 'defer'):
            null_cls = _slowest(S_end, trk) if trk.E.sum() > 50 else -1
            if ev_window is None:
                ev_window = max(1, int(hp.get('es_e_mult', 0.5) * M))
        # pending set (born <= t, label not yet arrived)
        while lo_pend < t and A[lo_pend] <= t:
            lo_pend += 1
        idx = np.arange(lo_pend, t + 1)
        idx = idx[A[idx] > t]
        if strategy == 'naive':
            # MLLS label-shift correction of the next dc predictions, from the last W unlabeled inputs
            W = int(min(2 * M, 2000))
            if len(recent_arr) > 200:
                ra = np.array(recent_arr[-W:])
                ptrn = np.bincount(ra, minlength=K) / len(ra)
                Pw = Pbirth[max(0, t - W + 1):t + 1].astype(np.float64)
                pi = mlls_prior(Pw, np.maximum(ptrn, 1e-3))
                mlls_ratio = pi / np.maximum(ptrn, 1e-3)
            continue
        if strategy == 'esdfm' and null_cls >= 0:
            # instances reaching elapsed age e without a label are inserted as 'no-event'
            s_e = t - ev_window
            cand = np.arange(max(0, s_e - dc + 1), s_e + 1)
            cand = cand[(cand >= 0) & (A[cand] > t) & (fake_lab[cand] < 0)]
            for s in cand:
                f = _fdp(Pbirth[s], null_cls, trk, S_end, ev_window)
                pn = Pbirth[s, null_cls]
                frn = pn / max(pn + f, 1e-9)
                base.train(s, null_cls, (1 + f) * frn); fake_lab[s] = null_cls
            continue
        if strategy == 'defer' and null_cls >= 0:
            w_age = ev_window
            s_e = t - w_age
            cand = np.arange(max(0, s_e - dc + 1), s_e + 1)
            cand = cand[(cand >= 0) & (A[cand] > t) & (fake_lab[cand] < 0)]
            for s in cand:
                Z, wn = _defer_w(Pbirth[s], null_cls, trk, S_end, w_age)
                base.train(s, null_cls, wn); fake_lab[s] = null_cls
            continue
        if strategy not in ('herald', 'st', 'dfm') or len(idx) == 0:
            continue
        idx = idx[~released[idx]]
        if len(idx) == 0:
            continue
        ages = t - idx
        if hp['refresh']:
            due = _due(ages, dc, refresh_ages)
            for s in idx[due]:
                Pbirth[s] = base.proba(s)
        P = Pbirth[idx].astype(np.float64)
        if strategy == 'st':
            Q = P
        elif strategy == 'dfm':
            if dfm_rates is None or t % (10 * dc) == 0:
                dfm_rates = _exp_rates(trk, S_end)
            S = np.exp(-ages[:, None] * dfm_rates[None, :])
            Q = P * S; Q /= Q.sum(1, keepdims=True) + 1e-300
        else:
            S = trk.S_at(ages, S_end)
            Q = P * S; Q /= Q.sum(1, keepdims=True) + 1e-300
        kst = Q.argmax(1)
        qm = Q[np.arange(len(idx)), kst]
        pk = P[np.arange(len(idx)), kst]
        r = (qm - pk) / np.maximum(1 - pk, 1e-9)
        ok = (qm >= hp['tau']) & (ages >= hp['a_min'])
        if strategy != 'st':
            ok &= r >= hp['omega']
        else:
            ok &= ages >= hp.get('st_age', 1)
        for j in np.nonzero(ok)[0]:
            s = idx[j]
            base.train(s, int(kst[j]), hp['w_rel'])
            released[s] = True; rel_label[s] = kst[j]; rel_time[s] = t
    if strategy == 'naive':
        pass
    out = dict(ds=ds, regime=regime, seed=seed, learner=learner, strategy=strategy, T=T, K=K,
               pred=pred, y=y, D=D, info={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()},
               time=time.time() - t0, n_pred=base.n_pred, n_train=base.n_train, n_corr=n_corr)
    if strategy in ('herald', 'st', 'dfm'):
        out.update(released=released, rel_label=rel_label, rel_time=rel_time)
        out['S_final'] = trk.curves(); out['edges'] = trk.edges
    if pred_alt is not None:
        out['pred_alt'] = pred_alt
    if record_P:
        out['P'] = Prec
    return out


def _due(ages, dc, refresh_ages):
    ra = np.array(sorted(refresh_ages))
    # an instance is refreshed when its age passed a refresh age within the last dc steps
    k = np.searchsorted(ra, ages, side='right')        # number of refresh ages <= age
    k2 = np.searchsorted(ra, ages - dc, side='right')
    return k > k2


def _slowest(S_end, trk):
    """class with the longest estimated median delay"""
    med = (S_end >= 0.5).sum(1)
    return int(np.argmax(med + 1e-3 * S_end.sum(1)))


def _fdp(p, null_cls, trk, S_end, e):
    S = trk.S_at(np.array([e]), S_end)[0]
    m = np.ones_like(S, dtype=bool); m[null_cls] = False
    return float((p[m] * S[m]).sum())


def _defer_w(p, null_cls, trk, S_end, w):
    S = trk.S_at(np.array([w]), S_end)[0]
    m = np.ones_like(S, dtype=bool); m[null_cls] = False
    pe_late = float((p[m] * S[m]).sum())
    pn = float(p[null_cls])
    Z = 1 + pn + pe_late
    wn = pn * Z / max(2 * pn + pe_late, 1e-9)
    return Z, wn


def _exp_rates(trk, S_end):
    """per-class exponential rate matched to the estimated class-conditional mean delay (DFM-style)"""
    e = trk.edges.astype(np.float64)
    widths = np.diff(e)
    S_beg = np.concatenate([np.ones((S_end.shape[0], 1)), S_end[:, :-1]], 1)
    mean = ((S_beg + S_end) / 2 * widths[None, :]).sum(1) + 1.0
    return 1.0 / np.maximum(mean, 1.0)


def metrics(y, pred, K):
    acc = float((pred == y).mean())
    rec = [float((pred[y == k] == k).mean()) for k in range(K) if (y == k).any()]
    bal = float(np.mean(rec))
    pe = float(sum((np.bincount(y, minlength=K) / len(y)) * (np.bincount(pred, minlength=K) / len(y))))
    kappa = (acc - pe) / max(1 - pe, 1e-9)
    return dict(acc=acc, bal=bal, kappa=kappa)


def run_river_naive(ds, regime, seed, model='AMF', data=None, delays=None, delay_kw=None, record_P=False):
    """Naive delayed training of a river learner (AMF: Mondrian forest with aggregation, Mourtada et al.)."""
    from river import forest
    t0 = time.time()
    X, y = data if data is not None else load(ds)
    T = len(y); K = int(y.max()) + 1
    if delays is None:
        D, info = make_delays(y, K, regime, seed, X=X, **(delay_kw or {}))
    else:
        D, info = delays
    A = np.arange(T) + D
    order = np.argsort(A, kind='stable'); As = A[order]; ptr = 0
    m = forest.AMFClassifier(n_estimators=10, use_aggregation=True, dirichlet=0.5, seed=seed)
    xs = [{j: float(v) for j, v in enumerate(X[i])} for i in range(T)]
    pred = np.zeros(T, dtype=np.int16)
    P = np.zeros((T, K), dtype=np.float32) if record_P else None
    for t in range(T):
        pr = m.predict_proba_one(xs[t]) if t > 0 else {}
        if pr:
            k = max(pr, key=pr.get); pred[t] = int(k)
            if record_P:
                for c, v in pr.items():
                    P[t, int(c)] = v
        while ptr < T and As[ptr] == t:
            s = order[ptr]; ptr += 1
            m.learn_one(xs[s], int(y[s]))
    out = dict(ds=ds, regime=regime, seed=seed, learner=model, strategy='naive', T=T, K=K, pred=pred, y=y, D=D,
               info={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()},
               time=time.time() - t0)
    if record_P:
        out['P'] = P
    return out


class RiverBase:
    """river learner with the Base interface (proba(s), train(s, label, w)). Weights are ignored (all are 1 in HERALD)."""

    def __init__(self, name, X, y, K, seed):
        from river import forest
        assert name == 'AMF'
        self.m = forest.AMFClassifier(n_estimators=10, use_aggregation=True, dirichlet=0.5, seed=seed)
        self.xs = [{j: float(v) for j, v in enumerate(X[i])} for i in range(len(X))]
        self.K = K; self.n_pred = 0; self.n_train = 0; self.started = False

    def proba(self, s):
        self.n_pred += 1
        out = np.zeros(self.K)
        if self.started:
            pr = self.m.predict_proba_one(self.xs[s])
            for c, v in pr.items():
                out[int(c)] = v
        sm = out.sum()
        return out / sm if sm > 0 else np.full(self.K, 1.0 / self.K)

    def train(self, s, label, w=1.0):
        if w <= 0:
            return
        self.n_train += 1; self.started = True
        self.m.learn_one(self.xs[s], int(label))
