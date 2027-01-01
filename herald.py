"""HERALD: hazard-informed early release and label propagation under delays.

Components (all label-free at prediction time except for labels that have already arrived):
  1. SurvivalTracker: online competing-risks estimate of S_k(a) = P(D > a | y = k).
  2. Fresh expert (CLP): kNN over the most recent W births; revealed neighbours carry one-hot targets, pending
     neighbours carry censoring posteriors q_j(k) ~ phat_j(k) S_k(a_j), where phat_j is the kNN posterior of j
     from its own (past) neighbours. Pending targets are refreshed every dc steps (one Jacobi sweep).
  3. Arrival expert(s): any stream learner trained on arrived labels, plus pending instances whose censoring
     posterior (under the geometric mean of the experts) is decisive (evidence-gated release, corrected on arrival).
  4. Expert weighting (stack='ipw', the default setting): exponential weights on the accuracy of each expert over the
     revealed births of the last Wst instances, each weighted by 1/F_{y_j}(a_j) (inverse probability of having been
     revealed by its age). This removes the fast-class over-representation of revealed births only where the
     revelation probability is positive inside the window (it cannot recover a class that is never revealed within
     Wst, e.g. the no-event class of regime R2). Log-linear stacking variants ('censored', 'revealed', 'arrivals')
     are kept for the ablation only.
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delays import SurvivalTracker, make_delays, scale_M
from runner import Base, RiverBase, load, _due

DEF = dict(W_mult=1.0, kn=10, dc=None, use_S=True, stack='ipw', eta=50.0, ipw_floor=0.1, release=True, tau=0.95, omega=0.5,
           refresh=True, w_corr=1.0, l2=1e-2, fit_steps=8, lr=0.5, experts=('base', 'clp'), stack_W_mult=1.0,
           trk_tau_mult=10.0, trk_alpha=5.0, clp_S='est', release_P='poe')


def _logp(P):
    return np.log(np.clip(P, 1e-4, 1.0))


class Stacker:
    """log-linear pool with class biases, censored-likelihood fit by gradient ascent (warm-started)."""

    def __init__(self, E, K, l2=1e-2):
        self.w = np.full(E, 1.0 / E)
        self.b = np.zeros(K)
        self.l2 = l2

    def predict(self, LP):              # LP: (n, E, K)
        z = np.einsum('nek,e->nk', LP, self.w) + self.b[None, :]
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        return p

    def fit(self, LP, Y, S, steps=8, lr=0.5):
        """Y: (n, K) target indicator (one-hot for revealed; S row for pending already folded in via S).
        For revealed rows S is one-hot of y; for pending rows S is S_k(a). Loss = -mean log sum_k p_k S_k."""
        n = len(LP)
        if n == 0:
            return
        for _ in range(steps):
            p = self.predict(LP)
            ps = p * S
            den = ps.sum(1, keepdims=True) + 1e-300
            q = ps / den                      # posterior of the class given the observation
            g = q - p                          # d loglik / d z
            gw = np.einsum('nk,nek->e', g, LP) / n - self.l2 * (self.w - 1.0 / len(self.w))
            gb = g.mean(0) - self.l2 * self.b
            self.w += lr * gw
            self.b += lr * gb
            self.w = np.clip(self.w, 0.0, 3.0)


class StoredBase:
    """Arrival expert whose posteriors at birth were computed before; training does not change them."""

    def __init__(self, P):
        self.P = P; self.n_pred = 0; self.n_train = 0

    def proba(self, s):
        return self.P[s]

    def train(self, s, label, w=1.0):
        return


def run_herald(ds, regime, seed, learner='ARF', hp=None, delay_kw=None, data=None, delays=None, log=False,
               base_P=None, trace=0, S_error=None, amax_mult=4.0, only_correct=False, wrong_share=0.0):
    """base_P: stored posteriors (T, K) of the arrival expert. trace: record the state every `trace` blocks.
    S_error: function (ages, S_at) -> survival used by HERALD in place of the estimate.
    only_correct: early labels only where they agree with the true label. wrong_share: share of the early labels that are
    replaced by a random wrong class. amax_mult: largest age of the tracker in units of M."""
    t_start = time.time()
    hp = dict(DEF, **(hp or {}))
    X, y = data if data is not None else load(ds)
    T = len(y); K = int(y.max()) + 1
    if delays is None:
        D, info = make_delays(y, K, regime, seed, X=X, **(delay_kw or {}))
    else:
        D, info = delays
    A = np.arange(T) + D
    order = np.argsort(A, kind='stable'); As = A[order]; ptr = 0
    M = info.get('M', scale_M(T))
    dc = hp['dc'] or max(5, int(round(M / 300)))
    W = int(hp['W_mult'] * M)
    Wst = int(hp['stack_W_mult'] * M)
    kn = hp['kn']
    a_max = int(amax_mult * M) + 10
    trk = SurvivalTracker(K, a_max, n_bins=40, tau=hp['trk_tau_mult'] * M, alpha=hp['trk_alpha'])
    S_end = trk.curves()
    if hp['clp_S'] == 'true':
        srt = [np.sort(D[y == k]) for k in range(K)]
        def S_fun(a):
            return np.stack([1 - np.searchsorted(s, a, side='right') / max(len(s), 1) for s in srt], 1)
    else:
        def S_fun(a):
            if S_error is not None:
                return S_error(a, lambda aa: trk.S_at(aa, S_end))
            return trk.S_at(a, S_end)
    rng_w = np.random.default_rng(1000 + seed)
    TR = dict(t=[], S=[], est=[], est_plain=[], true_all=[], true_vis=[], w=[], n_rev=[], cov=[])
    use_base = 'base' in hp['experts']
    use_clp = 'clp' in hp['experts']
    lnames = learner.split('+') if use_base else []
    if base_P is not None:
        bases = [StoredBase(base_P)] if use_base else []
    else:
        bases = [(RiverBase if L == 'AMF' else Base)(L, X, y, K, seed) for L in lnames]
    nb = len(bases)
    # cumulative sums for the standardization with the inputs observed before each block
    csum = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(X, 0)])
    csq = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(X ** 2, 0)])
    nbr = np.zeros((T, kn), dtype=np.int64); nw = np.zeros((T, kn), dtype=np.float32)
    targ = np.zeros((T, K), dtype=np.float32)
    E = nb + int(use_clp)
    LPb = np.zeros((T, E, K), dtype=np.float32)       # expert log-probs at birth (out-of-sample)
    Pb_base = np.zeros((max(nb, 1), T, K), dtype=np.float32)
    st = Stacker(E, K, hp['l2'])
    wmix = np.full(E, 1.0 / E)
    loglin = hp['stack'] in ('censored', 'revealed', 'arrivals')

    def combine(LP):                      # LP: (n, E, K) log-probs
        if E == 1:
            return np.exp(LP[:, 0])
        if loglin:
            return st.predict(LP)
        Pm = np.einsum('nek,e->nk', np.exp(LP), wmix)
        return Pm / Pm.sum(1, keepdims=True)
    pred = np.zeros(T, dtype=np.int16)
    Pc = np.zeros((T, K), dtype=np.float32)
    Pb_birth = np.zeros((T, K), dtype=np.float64) if nb else None
    pred_e = np.zeros((T, E), dtype=np.int16)
    released = np.zeros(T, dtype=bool); rel_label = np.full(T, -1, dtype=np.int16)
    rel_time = np.full(T, -1, dtype=np.int64)
    refresh_ages = set(int(dc * 2 ** j) for j in range(0, 30) if dc * 2 ** j < a_max)
    n_corr = 0
    eyeK = np.eye(K, dtype=np.float32)
    lo_pend = 0
    W_log = []
    for t0 in range(0, T, dc):
        t1 = min(T, t0 + dc)
        lo = max(0, t0 - W)
        if use_clp and t0 - lo >= kn:
            m_ = csum[t0] / t0; v_ = np.maximum(csq[t0] / t0 - m_ ** 2, 0); s_ = np.sqrt(v_) + 1e-9
            Q = ((X[t0:t1] - m_) / s_).astype(np.float32); R = ((X[lo:t0] - m_) / s_).astype(np.float32)
            d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ R.T + (R ** 2).sum(1)[None, :]
            ii = np.argpartition(d2, kn - 1, axis=1)[:, :kn]
            nbr[t0:t1] = ii + lo
            nw[t0:t1] = 1.0 / (np.sqrt(np.maximum(np.take_along_axis(d2, ii, 1), 0)) + 1e-3)
        for t in range(t0, t1):
            e = 0
            for bi, base in enumerate(bases):
                pbase = base.proba(t)
                Pb_base[bi, t] = pbase
                if bi == 0:
                    Pb_birth[t] = pbase
                LPb[t, e] = _logp(pbase); pred_e[t, e] = int(np.argmax(pbase)); e += 1
            if use_clp:
                if t - lo >= kn:
                    pc = (nw[t][:, None] * targ[nbr[t]]).sum(0)
                    sm = pc.sum()
                    pc = (pc + 0.02 * sm / K + 1e-6) / (1.02 * sm + K * 1e-6)
                else:
                    pc = np.full(K, 1.0 / K)
                LPb[t, e] = _logp(pc); pred_e[t, e] = int(np.argmax(pc)); e += 1
            p = combine(LPb[t][None].astype(np.float64))[0]
            Pc[t] = p
            pred[t] = int(np.argmax(p))
            # arrivals at t
            arr = []
            while ptr < T and As[ptr] == t:
                arr.append(order[ptr]); ptr += 1
            if arr:
                arr = np.array(arr)
                trk.arrive(t, t - arr, y[arr])
                targ[arr] = eyeK[y[arr]]
                for s in arr:
                    ys = int(y[s])
                    if released[s]:
                        if rel_label[s] != ys:
                            n_corr += 1
                            for base in bases:
                                base.train(s, ys, hp['w_corr'])
                    else:
                        for base in bases:
                            base.train(s, ys)
            trk.survive(t, lambda s: A[s] < t)
        t = t1 - 1
        S_end = trk.curves()
        # pending instances in the CLP window
        while lo_pend < t and A[lo_pend] <= t:
            lo_pend += 1
        plo = max(lo_pend, t - max(W, Wst, int(a_max)))
        idx = np.arange(plo, t + 1)
        idx = idx[A[idx] > t]
        Sp = S_fun(t - idx) if len(idx) else np.zeros((0, K))
        if not hp['use_S']:
            Sp = np.ones_like(Sp)
        if use_clp and len(idx):
            m = idx >= t - W
            ii = idx[m]
            if len(ii):
                ph = (nw[ii][:, :, None] * targ[nbr[ii]]).sum(1) + 1e-3
                ph /= ph.sum(1, keepdims=True)
                q = ph * Sp[m]
                q /= q.sum(1, keepdims=True) + 1e-300
                targ[ii] = q
        # stacking on the recent birth window (instances old enough to have an out-of-sample prediction)
        if E > 1 and hp['stack'] != 'fixed':
            j0 = max(0, t - Wst)
            jj = np.arange(j0, t + 1)
            rev = A[jj] <= t
            if hp['stack'] == 'censored':
                Sw = np.empty((len(jj), K))
                Sw[rev] = eyeK[y[jj[rev]]]
                if (~rev).any():
                    Sw[~rev] = S_fun(t - jj[~rev]) if hp['use_S'] else 1.0
                st.fit(LPb[jj].astype(np.float64), None, Sw, hp['fit_steps'], hp['lr'])
            elif hp['stack'] == 'revealed':       # biased: only arrived labels of the birth window
                jr = jj[rev]
                if len(jr):
                    st.fit(LPb[jr].astype(np.float64), None, eyeK[y[jr]].astype(np.float64), hp['fit_steps'], hp['lr'])
            elif hp['stack'] == 'arrivals':       # delayed-Hedge-like: the last Wst arrivals, any birth time
                jr = order[max(0, ptr - Wst):ptr]
                if len(jr):
                    st.fit(LPb[jr].astype(np.float64), None, eyeK[y[jr]].astype(np.float64), hp['fit_steps'], hp['lr'])
            elif hp['stack'] in ('ipw', 'ipw_off', 'arr_hedge', 'ideal'):
                # censoring-aware model weighting: inverse-probability-of-revelation weighted accuracy
                if hp['stack'] == 'arr_hedge':
                    jr = order[max(0, ptr - Wst):ptr]; wts = np.ones(len(jr))
                elif hp['stack'] == 'ideal':          # reference: accuracy on all recent births, with their true labels
                    jr = jj; wts = np.ones(len(jr))
                else:
                    jr = jj[rev]
                    if len(jr):
                        F = 1 - S_fun(t - jr)[np.arange(len(jr)), y[jr]]
                        wts = 1.0 / np.maximum(F, hp['ipw_floor'])
                        if hp['stack'] == 'ipw_off' or not hp['use_S']:
                            wts = np.ones(len(jr))
                if len(jr) >= 20:
                    corr = (LPb[jr].argmax(2) == y[jr][:, None]).astype(np.float64)
                    acc = (wts[:, None] * corr).sum(0) / wts.sum()
                    w = np.exp(hp['eta'] * (acc - acc.max())); wmix = w / w.sum()
            if trace and (t0 // dc) % trace == 0 and hp['stack'] in ('ipw', 'ipw_off') and len(jr) >= 20:
                hit = (LPb[jj].argmax(2) == y[jj][:, None]).astype(np.float64)
                vis = np.isin(y[jj], np.unique(y[jr]))
                TR['t'].append(t); TR['S'].append(S_end.astype(np.float32).copy())
                TR['est'].append(acc.copy()); TR['est_plain'].append(corr.mean(0))
                TR['true_all'].append(hit.mean(0)); TR['true_vis'].append(hit[vis].mean(0))
                TR['w'].append(wmix.copy()); TR['n_rev'].append(len(jr)); TR['cov'].append(vis.mean())
            if log and t0 % (50 * dc) == 0:
                W_log.append((t, wmix.copy() if not loglin else st.w.copy()))
        # evidence-gated release into the arrival learner
        if use_base and hp['release'] and len(idx):
            m = ~released[idx]
            ii = idx[m]; Si = Sp[m]
            if len(ii):
                ages = t - ii
                if hp['refresh']:
                    due = _due(ages, dc, refresh_ages)
                    for s in ii[due]:
                        for bi, base in enumerate(bases):
                            Pb_base[bi, s] = base.proba(s)        # refreshed posterior, kept apart from LPb
                LP = LPb[ii].astype(np.float64)
                for bi in range(nb):
                    LP[:, bi, :] = _logp(Pb_base[bi, ii])
                if use_clp:
                    LP[:, nb, :] = _logp(np.clip((nw[ii][:, :, None] * targ[nbr[ii]]).sum(1) + 1e-3, 0, None)
                                        / ((nw[ii][:, :, None] * targ[nbr[ii]]).sum(1) + 1e-3).sum(1, keepdims=True))
                if hp['release_P'] == 'poe' and E > 1:
                    P = np.exp(LP.mean(1)); P /= P.sum(1, keepdims=True)
                elif hp['release_P'] == 'base':
                    P = np.exp(LP[:, :nb].mean(1)); P /= P.sum(1, keepdims=True)
                else:
                    P = combine(LP)
                Qp = P * Si; Qp /= Qp.sum(1, keepdims=True) + 1e-300
                kst = Qp.argmax(1)
                ar = np.arange(len(ii))
                qm = Qp[ar, kst]; pk = P[ar, kst]
                r = (qm - pk) / np.maximum(1 - pk, 1e-9)
                ok = (qm >= hp['tau']) & (r >= hp['omega'])
                for j in np.nonzero(ok)[0]:
                    s = ii[j]; lab = int(kst[j])
                    if only_correct and lab != int(y[s]):
                        continue
                    if wrong_share > 0 and rng_w.random() < wrong_share:
                        lab = int((lab + rng_w.integers(1, K)) % K)
                    for base in bases:
                        base.train(s, lab)
                    released[s] = True; rel_label[s] = lab; rel_time[s] = t
    out = dict(ds=ds, regime=regime, seed=seed, learner=learner, strategy='herald', T=T, K=K, pred=pred,
               pred_e=pred_e, y=y, D=D, released=released, rel_label=rel_label, rel_time=rel_time,
               n_corr=n_corr, time=time.time() - t_start, w=(st.w.copy() if loglin else wmix.copy()), W_log=W_log,
               S_final=trk.curves(), edges=trk.edges, trace={k: np.array(v) for k, v in TR.items()},
               Pbase=Pb_birth, LPb=LPb if log else None, P=Pc,
               info={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()})
    return out
