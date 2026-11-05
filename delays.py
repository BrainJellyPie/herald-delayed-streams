"""Label-delay generators (class-conditional and controls) and the online class-conditional survival estimator.

Delay of instance t: its label becomes available at time t + D_t (D_t >= 1, integer, instance-time units).
Regimes:
  R0  control      : one lognormal law for every class (no class information in the delay)
  R1  class-hetero : lognormal laws whose means are geometric between 0.1M and M, random class order per seed
  R2  horizon      : one random 'no-event' class revealed at the horizon H=M (+U[0,0.1]H); every other class
                     revealed at an exponential event time with mean geometric in [0.05M, 0.3M], truncated below H
Robustness regimes: R3 feature-dependent delays (R1 times exp(beta * z(x))); R4 R1 with the class-to-law
assignment re-drawn at T/2 (drifting delay laws).
M = 3000 * min(1, T / 50000) * scale."""
import numpy as np

SIG = 0.5


def scale_M(T, scale=1.0):
    return 3000.0 * min(1.0, T / 50000.0) * scale


def _lognormal(rng, mean, size, sig=SIG):
    m = np.log(mean) - 0.5 * sig ** 2
    return rng.lognormal(m, sig, size)


def class_means(K, rng, lo, hi):
    order = rng.permutation(K)
    if K == 1:
        return np.array([hi])
    g = lo * (hi / lo) ** (np.arange(K) / (K - 1))
    return g[order]


def make_delays(y, K, regime, seed, X=None, scale=1.0, ratio=10.0, sig=SIG, beta=0.5):
    """Return integer delays D (>=1) and a dict describing the law. y: int labels."""
    T = len(y)
    rs = {'R0': 11, 'R1': 13, 'R2': 17, 'R3': 19, 'R4': 23}.get(regime, 29)
    rng = np.random.default_rng(seed * 7919 + rs)
    M = scale_M(T, scale)
    info = {'regime': regime, 'M': M}
    if regime == 'R0':
        mu = np.full(K, M / np.sqrt(ratio))
        D = _lognormal(rng, mu[y], T, sig)
        info['mu'] = mu
    elif regime in ('R1', 'R3', 'R4'):
        mu = class_means(K, rng, M / ratio, M)
        D = _lognormal(rng, mu[y], T, sig)
        info['mu'] = mu
        if regime == 'R3':
            assert X is not None
            w = rng.normal(size=X.shape[1])
            z = X[:1000] @ w
            zz = (X @ w - z.mean()) / (z.std() + 1e-9)
            zz = np.clip(zz, -3, 3)
            D = D * np.exp(beta * zz)
            info['beta'] = beta
        if regime == 'R4':
            mu2 = class_means(K, rng, M / ratio, M)
            h = T // 2
            D[h:] = _lognormal(rng, mu2[y[h:]], T - h, sig)
            info['mu2'] = mu2
    elif regime == 'R2':
        null = int(rng.integers(K))
        H = M
        mu = class_means(K, rng, 0.05 * M, 0.3 * M)
        mu[null] = H
        D = np.empty(T)
        ev = y != null
        D[~ev] = H * (1 + 0.1 * rng.random((~ev).sum()))
        e = rng.exponential(mu[y[ev]])
        bad = e >= 0.95 * H
        while bad.any():
            e[bad] = rng.exponential(mu[y[ev]][bad]); bad = e >= 0.95 * H
        D[ev] = e
        info.update(mu=mu, null=null, H=H)
    else:
        raise ValueError(regime)
    D = np.maximum(1, np.ceil(D)).astype(np.int64)
    return D, info


class SurvivalTracker:
    """Online, label-free-at-prediction estimate of the class-conditional delay survival S_k(a) = P(D > a | y = k).

    Discrete-age competing-risks (Aalen-Johansen type) estimator on a geometric age grid. Each instance is one
    'subject'; the event is the arrival of its label and the event type is its class. Censoring is by the
    current time. Exponential forgetting over calendar time tracks drifting delay laws. Cause-specific hazards
    are shrunk towards proportional hazards (identical class laws) with alpha pseudo-subjects per bin, so the
    estimate is uninformative until arrivals show a class difference."""

    def __init__(self, K, a_max, n_bins=40, tau=None, alpha=5.0):
        self.K = K
        e = np.unique(np.round(np.geomspace(1, a_max, n_bins + 1)).astype(np.int64))
        self.edges = e                      # bin b = [e_b, e_{b+1})
        self.B = len(e) - 1
        self.R = np.zeros(self.B)           # subjects that completed bin b (event in b or survived it)
        self.E = np.zeros((K, self.B))      # events of class k in bin b
        self.g = 1.0 if tau is None else np.exp(-1.0 / tau)
        self.alpha = alpha
        self.t_last = 0

    def _decay(self, t):
        if self.g < 1.0 and t > self.t_last:
            f = self.g ** (t - self.t_last)
            self.R *= f; self.E *= f
        self.t_last = t

    def bin_of(self, a):
        return np.clip(np.searchsorted(self.edges, a, side='right') - 1, 0, self.B - 1)

    def arrive(self, t, ages, classes):
        """labels of instances with the given ages (= delays) and classes arrived at time t"""
        self._decay(t)
        if len(ages):
            b = self.bin_of(np.asarray(ages))
            np.add.at(self.R, b, 1.0)
            np.add.at(self.E, (np.asarray(classes), b), 1.0)

    def survive(self, t, arrived_before_t):
        """arrived_before_t: callable s -> bool array (label of s arrived strictly before t)."""
        self._decay(t)
        s = t - self.edges[1:]
        ok = s >= 0
        if not ok.any():
            return
        bs = np.nonzero(ok)[0]
        surv = ~arrived_before_t(s[bs])
        np.add.at(self.R, bs[surv], 1.0)

    def curves(self):
        """Return class-conditional survival at bin ends S_end[k, b] = P(D >= e_{b+1} | k) and the grid."""
        R, E = self.R, self.E
        Etot = E.sum(0)
        tot = Etot.sum()
        pi = (E.sum(1) + 1e-9) / (tot + 1e-9 * self.K)
        hpool = np.where(R > 0, Etot / np.maximum(R, 1e-12), 0.0)
        a = self.alpha
        hk = (E + a * pi[:, None] * hpool[None, :]) / (R[None, :] + a)
        h = np.clip(hk.sum(0), 0, 1)
        S_start = np.concatenate([[1.0], np.cumprod(1 - h)[:-1]])
        cif = np.cumsum(S_start[None, :] * hk, 1)
        last = cif[:, -1:] + 1e-12
        S_end = np.clip(1.0 - cif / last, 0.0, 1.0)
        return S_end

    def S_at(self, ages, S_end=None):
        """S_k(a) for each age (n,) -> (n, K); linear interpolation inside a bin."""
        if S_end is None:
            S_end = self.curves()
        ages = np.asarray(ages, dtype=np.float64)
        b = self.bin_of(ages)
        lo = self.edges[b]; hi = self.edges[b + 1]
        frac = np.clip((ages - lo) / np.maximum(hi - lo, 1), 0, 1)
        S_beg = np.where(b[None, :] > 0, S_end[:, np.maximum(b - 1, 0)], 1.0)
        S = S_beg + frac[None, :] * (S_end[:, b] - S_beg)
        return S.T
