"""Further delay laws for the sensitivity tests. All of them start from the class-specific regime R1.

Kinds
  reg      one of the regimes of delays.make_delays (R0, R1, R2, R3, R4) with its keyword arguments
  proj     feature-dependent: R1 delays times exp(beta * u(x)), u a standardized random projection of the features
  severity delays shrink with the distance of an instance from the typical input: times exp(-beta * v(x))
  opposite the feature effect has opposite signs in neighboring classes of the delay ranking: times exp(+-beta * u(x))
  reversed in a share phi of the feature space the order of the class mean delays is reversed
  tail     log-normal laws with the medians of R1 and a larger log-scale sigma, and labels that never arrive
  drift    the order of the class mean delays is reversed at T/2, within a transition of `width` delay scales
"""
import numpy as np
from delays import make_delays, scale_M, class_means, _lognormal, SIG

NEVER = 10 ** 8


def _u(X, rng):
    w = rng.normal(size=X.shape[1])
    z = X @ w
    return np.clip((z - z[:1000].mean()) / (z[:1000].std() + 1e-9), -3, 3)


def _v(X):
    m, s = X[:1000].mean(0), X[:1000].std(0)
    keep = s > 1e-9
    d = np.sqrt((((X[:, keep] - m[keep]) / s[keep]) ** 2).mean(1))
    return np.clip((d - d[:1000].mean()) / (d[:1000].std() + 1e-9), -3, 3)


def make(kind, X, y, K, seed, **kw):
    T = len(y)
    if kind == 'reg':
        kw = dict(kw); reg = kw.pop('regime')
        return make_delays(y, K, reg, seed, X=X, **kw)
    M = scale_M(T)
    rng = np.random.default_rng(seed * 7919 + 13)          # same class order as R1 of the same seed
    mu = class_means(K, rng, M / 10.0, M)
    D = _lognormal(rng, mu[y], T, SIG)                      # same base delays as R1 of the same seed
    r2 = np.random.default_rng(seed * 104729 + 7)
    info = {'regime': kind, 'M': M, 'mu': mu}
    rank = np.argsort(np.argsort(mu))
    if kind == 'proj':
        f = kw['beta'] * _u(X, r2); D = D * np.exp(f)
    elif kind == 'severity':
        f = -kw['beta'] * _v(X); D = D * np.exp(f)
    elif kind == 'opposite':
        sg = np.where(rank % 2 == 0, 1.0, -1.0)
        f = kw['beta'] * sg[y] * _u(X, r2); D = D * np.exp(f)
    elif kind == 'reversed':
        z = X @ r2.normal(size=X.shape[1])
        reg = z > np.quantile(z, 1 - kw['phi'])
        mu2 = 0.1 * M * M / mu
        f = np.where(reg, np.log(mu2[y] / mu[y]), 0.0); D = D * np.exp(f)
        info['share'] = float(reg.mean())
    elif kind == 'tail':
        sig = kw.get('sigma', SIG)
        if sig != SIG:
            med = np.log(mu) - 0.5 * SIG ** 2
            D = r2.lognormal(med[y], sig, T)
        q = np.zeros(K)
        if kw.get('never') == 'equal':
            q[:] = kw['q']
        elif kw.get('never') == 'class':
            q = kw['q'] * rank / max(K - 1, 1)
        D = np.where(r2.random(T) < q[y], NEVER, D)
        info.update(sigma=sig, q=q)
        f = None
    elif kind == 'drift':
        mu2 = 0.1 * M * M / mu
        w = max(kw['width'] * M, 1e-9)
        p = np.clip((np.arange(T) - T // 2) / w, 0, 1)
        if kw['width'] == 0:
            p = (np.arange(T) >= T // 2).astype(float)
        new = r2.random(T) < p
        D = np.where(new, D * mu2[y] / mu[y], D)
        info.update(mu2=mu2, width=kw['width'])
        f = None
    else:
        raise ValueError(kind)
    if f is not None:
        # share of the variance of log D inside a class that the features explain
        num = np.mean([np.var(f[y == k]) for k in range(K) if (y == k).sum() > 1])
        info['within_share'] = float(num / (num + SIG ** 2))
    D = np.maximum(1, np.ceil(D)).astype(np.int64)
    return D, info
