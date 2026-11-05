"""Statistics helpers: average ranks, Friedman, Nemenyi CD, one-sided Wilcoxon with Holm correction."""
import numpy as np
from scipy import stats


def avg_ranks(Mat):
    """Mat: (cells, methods), higher is better. Returns mean rank (1 = best) with ties averaged."""
    R = np.vstack([stats.rankdata(-row, method='average') for row in Mat])
    return R.mean(0), R


def friedman(Mat):
    if Mat.shape[1] < 3:
        return np.nan, np.nan
    s = stats.friedmanchisquare(*[Mat[:, j] for j in range(Mat.shape[1])])
    return float(s.statistic), float(s.pvalue)


def nemenyi_cd(k, n, alpha=0.05):
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    if k in q:
        qa = q[k]
    else:
        # studentized range quantile / sqrt(2) for infinite df
        qa = stats.studentized_range.ppf(1 - alpha, k, 1e6) / np.sqrt(2)
    return float(qa * np.sqrt(k * (k + 1) / (6.0 * n)))


def wilcoxon_greater(a, b):
    """one-sided H1: a > b (paired). zero_method='zsplit'."""
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method='zsplit', alternative='greater').pvalue)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def wtl(a, b, tie=0.005):
    d = np.asarray(a) - np.asarray(b)
    return int((d > tie).sum()), int((np.abs(d) <= tie).sum()), int((d < -tie).sum())


def boot_ci(x, n=10000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    bs = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
