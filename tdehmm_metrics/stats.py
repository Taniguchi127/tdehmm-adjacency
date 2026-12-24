"""Group comparison statistics used in the paper."""
import numpy as np
from scipy import stats


def rank_biserial(x_sz, x_hc):
    """Rank-biserial correlation of a two-sided Mann-Whitney U test (positive = higher in SZ than in HC) and P."""
    x_sz, x_hc = np.asarray(x_sz), np.asarray(x_hc)
    u, p = stats.mannwhitneyu(x_sz, x_hc, alternative='two-sided')
    return 2 * u / (len(x_sz) * len(x_hc)) - 1, p


def bootstrap_ci(x_sz, x_hc, n_boot=10000, seed=0):
    """Percentile bootstrap 95% CI of the rank-biserial correlation (resampling within groups)."""
    rng = np.random.default_rng(seed)
    x_sz, x_hc = np.asarray(x_sz), np.asarray(x_hc)
    r = [rank_biserial(rng.choice(x_sz, len(x_sz)), rng.choice(x_hc, len(x_hc)))[0] for _ in range(n_boot)]
    return np.percentile(r, [2.5, 97.5])


def fdr_bh(p):
    """Benjamini-Hochberg q values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out
