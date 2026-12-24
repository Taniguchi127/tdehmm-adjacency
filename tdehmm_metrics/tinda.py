"""TINDA (temporal interval network density analysis) of a state sequence, as in van Es et al. (2025).

For each anchor state, every interval between two consecutive visits to the anchor is split into a first and a second half.
The asymmetry for state j is the mean fractional occupancy of j in the first half minus that in the second half.
"""
import numpy as np

MIN_INTERVAL = 2   # intervals shorter than this (samples) are skipped


def segment_labels(labels):
    """labels (T,) int -> (segment labels, segment starts, segment durations)."""
    labels = np.asarray(labels)
    change = np.where(np.diff(labels) != 0)[0]
    starts = np.concatenate([[0], change + 1])
    ends = np.concatenate([change + 1, [len(labels)]])
    return labels[starts], starts, ends - starts


def asym_matrix(labels, K, min_interval=MIN_INTERVAL):
    """K x K asymmetry matrix (anchor x state); the diagonal is NaN."""
    labels = np.asarray(labels)
    T = len(labels)
    cs = np.zeros((K, T + 1))
    for j in range(K):
        cs[j, 1:] = np.cumsum(labels == j)
    A = np.full((K, K), np.nan)
    for anchor in range(K):
        d = np.diff(np.concatenate([[False], labels == anchor, [False]]).astype(int))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
        if len(starts) < 2:
            continue
        s, e = ends[:-1] + 1, starts[1:] - 1
        ok = (e >= s) & ((e - s + 1) >= min_interval)
        s, e = s[ok], e[ok]
        h = (e - s + 1) // 2
        ok = h >= 1
        s, e, h = s[ok], e[ok], h[ok]
        if len(s) == 0:
            continue
        first = (cs[:, s + h] - cs[:, s]) / h
        second = (cs[:, e + 1] - cs[:, e - h + 1]) / h
        A[anchor] = first.mean(1) - second.mean(1)
        A[anchor, anchor] = np.nan
    return A


def sin_matrix(K):
    """R[m, n] = sin(theta_m - theta_n) for states placed evenly on a circle."""
    q = np.linspace(0, 2 * np.pi, K + 1)[:-1]
    R = np.sin(q[:, None] - q[None, :])
    np.fill_diagonal(R, np.nan)
    return R


def cycle_statistic(A_ordered, R):
    """Cycle strength S of an asymmetry matrix whose rows and columns are in cycle order."""
    m = ~np.isnan(A_ordered) & ~np.isnan(R)
    return np.nan if not m.any() else -np.sum(A_ordered[m] * R[m]) / np.nansum(R ** 2)


def sliding_window_occupancy_counts(labels, K, window):
    """(T, K) number of samples of each state in a window of `window` samples centred on each time point."""
    labels = np.asarray(labels)
    T = len(labels)
    cs = np.zeros((K, T + 1), dtype=np.int64)
    for k in range(K):
        cs[k, 1:] = np.cumsum(labels == k)
    idx = np.arange(T)
    a = np.clip(idx - window // 2, 0, T)
    b = np.clip(idx - window // 2 + window, 0, T)
    return (cs[:, b] - cs[:, a]).T
