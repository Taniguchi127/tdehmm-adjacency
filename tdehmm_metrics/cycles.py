"""Cycle order, cycle strength and cycle rate (van Es et al., 2025; github.com/OHBA-analysis/Tinda)."""
import itertools
import numpy as np
from .tinda import asym_matrix, sin_matrix, cycle_statistic, sliding_window_occupancy_counts, segment_labels


def state_metrics(labels_list, K, fs):
    """Fractional occupancy, mean visit duration (ms) and visit rate (per s) of each state, per recording."""
    n = len(labels_list)
    FO, LT, OCC = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K))
    for i, la in enumerate(labels_list):
        seg, _, dur = segment_labels(la)
        for k in range(K):
            d = dur[seg == k]
            FO[i, k] = np.mean(np.asarray(la) == k)
            LT[i, k] = d.mean() * 1000 / fs if len(d) else 0
            OCC[i, k] = len(d) / (len(la) / fs)
    return FO, LT, OCC


def best_order(A_group, K):
    """Cycle order that maximizes cycle strength of the group-mean asymmetry matrix (exhaustive search, K <= 8)."""
    R = sin_matrix(K)
    best = (-np.inf, None)
    for p in itertools.permutations(range(1, K)):
        o = (0,) + p
        s = cycle_statistic(A_group[np.ix_(o, o)], R)
        if s > best[0]:
            best = (s, o)
    return list(best[1]), best[0]


def cycle_strength(labels_list, K, order):
    """Cycle strength of each recording for a fixed (group-level) cycle order."""
    R = sin_matrix(K)
    return np.array([cycle_statistic(asym_matrix(la, K)[np.ix_(order, order)], R) for la in labels_list])


# ---- cycle rate: second-level Poisson HMM with four meta states (van Es et al., 2025)
def _lambdas(order, K, K2, W, fo):
    ang = np.empty(K)
    for i, s in enumerate(order, start=1):
        ang[s] = (i + 2) / K * 2 * np.pi
    meta = np.pi / 2 - np.arange(K2) * 2 * np.pi / K2
    lam = fo[None, :] * (1 + np.cos(ang[None, :] - meta[:, None]) / np.sqrt(2))
    return W * lam / lam.sum(1, keepdims=True)


def _model(lam):
    from hmmlearn import hmm
    K2 = len(lam)
    P = np.eye(K2) + 0.01 * np.roll(np.eye(K2), 1, axis=1)
    m = hmm.PoissonHMM(n_components=K2, init_params='', params='')
    m.startprob_ = np.full(K2, 1 / K2)
    m.transmat_ = P / P.sum(1, keepdims=True)
    m.lambdas_ = lam
    return m


def _rate(seq, fs):
    d = np.diff(seq)
    K2 = seq.max() + 1
    fw = np.where((d == 1) | (d == -(K2 - 1)))[0]
    if len(fw) == 0:
        return np.nan
    a, b = seq[fw[0]], seq[fw[0] + 1]
    full = np.where((seq[:-1] == a) & (seq[1:] == b))[0]
    return np.nan if len(full) < 2 else 1 / np.mean(np.diff(full) / fs)


def cycle_rate(labels_list, K, order, fs, mean_visit_ms, fit=None, K2=4):
    """Cycle rate (Hz) of each recording.

    The features are the sliding-window occupancy counts of the K states (window = mean visit duration).
    The second-level Poisson HMM is not trained: its rates follow the cycle order and the group fractional occupancy.
    The first state of the cycle is chosen among the K rotations by the summed log likelihood over recordings.
    One cycle is the interval between repetitions of the first forward meta-state transition in the Viterbi-like
    (maximum posterior) sequence, and the cycle rate is the inverse of its mean.
    Returns (rates, (fo, rotation)); pass `fit` to reuse the fractional occupancy and rotation of another set of recordings.
    """
    W = max(int(round(mean_visit_ms / 1000 * fs)), 2)
    rev = [order[0]] + list(order[1:])[::-1]
    if fit is None:
        fo = np.mean([np.bincount(la, minlength=K) / len(la) for la in labels_list], 0)
        rots = list(range(K))
    else:
        fo, rots = fit[0], [fit[1]]
    lams = [_lambdas(list(np.roll(rev, r)), K, K2, W, fo) for r in rots]
    res = []
    for la in labels_list:
        X = sliding_window_occupancy_counts(la, K, W)
        out = []
        for lam in lams:
            ll, post = _model(lam).score_samples(X)
            out.append((ll, _rate(post.argmax(1), fs)))
        res.append(out)
    ll = np.array([[x[j][0] for j in range(len(rots))] for x in res]).sum(0)
    j = int(np.argmax(ll))
    return np.array([x[j][1] for x in res]), (fo, rots[j])
