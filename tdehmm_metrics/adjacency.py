"""Adjacency strength: how strongly direct transitions favor state pairs with similar power.

For one recording:
1. Collapse consecutive identical states into visits.
2. C[i, j] = number of transitions from a visit of state i to the next visit of state j.
3. E[i, j] = N_i N_j / N, where N_i is the number of visits to state i and N the total number of visits.
4. Over the off-diagonal pairs with E > 0, adjacency strength = -Spearman rho(D[i, j], C[i, j] / E[i, j]),
   where D is the distance between the state templates (power.euclidean_distance).
Higher values mean that more transitions than expected occur between states with similar power.
"""
import numpy as np
from scipy import stats


def visits(labels):
    """Sequence of visits (consecutive identical states collapsed)."""
    labels = np.asarray(labels)
    return labels[np.r_[True, labels[1:] != labels[:-1]]]


def transition_counts(v, K):
    """Observed (C) and expected (E) transition counts between visits."""
    C = np.zeros((K, K))
    np.add.at(C, (v[:-1], v[1:]), 1)
    N = np.bincount(v, minlength=K).astype(float)
    return C, np.outer(N, N) / len(v)


def adjacency_strength(labels, D):
    """Adjacency strength of one recording. labels: state sequence (e.g. Viterbi path); D: K x K template distance."""
    K = D.shape[0]
    C, E = transition_counts(visits(labels), K)
    m = ~np.eye(K, dtype=bool) & (E > 0)
    return -stats.spearmanr(D[m], C[m] / E[m])[0]


def observed_expected(labels_list, K):
    """Observed / expected transitions pooled over recordings (as plotted against distance in Fig. 2d)."""
    C, E = np.zeros((K, K)), np.zeros((K, K))
    for la in labels_list:
        c, e = transition_counts(visits(la), K)
        C += c
        E += e
    with np.errstate(invalid='ignore', divide='ignore'):
        return C / E
