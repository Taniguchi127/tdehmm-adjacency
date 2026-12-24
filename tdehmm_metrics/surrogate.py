"""Visit-order surrogates.

Each surrogate is a permutation of the visit sequence in which no state follows itself. The number of visits to each
state is unchanged, so E (adjacency.transition_counts) is the same as in the observed sequence and only the order of
visits differs. Sequences are drawn with a swap Markov chain: two positions are chosen uniformly and swapped if no
state then follows itself. The proposal is symmetric, so the chain samples uniformly from all such sequences.
In the paper: 2,000 x (number of visits) burn-in proposals, then one surrogate every 200 x (number of visits) proposals,
1,000 surrogates per recording. c/swap_mcmc.c is the C implementation used in the paper (same algorithm, faster).
"""
import numpy as np
from scipy import stats
from .adjacency import visits, transition_counts


def _bad(w, t):
    return 0 <= t < len(w) - 1 and w[t] == w[t + 1]


def swap_chain(v, n_surr, burn=2000, thin=200, seed=0):
    """Yield n_surr surrogate visit sequences (pure Python; slow for long recordings)."""
    rng = np.random.default_rng(seed)
    w = np.array(v, dtype=np.int64)
    n = len(w)

    def run(iters):
        for _ in range(iters):
            i, j = rng.integers(n), rng.integers(n)
            if w[i] == w[j]:
                continue
            w[i], w[j] = w[j], w[i]
            if _bad(w, i - 1) or _bad(w, i) or _bad(w, j - 1) or _bad(w, j):
                w[i], w[j] = w[j], w[i]
    run(burn * n)
    for _ in range(n_surr):
        run(thin * n)
        yield w.copy()


def surrogate_adjacency(labels, D, n_surr=1000, seed=0, **kw):
    """Observed adjacency strength and the surrogate values of one recording."""
    K = D.shape[0]
    v = visits(labels)
    C, E = transition_counts(v, K)
    m = ~np.eye(K, dtype=bool) & (E > 0)
    adj = lambda c: -stats.spearmanr(D[m], c[m] / E[m])[0]
    s = []
    for w in swap_chain(v, n_surr, seed=seed, **kw):
        c = np.zeros((K, K))
        np.add.at(c, (w[:-1], w[1:]), 1)
        s.append(adj(c))
    return adj(C), np.array(s)
