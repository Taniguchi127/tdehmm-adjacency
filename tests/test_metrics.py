import numpy as np
from tdehmm_metrics import tinda, adjacency, surrogate, stats


def test_visits_and_expected_counts():
    la = np.array([0, 0, 1, 1, 1, 2, 0, 0, 2])
    v = adjacency.visits(la)
    assert v.tolist() == [0, 1, 2, 0, 2]
    C, E = adjacency.transition_counts(v, 3)
    assert C.sum() == len(v) - 1
    assert np.isclose(E[0, 2], 2 * 2 / 5)


def test_adjacency_sign():
    # transitions only between neighbors on a line of states; distance grows along the line
    la = np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 2, 1, 0, 1, 2, 3] * 20)
    D = np.abs(np.subtract.outer(np.arange(4), np.arange(4))).astype(float)
    assert adjacency.adjacency_strength(la, D) > 0.5


def test_surrogate_keeps_counts_and_no_repeats():
    rng = np.random.default_rng(0)
    v = adjacency.visits(rng.integers(0, 5, 400))
    for w in surrogate.swap_chain(v, 5, burn=20, thin=5):
        assert not (w[:-1] == w[1:]).any()
        assert (np.bincount(w, minlength=5) == np.bincount(v, minlength=5)).all()


def test_tinda_forward_cycle():
    la = np.repeat(np.tile(np.arange(4), 50), 5)          # 0 -> 1 -> 2 -> 3 -> 0 ...
    A = tinda.asym_matrix(la, 4)
    assert A[0, 1] > 0 and A[0, 3] < 0


def test_rank_biserial_and_fdr():
    r, _ = stats.rank_biserial([3, 4, 5], [0, 1, 2])
    assert r == 1
    assert np.allclose(stats.fdr_bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])
