"""Run all metrics on synthetic data (no EEG needed).

A 5-state sequence that tends to move around the cycle 0 -> 1 -> 2 -> 3 -> 4 -> 0 is generated for 20 "recordings".
Channel power is higher in the later states, so that neighboring states in the cycle have similar power.
"""
import numpy as np
from tdehmm_metrics import tinda, cycles, power, adjacency, surrogate, stats

rng = np.random.default_rng(1)
K, fs, n_rec, T, n_ch = 5, 250, 20, 250 * 60, 19


def simulate(p_forward):
    la, s = [], 0
    while len(la) < T:
        la += [s] * int(rng.integers(10, 30))                    # visit of 40-120 ms
        s = (s + 1) % K if rng.random() < p_forward else int(rng.choice([k for k in range(K) if k != s]))
    return np.array(la[:T])


groups = np.r_[np.zeros(n_rec // 2), np.ones(n_rec // 2)]        # 0 = HC-like, 1 = SZ-like (weaker cycle)
labs = [simulate(0.8 if g == 0 else 0.5) for g in groups]

# state power: Gamma is one-hot here; power rises with the state index plus channel noise
W_all = np.stack([power.state_power(
    np.exp(np.eye(K)[la] @ np.linspace(0, 1, K)[:, None] + 0.3 * rng.standard_normal((T, n_ch))),
    np.eye(K)[la].T) for la in labs])
D = power.euclidean_distance(power.template(W_all))

A = np.nanmean([tinda.asym_matrix(la, K) for la in labs], 0)
order, S = cycles.best_order(A, K)
cs = cycles.cycle_strength(labs, K, order)
lt = np.nanmean([cycles.state_metrics([la], K, fs)[1].ravel() for la in labs])
cr, _ = cycles.cycle_rate(labs, K, order, fs, lt)
adj = np.array([adjacency.adjacency_strength(la, D) for la in labs])
obs, surr = surrogate.surrogate_adjacency(labs[0], D, n_surr=20, burn=50, thin=10)

print('cycle order', order, 'group cycle strength', round(S, 3))
for name, x in [('cycle strength', cs), ('cycle rate (Hz)', cr), ('adjacency strength', adj)]:
    r, p = stats.rank_biserial(x[groups == 1], x[groups == 0])
    print(f'{name:20s} HC {np.nanmedian(x[groups == 0]):.3f}  SZ-like {np.nanmedian(x[groups == 1]):.3f}  r = {r:.2f}, P = {p:.3g}')
print(f'recording 1: observed adjacency {obs:.3f}, surrogate mean {surr.mean():.3f}')
