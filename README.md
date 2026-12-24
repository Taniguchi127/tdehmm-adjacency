# tdehmm-adjacency

Code to compute the state-dynamics measures of a time-delay embedded hidden Markov model (TDE-HMM) of resting EEG
used in our manuscript on schizophrenia (manuscript in preparation):

- **cycle strength** and **cycle order** from TINDA (van Es et al., *Nat Neurosci* 2025)
- **cycle rate** from a second-level Poisson HMM (van Es et al., 2025)
- **state power**: Gamma-weighted β (13–30 Hz), γ (30–45 Hz) or 1–45 Hz envelope power at each electrode
- **adjacency strength**: whether direct transitions between states favor state pairs with similar power
- **visit-order surrogates** for adjacency strength

No participant data are included. The EEG and clinical data are available from the corresponding author on reasonable
request, subject to approval by the ethics committees.

## Installation

```bash
git clone https://github.com/Taniguchi127/tdehmm-adjacency.git
cd tdehmm-adjacency
pip install -r requirements.txt
python examples/demo_synthetic.py      # all measures on synthetic data
```

The TDE-HMM itself is fitted in MATLAB with the HMM-MAR toolbox (https://github.com/OHBA-analysis/HMM-MAR).

## Pipeline

| Step | Code | Settings in the paper |
|---|---|---|
| 1. Fit the TDE-HMM | `matlab/train_tdehmm.m` | K = 5, embedded lags -7 to 7 at 250 Hz (±28 ms), 38 principal components, full covariance, 150 cycles, 10 seeds, fit with the lowest free energy kept |
| 2. State sequence | `vpath` of the fit (Viterbi path) | one sequence per recording (`T_trim` samples) |
| 3. Cycle order and cycle strength | `cycles.best_order`, `cycles.cycle_strength` | order from the group-mean TINDA matrix |
| 4. Cycle rate | `cycles.cycle_rate` | window = mean visit duration over all states and recordings |
| 5. State power | `power.envelope_power`, `power.state_power` | 2nd-order Butterworth band-pass (zero phase), squared Hilbert envelope, 7 samples trimmed at each end, states with summed Gamma ≤ 10 excluded |
| 6. Templates and distances | `power.template`, `power.euclidean_distance` | log state power averaged over recordings minus the mean over states |
| 7. Adjacency strength | `adjacency.adjacency_strength` | see below |
| 8. Surrogates | `surrogate.surrogate_adjacency`, `c/swap_mcmc.c` | 1,000 surrogates per recording |

### Adjacency strength

For each recording:

1. Collapse consecutive identical states into visits.
2. Count transitions between visits, `C[i, j]`.
3. Compute the expected count from the number of visits, `E[i, j] = N_i N_j / N`.
4. Over the 20 off-diagonal pairs with `E > 0`, adjacency strength = −Spearman ρ between the template distance `D[i, j]` and `C[i, j] / E[i, j]`.

Higher values mean that more direct transitions than expected occur between states with similar power.

## Reproducibility check

We checked these functions against the values used in the paper (discovery cohort, 329 recordings):

| Measure | Max. absolute difference |
|---|---|
| Cycle strength | < 1e-15 |
| Cycle rate | < 1e-15 |
| Adjacency strength (β, γ, 1–45 Hz) | < 1e-15 |
| State power | 0 |

The Python surrogate sampler uses a different random number generator from the C code, so individual surrogate values differ.
The distribution they sample from is the same.

## Tests

```bash
python -m pytest tests
```

## License

MIT
