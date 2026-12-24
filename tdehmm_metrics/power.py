"""Band-limited envelope power, Gamma-weighted state power and state templates."""
import numpy as np
from scipy import signal

BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}
TRIM = 7   # samples removed at each end so that the power matches the time points of the TDE-HMM (embedded lags -7 to 7)


def envelope_power(X, fs, band):
    """Squared Hilbert envelope (time x channels) of X (time x channels, the preprocessed TDE-HMM input).

    band: a name in BANDS (2nd-order Butterworth band-pass, zero phase with sosfiltfilt), a (low, high) tuple,
    or 'broad' for the unfiltered 1-45 Hz input. The 13-45 Hz maps in the paper (Fig. 2a, Supplementary Fig. 4a) use
    band=(13, 45), a direct 13-45 Hz band-pass with the same filter, not the sum of beta and gamma power.
    """
    if band == 'broad':
        z = signal.hilbert(X, axis=0)
    else:
        lo_hi = BANDS[band] if isinstance(band, str) else band
        sos = signal.butter(2, lo_hi, btype='bandpass', fs=fs, output='sos')
        z = signal.hilbert(signal.sosfiltfilt(sos, X, axis=0), axis=0)
    return np.abs(z[TRIM:-TRIM]) ** 2


def state_power(P, Gamma, min_gamma=10):
    """Gamma-weighted mean power of each state (K x channels) in one recording.

    P: time x channels power; Gamma: K x time state probabilities from the TDE-HMM.
    States whose summed Gamma is min_gamma or less are NaN.
    """
    den = Gamma.sum(1)
    W = np.full((Gamma.shape[0], P.shape[1]), np.nan)
    ok = den > min_gamma
    W[ok] = ((Gamma @ P) / den[:, None])[ok]
    return W


def template(W_all):
    """State template: log state power averaged over recordings minus the mean over states (K x channels).

    W_all: recordings x K x channels array of state power.
    """
    P = np.nanmean(np.log(W_all), 0)
    return P - P.mean(0, keepdims=True)


def euclidean_distance(T):
    """K x K Euclidean distance between the rows (states) of a template."""
    return np.sqrt(((T[:, None] - T[None]) ** 2).sum(-1))


def standardized_euclidean_distance(T):
    """Euclidean distance after z-scoring the channel values of each state (compares only the shape of the map)."""
    Z = (T - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)
    return euclidean_distance(Z)
