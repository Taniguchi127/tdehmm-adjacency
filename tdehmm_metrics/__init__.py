"""Metrics of state dynamics from a time-delay embedded hidden Markov model (TDE-HMM) of resting EEG.

Modules
-------
tinda      : fractional-occupancy asymmetry (TINDA) matrices and the cycle-strength statistic
cycles     : cycle order, cycle strength and cycle rate (second-level Poisson HMM)
power      : band-limited envelope power, Gamma-weighted state power, state templates and distances
adjacency  : visits, transition counts and adjacency strength
surrogate  : visit-order surrogates that keep the number of visits to each state
stats      : rank-biserial correlation, bootstrap CI and Benjamini–Hochberg FDR
"""
__version__ = '1.0.0'
