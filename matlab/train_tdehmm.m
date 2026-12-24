%% train_tdehmm.m
%% Fit the time-delay embedded hidden Markov model (TDE-HMM) with the HMM-MAR toolbox
%% (https://github.com/OHBA-analysis/HMM-MAR), with the settings used in the paper.
%%
%% Input : a .mat file with
%%           Xcell  : 1 x N cell, each a time x 19 matrix of preprocessed EEG (1-45 Hz, 250 Hz, up to 180 s,
%%                    z-scored per channel within each recording)
%%           T_full : N x 1 number of samples of each recording
%% Output: one .mat file per seed with hmm, Gamma, vpath, T_trim and the free-energy history (fehist).
%%         We used the fit with the lowest final free energy among ten seeds.
%%
%% Usage : edit the three paths below, then run in MATLAB.

hmmmar_path = '/path/to/HMM-MAR';
input_mat   = '/path/to/setup.mat';
outdir      = '/path/to/output';
addpath(genpath(hmmmar_path));
if ~exist(outdir, 'dir'), mkdir(outdir); end

K = 5; seeds = 1:10;
embeddedlags = -7:7;         % +-28 ms at 250 Hz
pca_dim = 38; fs = 250; cyc = 150;

S = load(input_mat, 'Xcell', 'T_full');
X = S.Xcell; T_full = S.T_full(:);

% principal components of the time-delay embedded data, shared by all seeds
A = highdim_pca(X, num2cell(T_full), pca_dim, embeddedlags, 1, 0, 0, 0, [], 0, fs);
T_trim = T_full - (max(0, -embeddedlags(1)) + max(0, embeddedlags(end)));

for seed = seeds
    options = struct('K', K, 'order', 0, 'embeddedlags', embeddedlags, 'A', A, 'pca', pca_dim, ...
        'covtype', 'full', 'standardise', 1, 'zeromean', 1, 'cyc', cyc, 'initcyc', 10, 'initrep', 1, ...
        'verbose', 0, 'useParallel', 0, 'Fs', fs);
    rng(seed);
    [hmm, Gamma, ~, vpath, ~, ~, fehist] = hmmmar(X, num2cell(T_full), options);
    Gamma = single(Gamma);
    save(fullfile(outdir, sprintf('hmm_K%d_seed%d.mat', K, seed)), 'hmm', 'Gamma', 'vpath', 'T_full', 'T_trim', ...
        'fehist', 'seed', 'K', 'fs', 'embeddedlags', 'pca_dim', '-v7.3');
    fprintf('K=%d seed=%d final free energy %.1f\n', K, seed, fehist(end));
end
