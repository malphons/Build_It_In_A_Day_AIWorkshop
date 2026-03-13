%% ========================================================================
%  HOUR 3: FACTOR INVESTING — WHERE CLASSICAL MEETS MODERN
%  ========================================================================
%  Columbia University Seminar: From Quant Models to AI Systems
%  Marshall Alphonso — Adjunct Faculty, Columbia University
%
%  THE QUESTION THAT CHANGED:
%  Factor investing asked: "Which systematic risk exposures (factors)
%  explain the cross-section of returns?"
%
%  This hour demolishes the naive answer and rebuilds it. Features are NOT
%  factors. Covariance matrices are mostly noise. Portfolio optimisation
%  amplifies estimation error. But Random Matrix Theory, hierarchical
%  clustering, and covariance denoising provide rigorous remedies.
%
%  TOPICS COVERED:
%    Demo 1 — Factor Crowding: The Multicollinearity Catastrophe
%    Demo 2 — Features vs Factors: PCA Decomposition
%    Demo 3 — Random Matrix Theory: The Marchenko-Pastur Law
%    Demo 4 — Covariance Denoising: Eigenvalue Clipping & Shrinkage
%    Demo 5 — Hierarchical Risk Parity (HRP)
%
%  REQUIRED TOOLBOXES: Statistics and Machine Learning, Financial
%  ========================================================================

%% Setup
clear; clc; close all;
rng(42);

fprintf('=============================================================\n');
fprintf(' HOUR 3: FACTOR INVESTING — WHERE CLASSICAL MEETS MODERN\n');
fprintf('=============================================================\n\n');

%% Generate Shared Multi-Asset Universe
% -----------------------------------------------------------------------
% We simulate a realistic 40-asset universe with:
%   - 3 true latent factors (market, value, momentum proxies)
%   - Correlated factor exposures (factor crowding)
%   - Idiosyncratic noise per asset
%
% This structure is typical of equity factor portfolios where many
% "different" factors are actually measuring similar exposures.
% -----------------------------------------------------------------------

N = 40;           % Number of assets
T = 120;          % Monthly observations (10 years)
nTrueFactors = 3; % True latent dimensionality

% True factor returns
factorMu = [0.005; 0.003; 0.002];   % Monthly expected returns
factorVol = [0.04; 0.03; 0.025];    % Monthly volatilities
factorCorr = [1.0  0.3  0.1;
              0.3  1.0  0.2;
              0.1  0.2  1.0];
factorCov = diag(factorVol) * factorCorr * diag(factorVol);
factorReturns = mvnrnd(factorMu', factorCov, T);

% Factor loadings (betas) — with crowding: many assets load on factor 1
B = zeros(N, nTrueFactors);
B(:,1) = 0.8 + 0.4 * rand(N,1);    % All assets load heavily on market
B(1:15,2) = 0.5 + 0.3 * rand(15,1); % Subset loads on "value"
B(16:30,3) = 0.4 + 0.3 * rand(15,1); % Different subset loads on "momentum"

% Idiosyncratic returns
idioVol = 0.03 + 0.04 * rand(1, N);
idioReturns = randn(T, N) .* idioVol;

% Asset returns
returns = factorReturns * B' + idioReturns;
% Add small expected return differences
mu_true = B * factorMu + 0.001 * randn(N, 1);

fprintf('Universe: %d assets, %d months, %d true factors\n\n', N, T, nTrueFactors);

%% Demo 1: Factor Crowding — The Multicollinearity Catastrophe
% -----------------------------------------------------------------------
% WHY FEATURES ARE NOT FACTORS
%
% Lopez de Prado's central critique: the "factors" in most factor-
% investing products are observable features (value, momentum, quality)
% chosen by economic intuition. But true statistical factors must be
% orthogonal eigenvectors of the covariance matrix.
%
% When many investors use the same correlated features, the covariance
% matrix becomes near-singular:
%
%   kappa(Sigma) = lambda_max / lambda_min  -->  infinity as crowding --> 1
%
% For the equicorrelation model with rho average correlation among N assets:
%   kappa = (1 + (N-1)*rho) / (1 - rho)
%
% MVO INSTABILITY UNDER CROWDING:
% The mean-variance optimal weights w* = gamma^{-1} Sigma^{-1} mu are
% proportional to the inverse covariance. By spectral decomposition:
%   w* ~ sum_k (v_k' * mu / lambda_k) * v_k
%
% Small eigenvalues in the denominator amplify noise projected onto their
% eigenvectors. The result: extreme, unstable weights driven by
% estimation error rather than genuine expected returns.
% -----------------------------------------------------------------------

fprintf('Demo 1: Factor Crowding — The Multicollinearity Catastrophe\n');
fprintf('------------------------------------------------------------\n');

% Compute sample covariance and its properties
Sigma_hat = cov(returns);
corrMat = corr(returns);
eigVals = sort(eig(Sigma_hat), 'descend');
condNum = eigVals(1) / eigVals(end);

% Show how condition number grows with correlation
rhoRange = 0.1:0.05:0.95;
condTheory = zeros(size(rhoRange));
for i = 1:length(rhoRange)
    rho = rhoRange(i);
    condTheory(i) = (1 + (N-1)*rho) / (1 - rho);
end

% Demonstrate MVO instability via bootstrap
nBoot = 200;
mu_hat = mean(returns)';
w_mvo_all = zeros(N, nBoot);

for b = 1:nBoot
    idx = randi(T, T, 1);
    R_boot = returns(idx, :);
    Sigma_boot = cov(R_boot);
    mu_boot = mean(R_boot)';
    w = Sigma_boot \ mu_boot;
    w_mvo_all(:,b) = w / sum(abs(w));  % Normalise
end

figure('Name', 'Demo 1: Factor Crowding', 'Position', [100 100 1400 450]);

% Panel 1: Correlation matrix heatmap
subplot(1,4,1);
imagesc(corrMat);
colorbar; colormap(subplot(1,4,1), parula);
title('Correlation Matrix', 'FontSize', 12);
xlabel('Asset'); ylabel('Asset');
axis square;

% Panel 2: Eigenvalue spectrum
subplot(1,4,2);
bar(eigVals);
xlabel('Eigenvalue Rank', 'FontSize', 11);
ylabel('Eigenvalue', 'FontSize', 11);
title(sprintf('Spectrum (\\kappa = %.1f)', condNum), 'FontSize', 12);
grid on;

% Panel 3: Condition number vs correlation
subplot(1,4,3);
semilogy(rhoRange, condTheory, 'b-', 'LineWidth', 2);
hold on;
avgCorr = (sum(sum(corrMat)) - N) / (N*(N-1));
yline(condNum, 'r--', sprintf('Our data (\\rho=%.2f)', avgCorr), ...
    'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');
xlabel('Average Correlation \rho', 'FontSize', 11);
ylabel('\kappa(\Sigma)', 'FontSize', 11);
title('Condition Number vs Crowding', 'FontSize', 12);
grid on;
hold off;

% Panel 4: MVO weight instability
subplot(1,4,4);
boxplot(w_mvo_all', 'PlotStyle', 'compact');
xlabel('Asset', 'FontSize', 11);
ylabel('MVO Weight', 'FontSize', 11);
title('Weight Instability (200 Bootstraps)', 'FontSize', 12);
grid on;

fprintf('  Average pairwise correlation: %.3f\n', avgCorr);
fprintf('  Condition number kappa(Sigma): %.1f\n', condNum);
fprintf('  Weight std (mean across assets): %.4f\n', mean(std(w_mvo_all, 0, 2)));
fprintf('  MVO is like navigating by a compass that amplifies every fluctuation\n\n');

%% Demo 2: Features vs Factors — PCA Decomposition
% -----------------------------------------------------------------------
% TRUE FACTORS ARE EIGENVECTORS, NOT NAMED FEATURES
%
% We perform PCA on the return covariance to reveal:
%   1. How many true factors drive returns (vs noise)
%   2. The gap between "features" (named risk exposures) and
%      "factors" (orthogonal eigenvectors)
%   3. How much variance each principal component explains
% -----------------------------------------------------------------------

fprintf('Demo 2: Features vs Factors — PCA Decomposition\n');
fprintf('-------------------------------------------------\n');

[eigVecs, eigVals_diag] = eig(Sigma_hat);
eigVals_sorted = sort(diag(eigVals_diag), 'descend');
[~, sortIdx] = sort(diag(eigVals_diag), 'descend');
eigVecs_sorted = eigVecs(:, sortIdx);

% Variance explained
varExplained = eigVals_sorted / sum(eigVals_sorted) * 100;
cumVarExplained = cumsum(varExplained);

% Project returns onto top factors
scores = (returns - mean(returns)) * eigVecs_sorted;

figure('Name', 'Demo 2: Features vs Factors', 'Position', [100 100 1200 450]);

% Panel 1: Scree plot
subplot(1,3,1);
yyaxis left;
bar(varExplained(1:15), 'FaceColor', [0.2 0.4 0.8], 'FaceAlpha', 0.7);
ylabel('Variance Explained (%)', 'FontSize', 11);
yyaxis right;
plot(cumVarExplained(1:15), 'r-o', 'LineWidth', 2);
ylabel('Cumulative %', 'FontSize', 11);
xlabel('Principal Component', 'FontSize', 11);
title('Scree Plot: Variance by Component', 'FontSize', 12);
grid on;

% Panel 2: First 3 eigenvector loadings
subplot(1,3,2);
bar(eigVecs_sorted(:, 1:3));
xlabel('Asset', 'FontSize', 11);
ylabel('Loading', 'FontSize', 11);
title('Eigenvector Loadings (Top 3)', 'FontSize', 12);
legend({'PC1 (Market)', 'PC2 (Value?)', 'PC3 (Momentum?)'}, ...
    'FontSize', 9, 'Location', 'southwest');
grid on;

% Panel 3: Factor scores time series
subplot(1,3,3);
plot(scores(:, 1:3), 'LineWidth', 1);
xlabel('Month', 'FontSize', 11);
ylabel('Factor Score', 'FontSize', 11);
title('Extracted Factor Time Series', 'FontSize', 12);
legend({'PC1', 'PC2', 'PC3'}, 'FontSize', 10);
grid on;

fprintf('  Variance explained by top 3 PCs: %.1f%%\n', cumVarExplained(3));
fprintf('  Variance explained by top 5 PCs: %.1f%%\n', cumVarExplained(5));
fprintf('  Remaining %d PCs: mostly noise (%.1f%% of variance)\n', ...
    N-5, 100-cumVarExplained(5));
fprintf('  The named "factors" are linear combinations — not pure signals\n\n');

%% Demo 3: Random Matrix Theory — The Marchenko-Pastur Law
% -----------------------------------------------------------------------
% SEPARATING SIGNAL FROM NOISE IN COVARIANCE MATRICES
%
% Theorem (Marchenko-Pastur, 1967):
%   For a T x N random matrix with i.i.d. entries of variance sigma² and
%   concentration ratio q = T/N > 1, the eigenvalues of the sample
%   covariance are bounded by:
%
%     lambda_± = sigma² (1 ± 1/sqrt(q))²
%
%   Any eigenvalue ABOVE lambda_+ likely carries genuine signal.
%
% In a typical 40-asset, 10-year monthly universe (N=40, T=120, q=3):
%   - lambda_+ = sigma²(1 + 1/sqrt(3))² ≈ 2.49*sigma²
%   - Only 3-5 eigenvalues typically exceed lambda_+
%   - The remaining 35+ eigenvalues are pure noise
%   - Yet MVO treats all 40 eigenvalues as informative
%
% PROFOUND RESULT: approximately 90% of the covariance matrix is noise.
% MVO inverts the ENTIRE matrix, including the noise. This explains why
% MVO fails so spectacularly — it is optimising over a matrix that is
% mostly fiction.
% -----------------------------------------------------------------------

fprintf('Demo 3: Random Matrix Theory — Marchenko-Pastur Law\n');
fprintf('----------------------------------------------------\n');

% Compute MP bounds
q = T / N;  % Concentration ratio
sigma2 = mean(diag(Sigma_hat));  % Average variance estimate
lambda_plus  = sigma2 * (1 + 1/sqrt(q))^2;
lambda_minus = sigma2 * (1 - 1/sqrt(q))^2;

% Marchenko-Pastur density function
mpDensity = @(x) q / (2 * pi * sigma2) .* ...
    sqrt(max(0, (lambda_plus - x) .* (x - lambda_minus))) ./ x;

% Generate pure noise matrix for comparison
X_noise = randn(T, N);
Sigma_noise = cov(X_noise);
eigNoise = sort(eig(Sigma_noise), 'descend');

% Count signal eigenvalues
nSignal = sum(eigVals_sorted > lambda_plus);

figure('Name', 'Demo 3: Marchenko-Pastur', 'Position', [100 100 1200 450]);

% Panel 1: Eigenvalue histogram vs MP density
subplot(1,3,1);
histogram(eigVals_sorted, 20, 'Normalization', 'pdf', ...
    'FaceColor', [0.2 0.4 0.8], 'FaceAlpha', 0.7, 'DisplayName', 'Data Eigenvalues');
hold on;
xGrid = linspace(lambda_minus * 0.5, lambda_plus * 1.5, 200);
plot(xGrid, mpDensity(xGrid), 'r-', 'LineWidth', 2.5, 'DisplayName', 'MP Density');
xline(lambda_plus, 'g--', '\lambda_+', 'LineWidth', 2, 'FontSize', 12, ...
    'DisplayName', 'MP Upper Bound');
xlabel('Eigenvalue', 'FontSize', 11);
ylabel('Density', 'FontSize', 11);
title('Eigenvalue Distribution vs MP Law', 'FontSize', 12);
legend('Location', 'northeast', 'FontSize', 9);
grid on;
hold off;

% Panel 2: Signal vs Noise eigenvalues
subplot(1,3,2);
colors = zeros(N, 3);
colors(1:nSignal, :) = repmat([0 0.6 0], nSignal, 1);       % Green = signal
colors(nSignal+1:end, :) = repmat([0.8 0.1 0.1], N-nSignal, 1); % Red = noise
b = bar(eigVals_sorted);
b.FaceColor = 'flat';
b.CData = colors;
yline(lambda_plus, 'k--', '\lambda_+ (MP bound)', 'LineWidth', 2, 'FontSize', 11);
xlabel('Eigenvalue Rank', 'FontSize', 11);
ylabel('Eigenvalue', 'FontSize', 11);
title(sprintf('Signal (%d green) vs Noise (%d red)', nSignal, N-nSignal), 'FontSize', 12);
grid on;

% Panel 3: Pure noise comparison
subplot(1,3,3);
histogram(eigNoise, 15, 'Normalization', 'pdf', ...
    'FaceColor', [0.7 0.7 0.7], 'FaceAlpha', 0.7, 'DisplayName', 'Pure Noise');
hold on;
sigma2_noise = 1;
q_noise = T / N;
lp_noise = sigma2_noise * (1 + 1/sqrt(q_noise))^2;
lm_noise = sigma2_noise * (1 - 1/sqrt(q_noise))^2;
mpNoise = @(x) q_noise / (2 * pi * sigma2_noise) .* ...
    sqrt(max(0, (lp_noise - x) .* (x - lm_noise))) ./ x;
xGridN = linspace(lm_noise * 0.5, lp_noise * 1.5, 200);
plot(xGridN, mpNoise(xGridN), 'r-', 'LineWidth', 2.5, 'DisplayName', 'MP Density');
xlabel('Eigenvalue', 'FontSize', 11);
ylabel('Density', 'FontSize', 11);
title('Pure Noise Matrix: Perfect MP Fit', 'FontSize', 12);
legend('FontSize', 9);
grid on;
hold off;

fprintf('  Concentration ratio q = T/N = %d/%d = %.2f\n', T, N, q);
fprintf('  MP bounds: lambda_- = %.4f, lambda_+ = %.4f\n', lambda_minus, lambda_plus);
fprintf('  Signal eigenvalues (> lambda_+): %d out of %d\n', nSignal, N);
fprintf('  Noise eigenvalues: %d (%.0f%% of the matrix is noise!)\n', ...
    N - nSignal, (N - nSignal)/N * 100);
fprintf('  MVO inverts ALL eigenvalues — including the %.0f%% that are noise\n\n', ...
    (N-nSignal)/N*100);

%% Demo 4: Covariance Denoising
% -----------------------------------------------------------------------
% THREE METHODS TO REPAIR THE COVARIANCE MATRIX
%
% Method 1: MP Eigenvalue Clipping
%   Replace noise eigenvalues (<=lambda_+) with their average,
%   preserving the trace.
%
% Method 2: Ledoit-Wolf Shrinkage
%   Shrink toward a structured target:
%   Sigma_LW = alpha*F + (1-alpha)*Sigma_hat
%
% Method 3: Detoning
%   Remove the market mode:
%   Sigma_det = Sigma - lambda_1 * v_1 * v_1'
%   (for market-neutral strategies only)
% -----------------------------------------------------------------------

fprintf('Demo 4: Covariance Denoising\n');
fprintf('-----------------------------\n');

% Method 1: Marchenko-Pastur Eigenvalue Clipping
eigVals_clipped = eigVals_sorted;
noiseIdx = eigVals_sorted <= lambda_plus;
if any(noiseIdx)
    % Replace noise eigenvalues with their average (preserves trace)
    noiseAvg = (trace(Sigma_hat) - sum(eigVals_sorted(~noiseIdx))) / sum(noiseIdx);
    eigVals_clipped(noiseIdx) = noiseAvg;
end
Sigma_denoised_MP = eigVecs_sorted * diag(eigVals_clipped) * eigVecs_sorted';

% Method 2: Ledoit-Wolf Shrinkage
[Sigma_LW, alphaLW] = ledoitWolfShrinkage(returns);
eigLW = sort(eig(Sigma_LW), 'descend');

% Method 3: Detoning (remove market mode)
Sigma_detoned = Sigma_hat - eigVals_sorted(1) * (eigVecs_sorted(:,1) * eigVecs_sorted(:,1)');
% Ensure positive semi-definite after detoning
[V_dt, D_dt] = eig(Sigma_detoned);
D_dt = max(D_dt, 1e-10);
Sigma_detoned = V_dt * D_dt * V_dt';
eigDetoned = sort(eig(Sigma_detoned), 'descend');

% Compute condition numbers
condSample = eigVals_sorted(1) / eigVals_sorted(end);
condMP = eigVals_clipped(1) / eigVals_clipped(end);
condLW = eigLW(1) / eigLW(end);
condDT = eigDetoned(1) / eigDetoned(end);

figure('Name', 'Demo 4: Covariance Denoising', 'Position', [100 100 1200 500]);

% Panel 1: Eigenvalue spectra comparison
subplot(1,3,1);
semilogy(1:N, eigVals_sorted, 'ro-', 'LineWidth', 1.5, 'DisplayName', 'Sample');
hold on;
semilogy(1:N, eigVals_clipped, 'bs-', 'LineWidth', 1.5, 'DisplayName', 'MP Clipped');
semilogy(1:N, eigLW, 'g^-', 'LineWidth', 1.5, 'DisplayName', 'Ledoit-Wolf');
semilogy(1:N, eigDetoned, 'md-', 'LineWidth', 1.5, 'DisplayName', 'Detoned');
yline(lambda_plus, 'k--', '\lambda_+', 'LineWidth', 1.5);
xlabel('Eigenvalue Rank', 'FontSize', 11);
ylabel('Eigenvalue (log)', 'FontSize', 11);
title('Eigenvalue Spectra: Before & After', 'FontSize', 12);
legend('Location', 'northeast', 'FontSize', 9);
grid on;
hold off;

% Panel 2: Condition numbers
subplot(1,3,2);
condNums = [condSample, condMP, condLW, condDT];
bar(condNums);
set(gca, 'XTickLabel', {'Sample', 'MP Clip', 'LW', 'Detoned'}, 'FontSize', 10);
ylabel('\kappa(\Sigma)', 'FontSize', 11);
title('Condition Number Improvement', 'FontSize', 12);
grid on;

% Panel 3: Portfolio weights comparison
subplot(1,3,3);
mu_hat = mean(returns)';
w_sample = Sigma_hat \ mu_hat;       w_sample = w_sample / sum(abs(w_sample));
w_MP = Sigma_denoised_MP \ mu_hat;   w_MP = w_MP / sum(abs(w_MP));
w_LW = Sigma_LW \ mu_hat;            w_LW = w_LW / sum(abs(w_LW));

plot(1:N, abs(w_sample), 'r-', 'LineWidth', 1.5, 'DisplayName', 'Sample MVO');
hold on;
plot(1:N, abs(w_MP), 'b-', 'LineWidth', 1.5, 'DisplayName', 'MP Denoised');
plot(1:N, abs(w_LW), 'g-', 'LineWidth', 1.5, 'DisplayName', 'Ledoit-Wolf');
xlabel('Asset', 'FontSize', 11);
ylabel('|Weight|', 'FontSize', 11);
title('Portfolio Weights After Denoising', 'FontSize', 12);
legend('Location', 'northeast', 'FontSize', 9);
grid on;
hold off;

fprintf('  Condition numbers:\n');
fprintf('    Sample:      %.1f\n', condSample);
fprintf('    MP Clipped:  %.1f\n', condMP);
fprintf('    Ledoit-Wolf: %.1f (shrinkage alpha = %.3f)\n', condLW, alphaLW);
fprintf('    Detoned:     %.1f\n', condDT);
fprintf('  Denoising compresses eigenvalue range, stabilising optimisation\n\n');

%% Demo 5: Hierarchical Risk Parity (HRP)
% -----------------------------------------------------------------------
% A STRUCTURAL ALTERNATIVE TO MEAN-VARIANCE OPTIMISATION
%
% HRP avoids matrix inversion entirely by allocating through a tree:
%
%   Step 1 — CLUSTER: Compute d(i,j) = sqrt((1-rho_ij)/2); build dendrogram
%   Step 2 — QUASI-DIAGONALISE: Reorder by dendrogram seriation
%   Step 3 — BISECT: Recursively split; allocate by inverse-variance ratio
%             alpha_1 = 1 - V_tilde_1 / (V_tilde_1 + V_tilde_2)
%
% HRP is robust because it NEVER inverts Sigma. It uses only pairwise
% correlations (for clustering) and marginal variances (for allocation).
% This makes it immune to the small-eigenvalue amplification that
% destroys MVO.
% -----------------------------------------------------------------------

fprintf('Demo 5: Hierarchical Risk Parity (HRP)\n');
fprintf('----------------------------------------\n');

% Step 1: Compute correlation distance and hierarchical clustering
corrMatrix = corr(returns);
distMatrix = sqrt((1 - corrMatrix) / 2);

% Flatten distance matrix for linkage
distVec = squareform(distMatrix);
Z = linkage(distVec, 'single');

% Step 2: Get quasi-diagonal ordering from dendrogram
leafOrder = optimalleaforder(Z, distVec);

% Step 3: Recursive bisection for HRP weights
variances = var(returns)';
w_hrp = hrpAllocate(corrMatrix, variances, leafOrder);

% Compare with other allocation methods
% (a) Equal Weight
w_ew = ones(N,1) / N;

% (b) Sample MVO (min variance)
onesVec = ones(N,1);
w_minvar_sample = Sigma_hat \ onesVec;
w_minvar_sample = w_minvar_sample / sum(w_minvar_sample);

% (c) Denoised MVO (min variance)
w_minvar_denoised = Sigma_denoised_MP \ onesVec;
w_minvar_denoised = w_minvar_denoised / sum(w_minvar_denoised);

% (d) Inverse Volatility
w_ivol = (1 ./ sqrt(variances));
w_ivol = w_ivol / sum(w_ivol);

% Out-of-sample test using walk-forward
T_oos = 60;  % 5 years out-of-sample
rng(123);
factorReturns_oos = mvnrnd(factorMu', factorCov, T_oos);
idioReturns_oos = randn(T_oos, N) .* idioVol;
returns_oos = factorReturns_oos * B' + idioReturns_oos;

portfolios = {w_ew, w_hrp, w_minvar_sample, w_minvar_denoised, w_ivol};
portNames = {'Equal Weight', 'HRP', 'Sample MinVar', 'Denoised MinVar', 'Inv Vol'};
nPort = length(portfolios);

figure('Name', 'Demo 5: HRP', 'Position', [100 100 1400 500]);

% Panel 1: Dendrogram
subplot(2,3,1);
dendrogram(Z, 0, 'Reorder', leafOrder, 'ColorThreshold', 'default');
title('Hierarchical Clustering', 'FontSize', 12);
xlabel('Asset', 'FontSize', 10);
ylabel('Distance', 'FontSize', 10);

% Panel 2: Quasi-diagonalised correlation
subplot(2,3,2);
imagesc(corrMatrix(leafOrder, leafOrder));
colorbar;
title('Quasi-Diagonal Correlation', 'FontSize', 12);
xlabel('Asset (reordered)'); ylabel('Asset (reordered)');
axis square;

% Panel 3: Weight distributions
subplot(2,3,3);
weightMat = [w_ew, w_hrp, w_ivol, w_minvar_denoised];
bar(weightMat);
xlabel('Asset', 'FontSize', 10);
ylabel('Weight', 'FontSize', 10);
title('Allocation Weights', 'FontSize', 12);
legend({'EW', 'HRP', 'InvVol', 'Denoised'}, 'FontSize', 8, 'Location', 'northwest');
grid on;

% Panel 4: Cumulative returns
subplot(2,3,4:5);
hold on;
colors = lines(nPort);
for i = 1:nPort
    portRet = returns_oos * portfolios{i};
    cumRet = cumprod(1 + portRet);
    plot(cumRet, 'Color', colors(i,:), 'LineWidth', 2, 'DisplayName', portNames{i});
end
xlabel('Month (OOS)', 'FontSize', 11);
ylabel('Cumulative Return', 'FontSize', 11);
title('Out-of-Sample Portfolio Performance', 'FontSize', 12);
legend('Location', 'northwest', 'FontSize', 9);
grid on;
hold off;

% Panel 6: Summary statistics table
subplot(2,3,6);
SR_oos = zeros(nPort, 1);
Vol_oos = zeros(nPort, 1);
MaxDD_oos = zeros(nPort, 1);
for i = 1:nPort
    portRet = returns_oos * portfolios{i};
    SR_oos(i) = mean(portRet) / std(portRet) * sqrt(12);
    Vol_oos(i) = std(portRet) * sqrt(12);
    cumRet = cumprod(1 + portRet);
    MaxDD_oos(i) = maxDrawdown(cumRet);
end

bar([SR_oos, Vol_oos*10, MaxDD_oos*10]);
set(gca, 'XTickLabel', portNames, 'FontSize', 8);
xtickangle(30);
ylabel('Metric Value', 'FontSize', 11);
title('Risk Metrics (Vol & DD x10 for scale)', 'FontSize', 12);
legend({'Sharpe', 'Vol x10', 'MaxDD x10'}, 'FontSize', 8);
grid on;

fprintf('  Out-of-Sample Performance:\n');
fprintf('  %-20s %8s %8s %8s\n', 'Strategy', 'SR', 'Vol', 'MaxDD');
fprintf('  %s\n', repmat('-', 1, 48));
for i = 1:nPort
    fprintf('  %-20s %8.3f %8.3f %8.3f\n', portNames{i}, SR_oos(i), Vol_oos(i), MaxDD_oos(i));
end
fprintf('\n  HRP: no matrix inversion, uses only correlations & variances\n');
fprintf('  Robust to estimation error, especially in crowded regimes\n\n');

%% Hour 3 Summary
% -----------------------------------------------------------------------
% TRANSITION: FROM BUILDING MODELS TO POLICING MODELS
%
%   Hour 3 mindset:              Hour 4 mindset:
%   "Separate signal from  -->   "How do we know our discoveries
%    noise in covariance"         are real and not overfit?"
%
% KEY TAKEAWAYS FROM HOUR 3:
%   1. Features are NOT factors — orthogonal PCA decomposition reveals truth
%   2. ~90% of sample covariance is noise (Marchenko-Pastur)
%   3. Denoising (MP clipping, LW shrinkage) is essential before optimisation
%   4. HRP avoids matrix inversion entirely — more robust under crowding
%   5. The portfolio context amplifies all estimation errors
% -----------------------------------------------------------------------

fprintf('=============================================================\n');
fprintf(' HOUR 3 COMPLETE\n');
fprintf('=============================================================\n');
fprintf(' Factor investing meets modern methods:\n');
fprintf('   Random Matrix Theory separates signal from noise\n');
fprintf('   Denoising repairs the covariance matrix\n');
fprintf('   HRP allocates without matrix inversion\n');
fprintf(' Next (Hour 4): Governance — policing our models\n');
fprintf('=============================================================\n');

%% ========================================================================
%  LOCAL HELPER FUNCTIONS
%  ========================================================================

function w = hrpAllocate(corrMatrix, variances, order)
% HRPALLOCATE  Hierarchical Risk Parity allocation
%   w = hrpAllocate(corrMatrix, variances, order) computes HRP weights
%   using recursive bisection on the quasi-diagonalised correlation.
%
%   ALGORITHM:
%     1. Start with all assets as one cluster
%     2. Split into two halves based on dendrogram ordering
%     3. Compute cluster variance for each half
%     4. Allocate inversely proportional to cluster variance
%     5. Recurse on each half

    N = length(variances);
    w = ones(N, 1);

    % Recursive bisection
    clusters = {order};  % Start with one cluster

    while ~isempty(clusters)
        newClusters = {};
        for ci = 1:length(clusters)
            cluster = clusters{ci};
            if length(cluster) <= 1
                continue;
            end

            % Split in half
            mid = floor(length(cluster) / 2);
            left = cluster(1:mid);
            right = cluster(mid+1:end);

            % Cluster variance using inverse-variance portfolio within cluster
            vL = clusterVariance(corrMatrix, variances, left);
            vR = clusterVariance(corrMatrix, variances, right);

            % Allocate by inverse variance
            alpha = 1 - vL / (vL + vR);

            % Scale weights
            w(left) = w(left) * alpha;
            w(right) = w(right) * (1 - alpha);

            % Add sub-clusters for further recursion
            if length(left) > 1
                newClusters{end+1} = left; %#ok<AGROW>
            end
            if length(right) > 1
                newClusters{end+1} = right; %#ok<AGROW>
            end
        end
        clusters = newClusters;
    end

    % Normalise
    w = w / sum(w);
end

function v = clusterVariance(corrMatrix, variances, indices)
% CLUSTERVARIANCE  Compute variance of the inverse-variance portfolio
%   within a cluster of assets.

    subCorr = corrMatrix(indices, indices);
    subVar = variances(indices);

    % Inverse variance weights within cluster
    ivw = 1 ./ subVar;
    ivw = ivw / sum(ivw);

    % Portfolio variance
    subCov = diag(sqrt(subVar)) * subCorr * diag(sqrt(subVar));
    v = ivw' * subCov * ivw;
end

function dd = maxDrawdown(cumReturns)
% MAXDRAWDOWN  Compute maximum peak-to-trough drawdown
    peak = cumReturns(1);
    dd = 0;
    for t = 2:length(cumReturns)
        peak = max(peak, cumReturns(t));
        dd = max(dd, (peak - cumReturns(t)) / peak);
    end
end

function [SigmaLW, alpha] = ledoitWolfShrinkage(returns)
% LEDOITWOLFSHRINKAGE  Ledoit-Wolf covariance shrinkage
%   Same implementation as Hour 1 — included here for self-containment.

    [T, N] = size(returns);
    X = returns - mean(returns, 1);
    S = (X' * X) / T;
    mu = trace(S) / N;
    F = mu * eye(N);
    delta = S - F;
    sum2 = sum(sum(delta.^2));
    Y = X.^2;
    phiMat = (Y' * Y) / T - S.^2;
    phi = sum(sum(phiMat));
    kappa = (phi / sum2) / T;
    alpha = max(0, min(1, kappa));
    SigmaLW = alpha * F + (1 - alpha) * S;
end
