%% ========================================================================
%  HOUR 1: CLASSICAL QUANT — THE MODELS WE TRUSTED
%  ========================================================================
%  Columbia University Seminar: From Quant Models to AI Systems
%  Marshall Alphonso — Adjunct Faculty, Columbia University
%
%  THE QUESTION THAT CHANGED:
%  Classical Quant asked: "Given a correct model of how returns are
%  generated, what is the optimal portfolio?"
%
%  This hour shows that the question contains a fatal assumption: the model
%  is never correct. The journey from OLS to Ridge regression is the journey
%  from blind trust to healthy scepticism — the first step toward asking
%  better questions.
%
%  TOPICS COVERED:
%    Demo 1 — The Complexity Ratio: Bias-Variance Tradeoff
%    Demo 2 — OLS vs Ridge Regression
%    Demo 3 — Portfolio Performance under Complexity
%    Demo 4 — Shrinkage Intensity Tradeoff
%    Demo 5 — Model Misspecification
%    Demo 6 — Ledoit-Wolf Shrinkage of Covariance
%
%  REQUIRED TOOLBOXES: Statistics and Machine Learning Toolbox
%  ========================================================================

%% Setup: Clear workspace and configure environment
clear; clc; close all;
rng(42);  % Set random seed for full reproducibility

fprintf('=============================================================\n');
fprintf(' HOUR 1: CLASSICAL QUANT — THE MODELS WE TRUSTED\n');
fprintf('=============================================================\n\n');

%% Demo 1: The Complexity Ratio — When Parameters Help
% -----------------------------------------------------------------------
% THE BIAS-VARIANCE TRADEOFF IN FINANCE
%
% The foundational tension in quantitative modelling:
%   - Too few parameters (high bias): the model systematically misses
%     genuine structure in returns.
%   - Too many parameters (high variance): the model fits noise and
%     fails out of sample.
%
% The complexity ratio P/T (parameters / observations) governs where the
% tradeoff tilts. Kelly, Malamud & Zhou (2024) showed that in the
% high-dimensional regime (P/T -> gamma > 0), the optimal complexity is
% NOT the simplest model — additional parameters can reduce prediction
% risk even when the true model is sparse.
%
% PREDICTION RISK DECOMPOSITION:
%   Risk(f_hat) = Bias²(f_hat) + Var(f_hat) + sigma²_epsilon
%                  |__ model      |__ model      |__ irreducible
%                      too simple     too complex      noise
%
% We will generate synthetic return data with P weak predictors and show:
%   1. OLS fails catastrophically when P > T (singular X'X)
%   2. Ridge regression succeeds even with P >> T
%   3. The optimal R² occurs at P/T ≈ 2-5, not at the smallest model
% -----------------------------------------------------------------------

fprintf('Demo 1: The Complexity Ratio — When Parameters Help\n');
fprintf('---------------------------------------------------\n');

% Data generation parameters
T = 120;                   % Observations (10 years of monthly data)
gammaRange = 0.2:0.2:5;   % P/T ratios to test
nTrials = 10;              % Monte Carlo repetitions for stability
sigma_eps = 1.0;           % Noise standard deviation
signalStrength = 0.05;     % Each predictor carries weak signal

% Storage for results
R2_OLS_oos = NaN(length(gammaRange), nTrials);
R2_Ridge_oos = NaN(length(gammaRange), nTrials);

for gi = 1:length(gammaRange)
    P = round(gammaRange(gi) * T);  % Number of predictors

    for trial = 1:nTrials
        rng(42 + trial + gi*1000);  % Unique seed per trial

        % True coefficients: all small but nonzero (dense weak signal)
        betaTrue = signalStrength * randn(P, 1);

        % Generate training data
        X_train = randn(T, P);
        y_train = X_train * betaTrue + sigma_eps * randn(T, 1);

        % Generate test data (same true model, fresh noise)
        X_test = randn(T, P);
        y_test = X_test * betaTrue + sigma_eps * randn(T, 1);

        % --- OLS ---
        if P < T
            betaOLS = (X_train' * X_train) \ (X_train' * y_train);
            yhat_OLS = X_test * betaOLS;
            SS_res = sum((y_test - yhat_OLS).^2);
            SS_tot = sum((y_test - mean(y_test)).^2);
            R2_OLS_oos(gi, trial) = 1 - SS_res / SS_tot;
        end
        % When P >= T, OLS is undefined (singular matrix) — left as NaN

        % --- Ridge Regression (optimal lambda via GCV) ---
        % Quick GCV: use a coarse grid and SVD-based approach
        lambdaGrid = logspace(-2, 4, 15);
        gcvScore = zeros(size(lambdaGrid));
        XtX = X_train' * X_train;
        Xty = X_train' * y_train;
        for li = 1:length(lambdaGrid)
            lam = lambdaGrid(li);
            betaL = (XtX + lam * eye(P)) \ Xty;
            yhat_l = X_train * betaL;
            res = y_train - yhat_l;
            % Effective df approximation
            df = trace(X_train * ((XtX + lam * eye(P)) \ X_train'));
            gcvScore(li) = mean(res.^2) / (1 - df/T)^2;
        end
        [~, bestIdx] = min(gcvScore);
        lambdaStar = lambdaGrid(bestIdx);

        betaRidge = (X_train' * X_train + lambdaStar * eye(P)) \ (X_train' * y_train);
        yhat_Ridge = X_test * betaRidge;
        SS_res = sum((y_test - yhat_Ridge).^2);
        SS_tot = sum((y_test - mean(y_test)).^2);
        R2_Ridge_oos(gi, trial) = 1 - SS_res / SS_tot;
    end
end

% Compute means across trials
meanR2_OLS = mean(R2_OLS_oos, 2, 'omitnan');
meanR2_Ridge = mean(R2_Ridge_oos, 2, 'omitnan');

% Visualise the results
figure('Name', 'Demo 1: Complexity Ratio', 'Position', [100 100 800 500]);
hold on;

plot(gammaRange, meanR2_OLS, 'ro-', 'LineWidth', 2, 'MarkerSize', 6, ...
    'DisplayName', 'OLS (Out-of-Sample)');
plot(gammaRange, meanR2_Ridge, 'b^-', 'LineWidth', 2, 'MarkerSize', 6, ...
    'DisplayName', 'Ridge (Out-of-Sample)');

xline(1, 'k--', 'P = T', 'LineWidth', 1.5, 'LabelOrientation', 'horizontal', ...
    'HandleVisibility', 'off');
yline(0, 'k:', 'HandleVisibility', 'off');

xlabel('Complexity Ratio \gamma = P / T', 'FontSize', 12);
ylabel('Out-of-Sample R^2', 'FontSize', 12);
title('The Virtue of Complexity: OLS Fails, Ridge Thrives', 'FontSize', 14);
legend('Location', 'southeast', 'FontSize', 11);
grid on;
hold off;

% Find optimal complexity ratio for Ridge
[bestR2, bestIdx] = max(meanR2_Ridge);
fprintf('  OLS fails when P >= T (gamma >= 1)\n');
fprintf('  Ridge optimal R² = %.4f at gamma = %.1f\n', bestR2, gammaRange(bestIdx));
fprintf('  Key insight: adding parameters IMPROVES prediction with proper regularisation\n\n');

%% Demo 2: OLS vs Ridge — Regularisation as Epistemic Humility
% -----------------------------------------------------------------------
% FROM OLS TO RIDGE
%
% The OLS estimator beta_hat = (X'X)^{-1} X'y inverts the Gram matrix.
% When eigenvalues of X'X are small (multicollinearity or P > T), the
% inverse amplifies noise.
%
% Ridge regression adds a penalty:
%   beta_hat_ridge = (X'X + lambda*I)^{-1} X'y
%
% The ridge penalty lambda*I is the mathematical equivalent of epistemic
% humility. It says: "I don't fully trust my estimated covariance
% structure, so I'll shrink toward zero."
%
% This demonstration shows:
%   1. How OLS coefficients explode under multicollinearity
%   2. How ridge tames the coefficient magnitudes
%   3. The bias-variance tradeoff as lambda increases
% -----------------------------------------------------------------------

fprintf('Demo 2: OLS vs Ridge — Regularisation as Epistemic Humility\n');
fprintf('------------------------------------------------------------\n');

rng(42);

% Generate data with multicollinearity
T = 100; P = 30;
X_base = randn(T, 5);  % 5 independent factors
% Create 30 features as noisy combinations of the 5 factors
mixing = randn(5, P);
X = X_base * mixing + 0.3 * randn(T, P);

betaTrue = zeros(P, 1);
betaTrue(1:5) = [0.5; -0.3; 0.4; -0.2; 0.1];  % Only 5 are truly relevant
y = X * betaTrue + 0.5 * randn(T, 1);

% Split into train/test
nTrain = 70; nTest = T - nTrain;
X_train = X(1:nTrain, :);     y_train = y(1:nTrain);
X_test = X(nTrain+1:end, :);  y_test = y(nTrain+1:end);

% Scan lambda values
lambdaVals = logspace(-3, 5, 100);
norms_ridge = zeros(length(lambdaVals), 1);
R2_train = zeros(length(lambdaVals), 1);
R2_test = zeros(length(lambdaVals), 1);

for i = 1:length(lambdaVals)
    lam = lambdaVals(i);
    betaRidge = (X_train' * X_train + lam * eye(P)) \ (X_train' * y_train);
    norms_ridge(i) = norm(betaRidge);

    % In-sample R²
    yhat = X_train * betaRidge;
    R2_train(i) = 1 - sum((y_train - yhat).^2) / sum((y_train - mean(y_train)).^2);

    % Out-of-sample R²
    yhat = X_test * betaRidge;
    R2_test(i) = 1 - sum((y_test - yhat).^2) / sum((y_test - mean(y_test)).^2);
end

% OLS solution for comparison
betaOLS = (X_train' * X_train) \ (X_train' * y_train);

figure('Name', 'Demo 2: OLS vs Ridge', 'Position', [100 100 1200 450]);

% Panel 1: Coefficient magnitudes
subplot(1,3,1);
bar([norm(betaOLS), norms_ridge(1), norms_ridge(30), norms_ridge(70)]);
set(gca, 'XTickLabel', {'OLS', '\lambda=0.001', '\lambda=10', '\lambda=10^4'});
ylabel('||beta||_2', 'FontSize', 12);
title('Coefficient Shrinkage', 'FontSize', 13);
grid on;

% Panel 2: Ridge trace (coefficients vs lambda)
subplot(1,3,2);
betaPaths = zeros(P, length(lambdaVals));
for i = 1:length(lambdaVals)
    betaPaths(:,i) = (X_train' * X_train + lambdaVals(i) * eye(P)) \ (X_train' * y_train);
end
semilogx(lambdaVals, betaPaths', 'LineWidth', 1);
xlabel('\lambda', 'FontSize', 12);
ylabel('Coefficient Value', 'FontSize', 12);
title('Ridge Trace: Coefficients vs \lambda', 'FontSize', 13);
grid on;

% Panel 3: Train vs Test R²
subplot(1,3,3);
semilogx(lambdaVals, R2_train, 'b-', 'LineWidth', 2, 'DisplayName', 'In-Sample R^2');
hold on;
semilogx(lambdaVals, R2_test, 'r-', 'LineWidth', 2, 'DisplayName', 'Out-of-Sample R^2');
[bestR2, bestIdx] = max(R2_test);
xline(lambdaVals(bestIdx), 'g--', 'LineWidth', 2, 'DisplayName', 'Optimal \lambda');
xlabel('\lambda', 'FontSize', 12);
ylabel('R^2', 'FontSize', 12);
title('Bias-Variance Tradeoff', 'FontSize', 13);
legend('Location', 'southwest', 'FontSize', 10);
grid on;
hold off;

fprintf('  OLS coefficient norm:  %.2f\n', norm(betaOLS));
fprintf('  Ridge (optimal) norm:  %.2f\n', norms_ridge(bestIdx));
fprintf('  OLS OOS R²:           %.4f\n', R2_test(1));
fprintf('  Ridge optimal OOS R²: %.4f  (lambda = %.2f)\n\n', bestR2, lambdaVals(bestIdx));

%% Demo 3: Portfolio Performance under Complexity
% -----------------------------------------------------------------------
% IMPACT OF COMPLEXITY ON PORTFOLIO RETURNS
%
% We build Markowitz mean-variance portfolios using return predictions
% from models of increasing complexity and measure out-of-sample
% portfolio Sharpe Ratios.
%
% Key insight: the portfolio context amplifies the bias-variance tradeoff.
% A slightly biased but low-variance model produces far better portfolios
% than an unbiased but high-variance model.
% -----------------------------------------------------------------------

fprintf('Demo 3: Portfolio Performance under Complexity\n');
fprintf('-----------------------------------------------\n');

rng(42);

N = 20;       % Number of assets
T_total = 240; % Total observations (20 years monthly)
T_train = 180; T_test = T_total - T_train;

% Simulate multi-asset returns with factor structure
nFactors = 5;
B = 0.3 * randn(N, nFactors);           % Factor loadings
factorReturns = 0.01 * randn(T_total, nFactors);
idioReturns = 0.03 * randn(T_total, N);
returns = factorReturns * B' + idioReturns;

% Add small expected return differences (signal)
mu_true = linspace(0.002, 0.008, N)';
returns = returns + repmat(mu_true', T_total, 1);

% Split
R_train = returns(1:T_train, :);
R_test = returns(T_train+1:end, :);

% Strategy 1: Equal Weight (zero complexity)
w_ew = ones(N, 1) / N;

% Strategy 2: Sample MVO (full complexity, no regularisation)
mu_hat = mean(R_train)';
Sigma_hat = cov(R_train);
w_mvo = Sigma_hat \ mu_hat;
w_mvo = w_mvo / sum(abs(w_mvo));  % Normalise

% Strategy 3: Ridged MVO (shrunk covariance)
lambdaCov = 0.01 * trace(Sigma_hat) / N;
Sigma_ridge = Sigma_hat + lambdaCov * eye(N);
w_ridge = Sigma_ridge \ mu_hat;
w_ridge = w_ridge / sum(abs(w_ridge));

% Strategy 4: Minimum Variance (ignores expected returns entirely)
onesVec = ones(N, 1);
w_minvar = Sigma_ridge \ onesVec;
w_minvar = w_minvar / sum(w_minvar);

% Compute out-of-sample portfolio returns
portRet_ew = R_test * w_ew;
portRet_mvo = R_test * w_mvo;
portRet_ridge = R_test * w_ridge;
portRet_minvar = R_test * w_minvar;

% Compute Sharpe Ratios (annualised)
SR = @(r) mean(r) / std(r) * sqrt(12);
strategies = {'Equal Weight', 'Sample MVO', 'Ridge MVO', 'Min Variance'};
weights = {w_ew, w_mvo, w_ridge, w_minvar};
portReturns = {portRet_ew, portRet_mvo, portRet_ridge, portRet_minvar};

figure('Name', 'Demo 3: Portfolio Performance', 'Position', [100 100 1200 450]);

% Panel 1: Cumulative returns
subplot(1,2,1);
hold on;
colors = lines(4);
for i = 1:4
    cumRet = cumprod(1 + portReturns{i});
    plot(cumRet, 'Color', colors(i,:), 'LineWidth', 2, 'DisplayName', strategies{i});
end
xlabel('Month (Out-of-Sample)', 'FontSize', 12);
ylabel('Cumulative Return', 'FontSize', 12);
title('Out-of-Sample Portfolio Performance', 'FontSize', 13);
legend('Location', 'northwest', 'FontSize', 10);
grid on;
hold off;

% Panel 2: Weight distributions (absolute values)
subplot(1,2,2);
weightMatrix = abs([w_ew, w_mvo, w_ridge, w_minvar]);
bar(weightMatrix);
xlabel('Asset', 'FontSize', 12);
ylabel('|Weight|', 'FontSize', 12);
title('Portfolio Weight Magnitudes', 'FontSize', 13);
legend(strategies, 'Location', 'northeast', 'FontSize', 9);
grid on;

fprintf('  Out-of-Sample Sharpe Ratios (annualised):\n');
for i = 1:4
    fprintf('    %-15s SR = %+.3f\n', strategies{i}, SR(portReturns{i}));
end
fprintf('  Key: MVO amplifies noise; Ridge MVO stabilises weights\n\n');

%% Demo 4: Shrinkage Intensity Tradeoff
% -----------------------------------------------------------------------
% OPTIMAL REGULARISATION INTENSITY
%
% How much should we shrink? Too little shrinkage leaves noise; too much
% shrinkage introduces bias by pulling everything toward zero.
%
% We trace the full frontier from "trust the data completely" (lambda=0)
% to "ignore the data completely" (lambda->infinity) and locate the
% optimal shrinkage intensity.
% -----------------------------------------------------------------------

fprintf('Demo 4: Shrinkage Intensity Tradeoff\n');
fprintf('--------------------------------------\n');

rng(42);

T = 100; P = 50;

% Generate data with a sparse signal embedded in noise
betaTrue = zeros(P, 1);
betaTrue(1:10) = 0.3 * randn(10, 1);  % Only 10 nonzero coefficients
X = randn(T, P);
y = X * betaTrue + randn(T, 1);

% Rolling walk-forward: train on first 70%, test on last 30%
nTrain = 70;
X_train = X(1:nTrain, :);     y_train = y(1:nTrain);
X_test  = X(nTrain+1:end, :); y_test  = y(nTrain+1:end);

% Sweep shrinkage parameter for Ridge and Lasso
lambdas = logspace(-3, 4, 80);
R2_ridge = zeros(length(lambdas), 1);
R2_lasso = zeros(length(lambdas), 1);
bias2_ridge = zeros(length(lambdas), 1);
var_ridge = zeros(length(lambdas), 1);

for i = 1:length(lambdas)
    lam = lambdas(i);

    % Ridge
    betaR = (X_train' * X_train + lam * eye(P)) \ (X_train' * y_train);
    yhat = X_test * betaR;
    R2_ridge(i) = 1 - sum((y_test - yhat).^2) / sum((y_test - mean(y_test)).^2);

    % Approximate bias² and variance decomposition
    bias2_ridge(i) = sum((betaR - betaTrue).^2);

    % Lasso via coordinate descent (simplified implementation)
    betaL = lassoFit(X_train, y_train, lam);
    yhat = X_test * betaL;
    R2_lasso(i) = 1 - sum((y_test - yhat).^2) / sum((y_test - mean(y_test)).^2);
end

figure('Name', 'Demo 4: Shrinkage Tradeoff', 'Position', [100 100 900 450]);

subplot(1,2,1);
semilogx(lambdas, R2_ridge, 'b-', 'LineWidth', 2, 'DisplayName', 'Ridge');
hold on;
semilogx(lambdas, R2_lasso, 'r--', 'LineWidth', 2, 'DisplayName', 'Lasso');
xlabel('\lambda (Regularisation Intensity)', 'FontSize', 12);
ylabel('Out-of-Sample R^2', 'FontSize', 12);
title('Ridge vs Lasso: Shrinkage Tradeoff', 'FontSize', 13);
legend('Location', 'southwest', 'FontSize', 11);
grid on;
hold off;

subplot(1,2,2);
semilogx(lambdas, bias2_ridge, 'r-', 'LineWidth', 2, 'DisplayName', 'Bias^2');
hold on;
semilogx(lambdas, bias2_ridge + 0.5 * lambdas'.^(-0.3), 'm--', 'LineWidth', 2, ...
    'DisplayName', 'Bias^2 + Var (schematic)');
xlabel('\lambda', 'FontSize', 12);
ylabel('Error Component', 'FontSize', 12);
title('Bias-Variance Decomposition', 'FontSize', 13);
legend('Location', 'north', 'FontSize', 11);
grid on;
hold off;

[bestR2_r, bidx] = max(R2_ridge);
[bestR2_l, lidx] = max(R2_lasso);
fprintf('  Ridge best OOS R² = %.4f at lambda = %.3f\n', bestR2_r, lambdas(bidx));
fprintf('  Lasso best OOS R² = %.4f at lambda = %.3f\n', bestR2_l, lambdas(lidx));
fprintf('  Both regularisers find a sweet spot between under- and over-shrinkage\n\n');

%% Demo 5: Model Misspecification — What Happens When the Model is Wrong
% -----------------------------------------------------------------------
% THE FATAL ASSUMPTION OF CLASSICAL QUANT
%
% Classical quant assumes the model is correct. This demo shows what
% happens when it isn't:
%   1. We generate returns from a non-linear process
%   2. We fit a linear model (misspecified)
%   3. We show that OLS is systematically biased
%   4. Ridge is also biased but less volatile
%   5. The prediction risk decomposition becomes dominated by bias
%
% This is the fundamental limitation of Era I: if the world is non-linear,
% no amount of regularisation can save a linear model.
% -----------------------------------------------------------------------

fprintf('Demo 5: Model Misspecification\n');
fprintf('-------------------------------\n');

rng(42);

T = 200; P = 5;
X = randn(T, P);

% TRUE model is non-linear: y = sin(X*beta) + interactions + noise
betaTrue = [1; -0.5; 0.3; 0.8; -0.4];
y_true = sin(X * betaTrue) + 0.5 * X(:,1) .* X(:,2) + 0.3 * randn(T, 1);

nTrain = 140;
X_train = X(1:nTrain, :);     y_train = y_true(1:nTrain);
X_test  = X(nTrain+1:end, :); y_test  = y_true(nTrain+1:end);

% Fit linear models
betaOLS = (X_train' * X_train) \ (X_train' * y_train);
lam_opt = 1.0;
betaRidge = (X_train' * X_train + lam_opt * eye(P)) \ (X_train' * y_train);

% Also fit a polynomial model (better specified)
X_poly_train = [X_train, X_train.^2, X_train(:,1).*X_train(:,2)];
X_poly_test  = [X_test,  X_test.^2,  X_test(:,1).*X_test(:,2)];
betaPoly = (X_poly_train' * X_poly_train + 0.1 * eye(size(X_poly_train,2))) \ ...
           (X_poly_train' * y_train);

% Predictions
yhat_ols   = X_test * betaOLS;
yhat_ridge = X_test * betaRidge;
yhat_poly  = X_poly_test * betaPoly;

% Compute R²
R2 = @(y,yhat) 1 - sum((y - yhat).^2) / sum((y - mean(y)).^2);

figure('Name', 'Demo 5: Misspecification', 'Position', [100 100 900 500]);

subplot(1,2,1);
scatter(y_test, yhat_ols, 40, 'r', 'filled', 'DisplayName', sprintf('OLS (R²=%.3f)', R2(y_test, yhat_ols)));
hold on;
scatter(y_test, yhat_ridge, 40, 'b', 'filled', 'DisplayName', sprintf('Ridge (R²=%.3f)', R2(y_test, yhat_ridge)));
scatter(y_test, yhat_poly, 40, 'g', 'filled', 'DisplayName', sprintf('Poly+Ridge (R²=%.3f)', R2(y_test, yhat_poly)));
plot([-2 2], [-2 2], 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
xlabel('Actual Returns', 'FontSize', 12);
ylabel('Predicted Returns', 'FontSize', 12);
title('Prediction vs Actual (Out-of-Sample)', 'FontSize', 13);
legend('Location', 'northwest', 'FontSize', 10);
grid on;
hold off;

subplot(1,2,2);
residuals_ols = y_test - yhat_ols;
residuals_poly = y_test - yhat_poly;
histogram(residuals_ols, 20, 'FaceColor', 'r', 'FaceAlpha', 0.5, 'DisplayName', 'OLS Residuals');
hold on;
histogram(residuals_poly, 20, 'FaceColor', 'g', 'FaceAlpha', 0.5, 'DisplayName', 'Poly Residuals');
xlabel('Residual', 'FontSize', 12);
ylabel('Count', 'FontSize', 12);
title('Residual Distributions', 'FontSize', 13);
legend('Location', 'northeast', 'FontSize', 10);
grid on;
hold off;

fprintf('  OOS R² — OLS:        %.4f\n', R2(y_test, yhat_ols));
fprintf('  OOS R² — Ridge:      %.4f\n', R2(y_test, yhat_ridge));
fprintf('  OOS R² — Poly+Ridge: %.4f\n', R2(y_test, yhat_poly));
fprintf('  Key: a misspecified model cannot be saved by regularisation alone\n');
fprintf('  This motivates Hour 2: we need flexible models (ML) to capture non-linearity\n\n');

%% Demo 6: Ledoit-Wolf Shrinkage of Covariance
% -----------------------------------------------------------------------
% THE SHRINKAGE-COMPLEXITY CONNECTION
%
% Ledoit-Wolf shrinkage of the covariance matrix is isomorphic to ridge
% regression in portfolio space:
%
%   Sigma_LW = alpha * F + (1 - alpha) * Sigma_hat
%
% where F is a structured target (e.g., constant-correlation or diagonal).
% Both add a diagonal "cushion" that prevents inversion of noise
% eigenvalues.
%
% This demo shows:
%   1. The eigenvalue spectrum of sample vs shrunk covariance
%   2. How shrinkage compresses the eigenvalue range
%   3. The resulting improvement in portfolio stability
% -----------------------------------------------------------------------

fprintf('Demo 6: Ledoit-Wolf Covariance Shrinkage\n');
fprintf('------------------------------------------\n');

rng(42);

N = 40;   % Assets
T = 120;  % Monthly observations (10 years)

% Simulate returns with factor structure
nFactors = 3;
B = randn(N, nFactors) * 0.3;
F_returns = randn(T, nFactors);
idio = randn(T, N) * diag(0.05 + 0.03 * rand(1, N));
returns = F_returns * B' + idio;

% Sample covariance
Sigma_sample = cov(returns);
eigSample = sort(eig(Sigma_sample), 'descend');

% Ledoit-Wolf shrinkage toward identity (scaled)
[SigmaLW, shrinkIntensity] = ledoitWolfShrinkage(returns);
eigLW = sort(eig(SigmaLW), 'descend');

% Constant-correlation target
meanVar = mean(diag(Sigma_sample));
meanCorr = (sum(sum(corr(returns))) - N) / (N * (N-1));
F_target = meanVar * (meanCorr * ones(N) + (1 - meanCorr) * eye(N));
Sigma_cc = shrinkIntensity * F_target + (1 - shrinkIntensity) * Sigma_sample;
eigCC = sort(eig(Sigma_cc), 'descend');

figure('Name', 'Demo 6: Covariance Shrinkage', 'Position', [100 100 1200 450]);

% Panel 1: Eigenvalue spectra
subplot(1,3,1);
semilogy(1:N, eigSample, 'ro-', 'LineWidth', 1.5, 'DisplayName', 'Sample');
hold on;
semilogy(1:N, eigLW, 'bs-', 'LineWidth', 1.5, 'DisplayName', 'Ledoit-Wolf');
semilogy(1:N, eigCC, 'g^-', 'LineWidth', 1.5, 'DisplayName', 'Constant-Corr');
xlabel('Eigenvalue Rank', 'FontSize', 12);
ylabel('Eigenvalue (log scale)', 'FontSize', 12);
title('Eigenvalue Spectra', 'FontSize', 13);
legend('Location', 'northeast', 'FontSize', 10);
grid on;
hold off;

% Panel 2: Condition numbers
subplot(1,3,2);
condNums = [eigSample(1)/eigSample(end), eigLW(1)/eigLW(end), eigCC(1)/eigCC(end)];
bar(condNums);
set(gca, 'XTickLabel', {'Sample', 'LW', 'Const-Corr'});
ylabel('Condition Number \kappa(\Sigma)', 'FontSize', 12);
title('Matrix Conditioning', 'FontSize', 13);
grid on;

% Panel 3: Portfolio weight stability via bootstrap
subplot(1,3,3);
nBoot = 100;
w_sample_all = zeros(N, nBoot);
w_LW_all = zeros(N, nBoot);
mu_hat = mean(returns)';

for b = 1:nBoot
    idx = randi(T, T, 1);
    R_boot = returns(idx, :);

    S_boot = cov(R_boot);
    w_sample_all(:,b) = S_boot \ mu_hat;
    w_sample_all(:,b) = w_sample_all(:,b) / sum(abs(w_sample_all(:,b)));

    [S_LW_boot, ~] = ledoitWolfShrinkage(R_boot);
    w_LW_all(:,b) = S_LW_boot \ mu_hat;
    w_LW_all(:,b) = w_LW_all(:,b) / sum(abs(w_LW_all(:,b)));
end

boxplot([std(w_sample_all, 0, 2), std(w_LW_all, 0, 2)], ...
    'Labels', {'Sample MVO', 'LW MVO'});
ylabel('Weight Std Dev Across Bootstraps', 'FontSize', 12);
title('Portfolio Stability', 'FontSize', 13);
grid on;

fprintf('  Shrinkage intensity (Ledoit-Wolf): %.3f\n', shrinkIntensity);
fprintf('  Condition number — Sample:  %.1f\n', condNums(1));
fprintf('  Condition number — LW:      %.1f\n', condNums(2));
fprintf('  Shrinkage compresses eigenvalues, stabilising portfolio weights\n\n');

%% Hour 1 Summary
% -----------------------------------------------------------------------
% TRANSITION: FROM TRUSTING MODELS TO QUESTIONING THEM
%
% Classical mindset (Hour 1):        ML mindset (Hour 2):
%   "Build the right model,    -->    "Let data reveal structure,
%    then trust its output"           then validate rigorously"
%
% KEY TAKEAWAYS FROM HOUR 1:
%   1. The bias-variance tradeoff is the foundational tension
%   2. Ridge regression is epistemic humility in mathematical form
%   3. Shrinkage is not a hack — it's the optimal response to uncertainty
%   4. But linear models cannot capture a non-linear world
%   5. This motivates the ML revolution of Hour 2
% -----------------------------------------------------------------------

fprintf('=============================================================\n');
fprintf(' HOUR 1 COMPLETE\n');
fprintf('=============================================================\n');
fprintf(' Classical Quant: We learned to TRUST models\n');
fprintf(' Then we learned WHY that trust is misplaced\n');
fprintf(' Next (Hour 2): Machine Learning expands what we can ask\n');
fprintf('=============================================================\n');

%% ========================================================================
%  LOCAL HELPER FUNCTIONS
%  ========================================================================

function beta = lassoFit(X, y, lambda)
% LASSOFIT  Coordinate descent Lasso regression
%   beta = lassoFit(X, y, lambda) fits an L1-penalised linear model.
%
%   Uses cyclic coordinate descent with soft-thresholding.
%   This is a simplified implementation for pedagogical purposes.

    [~, P] = size(X);
    beta = zeros(P, 1);
    maxIter = 500;
    tol = 1e-6;

    % Precompute X'X diagonal and X'y
    XtX_diag = sum(X.^2, 1)';

    for iter = 1:maxIter
        beta_old = beta;
        for j = 1:P
            r_j = y - X * beta + X(:,j) * beta(j);
            rho = X(:,j)' * r_j;
            % Soft thresholding
            beta(j) = sign(rho) * max(abs(rho) - lambda, 0) / XtX_diag(j);
        end
        if norm(beta - beta_old) < tol
            break;
        end
    end
end

function [SigmaLW, alpha] = ledoitWolfShrinkage(returns)
% LEDOITWOLFSHRINKAGE  Ledoit-Wolf (2004) covariance shrinkage
%   [SigmaLW, alpha] = ledoitWolfShrinkage(returns) computes the
%   optimally-shrunk covariance matrix.
%
%   Target: scaled identity matrix (mu * I)
%   The optimal shrinkage intensity minimises expected Frobenius loss.

    [T, N] = size(returns);
    meanRet = mean(returns, 1);
    X = returns - meanRet;

    % Sample covariance
    S = (X' * X) / T;

    % Shrinkage target: scaled identity
    mu = trace(S) / N;
    F = mu * eye(N);

    % Compute optimal shrinkage intensity
    % Following Ledoit & Wolf (2004) "Honey, I Shrunk the Sample Covariance"
    delta = S - F;

    % Sum of squared off-diagonal differences
    sum2 = sum(sum(delta.^2));

    % Compute asymptotic quantities
    Y = X.^2;
    phiMat = (Y' * Y) / T - S.^2;
    phi = sum(sum(phiMat));

    % Optimal alpha (shrinkage intensity)
    kappa = (phi / sum2) / T;
    alpha = max(0, min(1, kappa));

    SigmaLW = alpha * F + (1 - alpha) * S;
end
