%% ========================================================================
%  HOUR 4: AI GOVERNANCE — ASKING BETTER QUESTIONS RESPONSIBLY
%  ========================================================================
%  Columbia University Seminar: From Quant Models to AI Systems
%  Marshall Alphonso — Adjunct Faculty, Columbia University
%
%  THE QUESTION THAT CHANGED:
%  AI systems ask: "What hypotheses should we be generating and testing
%  across a vast space of possible models?"
%
%  This hour confronts the governance crisis. If classical quant tested
%  one model and ML tested dozens, autonomous systems can test thousands.
%  Without principled safeguards, the result is an epidemic of false
%  discoveries masquerading as insight.
%
%  TOPICS COVERED:
%    Demo 1 — The False Discovery Epidemic
%    Demo 2 — The Deflated Sharpe Ratio (DSR)
%    Demo 3 — CSCV & Probability of Backtest Overfitting (PBO)
%    Demo 4 — Feature Importance Triangulation (MDI, MDA, SFI)
%    Demo 5 — Fractional Differentiation: Memory with Stationarity
%    Demo 6 — Meta-Labeling: Separating Direction from Conviction
%    Demo 7 — Grand Synthesis: The Six-Stage Pipeline
%
%  REQUIRED TOOLBOXES: Statistics and Machine Learning, Financial
%  ========================================================================

%% Setup
clear; clc; close all;
rng(42);

fprintf('=============================================================\n');
fprintf(' HOUR 4: AI GOVERNANCE — ASKING BETTER QUESTIONS RESPONSIBLY\n');
fprintf('=============================================================\n\n');

%% Demo 1: The False Discovery Epidemic
% -----------------------------------------------------------------------
% THE MULTIPLE TESTING PROBLEM
%
% Proposition: Testing N independent strategies at significance level alpha:
%   P(at least one false positive) = 1 - (1 - alpha)^N
%
% At alpha=0.05, N=100: P ≈ 99.4%.
%
% SELECTION BIAS VIA THE MAXIMUM:
% The expected best Sharpe Ratio from N null strategies:
%   E[max SR_i] ≈ sigma_SR * sqrt(2 * ln(N))
%
%   N tested     Expected max SR (null)    P(≥1 false positive)
%   1            0.00                      5.0%
%   10           0.76                      40.1%
%   100          1.07                      99.4%
%   1,000        1.31                      ≈100%
%   10,000       1.52                      ≈100%
%
% An autonomous system can easily reach N=10,000 in a single day. At that
% scale, it will certainly discover strategies with SR > 1.5 — none of
% which need be genuine. Without governance, strategy search is a
% FALSE-DISCOVERY FACTORY.
% -----------------------------------------------------------------------

fprintf('Demo 1: The False Discovery Epidemic\n');
fprintf('--------------------------------------\n');

% Simulate the multiple testing trap
T = 120;  % 10 years monthly
nTrialsRange = [1, 5, 10, 50, 100, 500, 1000];
nSim = 500;  % Monte Carlo repetitions

maxSR_observed = zeros(length(nTrialsRange), nSim);

for ni = 1:length(nTrialsRange)
    N_trials = nTrialsRange(ni);
    for sim = 1:nSim
        % Generate N_trials of PURE NOISE strategies (no skill)
        noiseReturns = randn(T, N_trials) * 0.05;  % Monthly vol ~5%
        SRs = mean(noiseReturns) ./ std(noiseReturns) * sqrt(12);
        maxSR_observed(ni, sim) = max(SRs);
    end
end

% Theoretical false discovery rate
alphaLevel = 0.05;
N_fp = 1:1000;
pFalseDiscovery = 1 - (1 - alphaLevel).^N_fp;

% Theoretical expected max SR under null
sigma_SR = 1 / sqrt(T);  % SE of SR under null
expectedMaxSR = sigma_SR * sqrt(2 * log(max(nTrialsRange, 1)));

figure('Name', 'Demo 1: False Discovery', 'Position', [100 100 1300 500]);

% Panel 1: Distribution of max SR under null
subplot(1,3,1);
hold on;
colors = parula(length(nTrialsRange));
for ni = 1:length(nTrialsRange)
    histogram(maxSR_observed(ni,:), 30, 'FaceColor', colors(ni,:), ...
        'FaceAlpha', 0.4, 'DisplayName', sprintf('N=%d', nTrialsRange(ni)));
end
xline(0, 'k--', 'True SR = 0', 'LineWidth', 1.5, 'HandleVisibility', 'off');
xlabel('Maximum Observed SR', 'FontSize', 11);
ylabel('Frequency', 'FontSize', 11);
title('Max SR Under the Null (No Skill)', 'FontSize', 12);
legend('Location', 'northeast', 'FontSize', 8);
grid on;
hold off;

% Panel 2: P(false positive) vs N
subplot(1,3,2);
semilogx(N_fp, pFalseDiscovery * 100, 'b-', 'LineWidth', 2);
hold on;
yline(95, 'r--', '95%', 'LineWidth', 1.5);
xlabel('Number of Strategies Tested (N)', 'FontSize', 11);
ylabel('P(at least 1 false positive) %', 'FontSize', 11);
title('False Discovery Rate vs N', 'FontSize', 12);
grid on;
hold off;

% Panel 3: Expected max SR vs N
subplot(1,3,3);
N_range = 1:10000;
sigma_SR_annual = 1 / sqrt(T/12);
expMaxSR = sqrt(2 * log(max(N_range, 2))) / sqrt(T/12);
semilogx(N_range, expMaxSR, 'b-', 'LineWidth', 2);
hold on;
yline(1.0, 'r--', 'SR = 1.0 (looks good)', 'LineWidth', 1.5);
yline(1.5, 'm--', 'SR = 1.5 (looks great)', 'LineWidth', 1.5);
yline(2.0, 'g--', 'SR = 2.0 (too good)', 'LineWidth', 1.5);
xlabel('Number of Strategies Tested (N)', 'FontSize', 11);
ylabel('Expected Max SR (Null)', 'FontSize', 11);
title('Expected Best SR From Noise', 'FontSize', 12);
grid on;
hold off;

fprintf('  Mean max SR observed under null:\n');
for ni = 1:length(nTrialsRange)
    fprintf('    N = %5d: max SR = %.3f (all noise!)\n', ...
        nTrialsRange(ni), mean(maxSR_observed(ni,:)));
end
fprintf('  Lesson: SR = 1.5 means nothing if you tested 10,000 strategies\n\n');

%% Demo 2: The Deflated Sharpe Ratio (DSR)
% -----------------------------------------------------------------------
% A PRINCIPLED CORRECTION FOR MULTIPLE TESTING
%
% Standard Error under Non-Normality:
%   SE(SR_hat) = sqrt( (1 - gamma3*SR + (gamma4/4)*SR²) / T )
%
% where gamma3 = skewness, gamma4 = excess kurtosis
%
% DSR Formula (Lopez de Prado, 2019):
%   DSR = Phi( (SR_hat - SR_0) / SE(SR_hat) )
%
% where SR_0 is the expected max SR under the null:
%   SR_0 ≈ SE * [(1-gamma)*Phi^{-1}(1 - 1/N) + gamma*Phi^{-1}(1 - 1/(N*e))]
%
% with gamma ≈ 0.5772 (Euler-Mascheroni constant)
%
% INTERPRETATION:
%   DSR > 0.95: result survives multiple-testing correction
%   DSR < 0.50: more likely noise than signal
%
% MINIMUM SIGNIFICANT SHARPE RATIO TABLE:
%   Trials N | 5 years | 10 years | 20 years
%   ---------|---------|----------|----------
%         1  |   0.90  |   0.64   |   0.45
%        10  |   1.36  |   0.96   |   0.68
%       100  |   1.69  |   1.20   |   0.85
%     1,000  |   1.97  |   1.39   |   0.98
% -----------------------------------------------------------------------

fprintf('Demo 2: The Deflated Sharpe Ratio\n');
fprintf('----------------------------------\n');

% Generate a realistic strategy with moderate skill
T_bt = 120;  % 10 years
rng(42);
trueAlpha = 0.003;  % Small monthly alpha
stratReturns = trueAlpha + 0.04 * randn(T_bt, 1);

% Add realistic non-normality (negative skew, fat tails)
stratReturns = stratReturns - 0.02 * (randn(T_bt,1).^2 - 1);  % Negative skew
stratReturns = stratReturns + 0.01 * (randn(T_bt,1).^3);       % Excess kurtosis

% Compute observed statistics
SR_hat = mean(stratReturns) / std(stratReturns) * sqrt(12);
gamma3 = skewness(stratReturns);
gamma4 = kurtosis(stratReturns) - 3;  % Excess kurtosis

% Compute DSR for different numbers of trials
nTrialsTest = [1, 5, 10, 50, 100, 500, 1000];
DSR_values = zeros(size(nTrialsTest));
SR0_values = zeros(size(nTrialsTest));

for i = 1:length(nTrialsTest)
    [DSR_values(i), SR0_values(i)] = deflatedSharpeRatio(SR_hat, T_bt, ...
        nTrialsTest(i), gamma3, gamma4);
end

% Minimum Significant Sharpe Ratio table
backtestYears = [5, 10, 20];
trialsForTable = [1, 10, 100, 1000];
minSR_table = zeros(length(trialsForTable), length(backtestYears));

for yi = 1:length(backtestYears)
    T_y = backtestYears(yi) * 12;
    for ti = 1:length(trialsForTable)
        % Find SR such that DSR = 0.95
        srGrid = linspace(0, 3, 1000);
        for si = 1:length(srGrid)
            [dsr, ~] = deflatedSharpeRatio(srGrid(si), T_y, trialsForTable(ti), 0, 0);
            if dsr >= 0.95
                minSR_table(ti, yi) = srGrid(si);
                break;
            end
        end
    end
end

figure('Name', 'Demo 2: Deflated Sharpe Ratio', 'Position', [100 100 1200 500]);

% Panel 1: DSR vs Number of Trials
subplot(1,3,1);
semilogx(nTrialsTest, DSR_values, 'bo-', 'LineWidth', 2, 'MarkerSize', 8);
hold on;
yline(0.95, 'g--', 'DSR = 0.95 (significant)', 'LineWidth', 1.5);
yline(0.50, 'r--', 'DSR = 0.50 (coin flip)', 'LineWidth', 1.5);
xlabel('Number of Trials (N)', 'FontSize', 11);
ylabel('DSR', 'FontSize', 11);
title(sprintf('DSR vs Trials (SR_{obs}=%.2f)', SR_hat), 'FontSize', 12);
grid on;
hold off;

% Panel 2: SR₀ (null threshold) vs N
subplot(1,3,2);
semilogx(nTrialsTest, SR0_values, 'rs-', 'LineWidth', 2, 'MarkerSize', 8);
hold on;
yline(SR_hat, 'b--', sprintf('Observed SR = %.2f', SR_hat), 'LineWidth', 1.5);
xlabel('Number of Trials (N)', 'FontSize', 11);
ylabel('SR_0 (Expected Max Under Null)', 'FontSize', 11);
title('Null Threshold Rises with N', 'FontSize', 12);
grid on;
hold off;

% Panel 3: Minimum Significant SR table visualisation
subplot(1,3,3);
imagesc(minSR_table);
colorbar;
colormap(flipud(hot));
set(gca, 'XTick', 1:3, 'XTickLabel', string(backtestYears) + " yr");
set(gca, 'YTick', 1:4, 'YTickLabel', string(trialsForTable));
xlabel('Backtest Length', 'FontSize', 11);
ylabel('Trials (N)', 'FontSize', 11);
title('Minimum Significant SR (DSR>0.95)', 'FontSize', 12);
% Add text annotations
for yi = 1:length(backtestYears)
    for ti = 1:length(trialsForTable)
        text(yi, ti, sprintf('%.2f', minSR_table(ti,yi)), ...
            'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 11);
    end
end

fprintf('  Observed SR = %.3f (annualised)\n', SR_hat);
fprintf('  Skewness = %.3f, Excess Kurtosis = %.3f\n', gamma3, gamma4);
fprintf('\n  DSR by number of trials:\n');
for i = 1:length(nTrialsTest)
    status = 'SIGNIFICANT';
    if DSR_values(i) < 0.95, status = 'NOT SIGNIFICANT'; end
    if DSR_values(i) < 0.50, status = 'LIKELY NOISE'; end
    fprintf('    N = %5d: DSR = %.3f  SR_0 = %.3f  [%s]\n', ...
        nTrialsTest(i), DSR_values(i), SR0_values(i), status);
end

fprintf('\n  Minimum Significant SR table (post on the wall!):\n');
fprintf('    %-8s', 'Trials');
for yi = 1:length(backtestYears)
    fprintf(' %6d yr', backtestYears(yi));
end
fprintf('\n');
for ti = 1:length(trialsForTable)
    fprintf('    %-8d', trialsForTable(ti));
    for yi = 1:length(backtestYears)
        fprintf(' %8.2f', minSR_table(ti, yi));
    end
    fprintf('\n');
end
fprintf('\n');

%% Demo 3: CSCV & Probability of Backtest Overfitting (PBO)
% -----------------------------------------------------------------------
% COMBINATORIAL SYMMETRIC CROSS-VALIDATION
%
% Bailey et al. (2017) propose splitting the backtest into S sub-periods,
% then forming C(S, S/2) train/test combinations. For each combination:
%   1. Select the best strategy on the TRAINING half
%   2. Evaluate it on the TEST half
%   3. If the best in-sample strategy underperforms the median
%      out-of-sample, it's a sign of overfitting
%
% PBO = fraction of combinations where the IS-optimal strategy ranks
%       below median OOS.
%
% PBO > 0.50 means you are more likely to select an overfit strategy
% than a genuinely good one.
% -----------------------------------------------------------------------

fprintf('Demo 3: CSCV & Probability of Backtest Overfitting (PBO)\n');
fprintf('---------------------------------------------------------\n');

rng(42);

T_pbo = 240;  % 20 years monthly
nStrategies = 20;  % Number of candidate strategies

% Generate strategy returns: a few with genuine (weak) alpha, most are noise
alphas = zeros(nStrategies, 1);
alphas(1:3) = [0.002; 0.0015; 0.001];  % 3 strategies have true skill

stratReturns_all = zeros(T_pbo, nStrategies);
for s = 1:nStrategies
    stratReturns_all(:,s) = alphas(s) + 0.04 * randn(T_pbo, 1);
end

% CSCV: Split into S sub-periods
S = 16;  % Number of sub-periods (must be even)
subPeriodLen = floor(T_pbo / S);

% Compute strategy performance per sub-period
perfPerBlock = zeros(S, nStrategies);
for s = 1:S
    startIdx = (s-1) * subPeriodLen + 1;
    endIdx = min(s * subPeriodLen, T_pbo);
    blockRet = stratReturns_all(startIdx:endIdx, :);
    perfPerBlock(s,:) = mean(blockRet) ./ std(blockRet) * sqrt(12);
end

% Generate all C(S, S/2) combinations (sample a subset if too many)
halfS = S / 2;
nCombinations = nchoosek(S, halfS);
maxCombinations = min(nCombinations, 500);  % Cap for computation

% Generate combinations
allCombs = nchoosek(1:S, halfS);
if size(allCombs, 1) > maxCombinations
    combIdx = randperm(size(allCombs,1), maxCombinations);
    allCombs = allCombs(combIdx, :);
end
nCombs = size(allCombs, 1);

isOptRank_oos = zeros(nCombs, 1);  % OOS rank of IS-best strategy
isOptPerf_oos = zeros(nCombs, 1);  % OOS performance of IS-best strategy

for ci = 1:nCombs
    trainBlocks = allCombs(ci, :);
    testBlocks = setdiff(1:S, trainBlocks);

    % Compute IS performance (training blocks)
    perfIS = mean(perfPerBlock(trainBlocks, :), 1);
    [~, bestIS] = max(perfIS);

    % Compute OOS performance (test blocks)
    perfOOS = mean(perfPerBlock(testBlocks, :), 1);
    isOptPerf_oos(ci) = perfOOS(bestIS);

    % Rank of IS-best strategy in OOS
    [~, oosRankOrder] = sort(perfOOS, 'descend');
    isOptRank_oos(ci) = find(oosRankOrder == bestIS);
end

% PBO = fraction where IS-best ranks below median OOS
PBO = mean(isOptRank_oos > nStrategies / 2);

% Performance degradation: IS SR vs OOS SR of selected strategy
figure('Name', 'Demo 3: PBO', 'Position', [100 100 1200 450]);

% Panel 1: Distribution of OOS rank for IS-best
subplot(1,3,1);
histogram(isOptRank_oos, 1:nStrategies+1, 'FaceColor', [0.2 0.4 0.8], ...
    'FaceAlpha', 0.7);
hold on;
xline(nStrategies/2, 'r--', 'Median', 'LineWidth', 2, 'FontSize', 12);
xlabel('OOS Rank of IS-Best Strategy', 'FontSize', 11);
ylabel('Count', 'FontSize', 11);
title(sprintf('PBO = %.1f%%', PBO*100), 'FontSize', 13);
grid on;
hold off;

% Panel 2: IS vs OOS Sharpe Ratios scatter
subplot(1,3,2);
IS_SRs = zeros(nCombs, 1);
OOS_SRs = zeros(nCombs, 1);
for ci = 1:nCombs
    trainBlocks = allCombs(ci, :);
    testBlocks = setdiff(1:S, trainBlocks);
    perfIS = mean(perfPerBlock(trainBlocks, :), 1);
    [IS_SRs(ci), bestIS] = max(perfIS);
    perfOOS = mean(perfPerBlock(testBlocks, :), 1);
    OOS_SRs(ci) = perfOOS(bestIS);
end
scatter(IS_SRs, OOS_SRs, 20, 'filled', 'MarkerFaceAlpha', 0.5);
hold on;
plot([min(IS_SRs) max(IS_SRs)], [min(IS_SRs) max(IS_SRs)], 'r--', 'LineWidth', 1.5);
xlabel('In-Sample SR (best strategy)', 'FontSize', 11);
ylabel('Out-of-Sample SR', 'FontSize', 11);
title('IS vs OOS: Performance Haircut', 'FontSize', 12);
grid on;
hold off;

% Panel 3: Logit (stochastic dominance)
subplot(1,3,3);
% Relative rank normalised to [0,1]
relRank = isOptRank_oos / nStrategies;
[f, xi] = ecdf(relRank);
logitVals = log(f ./ max(1 - f, 1e-10));
plot(xi, logitVals, 'b-', 'LineWidth', 2);
hold on;
yline(0, 'r--', 'PBO = 50% line', 'LineWidth', 1.5);
xlabel('Relative OOS Rank', 'FontSize', 11);
ylabel('Logit of CDF', 'FontSize', 11);
title('Stochastic Dominance Plot', 'FontSize', 12);
grid on;
hold off;

fprintf('  PBO = %.1f%%\n', PBO * 100);
if PBO > 0.5
    fprintf('  WARNING: More likely to pick an overfit strategy than a good one!\n');
else
    fprintf('  The portfolio of strategies shows some genuine skill\n');
end
fprintf('  Mean IS SR of selected: %.3f\n', mean(IS_SRs));
fprintf('  Mean OOS SR of selected: %.3f (%.0f%% haircut)\n', ...
    mean(OOS_SRs), (1 - mean(OOS_SRs)/mean(IS_SRs))*100);
fprintf('\n');

%% Demo 4: Feature Importance Triangulation (MDI, MDA, SFI)
% -----------------------------------------------------------------------
% THREE COMPLEMENTARY METHODS TO EVALUATE FEATURES
%
% MDI — Mean Decrease Impurity (tree-based):
%   MDI(j) = (1/B) * sum_b sum_{t in T_b, v(t)=j} Delta_I(t)
%   Biased toward high-cardinality features.
%
% MDA — Mean Decrease Accuracy (permutation-based):
%   MDA(j) = (1/K) * sum_k (L_k(perm j) - L_k)
%   Fails under multicollinearity (permuting one correlated feature
%   is compensated by another).
%
% SFI — Single Feature Importance (standalone):
%   SFI(j) = OOS score using ONLY feature j
%   Misses interactions but immune to collinearity issues.
%
% GOVERNANCE RULE: A feature is trusted only if ALL THREE methods agree.
% -----------------------------------------------------------------------

fprintf('Demo 4: Feature Importance Triangulation\n');
fprintf('------------------------------------------\n');

rng(42);

% Generate data with known important features
T_fi = 500; P_fi = 15;
X_fi = randn(T_fi, P_fi);

% Add collinearity: features 11-15 are noisy copies of features 1-5
X_fi(:, 11:15) = X_fi(:, 1:5) + 0.3 * randn(T_fi, 5);

% True model: only features 1, 2, 3 matter
y_fi = 0.5*X_fi(:,1) - 0.3*X_fi(:,2) + 0.2*X_fi(:,1).*X_fi(:,3) + 0.5*randn(T_fi,1);

nTrain_fi = 350;
X_tr = X_fi(1:nTrain_fi, :);          y_tr = y_fi(1:nTrain_fi);
X_te = X_fi(nTrain_fi+1:end, :);      y_te = y_fi(nTrain_fi+1:end);

% Train a random forest
mdlRF = fitrensemble(X_tr, y_tr, 'Method', 'Bag', 'NumLearningCycles', 200, ...
    'Learners', templateTree('MinLeafSize', 5));

% METHOD 1: MDI (Mean Decrease Impurity)
mdi = predictorImportance(mdlRF);
mdi = mdi / sum(mdi);  % Normalise

% METHOD 2: MDA (Mean Decrease Accuracy via permutation)
yhat_base = predict(mdlRF, X_te);
mse_base = mean((y_te - yhat_base).^2);

mda = zeros(1, P_fi);
nPerm = 20;
for j = 1:P_fi
    mse_perm = 0;
    for p = 1:nPerm
        X_perm = X_te;
        X_perm(:, j) = X_perm(randperm(size(X_te,1)), j);
        yhat_perm = predict(mdlRF, X_perm);
        mse_perm = mse_perm + mean((y_te - yhat_perm).^2);
    end
    mda(j) = (mse_perm / nPerm - mse_base) / mse_base;
end
mda = max(mda, 0);
mda = mda / max(sum(mda), 1e-10);

% METHOD 3: SFI (Single Feature Importance)
sfi = zeros(1, P_fi);
for j = 1:P_fi
    mdlSingle = fitrensemble(X_tr(:,j), y_tr, 'Method', 'Bag', ...
        'NumLearningCycles', 100, 'Learners', templateTree('MinLeafSize', 5));
    yhat_single = predict(mdlSingle, X_te(:,j));
    sfi(j) = max(0, R2fn(y_te, yhat_single));
end
sfi = sfi / max(sum(sfi), 1e-10);

% Triangulation: features where all three agree
threshold = 0.05;  % Minimum importance in each method
trusted = (mdi > threshold) & (mda > threshold) & (sfi > threshold);

featureLabels = arrayfun(@(x) sprintf('X_%d', x), 1:P_fi, 'UniformOutput', false);

figure('Name', 'Demo 4: Feature Importance', 'Position', [100 100 1200 500]);

% Panel 1: Three methods side by side
subplot(1,2,1);
barData = [mdi', mda', sfi'];
b = bar(barData);
b(1).FaceColor = [0.2 0.4 0.8];
b(2).FaceColor = [0.8 0.2 0.2];
b(3).FaceColor = [0.2 0.7 0.3];
set(gca, 'XTickLabel', featureLabels, 'FontSize', 8);
xtickangle(45);
ylabel('Normalised Importance', 'FontSize', 11);
title('Feature Importance: Three Methods', 'FontSize', 12);
legend({'MDI (Impurity)', 'MDA (Permutation)', 'SFI (Standalone)'}, ...
    'FontSize', 9, 'Location', 'northeast');
grid on;

% Panel 2: Triangulation consensus
subplot(1,2,2);
consensusScore = mdi .* mda .* sfi;  % Product captures agreement
consensusScore = consensusScore / max(consensusScore);
barColors = zeros(P_fi, 3);
for j = 1:P_fi
    if trusted(j)
        barColors(j,:) = [0.2 0.7 0.3];  % Green = trusted
    else
        barColors(j,:) = [0.7 0.2 0.2];  % Red = not trusted
    end
end
bh = bar(consensusScore);
bh.FaceColor = 'flat';
bh.CData = barColors;
set(gca, 'XTickLabel', featureLabels, 'FontSize', 8);
xtickangle(45);
ylabel('Consensus Score (MDI x MDA x SFI)', 'FontSize', 11);
title('Triangulation: Green = All 3 Agree', 'FontSize', 12);
grid on;

trulyImportant = [1, 2, 3];  % Ground truth
fprintf('  Ground truth important features: X_1, X_2, X_3\n');
fprintf('  Collinear copies: X_11≈X_1, X_12≈X_2, X_13≈X_3, X_14≈X_4, X_15≈X_5\n');
fprintf('\n  Trusted features (all 3 methods agree): ');
fprintf('%s ', featureLabels{trusted});
fprintf('\n');
fprintf('  MDI is biased by collinear features (X_11-15 steal importance from X_1-5)\n');
fprintf('  MDA fails under collinearity (permuting X_1 is compensated by X_11)\n');
fprintf('  SFI misses interactions (X_3 only matters via X_1*X_3)\n');
fprintf('  Triangulation provides the most robust consensus\n\n');

%% Demo 5: Fractional Differentiation — Memory with Stationarity
% -----------------------------------------------------------------------
% THE OPERATOR (1-B)^d WITH d in (0,1)
%
% Bridges the gap between raw prices (d=0, non-stationary) and returns
% (d=1, memoryless):
%
%   (1-B)^d X_t = sum_k omega_k X_{t-k}
%
%   omega_k = omega_{k-1} * (-(d - k + 1) / k)
%
% The optimal d* is the MINIMUM value achieving stationarity (via ADF
% test) while preserving MAXIMUM memory (correlation with price level).
% Typically d* ≈ 0.35, preserving ~69% of price-level memory.
%
% INTUITION:
% Standard returns discard the most important piece of information in a
% price series: the LEVEL. A stock at $100 that falls 5% is not the same
% as a stock at $10 that falls 5% — the level carries information about
% support, resistance, and mean-reversion targets. Fractional diff
% retains this while satisfying stationarity requirements.
% -----------------------------------------------------------------------

fprintf('Demo 5: Fractional Differentiation\n');
fprintf('------------------------------------\n');

rng(42);

% Generate a realistic price series (random walk with drift + mean reversion)
T_fd = 1000;
logPrice = zeros(T_fd, 1);
logPrice(1) = log(100);
for t = 2:T_fd
    logPrice(t) = logPrice(t-1) + 0.0003 + 0.02 * randn;
end
price = exp(logPrice);

% Compute fractional differences for various d
dRange = 0:0.05:1.0;
fracDiffSeries = zeros(T_fd, length(dRange));
adfPvalues = zeros(length(dRange), 1);
corrWithLevel = zeros(length(dRange), 1);

for di = 1:length(dRange)
    d = dRange(di);
    fd = fracDiff(price, d, 100);  % 100-lag truncation
    fracDiffSeries(:, di) = fd;

    % ADF test for stationarity
    validIdx = ~isnan(fd) & ~isinf(fd) & fd ~= 0;
    if sum(validIdx) > 50
        try
            [~, adfPvalues(di)] = adftest(fd(validIdx));
        catch
            adfPvalues(di) = 1;  % If test fails, mark as non-stationary
        end
        corrWithLevel(di) = abs(corr(fd(validIdx), price(validIdx)));
    else
        adfPvalues(di) = 1;
        corrWithLevel(di) = 0;
    end
end

% Find optimal d*: minimum d where ADF p-value < 0.05
stationaryIdx = find(adfPvalues < 0.05);
if ~isempty(stationaryIdx)
    dStar = dRange(stationaryIdx(1));
    dStarIdx = stationaryIdx(1);
else
    dStar = 1.0;
    dStarIdx = length(dRange);
end

figure('Name', 'Demo 5: Fractional Differentiation', 'Position', [100 100 1300 500]);

% Panel 1: ADF p-value and correlation vs d
subplot(1,3,1);
yyaxis left;
plot(dRange, adfPvalues, 'b-o', 'LineWidth', 2, 'MarkerSize', 5);
yline(0.05, 'b--', 'p=0.05', 'LineWidth', 1.5);
ylabel('ADF p-value (lower = stationary)', 'FontSize', 10);
ylim([0 1]);

yyaxis right;
plot(dRange, corrWithLevel, 'r-s', 'LineWidth', 2, 'MarkerSize', 5);
ylabel('Correlation with Price Level', 'FontSize', 10);

xline(dStar, 'g--', sprintf('d* = %.2f', dStar), 'LineWidth', 2, 'FontSize', 11);
xlabel('Fractional Order d', 'FontSize', 11);
title('Stationarity vs Memory Tradeoff', 'FontSize', 12);
grid on;

% Panel 2: Time series at different d
subplot(1,3,2);
hold on;
dToPlot = [0, 0.3, dStar, 0.7, 1.0];
colors = lines(length(dToPlot));
for i = 1:length(dToPlot)
    di = find(abs(dRange - dToPlot(i)) < 0.01, 1);
    if ~isempty(di)
        fd = fracDiffSeries(:, di);
        validIdx = fd ~= 0 & ~isnan(fd);
        fdNorm = (fd(validIdx) - mean(fd(validIdx))) / std(fd(validIdx));
        plot(find(validIdx), fdNorm, 'Color', colors(i,:), 'LineWidth', 1, ...
            'DisplayName', sprintf('d=%.2f', dRange(di)));
    end
end
xlabel('Time', 'FontSize', 11);
ylabel('Normalised Value', 'FontSize', 11);
title('Fractionally Differenced Series', 'FontSize', 12);
legend('Location', 'best', 'FontSize', 8);
grid on;
hold off;

% Panel 3: Weights decay for different d
subplot(1,3,3);
maxLag = 50;
hold on;
for i = 1:length(dToPlot)
    d = dToPlot(i);
    weights = fracDiffWeights(d, maxLag);
    plot(0:maxLag, weights, 'Color', colors(i,:), 'LineWidth', 2, ...
        'DisplayName', sprintf('d=%.2f', d));
end
xlabel('Lag k', 'FontSize', 11);
ylabel('Weight \omega_k', 'FontSize', 11);
title('Fractional Difference Weights', 'FontSize', 12);
legend('Location', 'northeast', 'FontSize', 8);
grid on;
hold off;

fprintf('  Optimal d* = %.2f\n', dStar);
if dStarIdx <= length(corrWithLevel)
    fprintf('  Memory preserved (corr with level): %.1f%%\n', corrWithLevel(dStarIdx)*100);
end
fprintf('  Standard returns (d=1.0) discard ALL level information\n');
fprintf('  Fractional diff retains level memory while achieving stationarity\n\n');

%% Demo 6: Meta-Labeling — Separating Direction from Conviction
% -----------------------------------------------------------------------
% TWO-STAGE APPROACH:
%
%   Stage 1 — Primary Model: Predict trade direction (optimise for recall)
%   Stage 2 — Meta-Model: Predict trade outcome given the primary signal
%             (optimise for precision). Output probability p sizes position.
%
% Position sizing via the Kelly Criterion:
%   f* = (p(b+1) - 1) / b = p - (1-p)/b
%
% META-LABELING EMBODIES GOVERNANCE:
% The direction model asks "should we trade?"
% The meta-model asks "how confident are we?"
% By separating these questions, even a mediocre directional model can
% produce excellent risk-adjusted returns through disciplined sizing.
% -----------------------------------------------------------------------

fprintf('Demo 6: Meta-Labeling\n');
fprintf('----------------------\n');

rng(42);

% Generate a trading signal (imperfect directional model)
T_ml = 1000;
trueDirection = sign(randn(T_ml, 1));  % True up/down
noise = randn(T_ml, 1);

% Primary model prediction: correct ~55% of the time (weak signal)
signalStrength = 0.3;
primarySignal = sign(signalStrength * trueDirection + noise);

% Actual returns proportional to direction
actualReturns = 0.02 * trueDirection + 0.03 * randn(T_ml, 1);

% Stage 1: Evaluate primary model
primaryCorrect = (primarySignal == trueDirection);
primaryAccuracy = mean(primaryCorrect);

% Create meta-features: characteristics of when primary model is right
metaFeatures = zeros(T_ml, 5);
metaFeatures(:,1) = abs(signalStrength * trueDirection + noise);  % Signal magnitude
metaFeatures(:,2) = [0; abs(actualReturns(1:end-1))];             % Recent volatility
metaFeatures(:,3) = movmean([0; primaryCorrect(1:end-1)], 20);    % Recent accuracy
metaFeatures(:,4) = movstd(actualReturns, 20);                    % Rolling vol
metaFeatures(:,5) = randn(T_ml, 1);                               % Noise feature

% Meta-labels: 1 if primary model's trade would be profitable
metaLabels = double(primarySignal .* actualReturns > 0);

% Split (train on first 700, test on last 300)
nTr_ml = 700;
X_meta_train = metaFeatures(1:nTr_ml, :);
y_meta_train = metaLabels(1:nTr_ml);
X_meta_test  = metaFeatures(nTr_ml+1:end, :);
y_meta_test  = metaLabels(nTr_ml+1:end);

% Stage 2: Train meta-model (classify: will this trade be profitable?)
metaModel = fitcensemble(X_meta_train, y_meta_train, ...
    'Method', 'Bag', 'NumLearningCycles', 100);

% Get probability scores
[~, metaScores] = predict(metaModel, X_meta_test);
metaProbability = metaScores(:, 2);  % P(profitable)

% Kelly-based position sizing
b = 1;  % Assume symmetric payoff
kellyFraction = max(0, metaProbability - (1 - metaProbability) / b);
kellyFraction = kellyFraction / max(kellyFraction);  % Normalise to [0,1]

% Compute strategy returns
testReturns = actualReturns(nTr_ml+1:end);
testSignal = primarySignal(nTr_ml+1:end);

% Strategy 1: Primary model only (equal size)
ret_primary = testSignal .* testReturns;

% Strategy 2: Meta-labeled (Kelly sized)
ret_metalabel = testSignal .* testReturns .* kellyFraction;

% Strategy 3: Oracle (perfect sizing = primary * |true direction|)
ret_oracle = testSignal .* testReturns .* double(primarySignal(nTr_ml+1:end) == trueDirection(nTr_ml+1:end));

SR_primary = mean(ret_primary) / std(ret_primary) * sqrt(252);
SR_meta = mean(ret_metalabel) / std(ret_metalabel) * sqrt(252);
SR_oracle = mean(ret_oracle) / std(ret_oracle) * sqrt(252);

figure('Name', 'Demo 6: Meta-Labeling', 'Position', [100 100 1300 500]);

% Panel 1: Cumulative returns comparison
subplot(1,3,1);
cumRet_primary = cumprod(1 + ret_primary);
cumRet_meta = cumprod(1 + ret_metalabel);
cumRet_oracle = cumprod(1 + ret_oracle);
plot(cumRet_primary, 'b-', 'LineWidth', 1.5, 'DisplayName', sprintf('Primary (SR=%.2f)', SR_primary));
hold on;
plot(cumRet_meta, 'r-', 'LineWidth', 2, 'DisplayName', sprintf('Meta-Labeled (SR=%.2f)', SR_meta));
plot(cumRet_oracle, 'g--', 'LineWidth', 1.5, 'DisplayName', sprintf('Oracle (SR=%.2f)', SR_oracle));
xlabel('Trade', 'FontSize', 11);
ylabel('Cumulative Return', 'FontSize', 11);
title('Meta-Labeling: Direction + Conviction', 'FontSize', 12);
legend('Location', 'northwest', 'FontSize', 9);
grid on;
hold off;

% Panel 2: Position sizing distribution
subplot(1,3,2);
histogram(kellyFraction, 30, 'FaceColor', [0.2 0.4 0.8], 'FaceAlpha', 0.7);
xlabel('Kelly Fraction (Position Size)', 'FontSize', 11);
ylabel('Count', 'FontSize', 11);
title('Meta-Model Position Sizing', 'FontSize', 12);
grid on;

% Panel 3: Confusion matrix of meta-model
subplot(1,3,3);
metaPrediction = double(metaProbability > 0.5);
cm = confusionmat(y_meta_test, metaPrediction);
confusionchart(cm, {'No Trade', 'Trade'});
title('Meta-Model Confusion Matrix', 'FontSize', 12);

fprintf('  Primary model accuracy: %.1f%%\n', primaryAccuracy * 100);
fprintf('  Strategy Sharpe Ratios (annualised):\n');
fprintf('    Primary only (equal size): %.3f\n', SR_primary);
fprintf('    Meta-labeled (Kelly size): %.3f\n', SR_meta);
fprintf('    Oracle (perfect sizing):   %.3f\n', SR_oracle);
fprintf('  Meta-labeling improves risk-adjusted returns via bet sizing\n');
fprintf('  Separating direction from conviction is a governance principle\n\n');

%% Demo 7: Grand Synthesis — The Six-Stage Pipeline
% -----------------------------------------------------------------------
% THE SEMINAR'S TEN TOPICS COMPOSE INTO A UNIFIED PIPELINE:
%
%   1. FRACTIONALISE: d* ≈ 0.35 — stationarity + memory preservation
%   2. ORTHOGONALISE: PCA + MP — true factors from latent structure
%   3. DENOISE: Sigma_tilde — stable covariance estimation
%   4. SELECT FEATURES: MDI/MDA/SFI — feature consensus across 3 methods
%   5. META-LABEL: bet sizing — confidence-based position sizing
%   6. ALLOCATE: HRP / denoised MVO — inversion-free or denoised alloc
%
%   Deflated Sharpe Ratio + PBO at every stage
%
% EACH STAGE ASKS A PROGRESSIVELY MORE REFINED QUESTION:
%   Stage 1: What d preserves memory?
%   Stage 2: What are the true factors?
%   Stage 3: What is the true covariance?
%   Stage 4: Which features are real?
%   Stage 5: How confident is this trade?
%   Stage 6: How should I allocate?
% -----------------------------------------------------------------------

fprintf('Demo 7: Grand Synthesis — The Six-Stage Pipeline\n');
fprintf('--------------------------------------------------\n');

% Create a visual summary of the pipeline
figure('Name', 'Demo 7: The Six-Stage Pipeline', 'Position', [100 100 1100 700]);

% Pipeline flow diagram (using annotations)
subplot(3,2,1);
title('Stage 1: Fractionalise', 'FontSize', 13, 'FontWeight', 'bold');
text(0.5, 0.7, 'd* \approx 0.35', 'FontSize', 16, 'HorizontalAlignment', 'center');
text(0.5, 0.4, 'Stationarity +', 'FontSize', 11, 'HorizontalAlignment', 'center');
text(0.5, 0.2, 'Memory Preservation', 'FontSize', 11, 'HorizontalAlignment', 'center');
axis off;

subplot(3,2,2);
title('Stage 2: Orthogonalise', 'FontSize', 13, 'FontWeight', 'bold');
text(0.5, 0.7, 'PCA + MP Law', 'FontSize', 16, 'HorizontalAlignment', 'center');
text(0.5, 0.4, 'True Factors from', 'FontSize', 11, 'HorizontalAlignment', 'center');
text(0.5, 0.2, 'Latent Structure', 'FontSize', 11, 'HorizontalAlignment', 'center');
axis off;

subplot(3,2,3);
title('Stage 3: Denoise', 'FontSize', 13, 'FontWeight', 'bold');
text(0.5, 0.7, '\Sigma_{denoised}', 'FontSize', 16, 'HorizontalAlignment', 'center');
text(0.5, 0.4, 'Stable Covariance', 'FontSize', 11, 'HorizontalAlignment', 'center');
text(0.5, 0.2, 'Estimation', 'FontSize', 11, 'HorizontalAlignment', 'center');
axis off;

subplot(3,2,4);
title('Stage 4: Select Features', 'FontSize', 13, 'FontWeight', 'bold');
text(0.5, 0.7, 'MDI \cap MDA \cap SFI', 'FontSize', 16, 'HorizontalAlignment', 'center');
text(0.5, 0.4, 'Consensus Across', 'FontSize', 11, 'HorizontalAlignment', 'center');
text(0.5, 0.2, '3 Methods', 'FontSize', 11, 'HorizontalAlignment', 'center');
axis off;

subplot(3,2,5);
title('Stage 5: Meta-Label', 'FontSize', 13, 'FontWeight', 'bold');
text(0.5, 0.7, 'f* = p - (1-p)/b', 'FontSize', 16, 'HorizontalAlignment', 'center');
text(0.5, 0.4, 'Confidence-Based', 'FontSize', 11, 'HorizontalAlignment', 'center');
text(0.5, 0.2, 'Position Sizing', 'FontSize', 11, 'HorizontalAlignment', 'center');
axis off;

subplot(3,2,6);
title('Stage 6: Allocate', 'FontSize', 13, 'FontWeight', 'bold');
text(0.5, 0.7, 'HRP / Denoised MVO', 'FontSize', 16, 'HorizontalAlignment', 'center');
text(0.5, 0.4, 'Inversion-Free or', 'FontSize', 11, 'HorizontalAlignment', 'center');
text(0.5, 0.2, 'Denoised Allocation', 'FontSize', 11, 'HorizontalAlignment', 'center');
axis off;

sgtitle({'The Six-Stage Pipeline', ...
    'Deflated Sharpe Ratio + PBO at Every Stage'}, ...
    'FontSize', 15, 'FontWeight', 'bold');

fprintf('  THE PIPELINE AS A SEQUENCE OF BETTER QUESTIONS:\n\n');
fprintf('  Stage  Question                             Why it is better\n');
fprintf('  %s\n', repmat('-', 1, 75));
fprintf('  1      What d preserves memory?             Asks how much history matters\n');
fprintf('  2      What are the true factors?            Reveals covariance structure\n');
fprintf('  3      What is the true covariance?          Separates signal from noise\n');
fprintf('  4      Which features are real?              Requires 3-method consensus\n');
fprintf('  5      How confident is this trade?          Separates direction from conviction\n');
fprintf('  6      How should I allocate?                Survives estimation error\n');
fprintf('\n');
fprintf('  GOVERNANCE AS COMPETITIVE ADVANTAGE:\n');
fprintf('  The DSR, PBO, feature triangulation, and meta-labeling are not\n');
fprintf('  bureaucratic overhead — they are the infrastructure that separates\n');
fprintf('  genuine insight from confident-sounding noise.\n\n');

%% Hour 4 Summary & Full Workshop Closing
% -----------------------------------------------------------------------
% THE SEMINAR'S CENTRAL THESIS, REVISITED:
%
%   Era I:  "What is the risk of this portfolio?"
%   Era II: "What patterns predict risk we're missing?"
%   Era III: "What questions should we be asking that we haven't
%             thought to ask?"
%
% Each era expanded the scope of inquiry — and each expansion brought
% new failure modes. The tools of Hour 4 (DSR, PBO, feature triangulation,
% fractional differentiation, meta-labeling) constitute the governance
% infrastructure that transforms AI-era risk management from an
% overconfidence machine into a disciplined discovery engine.
%
% CLOSING QUESTIONS FOR THE NEXT GENERATION:
%   1. Regime detection: Can systems learn when their own models enter
%      unseen regimes?
%   2. Causal structure: Can we move from prediction to causation?
%   3. Adversarial robustness: Strategies robust to adversarial exploitation?
%   4. Governance scaling: DSR-style corrections for millions of hypotheses?
%   5. Interpretability: Acting on risks no human anticipated?
% -----------------------------------------------------------------------

fprintf('=============================================================\n');
fprintf(' HOUR 4 COMPLETE — FULL WORKSHOP SYNTHESIS\n');
fprintf('=============================================================\n');
fprintf('\n');
fprintf(' Era I:   Classical Quant — trusted the model\n');
fprintf(' Era II:  Machine Learning — expanded the scope\n');
fprintf(' Era III: AI Governance — policed the discoveries\n');
fprintf('\n');
fprintf(' Each generation succeeds not by building better models,\n');
fprintf(' but by enabling practitioners to ask BETTER QUESTIONS.\n');
fprintf('\n');
fprintf(' The scarce resource is not model capacity\n');
fprintf(' but EPISTEMIC DISCIPLINE.\n');
fprintf('=============================================================\n');

%% ========================================================================
%  LOCAL HELPER FUNCTIONS
%  ========================================================================

function [DSR, SR0] = deflatedSharpeRatio(SR_hat, T, N, gamma3, gamma4)
% DEFLATEDSHARPERATIO  Compute the Deflated Sharpe Ratio
%   [DSR, SR0] = deflatedSharpeRatio(SR_hat, T, N, gamma3, gamma4)
%
%   INPUTS:
%     SR_hat - Observed annualised Sharpe Ratio
%     T      - Number of monthly observations
%     N      - Number of strategies tested
%     gamma3 - Skewness of returns
%     gamma4 - Excess kurtosis of returns
%
%   OUTPUTS:
%     DSR    - Deflated Sharpe Ratio (probability that SR is genuine)
%     SR0    - Expected max SR under the null
%
%   REFERENCE: Lopez de Prado (2019), "The Deflated Sharpe Ratio"

    % Convert to monthly SR for SE calculation
    SR_monthly = SR_hat / sqrt(12);

    % Standard Error of the Sharpe Ratio under non-normality (Eq. 18)
    SE_SR = sqrt((1 - gamma3 * SR_monthly + (gamma4/4) * SR_monthly^2) / T);

    % Expected max SR under the null (Eq. 20)
    % Using the approximation from Bailey & Lopez de Prado
    eulerGamma = 0.5772;  % Euler-Mascheroni constant

    if N > 1
        z1 = norminv(1 - 1/N);
        z2 = norminv(1 - 1/(N * exp(1)));
        SR0 = SE_SR * ((1 - eulerGamma) * z1 + eulerGamma * z2);
    else
        SR0 = 0;
    end

    % Annualise SR0 for comparison with SR_hat
    SR0_annual = SR0 * sqrt(12);

    % DSR (Eq. 19)
    SE_annual = SE_SR * sqrt(12);
    DSR = normcdf((SR_hat - SR0_annual) / max(SE_annual, 1e-10));
    SR0 = SR0_annual;
end

function fd = fracDiff(series, d, maxLag)
% FRACDIFF  Apply fractional differentiation operator (1-B)^d
%   fd = fracDiff(series, d, maxLag)
%
%   Uses the binomial series expansion truncated at maxLag:
%     (1-B)^d X_t = sum_{k=0}^{maxLag} omega_k * X_{t-k}
%     omega_k = omega_{k-1} * (-(d - k + 1) / k)
%
%   INPUTS:
%     series - Price or log-price series (T x 1)
%     d      - Fractional order (0=prices, 1=returns)
%     maxLag - Maximum lag for weight truncation
%
%   OUTPUT:
%     fd     - Fractionally differenced series

    T = length(series);
    weights = fracDiffWeights(d, maxLag);

    fd = zeros(T, 1);
    for t = (maxLag+1):T
        fd(t) = sum(weights .* series(t:-1:t-maxLag));
    end
end

function weights = fracDiffWeights(d, maxLag)
% FRACDIFFWEIGHTS  Compute fractional difference weights
%   weights = fracDiffWeights(d, maxLag)
%
%   omega_0 = 1
%   omega_k = omega_{k-1} * (-(d - k + 1) / k)

    weights = zeros(maxLag + 1, 1);
    weights(1) = 1;
    for k = 1:maxLag
        weights(k+1) = weights(k) * (-(d - k + 1) / k);
    end
end

function R2 = R2fn(ytrue, ypred)
% R2FN  Compute R-squared (coefficient of determination)
    SS_res = sum((ytrue - ypred).^2);
    SS_tot = sum((ytrue - mean(ytrue)).^2);
    R2 = 1 - SS_res / SS_tot;
end
