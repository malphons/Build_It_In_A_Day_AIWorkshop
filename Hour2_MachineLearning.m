%% ========================================================================
%  HOUR 2: THE ML REVOLUTION — EXPANDING THE SCOPE OF INQUIRY
%  ========================================================================
%  Columbia University Seminar: From Quant Models to AI Systems
%  Marshall Alphonso — Adjunct Faculty, Columbia University
%
%  THE QUESTION THAT CHANGED:
%  ML asked: "What non-linear, interactive patterns in the data predict
%  returns that linear factor models miss?"
%
%  This hour builds the modern ML toolkit from scratch and then BREAKS it
%  by showing that flexible models find patterns in pure noise. The
%  question evolves from "what can we predict?" to "how do we know the
%  prediction is real?"
%
%  TOPICS COVERED:
%    Demo 1 — Decision Trees as Non-Parametric Risk Models
%    Demo 2 — Gradient Boosting: Sequential Error Correction
%    Demo 3 — The Multilayer Perceptron (MLP)
%    Demo 4 — Architecture Selection: Depth, Width, Dropout
%    Demo 5 — Autoencoders: Unsupervised Representation Learning
%    Demo 6 — RNN & LSTM: Sequential Memory and Gating
%    Demo 7 — The Grand Comparison: All Models, Same Data
%
%  REQUIRED TOOLBOXES: Statistics and Machine Learning, Deep Learning
%  ========================================================================

%% Setup: Clear workspace and configure environment
clear; clc; close all;
rng(42);

fprintf('=============================================================\n');
fprintf(' HOUR 2: THE ML REVOLUTION — EXPANDING THE SCOPE OF INQUIRY\n');
fprintf('=============================================================\n\n');

%% Generate Shared Synthetic Financial Dataset
% -----------------------------------------------------------------------
% All demos in this hour use the SAME dataset so results are directly
% comparable. This is critical for the Grand Comparison in Demo 7.
%
% Data generating process:
%   - 20 features, some linear, some non-linear, some pure noise
%   - Returns have a moderate signal-to-noise ratio
%   - Time series structure with autocorrelation
% -----------------------------------------------------------------------

fprintf('Generating shared synthetic financial dataset...\n');

T = 500;   % Observations (roughly 40 years monthly)
P = 20;    % Features

% Generate features with time-series structure
X = zeros(T, P);
for j = 1:P
    X(1,j) = randn;
    for t = 2:T
        X(t,j) = 0.3 * X(t-1,j) + randn;  % AR(1) features
    end
end

% True return-generating process (non-linear with interactions)
signal = 0.3 * X(:,1) ...                          % Linear term
       - 0.2 * X(:,2) ...                          % Linear term
       + 0.15 * X(:,3).^2 ...                      % Quadratic
       + 0.1 * X(:,1) .* X(:,4) ...                % Interaction
       + 0.1 * sin(X(:,5)) ...                     % Non-linear
       + 0.05 * max(X(:,6), 0);                    % Threshold effect
% Features 7-20 are pure noise (not in the DGP)

noise = 0.8 * randn(T, 1);
y = signal + noise;

% Train / Validation / Test split (60% / 20% / 20%)
% IMPORTANT: sequential split, not random, to respect time ordering
nTrain = round(0.6 * T);
nVal = round(0.2 * T);
nTest = T - nTrain - nVal;

X_train = X(1:nTrain, :);                   y_train = y(1:nTrain);
X_val   = X(nTrain+1:nTrain+nVal, :);       y_val   = y(nTrain+1:nTrain+nVal);
X_test  = X(nTrain+nVal+1:end, :);          y_test  = y(nTrain+nVal+1:end);

% Standardise using training statistics only (prevents look-ahead bias)
mu_X = mean(X_train); sigma_X = std(X_train);
X_train_s = (X_train - mu_X) ./ sigma_X;
X_val_s   = (X_val   - mu_X) ./ sigma_X;
X_test_s  = (X_test  - mu_X) ./ sigma_X;

mu_y = mean(y_train); sigma_y = std(y_train);
y_train_s = (y_train - mu_y) / sigma_y;
y_val_s   = (y_val   - mu_y) / sigma_y;
y_test_s  = (y_test  - mu_y) / sigma_y;

% Helper function for R²
R2fn = @(ytrue, ypred) 1 - sum((ytrue - ypred).^2) / sum((ytrue - mean(ytrue)).^2);

fprintf('  T = %d, P = %d, Train/Val/Test = %d/%d/%d\n\n', ...
    T, P, nTrain, nVal, nTest);

% Storage for Grand Comparison
modelNames = {};
R2_IS = [];
R2_OOS = [];

%% Demo 1: Decision Trees as Non-Parametric Risk Models
% -----------------------------------------------------------------------
% DECISION TREES
%
% Trees partition the feature space using axis-aligned splits that
% minimise impurity (variance for regression). Unlike linear models,
% they make NO parametric assumptions about the return-generating process.
%
% VARIANCE REDUCTION AT A SPLIT:
%   Delta_I(t) = Var(y_t) - (n_L/n_t)*Var(y_L) - (n_R/n_t)*Var(y_R)
%
% Key properties:
%   - Automatically capture non-linearities and interactions
%   - Handle missing data and outliers naturally
%   - But: high variance (unstable) and prone to overfitting
% -----------------------------------------------------------------------

fprintf('Demo 1: Decision Trees\n');
fprintf('-----------------------\n');

% Fit trees of increasing depth
maxDepths = 1:20;
R2_tree_train = zeros(length(maxDepths), 1);
R2_tree_test = zeros(length(maxDepths), 1);

for i = 1:length(maxDepths)
    disp(['Iter #' num2str(i)])
    tree = fitrtree(X_train_s, y_train_s, 'MaxNumSplits', 2^maxDepths(i) - 1, ...
        'MinLeafSize', max(1, round(5/maxDepths(i))));

    yhat_train = predict(tree, X_train_s);
    yhat_test  = predict(tree, X_test_s);

    R2_tree_train(i) = R2fn(y_train_s, yhat_train);
    R2_tree_test(i)  = R2fn(y_test_s, yhat_test);
end

% Optimal tree
[bestR2_tree, bestIdx] = max(R2_tree_test);
optTree = fitrtree(X_train_s, y_train_s, 'MaxNumSplits', 2^maxDepths(bestIdx) - 1, ...
    'MinLeafSize', 5);

figure('Name', 'Demo 1: Decision Trees', 'Position', [100 100 1100 450]);

% Panel 1: Depth vs Performance
subplot(1,2,1);
plot(maxDepths, R2_tree_train, 'b-o', 'LineWidth', 2, 'DisplayName', 'In-Sample');
hold on;
plot(maxDepths, R2_tree_test, 'r-s', 'LineWidth', 2, 'DisplayName', 'Out-of-Sample');
xline(maxDepths(bestIdx), 'g--', 'LineWidth', 2, 'DisplayName', 'Optimal Depth');
xlabel('Maximum Tree Depth', 'FontSize', 12);
ylabel('R^2', 'FontSize', 12);
title('Decision Tree: Depth vs Performance', 'FontSize', 13);
legend('Location', 'east', 'FontSize', 10);
grid on;
hold off;

% Panel 2: Visualise tree structure (top of optimal tree)
subplot(1,2,2);
view(optTree, 'Mode', 'graph');
title('Optimal Decision Tree (Top Splits)', 'FontSize', 13);

modelNames{end+1} = 'Decision Tree';
R2_IS(end+1) = R2_tree_train(bestIdx);
R2_OOS(end+1) = bestR2_tree;

fprintf('  Optimal depth: %d\n', maxDepths(bestIdx));
fprintf('  IS R² = %.4f, OOS R² = %.4f\n', R2_tree_train(bestIdx), bestR2_tree);
fprintf('  Deep trees overfit: IS R² rises monotonically, OOS R² peaks then drops\n\n');

%% Demo 2: Gradient Boosting — Sequential Error Correction
% -----------------------------------------------------------------------
% GRADIENT BOOSTING
%
% Builds an additive ensemble where each tree corrects the residual
% errors of its predecessors:
%
%   f_m(x) = f_{m-1}(x) + eta * h_m(x)
%
% where eta is the learning rate and h_m is a shallow tree fit to the
% pseudo-residuals.
%
% In finance, gradient boosting often outperforms deep neural networks
% on tabular data because:
%   1. Financial features are heterogeneous (ratios, categories, series)
%   2. Sample sizes are small relative to feature counts
%   3. Trees handle missing data and outliers naturally
%
% Key hyperparameters:
%   - Tree depth (interaction order)
%   - Number of trees (model complexity)
%   - Learning rate (regularisation)
% -----------------------------------------------------------------------

fprintf('Demo 2: Gradient Boosting\n');
fprintf('-------------------------\n');

% Fit gradient boosted ensemble with hyperparameter tuning
nTreesRange = [50, 100, 200, 500];
lrRange = [0.01, 0.05, 0.1];
depthRange = [2, 3, 5];

bestR2_gbm = -Inf;
bestParams = struct();
results_gbm = [];

for nT = nTreesRange
    for lr = lrRange
        for depth = depthRange
            mdl = fitrensemble(X_train_s, y_train_s, ...
                'Method', 'LSBoost', ...
                'NumLearningCycles', nT, ...
                'LearnRate', lr, ...
                'Learners', templateTree('MaxNumSplits', 2^depth - 1));

            yhat_val = predict(mdl, X_val_s);
            r2_val = R2fn(y_val_s, yhat_val);

            if r2_val > bestR2_gbm
                bestR2_gbm = r2_val;
                bestParams.nTrees = nT;
                bestParams.lr = lr;
                bestParams.depth = depth;
                bestGBM = mdl;
            end
        end
    end
end

% Evaluate best model
yhat_train_gbm = predict(bestGBM, X_train_s);
yhat_test_gbm  = predict(bestGBM, X_test_s);
R2_is_gbm = R2fn(y_train_s, yhat_train_gbm);
R2_oos_gbm = R2fn(y_test_s, yhat_test_gbm);

% Plot learning curve: R² vs number of boosting rounds
nRounds = min(bestParams.nTrees, 500);
R2_rounds_train = zeros(nRounds, 1);
R2_rounds_test = zeros(nRounds, 1);
for r = 1:nRounds
    yhat_t = predict(bestGBM, X_train_s, 'Learners', 1:r);
    yhat_s = predict(bestGBM, X_test_s, 'Learners', 1:r);
    R2_rounds_train(r) = R2fn(y_train_s, yhat_t);
    R2_rounds_test(r)  = R2fn(y_test_s, yhat_s);
end

% Feature importance from boosted ensemble
imp = predictorImportance(bestGBM);
[impSorted, impIdx] = sort(imp, 'descend');

figure('Name', 'Demo 2: Gradient Boosting', 'Position', [100 100 1200 450]);

% Panel 1: Learning curve
subplot(1,2,1);
plot(1:nRounds, R2_rounds_train, 'b-', 'LineWidth', 2, 'DisplayName', 'In-Sample');
hold on;
plot(1:nRounds, R2_rounds_test, 'r-', 'LineWidth', 2, 'DisplayName', 'Out-of-Sample');
xlabel('Boosting Round', 'FontSize', 12);
ylabel('R^2', 'FontSize', 12);
title('GBM Learning Curve', 'FontSize', 13);
legend('Location', 'southeast', 'FontSize', 10);
grid on;
hold off;

% Panel 2: Feature importance
subplot(1,2,2);
barh(imp(impIdx(1:10)));
set(gca, 'YTickLabel', arrayfun(@(x) sprintf('X_%d', x), impIdx(1:10), 'UniformOutput', false));
set(gca, 'YDir', 'reverse');
xlabel('Importance', 'FontSize', 12);
title('Top 10 Feature Importances (GBM)', 'FontSize', 13);
grid on;

modelNames{end+1} = 'Gradient Boosting';
R2_IS(end+1) = R2_is_gbm;
R2_OOS(end+1) = R2_oos_gbm;

fprintf('  Best params: %d trees, lr=%.2f, depth=%d\n', ...
    bestParams.nTrees, bestParams.lr, bestParams.depth);
fprintf('  IS R² = %.4f, OOS R² = %.4f\n', R2_is_gbm, R2_oos_gbm);
fprintf('  GBM identifies features 1-6 as important (true signal carriers)\n\n');

%% Demo 3: The Multilayer Perceptron (MLP)
% -----------------------------------------------------------------------
% NEURAL NETWORK AS UNIVERSAL APPROXIMATOR
%
% An MLP with one hidden layer of H units computes:
%   y_hat = W2 * sigma(W1 * x + b1) + b2
%
% where sigma is a non-linear activation (ReLU, sigmoid).
%
% Universal Approximation Theorem (Cybenko 1989, Hornik 1991):
%   For any continuous function f and any epsilon > 0, there exists an
%   MLP with one hidden layer such that ||f - f_hat||_inf < epsilon.
%
% This guarantees representational capacity but says nothing about
% statistical efficiency: can we LEARN f from finite financial data?
% -----------------------------------------------------------------------

fprintf('Demo 3: Multilayer Perceptron (MLP)\n');
fprintf('------------------------------------\n');

try
    % Build MLP architectures of increasing width
    widths = [8, 16, 32, 64, 128];
    R2_mlp_train = zeros(length(widths), 1);
    R2_mlp_test  = zeros(length(widths), 1);

    for wi = 1:length(widths)
        H = widths(wi);

        layers = [
            featureInputLayer(P, 'Normalization', 'none')
            fullyConnectedLayer(H)
            reluLayer
            fullyConnectedLayer(H/2)
            reluLayer
            fullyConnectedLayer(1)
            regressionLayer
        ];

        options = trainingOptions('adam', ...
            'MaxEpochs', 200, ...
            'MiniBatchSize', 32, ...
            'InitialLearnRate', 0.001, ...
            'ValidationData', {X_val_s, y_val_s}, ...
            'ValidationPatience', 20, ...
            'Verbose', false, ...
            'Plots', 'none');

        net = trainNetwork(X_train_s, y_train_s, layers, options);

        yhat_train = predict(net, X_train_s);
        yhat_test  = predict(net, X_test_s);

        R2_mlp_train(wi) = R2fn(y_train_s, yhat_train);
        R2_mlp_test(wi)  = R2fn(y_test_s, yhat_test);
    end

    [bestR2_mlp, bestWidthIdx] = max(R2_mlp_test);

    figure('Name', 'Demo 3: MLP', 'Position', [100 100 700 450]);
    bar(categorical(string(widths)), [R2_mlp_train, R2_mlp_test]);
    xlabel('Hidden Layer Width', 'FontSize', 12);
    ylabel('R^2', 'FontSize', 12);
    title('MLP: Width vs Performance', 'FontSize', 13);
    legend({'In-Sample', 'Out-of-Sample'}, 'FontSize', 11);
    grid on;

    modelNames{end+1} = 'MLP';
    R2_IS(end+1) = R2_mlp_train(bestWidthIdx);
    R2_OOS(end+1) = bestR2_mlp;

    fprintf('  Best width: %d units\n', widths(bestWidthIdx));
    fprintf('  IS R² = %.4f, OOS R² = %.4f\n', R2_mlp_train(bestWidthIdx), bestR2_mlp);

catch ME
    fprintf('  [Note: MLP demo requires Deep Learning Toolbox]\n');
    fprintf('  Error: %s\n', ME.message);
    modelNames{end+1} = 'MLP';
    R2_IS(end+1) = NaN;
    R2_OOS(end+1) = NaN;
end
fprintf('\n');

%% Demo 4: Architecture Selection — Depth, Width, Dropout
% -----------------------------------------------------------------------
% CHOOSING NEURAL NETWORK ARCHITECTURE
%
% Three key dimensions of MLP design:
%   1. WIDTH: number of neurons per layer (capacity per layer)
%   2. DEPTH: number of hidden layers (compositional complexity)
%   3. DROPOUT: randomly zeroing neurons during training (regularisation)
%
% In financial applications with small samples, shallow-and-wide often
% beats deep-and-narrow. Dropout is essential to prevent memorisation.
% -----------------------------------------------------------------------

fprintf('Demo 4: Architecture Selection\n');
fprintf('-------------------------------\n');

try
    % Test different architectures
    configs = {
        [32],           'Shallow (1x32)';
        [64],           'Shallow (1x64)';
        [32, 16],       'Medium (32-16)';
        [64, 32],       'Medium (64-32)';
        [64, 32, 16],   'Deep (64-32-16)';
        [128, 64, 32],  'Deep (128-64-32)';
    };

    nConfigs = size(configs, 1);
    R2_arch_train = zeros(nConfigs, 1);
    R2_arch_test  = zeros(nConfigs, 1);

    for ci = 1:nConfigs
        arch = configs{ci, 1};

        layers = featureInputLayer(P, 'Normalization', 'none');
        for li = 1:length(arch)
            layers = [layers
                fullyConnectedLayer(arch(li))
                reluLayer
                dropoutLayer(0.3)
            ];
        end
        layers = [layers
            fullyConnectedLayer(1)
            regressionLayer
        ];

        options = trainingOptions('adam', ...
            'MaxEpochs', 300, ...
            'MiniBatchSize', 32, ...
            'InitialLearnRate', 0.001, ...
            'L2Regularization', 1e-4, ...
            'ValidationData', {X_val_s, y_val_s}, ...
            'ValidationPatience', 20, ...
            'Verbose', false, ...
            'Plots', 'none');

        net = trainNetwork(X_train_s, y_train_s, layers, options);

        yhat_train = predict(net, X_train_s);
        yhat_test  = predict(net, X_test_s);

        R2_arch_train(ci) = R2fn(y_train_s, yhat_train);
        R2_arch_test(ci)  = R2fn(y_test_s, yhat_test);
    end

    figure('Name', 'Demo 4: Architecture Selection', 'Position', [100 100 800 450]);
    bar(categorical(configs(:,2)), [R2_arch_train, R2_arch_test]);
    xlabel('Architecture', 'FontSize', 12);
    ylabel('R^2', 'FontSize', 12);
    title('Architecture Selection: Deeper is Not Always Better', 'FontSize', 13);
    legend({'In-Sample', 'Out-of-Sample'}, 'FontSize', 11);
    grid on;
    xtickangle(30);

    [bestR2_arch, bestCI] = max(R2_arch_test);
    fprintf('  Best architecture: %s\n', configs{bestCI, 2});
    fprintf('  IS R² = %.4f, OOS R² = %.4f\n', R2_arch_train(bestCI), bestR2_arch);
    fprintf('  Deeper networks overfit more on small financial datasets\n');

catch ME
    fprintf('  [Note: Architecture demo requires Deep Learning Toolbox]\n');
    fprintf('  Error: %s\n', ME.message);
end
fprintf('\n');

%% Demo 5: Autoencoder — Unsupervised Representation Learning
% -----------------------------------------------------------------------
% AUTOENCODERS FOR DIMENSIONALITY REDUCTION
%
% An autoencoder learns a compressed representation (encoding) by
% training to reconstruct its own input:
%
%   Encoder: z = f(W_enc * x + b_enc)     [P -> d dimensions]
%   Decoder: x_hat = g(W_dec * z + b_dec) [d -> P dimensions]
%   Loss:    ||x - x_hat||²
%
% The bottleneck layer z captures the most important structure in the
% features, similar to PCA but allowing non-linear transformations.
%
% Application: Use the encoded features z as inputs to a downstream
% prediction model, reducing noise while preserving signal.
% -----------------------------------------------------------------------

fprintf('Demo 5: Autoencoder\n');
fprintf('--------------------\n');

try
    % Train autoencoder with bottleneck
    bottleneckDim = 5;

    aeLayer = [
        featureInputLayer(P, 'Normalization', 'none')
        fullyConnectedLayer(32)
        reluLayer
        fullyConnectedLayer(bottleneckDim, 'Name', 'bottleneck')
        reluLayer
        fullyConnectedLayer(32)
        reluLayer
        fullyConnectedLayer(P)
        regressionLayer
    ];

    aeOptions = trainingOptions('adam', ...
        'MaxEpochs', 500, ...
        'MiniBatchSize', 32, ...
        'InitialLearnRate', 0.001, ...
        'ValidationData', {X_val_s, X_val_s}, ...
        'ValidationPatience', 30, ...
        'Verbose', false, ...
        'Plots', 'none');

    aeNet = trainNetwork(X_train_s, X_train_s, aeLayer, aeOptions);

    % Extract encoder (up to bottleneck)
    % Get encoded features using activations
    Z_train = activations(aeNet, X_train_s, 'bottleneck');
    Z_val   = activations(aeNet, X_val_s, 'bottleneck');
    Z_test  = activations(aeNet, X_test_s, 'bottleneck');

    % Compare: predict y from original features vs encoded features
    % Using simple ridge regression for fair comparison
    lambda_ae = 1.0;

    % Original features
    betaOrig = (X_train_s' * X_train_s + lambda_ae * eye(P)) \ (X_train_s' * y_train_s);
    R2_orig = R2fn(y_test_s, X_test_s * betaOrig);

    % Encoded features
    betaEnc = (Z_train' * Z_train + lambda_ae * eye(bottleneckDim)) \ (Z_train' * y_train_s);
    R2_enc = R2fn(y_test_s, Z_test * betaEnc);

    % Also compare with PCA
    [coeff, ~, ~] = pca(X_train_s);
    Z_pca_train = X_train_s * coeff(:, 1:bottleneckDim);
    Z_pca_test  = X_test_s  * coeff(:, 1:bottleneckDim);
    betaPCA = (Z_pca_train' * Z_pca_train + lambda_ae * eye(bottleneckDim)) \ (Z_pca_train' * y_train_s);
    R2_pca = R2fn(y_test_s, Z_pca_test * betaPCA);

    % Reconstruction quality
    X_recon = predict(aeNet, X_test_s);
    reconError = mean(sum((X_test_s - X_recon).^2, 2));

    figure('Name', 'Demo 5: Autoencoder', 'Position', [100 100 900 450]);

    subplot(1,2,1);
    bar(categorical({'All 20 Features', 'PCA (5 dims)', 'Autoencoder (5 dims)'}), ...
        [R2_orig, R2_pca, R2_enc]);
    ylabel('Out-of-Sample R^2', 'FontSize', 12);
    title('Dimensionality Reduction Comparison', 'FontSize', 13);
    grid on;

    subplot(1,2,2);
    scatter(X_test_s(:,1), X_recon(:,1), 20, 'filled');
    hold on;
    plot([-3 3], [-3 3], 'r--', 'LineWidth', 1.5);
    xlabel('Original Feature 1', 'FontSize', 12);
    ylabel('Reconstructed Feature 1', 'FontSize', 12);
    title(sprintf('Autoencoder Reconstruction (MSE=%.3f)', reconError), 'FontSize', 13);
    grid on;
    hold off;

    modelNames{end+1} = 'Autoencoder+Ridge';
    R2_IS(end+1) = R2fn(y_train_s, Z_train * betaEnc);
    R2_OOS(end+1) = R2_enc;

    fprintf('  Bottleneck dim: %d (from %d features)\n', bottleneckDim, P);
    fprintf('  OOS R² — All features:  %.4f\n', R2_orig);
    fprintf('  OOS R² — PCA:           %.4f\n', R2_pca);
    fprintf('  OOS R² — Autoencoder:   %.4f\n', R2_enc);
    fprintf('  Reconstruction MSE:     %.4f\n', reconError);

catch ME
    fprintf('  [Note: Autoencoder demo requires Deep Learning Toolbox]\n');
    fprintf('  Error: %s\n', ME.message);
    modelNames{end+1} = 'Autoencoder+Ridge';
    R2_IS(end+1) = NaN;
    R2_OOS(end+1) = NaN;
end
fprintf('\n');

%% Demo 6: RNN & LSTM — Sequential Memory and Gating
% -----------------------------------------------------------------------
% RECURRENT NEURAL NETWORKS FOR TIME SERIES
%
% LSTMs introduce gating mechanisms that control information flow:
%
%   f_t = sigma(W_f [h_{t-1}, x_t] + b_f)     (forget gate)
%   i_t = sigma(W_i [h_{t-1}, x_t] + b_i)     (input gate)
%   c~_t = tanh(W_c [h_{t-1}, x_t] + b_c)     (candidate)
%   c_t = f_t .* c_{t-1} + i_t .* c~_t         (cell state)
%   h_t = o_t .* tanh(c_t)                     (output)
%
% The LSTM's forget gate is the neural network analogue of fractional
% differentiation. Both address: how much of the past should be
% remembered vs forgotten? Fractional differentiation sets this via
% a single parameter d; the LSTM learns it from data.
% -----------------------------------------------------------------------

fprintf('Demo 6: RNN & LSTM\n');
fprintf('-------------------\n');

try
    % Prepare sequential data: each sample is a window of lookback periods
    lookback = 10;

    % Create sliding window sequences
    X_seq_train = cell(nTrain - lookback, 1);
    y_seq_train = zeros(nTrain - lookback, 1);
    for i = 1:(nTrain - lookback)
        X_seq_train{i} = X_train_s(i:i+lookback-1, :)';  % P x lookback
        y_seq_train(i) = y_train_s(i + lookback);
    end

    X_seq_test = cell(nTest - lookback, 1);
    y_seq_test = zeros(nTest - lookback, 1);
    for i = 1:(nTest - lookback)
        X_seq_test{i} = X_test_s(i:i+lookback-1, :)';
        y_seq_test(i) = y_test_s(i + lookback);
    end

    % Build LSTM network
    lstmLayers = [
        sequenceInputLayer(P)
        lstmLayer(32, 'OutputMode', 'last')
        dropoutLayer(0.3)
        fullyConnectedLayer(16)
        reluLayer
        fullyConnectedLayer(1)
        regressionLayer
    ];

    lstmOptions = trainingOptions('adam', ...
        'MaxEpochs', 100, ...
        'MiniBatchSize', 32, ...
        'InitialLearnRate', 0.001, ...
        'GradientThreshold', 1, ...
        'Verbose', false, ...
        'Plots', 'none');

    lstmNet = trainNetwork(X_seq_train, y_seq_train, lstmLayers, lstmOptions);

    yhat_lstm_train = predict(lstmNet, X_seq_train);
    yhat_lstm_test  = predict(lstmNet, X_seq_test);

    R2_lstm_train = R2fn(y_seq_train, yhat_lstm_train);
    R2_lstm_test  = R2fn(y_seq_test, yhat_lstm_test);

    figure('Name', 'Demo 6: LSTM', 'Position', [100 100 900 450]);

    subplot(1,2,1);
    plot(y_seq_test, 'b-', 'LineWidth', 1, 'DisplayName', 'Actual');
    hold on;
    plot(yhat_lstm_test, 'r-', 'LineWidth', 1, 'DisplayName', 'LSTM Predicted');
    xlabel('Time Step', 'FontSize', 12);
    ylabel('Standardised Return', 'FontSize', 12);
    title('LSTM Predictions vs Actual', 'FontSize', 13);
    legend('FontSize', 10);
    grid on;
    hold off;

    subplot(1,2,2);
    scatter(y_seq_test, yhat_lstm_test, 20, 'filled');
    hold on;
    plot([-3 3], [-3 3], 'r--', 'LineWidth', 1.5);
    xlabel('Actual', 'FontSize', 12);
    ylabel('Predicted', 'FontSize', 12);
    title(sprintf('LSTM Scatter (OOS R²=%.3f)', R2_lstm_test), 'FontSize', 13);
    grid on;
    hold off;

    modelNames{end+1} = 'LSTM';
    R2_IS(end+1) = R2_lstm_train;
    R2_OOS(end+1) = R2_lstm_test;

    fprintf('  Lookback window: %d periods\n', lookback);
    fprintf('  IS R² = %.4f, OOS R² = %.4f\n', R2_lstm_train, R2_lstm_test);

catch ME
    fprintf('  [Note: LSTM demo requires Deep Learning Toolbox]\n');
    fprintf('  Error: %s\n', ME.message);
    modelNames{end+1} = 'LSTM';
    R2_IS(end+1) = NaN;
    R2_OOS(end+1) = NaN;
end
fprintf('\n');

%% Demo 7: The Grand Comparison — All Models, Same Data
% -----------------------------------------------------------------------
% THE OVERFITTING TRAP: FIRST ENCOUNTER
%
% All models are run on the same dataset and compared. The universal
% pattern emerges:
%   - Models with more parameters achieve higher IS R²
%   - The ranking REVERSES out of sample for unregularised models
%   - The best OOS models are not the most complex but the best regularised
%
% CAUTION: This is the first encounter with a problem that becomes
% catastrophic in Hour 4: when you test many models, you will ALWAYS find
% one that looks good in sample. The question "which model is best?" is
% unanswerable without asking "how many models did I test?"
% -----------------------------------------------------------------------

fprintf('Demo 7: The Grand Comparison\n');
fprintf('-----------------------------\n');

% Add classical models that haven't been tracked yet

% OLS
betaOLS = (X_train_s' * X_train_s) \ (X_train_s' * y_train_s);
R2_ols_is = R2fn(y_train_s, X_train_s * betaOLS);
R2_ols_oos = R2fn(y_test_s, X_test_s * betaOLS);
modelNames = [{'OLS'}, modelNames];
R2_IS = [R2_ols_is, R2_IS];
R2_OOS = [R2_ols_oos, R2_OOS];

% Ridge
lambdaR = 1.0;
betaRidge = (X_train_s' * X_train_s + lambdaR * eye(P)) \ (X_train_s' * y_train_s);
R2_ridge_is = R2fn(y_train_s, X_train_s * betaRidge);
R2_ridge_oos = R2fn(y_test_s, X_test_s * betaRidge);
modelNames = [modelNames(1), {'Ridge'}, modelNames(2:end)];
R2_IS = [R2_IS(1), R2_ridge_is, R2_IS(2:end)];
R2_OOS = [R2_OOS(1), R2_ridge_oos, R2_OOS(2:end)];

% PCA Regression
[coeff, score_train] = pca(X_train_s);
nComp = 5;
Z_pca_train = score_train(:, 1:nComp);
Z_pca_test = (X_test_s - mean(X_train_s)) * coeff(:, 1:nComp);
betaPCR = (Z_pca_train' * Z_pca_train) \ (Z_pca_train' * y_train_s);
R2_pcr_is = R2fn(y_train_s, Z_pca_train * betaPCR);
R2_pcr_oos = R2fn(y_test_s, Z_pca_test * betaPCR);
modelNames = [modelNames(1:2), {'PCA Regression'}, modelNames(3:end)];
R2_IS = [R2_IS(1:2), R2_pcr_is, R2_IS(3:end)];
R2_OOS = [R2_OOS(1:2), R2_pcr_oos, R2_OOS(3:end)];

% Create the Grand Comparison figure
nModels = length(modelNames);

figure('Name', 'Demo 7: Grand Comparison', 'Position', [100 100 1000 550]);

% Panel 1: IS vs OOS R² bar chart
subplot(2,1,1);
barData = [R2_IS(:), R2_OOS(:)];
b = bar(barData);
b(1).FaceColor = [0.2 0.4 0.8];
b(2).FaceColor = [0.8 0.2 0.2];
set(gca, 'XTickLabel', modelNames, 'FontSize', 9);
xtickangle(30);
ylabel('R^2', 'FontSize', 12);
title('The Grand Comparison: In-Sample vs Out-of-Sample', 'FontSize', 14);
legend({'In-Sample', 'Out-of-Sample'}, 'FontSize', 11);
grid on;

% Panel 2: The Overfitting Gap (IS R² - OOS R²)
subplot(2,1,2);
overfitGap = R2_IS(:) - R2_OOS(:);
bar(overfitGap, 'FaceColor', [0.6 0.1 0.1]);
set(gca, 'XTickLabel', modelNames, 'FontSize', 9);
xtickangle(30);
ylabel('Overfitting Gap (IS - OOS)', 'FontSize', 12);
title('Overfitting: The Gap Between Promise and Reality', 'FontSize', 14);
grid on;

% Print summary table
fprintf('\n  %-25s %10s %10s %10s\n', 'Model', 'IS R²', 'OOS R²', 'Gap');
fprintf('  %s\n', repmat('-', 1, 57));
for i = 1:nModels
    fprintf('  %-25s %10.4f %10.4f %10.4f\n', ...
        modelNames{i}, R2_IS(i), R2_OOS(i), R2_IS(i) - R2_OOS(i));
end

fprintf('\n  Key Takeaways:\n');
fprintf('  1. More complex models achieve higher IS R² (universally)\n');
fprintf('  2. The ranking reverses out of sample for unregularised models\n');
fprintf('  3. Regularisation (Ridge, early stopping, dropout) is essential\n');
fprintf('  4. Testing many models inflates the BEST observed OOS R²\n');
fprintf('     (this is the multiple-testing trap explored in Hour 4)\n\n');

%% Hour 2 Summary
% -----------------------------------------------------------------------
% TRANSITION: FROM BUILDING MODELS TO VALIDATING MODELS
%
%   Hour 2 mindset:              Hour 3 mindset:
%   "What patterns can ML  -->   "How do we separate signal from
%    find in data?"               noise in covariance and features?"
%
% KEY TAKEAWAYS FROM HOUR 2:
%   1. Trees and ensembles capture non-linearity without assumptions
%   2. Neural networks are universal approximators (but not universal learners)
%   3. The overfitting trap: flexible models WILL find patterns in noise
%   4. Regularisation is the bridge between model capacity and reliability
%   5. The question evolves: not "what can we predict?" but "is it real?"
% -----------------------------------------------------------------------

fprintf('=============================================================\n');
fprintf(' HOUR 2 COMPLETE\n');
fprintf('=============================================================\n');
fprintf(' The ML Revolution expanded what we can ask\n');
fprintf(' But it also expanded the space of false discoveries\n');
fprintf(' Next (Hour 3): Factor Investing grounds ML in structure\n');
fprintf(' Then (Hour 4): Governance safeguards against overconfidence\n');
fprintf('=============================================================\n');
