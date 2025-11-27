%===========================================================
% LUNAR FEATURE VISUALIZER (Step-by-Step Navigation)
% Shows HOW the classifier processes images
%===========================================================
clc; clear; close all;

%% Step 1: Load Model
if ~isfile('moonSVMModel_6classes.mat')
    error('❌ Model file not found! Train the model first.');
end
load('moonSVMModel_6classes.mat', 'SVMModel');
disp('✅ Model loaded successfully!');

%% Step 2: Select Image
[filename, pathname] = uigetfile({'*.jpg;*.png;*.jpeg', 'Image Files'}, ...
    'Select a lunar image to analyze');

if filename == 0
    disp('No file selected. Exiting...');
    return;
end

testImagePath = fullfile(pathname, filename);
img = imread(testImagePath);
gray = im2gray(img);
gray = imresize(gray, [256 256]);
grayD = im2double(gray);

fprintf('Analyzing: %s\n', filename);

%% Step 3: Extract ALL features (same as training/testing)
scales = [1, 2, 4, 8];
hessian_features = [];
for s = 1:length(scales)
    sigma = scales(s);
    [lambda1, lambda2, gaussCurv, meanCurv] = computeEnhancedHessian(grayD, sigma);
    hessian_features = [hessian_features, ...
        mean2(lambda1), std2(lambda1), mean2(lambda2), std2(lambda2), ...
        mean2(gaussCurv), std2(gaussCurv), mean2(meanCurv), std2(meanCurv)];
end

lbp_features = extractLBPFeatures(gray, 'Upright', false);
lbp_mean = mean(lbp_features);
lbp_std = std(lbp_features);

[Gx, Gy] = gradient(grayD);
gradMag = sqrt(Gx.^2 + Gy.^2);
grad_mean = mean2(gradMag);
grad_std = std2(gradMag);
grad_max = max(gradMag(:));

edges = edge(gray, 'Canny');
edge_density = sum(edges(:)) / numel(edges);

feat_entropy = entropy(grayD);
feat_contrast = std2(grayD) / (mean2(grayD) + eps);

radial_var = computeRadialVariance(grayD);
linearity_score = computeLinearityScore(grayD);
[dir_std, dir_entropy] = computeDirectionalFeatures(grayD);
ridge_score = computeRidgeScore(grayD);
dome_score = computeDomeScore(grayD);

featVec = [hessian_features, lbp_mean, lbp_std, grad_mean, grad_std, grad_max, ...
           edge_density, feat_entropy, feat_contrast, radial_var, ...
           linearity_score, dir_std, dir_entropy, ridge_score, dome_score];

%% Step 4: Get Prediction
[predicted_label, score] = predict(SVMModel, featVec);
score_shifted = score - min(score) + 1e-10;
probs = exp(score_shifted) / sum(exp(score_shifted)) * 100;

%% Step 5: Prepare Visualizations
% Compute visualization data
[lambda1_vis, lambda2_vis, gaussCurv_vis, ~] = computeEnhancedHessian(grayD, 4);
lbp_map = extractLBPFeatures(gray, 'Upright', false);
[Gx, Gy] = gradient(grayD);
gradMag = sqrt(Gx.^2 + Gy.^2);
gradDir = atan2(Gy, Gx);

%% Step 6: Interactive Navigation Interface
currentStep = 1;
totalSteps = 8;

fig = figure('Position', [100, 100, 1400, 700], 'Name', 'Lunar Feature Analysis', ...
    'NumberTitle', 'off', 'Color', [0.95 0.95 0.95]);

% Create UI controls
uicontrol('Style', 'pushbutton', 'String', '◀ Previous', ...
    'Position', [50, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
    'Callback', @prevStep);

uicontrol('Style', 'pushbutton', 'String', 'Next ▶', ...
    'Position', [1230, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
    'Callback', @nextStep);

stepText = uicontrol('Style', 'text', 'String', '', ...
    'Position', [500, 20, 400, 40], 'FontSize', 14, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.95 0.95 0.95]);

% Display first step
displayStep();

%% Callback Functions
    function nextStep(~, ~)
        if currentStep < totalSteps
            currentStep = currentStep + 1;
            displayStep();
        end
    end

    function prevStep(~, ~)
        if currentStep > 1
            currentStep = currentStep - 1;
            displayStep();
        end
    end

%% Display Function
    function displayStep()
        clf(fig);
        set(fig, 'Color', [0.95 0.95 0.95]);
        
        % Recreate buttons
        uicontrol('Style', 'pushbutton', 'String', '◀ Previous', ...
            'Position', [50, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
            'Callback', @prevStep, 'Enable', ternary(currentStep > 1, 'on', 'off'));
        
        uicontrol('Style', 'pushbutton', 'String', 'Next ▶', ...
            'Position', [1230, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
            'Callback', @nextStep, 'Enable', ternary(currentStep < totalSteps, 'on', 'off'));
        
        uicontrol('Style', 'text', 'String', sprintf('Step %d of %d', currentStep, totalSteps), ...
            'Position', [500, 20, 400, 40], 'FontSize', 14, 'FontWeight', 'bold', ...
            'BackgroundColor', [0.95 0.95 0.95]);
        
        switch currentStep
            case 1
                showOriginalImage();
            case 2
                showEdgeDetection();
            case 3
                showGradientAnalysis();
            case 4
                showHessianAnalysis();
            case 5
                showTextureAnalysis();
            case 6
                showGeometricFeatures();
            case 7
                showTerrainScores();
            case 8
                showFinalPrediction();
        end
    end

%% Visualization Functions
    function showOriginalImage()
        subplot(1, 2, 1);
        imshow(img);
        title('Original Lunar Image', 'FontSize', 16, 'FontWeight', 'bold');
        
        subplot(1, 2, 2);
        imshow(gray);
        title('Grayscale (256×256)', 'FontSize', 16, 'FontWeight', 'bold');
        
        annotation('textbox', [0.2, 0.15, 0.6, 0.1], ...
            'String', sprintf('Image: %s\nSize: 256×256 pixels | Format: Grayscale', filename), ...
            'FontSize', 12, 'HorizontalAlignment', 'center', ...
            'EdgeColor', 'none', 'FontWeight', 'bold');
    end

    function showEdgeDetection()
        subplot(1, 2, 1);
        imshow(gray);
        title('Preprocessed Image', 'FontSize', 14, 'FontWeight', 'bold');
        
        subplot(1, 2, 2);
        imshow(edges);
        title(sprintf('Edge Detection (Canny)\nDensity: %.2f%%', edge_density*100), ...
            'FontSize', 14, 'FontWeight', 'bold');
        
        annotation('textbox', [0.15, 0.12, 0.7, 0.08], ...
            'String', '🔹 High edge density → Craters (sharp rims) | Low density → Mare/Dome (smooth)', ...
            'FontSize', 11, 'HorizontalAlignment', 'center', ...
            'EdgeColor', [0.3 0.5 0.8], 'LineWidth', 2, 'BackgroundColor', [0.9 0.95 1]);
    end

    function showGradientAnalysis()
        subplot(2, 2, 1);
        imshow(gray);
        title('Original', 'FontSize', 12, 'FontWeight', 'bold');
        
        subplot(2, 2, 2);
        imagesc(gradMag); colormap('hot'); colorbar;
        title(sprintf('Gradient Magnitude\nMean: %.3f | Max: %.3f', grad_mean, grad_max), ...
            'FontSize', 11, 'FontWeight', 'bold');
        axis image; axis off;
        
        subplot(2, 2, 3);
        imagesc(gradDir); colormap(gca, 'hsv'); colorbar;
        title(sprintf('Gradient Direction\nStd: %.3f | Entropy: %.3f', dir_std, dir_entropy), ...
            'FontSize', 11, 'FontWeight', 'bold');
        axis image; axis off;
        
        subplot(2, 2, 4);
        axis off;
        text(0.5, 0.5, sprintf(['Gradient Analysis:\n\n' ...
            '• Mean Magnitude: %.4f\n' ...
            '• Std Dev: %.4f\n' ...
            '• Max Gradient: %.4f\n\n' ...
            '• Directional Std: %.3f\n' ...
            '• Directional Entropy: %.3f'], ...
            grad_mean, grad_std, grad_max, dir_std, dir_entropy), ...
            'FontSize', 11, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', 'FontWeight', 'bold');
    end

    function showHessianAnalysis()
        subplot(2, 2, 1);
        imagesc(lambda1_vis); colormap(gca, 'jet'); colorbar;
        title('Hessian λ₁ (1st Eigenvalue)', 'FontSize', 11, 'FontWeight', 'bold');
        axis image; axis off;
        
        subplot(2, 2, 2);
        imagesc(lambda2_vis); colormap(gca, 'jet'); colorbar;
        title('Hessian λ₂ (2nd Eigenvalue)', 'FontSize', 11, 'FontWeight', 'bold');
        axis image; axis off;
        
        subplot(2, 2, 3);
        imagesc(gaussCurv_vis); colormap(gca, 'jet'); colorbar;
        title('Gaussian Curvature', 'FontSize', 11, 'FontWeight', 'bold');
        axis image; axis off;
        
        subplot(2, 2, 4);
        axis off;
        text(0.5, 0.5, sprintf(['Hessian Features:\n\n' ...
            '✓ Captures surface curvature\n' ...
            '✓ Detects ridges, valleys, peaks\n' ...
            '✓ Multi-scale analysis (σ=1,2,4,8)\n\n' ...
            'Gaussian Curvature:\n' ...
            '• Positive → Peaks (domes)\n' ...
            '• Negative → Saddles (craters)\n' ...
            '• Zero → Flat (mare)'], ...
            grad_mean, grad_std, grad_max, dir_std, dir_entropy), ...
            'FontSize', 10, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', 'FontWeight', 'bold');
    end

    function showTextureAnalysis()
        subplot(1, 2, 1);
        imshow(gray);
        title('Grayscale Image', 'FontSize', 14, 'FontWeight', 'bold');
        
        subplot(1, 2, 2);
        axis off;
        text(0.5, 0.7, 'Local Binary Pattern (LBP) Features', ...
            'FontSize', 16, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
        
        text(0.5, 0.5, sprintf(['Extracted %d LBP features\n\n' ...
            'Mean: %.4f\n' ...
            'Std Dev: %.4f\n\n' ...
            'Additional Texture Metrics:\n' ...
            '• Entropy: %.4f\n' ...
            '• Contrast: %.4f\n' ...
            '• Radial Variance: %.4f'], ...
            length(lbp_features), lbp_mean, lbp_std, ...
            feat_entropy, feat_contrast, radial_var), ...
            'FontSize', 12, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', 'FontWeight', 'bold');
        
        text(0.5, 0.15, '🔹 Texture helps distinguish rough (craters) vs smooth (mare) surfaces', ...
            'FontSize', 10, 'HorizontalAlignment', 'center', ...
            'EdgeColor', [0.3 0.5 0.8], 'LineWidth', 2, 'BackgroundColor', [0.9 0.95 1]);
    end

    function showGeometricFeatures()
        subplot(2, 1, 1);
        bar([linearity_score, radial_var], 'FaceColor', [0.2 0.6 0.8], 'EdgeColor', 'k', 'LineWidth', 1.5);
        set(gca, 'XTickLabel', {'Linearity Score', 'Radial Variance'});
        ylabel('Feature Value', 'FontSize', 12, 'FontWeight', 'bold');
        title('Geometric Shape Features', 'FontSize', 14, 'FontWeight', 'bold');
        grid on;
        
        subplot(2, 1, 2);
        axis off;
        text(0.5, 0.7, sprintf(['Linearity Score: %.4f\n' ...
            '→ High for elongated features (rilles, ridges)\n' ...
            '→ Low for circular features (craters, domes)\n\n' ...
            'Radial Variance: %.4f\n' ...
            '→ Low for symmetric circular features\n' ...
            '→ High for asymmetric/irregular shapes'], ...
            linearity_score, radial_var), ...
            'FontSize', 11, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', 'FontWeight', 'bold');
    end

    function showTerrainScores()
        terrain_scores = [ridge_score, dome_score];
        
        subplot(2, 1, 1);
        b = bar(1:2, terrain_scores, 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.5);
        b.CData(1,:) = [0.8 0.5 0.0]; % Ridge - Orange
        b.CData(2,:) = [0.7 0.3 0.7]; % Dome - Purple
        set(gca, 'XTickLabel', {'Ridge Score', 'Dome Score'});
        ylabel('Score', 'FontSize', 12, 'FontWeight', 'bold');
        title('Specialized Terrain Detection Scores', 'FontSize', 14, 'FontWeight', 'bold');
        grid on;
        
        subplot(2, 1, 2);
        axis off;
        text(0.5, 0.8, 'Terrain-Specific Features:', ...
            'FontSize', 13, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
        
        text(0.5, 0.5, sprintf(['Ridge Score: %.4f\n' ...
            '• Detects elongated elevated features\n' ...
            '• Uses negative λ₂ Hessian eigenvalue\n' ...
            '• Combined with eccentricity\n\n' ...
            'Dome Score: %.4f\n' ...
            '• Detects smooth circular elevations\n' ...
            '• Low edge density + radial symmetry\n' ...
            '• Positive Gaussian curvature'], ...
            ridge_score, dome_score), ...
            'FontSize', 11, 'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle');
    end

    function showFinalPrediction()
        % Left: Original image with prediction overlay
        subplot(1, 2, 1);
        imshow(img);
        hold on;
        
        pred_str = char(predicted_label);
        color_map = containers.Map(...
            {'crater', 'mare', 'rille', 'mountain', 'ridge', 'dome'}, ...
            {[0.8, 0.2, 0.2], [0.2, 0.2, 0.8], [0.2, 0.6, 0.2], ...
             [0.6, 0.4, 0.2], [0.8, 0.5, 0.0], [0.7, 0.3, 0.7]});
        
        textColor = color_map(pred_str);
        text(128, 230, sprintf('PREDICTED: %s', upper(pred_str)), ...
            'FontSize', 18, 'FontWeight', 'bold', 'Color', textColor, ...
            'HorizontalAlignment', 'center', 'BackgroundColor', [1 1 1 0.8], ...
            'EdgeColor', textColor, 'LineWidth', 3, 'Margin', 10);
        hold off;
        title('Classification Result', 'FontSize', 14, 'FontWeight', 'bold');
        
        % Right: Probability chart
        subplot(1, 2, 2);
        cat_names = {'Crater', 'Mare', 'Rille', 'Mountain', 'Ridge', 'Dome'};
        
        b = bar(1:6, probs, 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.5);
        b.CData(1,:) = [0.8 0.2 0.2];
        b.CData(2,:) = [0.2 0.2 0.8];
        b.CData(3,:) = [0.2 0.6 0.2];
        b.CData(4,:) = [0.6 0.4 0.2];
        b.CData(5,:) = [0.8 0.5 0.0];
        b.CData(6,:) = [0.7 0.3 0.7];
        
        hold on;
        [~, max_idx] = max(probs);
        plot(max_idx, probs(max_idx), 'k*', 'MarkerSize', 25, 'LineWidth', 3);
        hold off;
        
        set(gca, 'XTick', 1:6, 'XTickLabel', cat_names);
        xtickangle(45);
        ylabel('Probability (%)', 'FontSize', 12, 'FontWeight', 'bold');
        title('Classification Probabilities', 'FontSize', 14, 'FontWeight', 'bold');
        ylim([0 max(probs)+15]);
        grid on;
        
        % Add feature summary
        annotation('textbox', [0.15, 0.08, 0.7, 0.06], ...
            'String', sprintf('Total Features: %d | Model: Multi-class SVM (Gaussian Kernel)', length(featVec)), ...
            'FontSize', 10, 'HorizontalAlignment', 'center', ...
            'EdgeColor', 'k', 'LineWidth', 2, 'BackgroundColor', [0.9 1 0.9], 'FontWeight', 'bold');
    end

    function result = ternary(condition, trueVal, falseVal)
        if condition
            result = trueVal;
        else
            result = falseVal;
        end
    end

%% HELPER FUNCTIONS (Same as training/testing - REQUIRED)
    function [lambda1, lambda2, gaussCurv, meanCurv] = computeEnhancedHessian(I, sigma)
        G = fspecial('gaussian', ceil(3*sigma)*2+1, sigma);
        I_smooth = imfilter(I, G, 'replicate');
        [Ix, Iy] = gradient(I_smooth);
        [Ixx, Ixy] = gradient(Ix);
        [~, Iyy] = gradient(Iy);
        traceH = Ixx + Iyy;
        tmp = sqrt(max((Ixx - Iyy).^2 + 4*(Ixy.^2), 0));
        lambda1 = 0.5 * (traceH + tmp);
        lambda2 = 0.5 * (traceH - tmp);
        gaussCurv = lambda1 .* lambda2;
        meanCurv = (lambda1 + lambda2) / 2;
    end

    function radial_var = computeRadialVariance(I)
        [rows, cols] = size(I);
        [X, Y] = meshgrid(1:cols, 1:rows);
        angles = atan2(Y - rows/2, X - cols/2);
        num_bins = 16;
        angle_bins = linspace(-pi, pi, num_bins + 1);
        bin_means = zeros(1, num_bins);
        for b = 1:num_bins
            mask = (angles >= angle_bins(b)) & (angles < angle_bins(b+1));
            if sum(mask(:)) > 0
                bin_means(b) = mean(I(mask));
            end
        end
        radial_var = std(bin_means);
    end

    function linearity_score = computeLinearityScore(I)
        edges_local = edge(I, 'Canny');
        stats = regionprops(edges_local, 'Eccentricity', 'MajorAxisLength', 'MinorAxisLength');
        if isempty(stats)
            linearity_score = 0;
            return;
        end
        eccentricities = [stats.Eccentricity];
        avg_ecc = mean(eccentricities(~isnan(eccentricities)));
        aspect_ratios = [];
        for i = 1:length(stats)
            if stats(i).MinorAxisLength > 0
                aspect_ratios = [aspect_ratios, stats(i).MajorAxisLength / stats(i).MinorAxisLength];
            end
        end
        avg_aspect = isempty(aspect_ratios) ? 1 : mean(aspect_ratios);
        linearity_score = avg_ecc * min(avg_aspect, 5) / 5;
    end

    function [dir_std, dir_entropy] = computeDirectionalFeatures(I)
        [Gx, Gy] = gradient(I);
        grad_dir = atan2(Gy, Gx);
        grad_mag = sqrt(Gx.^2 + Gy.^2);
        grad_dir(grad_mag < mean(grad_mag(:))) = NaN;
        valid_dirs = grad_dir(~isnan(grad_dir));
        dir_std = isempty(valid_dirs) ? 0 : std(valid_dirs);
        [counts, ~] = histcounts(valid_dirs, 16);
        probs_local = counts / sum(counts);
        probs_local = probs_local(probs_local > 0);
        dir_entropy = -sum(probs_local .* log2(probs_local));
    end

    function ridge_score = computeRidgeScore(I)
        [~, lambda2, ~, ~] = computeEnhancedHessian(I, 3);
        ridge_strength = abs(lambda2) .* (lambda2 < 0);
        ridge_score_val = mean2(ridge_strength);
        edges_local = edge(I, 'Canny');
        stats = regionprops(edges_local, 'Eccentricity');
        avg_ecc = isempty(stats) ? 0 : mean([stats.Eccentricity]);
        ridge_score = ridge_score_val * (1 + avg_ecc) / 2;
    end

    function dome_score = computeDomeScore(I)
        edges_local = edge(I, 'Canny');
        edge_dens = sum(edges_local(:)) / numel(edges_local);
        smoothness = exp(-5 * edge_dens);
        
        [rows, cols] = size(I);
        [X, Y] = meshgrid(1:cols, 1:rows);
        radius = sqrt((X - cols/2).^2 + (Y - rows/2).^2);
        
        radial_bins = linspace(0, min(rows, cols)/2, 10);
        radial_profile = zeros(1, length(radial_bins)-1);
        for b = 1:length(radial_bins)-1
            mask = (radius >= radial_bins(b)) & (radius < radial_bins(b+1));
            if sum(mask(:)) > 0
                radial_profile(b) = mean(I(mask));
            end
        end
        
        radial_grad = diff(radial_profile);
        dome_profile = sum(radial_grad < 0) / length(radial_grad);
        
        [~, ~, gaussCurv, ~] = computeEnhancedHessian(I, 4);
        positive_curv = mean2(gaussCurv .* (gaussCurv > 0));
        
        dome_score = smoothness * dome_profile * (1 + positive_curv);
    end
end