% %===========================================================
% % ENHANCED LUNAR FEATURE VISUALIZER - COMPLETE & PROFESSIONAL
% % Shows EXACTLY what the classifier processes (ALL features in correct order)
% %===========================================================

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

%% Step 3: Extract ALL features using shared utility
featVec = lunarFeatureUtils.extractAllFeatures(gray, grayD);

% Extract individual components for visualization
scales = [1, 2, 4, 8];
hessian_data = struct();
[hessian_data.lambda1, hessian_data.lambda2, hessian_data.gaussCurv, hessian_data.meanCurv] = ...
    lunarFeatureUtils.computeEnhancedHessian(grayD, 4); % Scale 4 for visualization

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

radial_var = lunarFeatureUtils.computeRadialVariance(grayD);
linearity_score = lunarFeatureUtils.computeLinearityScore(grayD);

gradDir = atan2(Gy, Gx);
[dir_std, dir_entropy] = lunarFeatureUtils.computeDirectionalFeatures(grayD);

ridge_score = lunarFeatureUtils.computeRidgeScore(grayD);
dome_score = lunarFeatureUtils.computeDomeScore(grayD);

[concavity_score, crater_confidence] = ...
    lunarFeatureUtils.computeImprovedConcavityScore(grayD);

% Store concavity visualization data
concavity_data = computeConcavityVisualizationData(grayD);

%% Step 4: Get Prediction
[predicted_label, score] = predict(SVMModel, featVec);
score_shifted = score - min(score) + 1e-10;
probs = exp(score_shifted) / sum(exp(score_shifted)) * 100;

%% Step 5: Package all data
data = struct();
data.currentStep = 1;
data.totalSteps = 12;
data.filename = filename;
data.img = img;
data.gray = gray;
data.grayD = grayD;
data.edges = edges;
data.edge_density = edge_density;
data.gradMag = gradMag;
data.gradDir = gradDir;
data.grad_mean = grad_mean;
data.grad_std = grad_std;
data.grad_max = grad_max;
data.dir_std = dir_std;
data.dir_entropy = dir_entropy;
data.hessian_data = hessian_data;
data.scales = scales;
data.lbp_features = lbp_features;
data.lbp_mean = lbp_mean;
data.lbp_std = lbp_std;
data.feat_entropy = feat_entropy;
data.feat_contrast = feat_contrast;
data.radial_var = radial_var;
data.linearity_score = linearity_score;
data.ridge_score = ridge_score;
data.dome_score = dome_score;
data.concavity_score = concavity_score;
data.crater_confidence = crater_confidence;
data.concavity_data = concavity_data;
data.featVec = featVec;
data.predicted_label = predicted_label;
data.probs = probs;

%% Step 6: Create Interactive Interface
fig = figure('Position', [50, 50, 1400, 750], 'Name', 'Lunar Feature Analysis - Complete Pipeline', ...
    'NumberTitle', 'off', 'Color', [0.94 0.94 0.94]);
setappdata(fig, 'data', data);

% Navigation buttons
uicontrol('Parent', fig, 'Style', 'pushbutton', 'String', '◀ Previous', ...
    'Position', [50, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
    'Callback', @prevCallback);

uicontrol('Parent', fig, 'Style', 'pushbutton', 'String', 'Next ▶', ...
    'Position', [1230, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
    'Callback', @nextCallback);

uicontrol('Parent', fig, 'Style', 'text', 'String', '', ...
    'Position', [500, 20, 400, 40], 'FontSize', 14, 'FontWeight', 'bold', ...
    'BackgroundColor', [0.94 0.94 0.94], 'Tag', 'stepText');

displayCurrentStep(fig);

%% =============================================
%% CALLBACK FUNCTIONS
%% =============================================

function nextCallback(hObject, ~)
    fig = get(hObject, 'Parent');
    data = getappdata(fig, 'data');
    if data.currentStep < data.totalSteps
        data.currentStep = data.currentStep + 1;
        setappdata(fig, 'data', data);
        displayCurrentStep(fig);
    end
end

function prevCallback(hObject, ~)
    fig = get(hObject, 'Parent');
    data = getappdata(fig, 'data');
    if data.currentStep > 1
        data.currentStep = data.currentStep - 1;
        setappdata(fig, 'data', data);
        displayCurrentStep(fig);
    end
end

%% =============================================
%% MAIN DISPLAY FUNCTION
%% =============================================

function displayCurrentStep(fig)
    data = getappdata(fig, 'data');
    
    % Clear figure
    clf(fig);
    set(fig, 'Color', [0.94 0.94 0.94]);
    
    % Recreate buttons
    btn1_enable = lunarFeatureUtils.ternary(data.currentStep > 1, 'on', 'off');
    btn2_enable = lunarFeatureUtils.ternary(data.currentStep < data.totalSteps, 'on', 'off');
    
    uicontrol('Parent', fig, 'Style', 'pushbutton', 'String', '◀ Previous', ...
        'Position', [50, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
        'Callback', @prevCallback, 'Enable', btn1_enable);
    
    uicontrol('Parent', fig, 'Style', 'pushbutton', 'String', 'Next ▶', ...
        'Position', [1230, 20, 120, 40], 'FontSize', 12, 'FontWeight', 'bold', ...
        'Callback', @nextCallback, 'Enable', btn2_enable);
    
    uicontrol('Parent', fig, 'Style', 'text', ...
        'String', sprintf('Step %d of %d', data.currentStep, data.totalSteps), ...
        'Position', [500, 20, 400, 40], 'FontSize', 14, 'FontWeight', 'bold', ...
        'BackgroundColor', [0.94 0.94 0.94]);
    
    % Display appropriate step
    switch data.currentStep
        case 1
            showOriginalImage(data);
        case 2
            showMultiScaleHessian(data);
        case 3
            showTextureAnalysis(data);
        case 4
            showGradientMagnitude(data);
        case 5
            showEdgeDetection(data);
        case 6
            showEntropyContrast(data);
        case 7
            showRadialVariance(data);
        case 8
            showLinearityScore(data);
        case 9
            showDirectionalGradient(data);
        case 10
            showRidgeDomeScores(data);
        case 11
            showConcavityAnalysis(data);
        case 12
            showFinalPrediction(data);
    end
end

%% =============================================
%% VISUALIZATION FUNCTIONS (IN EXACT ORDER)
%% =============================================

function showOriginalImage(data)
    subplot(1, 2, 1);
    imshow(data.img);
    title('Original Lunar Image', 'FontSize', 16, 'FontWeight', 'bold');
    
    subplot(1, 2, 2);
    imshow(data.gray);
    title('Preprocessed: Grayscale 256×256', 'FontSize', 16, 'FontWeight', 'bold');
    
    annotation('textbox', [0.18, 0.12, 0.65, 0.08], ...
        'String', sprintf('File: %s | Processing Pipeline: 11 Feature Extraction Steps → SVM Classification', data.filename), ...
        'FontSize', 11, 'HorizontalAlignment', 'center', 'FontWeight', 'bold', ...
        'EdgeColor', [0.2 0.4 0.7], 'LineWidth', 2.5, 'BackgroundColor', [0.9 0.95 1]);
end

function showMultiScaleHessian(data)
    subplot(2, 3, 1);
    imshow(data.gray);
    title('Input Image', 'FontSize', 12, 'FontWeight', 'bold');
    
    subplot(2, 3, 2);
    imagesc(data.hessian_data.lambda1); colormap(gca, 'jet'); colorbar;
    title('λ₁ (1st Eigenvalue)', 'FontSize', 12, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 3);
    imagesc(data.hessian_data.lambda2); colormap(gca, 'jet'); colorbar;
    title('λ₂ (2nd Eigenvalue)', 'FontSize', 12, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 4);
    imagesc(data.hessian_data.gaussCurv); colormap(gca, 'jet'); colorbar;
    title('Gaussian Curvature (K)', 'FontSize', 12, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 5);
    imagesc(data.hessian_data.meanCurv); colormap(gca, 'jet'); colorbar;
    title('Mean Curvature (H)', 'FontSize', 12, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 6);
    axis off;
    text(0.5, 0.90, '🔍 Multi-Scale Hessian Analysis', 'FontSize', 13, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    text(0.5, 0.5, sprintf(['Scales: σ = 1, 2, 4, 8\n\n' ...
        'Features Extracted: 32\n' ...
        '(mean + std for λ₁, λ₂, K, H at 4 scales)\n\n' ...
        'Purpose:\n' ...
        '• Detects surface curvature\n' ...
        '• K > 0 → Peaks (domes)\n' ...
        '• K < 0 → Saddles (craters)\n' ...
        '• K ≈ 0 → Flat (mare)']), ...
        'FontSize', 10, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
end

function showTextureAnalysis(data)
    subplot(2, 3, 1);
    imshow(data.gray);
    title('Grayscale Image', 'FontSize', 13, 'FontWeight', 'bold');

    subplot(2, 3, 2);
    histogram(data.lbp_features, 30, 'FaceColor', [0.3 0.5 0.8], 'EdgeColor', 'k');
    title('LBP Feature Distribution', 'FontSize', 13, 'FontWeight', 'bold');
    xlabel('Feature Value', 'FontSize', 11);
    ylabel('Frequency', 'FontSize', 11);
    grid on;

    % Concavity Score Panel
    subplot(2, 3, 3);
    axis off;
    if data.concavity_score > 0
        indicator_color = [0.8 0.2 0.2];
        indicator_text = 'CONCAVE (Crater-like)';
    else
        indicator_color = [0.6 0.4 0.2];
        indicator_text = 'CONVEX (Mountain-like)';
    end
    text(0.5, 0.8, 'CONCAVITY SCORE', 'FontSize', 12, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    text(0.5, 0.6, sprintf('%.4f', data.concavity_score), ...
        'FontSize', 20, 'FontWeight', 'bold', 'Color', indicator_color, ...
        'HorizontalAlignment', 'center');
    text(0.5, 0.4, indicator_text, 'FontSize', 11, 'FontWeight', 'bold', ...
        'Color', indicator_color, 'HorizontalAlignment', 'center');
    text(0.5, 0.2, sprintf('Crater Confidence: %.1f%%', data.crater_confidence*100), ...
        'FontSize', 10, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');

    % LBP Summary Panel
    subplot(2, 3, [4, 5, 6]);
    axis off;
    text(0.5, 0.90, '🔍 LBP TEXTURE FEATURES', 'FontSize', 13, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    text(0.5, 0.5, sprintf(['Features Extracted: 2\n\n' ...
        'LBP Mean: %.4f\n' ...
        'LBP Std Dev: %.4f\n\n' ...
        'Purpose:\n' ...
        '• Captures local texture patterns\n' ...
        '• Rough (craters) vs smooth (mare)\n' ...
        '• Rotation-invariant descriptor\n' ...
        '• Histogram bins: %d'], ...
        data.lbp_mean, data.lbp_std, length(data.lbp_features)), ...
        'FontSize', 10, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');

    annotation('textbox', [0.1, 0.92, 0.8, 0.06], ...
        'String', 'Step 3: Texture Analysis (LBP) + Concavity Preview', ...
        'FontSize', 14, 'FontWeight', 'bold', 'HorizontalAlignment', 'center', ...
        'BackgroundColor', [0.94 0.94 0.94], 'EdgeColor', 'none');
end

function showGradientMagnitude(data)
    subplot(2, 2, 1);
    imshow(data.gray);
    title('Input Image', 'FontSize', 12, 'FontWeight', 'bold');
    
    subplot(2, 2, 2);
    imagesc(data.gradMag); colormap(gca, 'hot'); colorbar;
    title('Gradient Magnitude', 'FontSize', 12, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 2, [3, 4]);
    axis off;
    text(0.5, 0.90, '📈 Gradient Magnitude Statistics', 'FontSize', 14, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    text(0.5, 0.4, sprintf(['Features Extracted: 3\n\n' ...
        'Mean Gradient: %.4f\n' ...
        'Std Dev: %.4f\n' ...
        'Max Gradient: %.4f\n\n' ...
        'Purpose:\n' ...
        '• Measures intensity change rate\n' ...
        '• High gradients → Sharp boundaries (crater rims)\n' ...
        '• Low gradients → Smooth regions (mare)'], ...
        data.grad_mean, data.grad_std, data.grad_max), ...
        'FontSize', 11, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontWeight', 'bold');
end

function showEdgeDetection(data)
    % Left subplot — moved UP by increasing the bottom value
    axes('Position', [0.05,  0.22,  0.42,  0.70]);   % [left bottom width height]
    imshow(data.gray);
    title('Grayscale Image', 'FontSize',14,'FontWeight','bold');

    % Right subplot — same height, same upward shift
    axes('Position', [0.53,  0.22,  0.42,  0.70]);
    imshow(data.edges);
    title(sprintf('Edge Detection (Canny)\nDensity: %.2f%%', data.edge_density*100), ...
          'FontSize',14,'FontWeight','bold');
    
    annotation('textbox', [0.13, 0.03, 0.22, 0.18], ...
        'String', sprintf(['Feature Extracted: 1 (Edge Density)\n\n' ...
        'Edge Density = %.4f\n\n' ...
        'High density → Complex features (craters with rims, rilles)\n' ...
        'Low density → Smooth features (mare, domes)'], data.edge_density), ...
        'FontSize', 9, 'HorizontalAlignment', 'center', 'FontWeight', 'bold', ...
        'EdgeColor', [0.3 0.6 0.3], 'LineWidth', 0.1, 'BackgroundColor', [0.9 1 0.9]);
end

function showEntropyContrast(data)
    subplot(2, 2, 1);
    imshow(data.gray);
    title('Input Image', 'FontSize', 13, 'FontWeight', 'bold');
    
    subplot(2, 2, 2);
    hist_data = data.grayD(:);
    histogram(hist_data, 50, 'FaceColor', [0.4 0.4 0.8], 'EdgeColor', 'k');
    title('Intensity Distribution', 'FontSize', 13, 'FontWeight', 'bold');
    xlabel('Intensity', 'FontSize', 11);
    ylabel('Frequency', 'FontSize', 11);
    grid on;
    
    subplot(2, 2, [3, 4]);
    axis off;
    text(0.5, 0.9, '📉 Entropy & Contrast Features', 'FontSize', 14, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    text(0.5, 0.4, sprintf(['Features Extracted: 2\n\n' ...
        'Entropy: %.4f\n' ...
        '• Measures randomness/complexity\n' ...
        '• High entropy → Textured regions\n\n' ...
        'Normalized Contrast: %.4f\n' ...
        '• Ratio of std to mean intensity\n' ...
        '• High contrast → Sharp features'], ...
        data.feat_entropy, data.feat_contrast), ...
        'FontSize', 11, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontWeight', 'bold');
end

function showRadialVariance(data)
    [rows, cols] = size(data.grayD);
    center_x = cols/2; center_y = rows/2;
    [X, Y] = meshgrid(1:cols, 1:rows);
    angles = atan2(Y - center_y, X - center_x);
    num_bins = 16; 
    angle_bins = linspace(-pi, pi, num_bins+1);
    bin_means = zeros(1,num_bins);
    for b = 1:num_bins
        mask = (angles >= angle_bins(b)) & (angles < angle_bins(b+1));
        if sum(mask(:)) > 0
            bin_means(b) = mean(data.grayD(mask));
        end
    end

    subplot(1,2,1); 
    imshow(data.gray); 
    title('Input Image','FontSize',14,'FontWeight','bold');

    subplot(1,2,2); 
    polarplot(linspace(0,2*pi,num_bins), bin_means, 'LineWidth', 3, 'Color', [0 0.4 0.8]);
    title(sprintf('Radial Intensity Profile\nVariance = %.4f', data.radial_var), ...
        'FontSize', 14, 'FontWeight', 'bold');
    pax = gca;
    pax.ThetaTick = 0:45:315;
    pax.ThetaZeroLocation = 'top';

    annotation('textbox',[0.15 0.11 0.30 0.09],...
        'String',sprintf('Feature: Radial Variance = %.4f\nDetects circular symmetry (craters/domes) vs asymmetry', data.radial_var),...
        'FontSize',11,'FontWeight','bold','HorizontalAlignment','center',...
        'BackgroundColor',[0.9 1 0.9],'EdgeColor',[0.1 0.5 0.1],'LineWidth',1.5);
end

function showLinearityScore(data)
    edges_vis = edge(data.gray, 'Canny');
    stats = regionprops(edges_vis, 'Eccentricity', 'Orientation', 'MajorAxisLength', 'MinorAxisLength', 'Centroid');
    
    subplot(2, 2, 1);
    imshow(data.gray);
    title('Input Image', 'FontSize', 12, 'FontWeight', 'bold');
    
    subplot(2, 2, 2);
    imshow(edges_vis);
    hold on;
    for k = 1:min(5, length(stats))
        if stats(k).MajorAxisLength > 20
            theta = deg2rad(-stats(k).Orientation);
            x0 = stats(k).Centroid(1);
            y0 = stats(k).Centroid(2);
            majLen = stats(k).MajorAxisLength / 2;
            x1 = x0 + majLen * cos(theta);
            y1 = y0 - majLen * sin(theta);
            x2 = x0 - majLen * cos(theta);
            y2 = y0 + majLen * sin(theta);
            plot([x1 x2], [y1 y2], 'r-', 'LineWidth', 2);
        end
    end
    hold off;
    title('Edge Components (Top 5)', 'FontSize', 12, 'FontWeight', 'bold');
    
    subplot(2, 2, [3, 4]);
    axis off;
    text(0.5, 1.2, '📏 Linearity Score Analysis', 'FontSize', 14, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    text(0.5, 0.7, sprintf(['Feature Extracted: 1\n\n' ...
        'Linearity Score: %.4f\n\n' ...
        'Purpose:\n' ...
        '• Measures elongation of detected features\n' ...
        '• High score → Linear features (rilles, ridges)\n' ...
        '• Low score → Circular features (craters, domes)\n' ...
        '• Based on eccentricity and aspect ratio'], ...
        data.linearity_score), ...
        'FontSize', 11, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontWeight', 'bold');
end

function showDirectionalGradient(data)
    subplot(2, 2, 1);
    imshow(data.gray);
    title('Input Image', 'FontSize', 12, 'FontWeight', 'bold');
    
    subplot(2, 2, 2);
    imagesc(data.gradDir); colormap(gca, 'hsv'); colorbar;
    title('Gradient Direction', 'FontSize', 12, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 2, 3);
    valid_dirs = data.gradDir(data.gradMag > mean(data.gradMag(:)));
    polarhistogram(valid_dirs, 16, 'FaceColor', [0.3 0.6 0.8]);
    title('Directional Distribution', 'FontSize', 12, 'FontWeight', 'bold');
    
    subplot(2, 2, 4);
    axis off;
    text(0.5, 0.8, '🌟Directional Gradient', 'FontSize', 13, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    text(0.5, 0.35, sprintf(['Features Extracted: 2\n\n' ...
        'Direction Std: %.4f\n' ...
        'Direction Entropy: %.4f\n\n' ...
        'Purpose:\n' ...
        '• Low std/entropy → Aligned\n' ...
        '  gradients (rilles, ridges)\n' ...
        '• High values → Random\n' ...
        '  directions (craters, mare)'], ...
        data.dir_std, data.dir_entropy), ...
        'FontSize', 10, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontWeight', 'bold');
end

function showRidgeDomeScores(data)
    subplot(2, 1, 1);
    scores = [data.ridge_score, data.dome_score];
    b = bar(1:2, scores, 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 2);
    b.CData(1,:) = [0.8 0.5 0.0];
    b.CData(2,:) = [0.7 0.3 0.7];
    set(gca, 'XTickLabel', {'Ridge Score', 'Dome Score'}, 'FontSize', 12);
    ylabel('Score Value', 'FontSize', 13, 'FontWeight', 'bold');
    title('Terrain-Specific Detection Scores', 'FontSize', 15, 'FontWeight', 'bold');
    grid on;
    ylim([0 max(scores)*1.2 + 0.01]);
    
    subplot(2, 1, 2);
    axis off;
    text(0.5, 0.9, '🌐 Specialized Terrain Features', 'FontSize', 14, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    text(0.5, 0.45, sprintf(['Features Extracted: 2\n\n' ...
        'Ridge Score: %.4f\n' ...
        '• Detects elongated elevated features\n' ...
        '• Uses negative λ₂ Hessian eigenvalue\n' ...
        '• Combined with shape eccentricity\n\n' ...
        'Dome Score: %.4f\n' ...
        '• Detects smooth circular elevations\n' ...
        '• Low edge density + radial profile analysis\n' ...
        '• Positive Gaussian curvature weighted'], ...
        data.ridge_score, data.dome_score), ...
        'FontSize', 10, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
end

function showConcavityAnalysis(data)
    subplot(2, 3, 1);
    imagesc(data.concavity_data.ring_profile_img);
    colormap(gca, 'jet'); colorbar;
    title('Multi-Ring Analysis', 'FontSize', 11, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 2);
    imagesc(data.concavity_data.rim_edges);
    title('Rim Edge Detection', 'FontSize', 11, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 3);
    imagesc(data.concavity_data.laplacian);
    colormap(gca, 'jet'); colorbar;
    title('Laplacian Curvature', 'FontSize', 11, 'FontWeight', 'bold');
    axis image; axis off;
    
    subplot(2, 3, 4);
    plot(data.concavity_data.ring_profile, '-o', 'LineWidth', 2.5, 'MarkerSize', 8, ...
        'Color', [0.2 0.4 0.8], 'MarkerFaceColor', [0.4 0.6 1]);
    xlabel('Ring Number (center → rim)', 'FontSize', 10, 'FontWeight', 'bold');
    ylabel('Mean Intensity', 'FontSize', 10, 'FontWeight', 'bold');
    title('Radial Intensity Profile', 'FontSize', 11, 'FontWeight', 'bold');
    grid on;
    
    subplot(2, 3, [5, 6]);
    axis off;
    text(0.5, 1.1, '🔍 Concavity Analysis Summary', 'FontSize', 13, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    if data.concavity_score > 0
        color_indicator = [0.8 0.2 0.2];
        shape_type = 'CONCAVE (Crater)';
    else
        color_indicator = [0.6 0.4 0.2];
        shape_type = 'CONVEX (Mountain)';
    end
    
    text(0.5, 0.55, sprintf(['Features Extracted: 3\n\n' ...
        'Concavity Score: %.4f\n' ...
        'Concavity²: %.4f\n' ...
        'Crater Confidence: %.1f%%\n\n' ...
        'Classification: %s\n\n' ...
        'Methods Used:\n' ...
        '• Multi-ring radial profile\n' ...
        '• Edge rim detection\n' ...
        '• Laplacian analysis\n' ...
        '• Shadow analysis\n' ...
        '• Curvature consistency'], ...
        data.concavity_score, data.concavity_score^2, data.crater_confidence*100, shape_type), ...
        'FontSize', 9.5, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontWeight', 'bold');
    
    text(0.5, 0.01, shape_type, 'FontSize', 12, 'FontWeight', 'bold', ...
        'Color', color_indicator, 'HorizontalAlignment', 'center', ...
        'BackgroundColor', [1 1 1], 'EdgeColor', color_indicator, 'LineWidth', 2, 'Margin', 5);
end

function showFinalPrediction(data)
    % Left side - Image with prediction
    subplot(2, 3, [1, 4]);
    imshow(data.img);
    hold on;
    
    pred_str = char(data.predicted_label);
    color_map = containers.Map(...
        {'crater', 'mare', 'rille', 'mountain', 'ridge', 'dome'}, ...
        {[0.8, 0.2, 0.2], [0.2, 0.2, 0.8], [0.2, 0.6, 0.2], ...
         [0.6, 0.4, 0.2], [0.8, 0.5, 0.0], [0.7, 0.3, 0.7]});
    
    textColor = color_map(pred_str);
    
    text(150, 420, sprintf('PREDICTED:\n%s', upper(pred_str)), ...
        'FontSize', 16, 'FontWeight', 'bold', 'Color', textColor, ...
        'HorizontalAlignment', 'center', 'BackgroundColor', [1 1 1 0.9], ...
        'EdgeColor', textColor, 'LineWidth', 3, 'Margin', 8);
    hold off;
    title('Final Classification Result', 'FontSize', 14, 'FontWeight', 'bold');
    
    % Top right - Probability bar chart
    subplot(2, 3, [2, 3]);
    cat_names = {'Crater', 'Mare', 'Rille', 'Mountain', 'Ridge', 'Dome'};
    
    b = bar(1:6, data.probs, 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 1.8);
    b.CData(1,:) = [0.8 0.2 0.2];
    b.CData(2,:) = [0.2 0.2 0.8];
    b.CData(3,:) = [0.2 0.6 0.2];
    b.CData(4,:) = [0.6 0.4 0.2];
    b.CData(5,:) = [0.8 0.5 0.0];
    b.CData(6,:) = [0.7 0.3 0.7];
    
    hold on;
    [max_prob, max_idx] = max(data.probs);
    plot(max_idx, max_prob, 'k*', 'MarkerSize', 25, 'LineWidth', 3);
    hold off;
    
    set(gca, 'XTick', 1:6, 'XTickLabel', cat_names, 'FontSize', 11);
    xtickangle(45);
    ylabel('Probability (%)', 'FontSize', 12, 'FontWeight', 'bold');
    title('Classification Probabilities', 'FontSize', 14, 'FontWeight', 'bold');
    ylim([0 max(max_prob+15, 100)]);
    xlim([0.4 6.6]);
    grid on;
    
    % Bottom right - Summary statistics
    subplot(2, 3, [5, 6]);
    axis off;
    
    text(0.5, 0.95, '📊 CLASSIFICATION SUMMARY', 'FontSize', 13, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center');
    
    text(0.05, 0.85, sprintf(['Total Features Extracted: %d\n\n' ...
        'Feature Breakdown:\n' ...
        '  • Multi-scale Hessian: 32 features\n' ...
        '  • Texture (LBP): 2 features\n' ...
        '  • Gradient Magnitude: 3 features\n' ...
        '  • Edge Density: 1 feature\n' ...
        '  • Entropy & Contrast: 2 features\n' ...
        '  • Radial Variance: 1 feature\n' ...
        '  • Linearity Score: 1 feature\n' ...
        '  • Directional Gradient: 2 features\n' ...
        '  • Ridge Score: 1 feature\n' ...
        '  • Dome Score: 1 feature\n' ...
        '  • Concavity Features: 3 features'], ...
        length(data.featVec)), ...
        'FontSize', 9.5, 'VerticalAlignment', 'top', 'FontWeight', 'bold');
    
    text(0.52, 0.75, sprintf(['Probabilities:\n\n' ...
        '  Crater:      %5.1f%%\n' ...
        '  Mare:        %5.1f%%\n' ...
        '  Rille:       %5.1f%%\n' ...
        '  Mountain:    %5.1f%%\n' ...
        '  Ridge:       %5.1f%%\n' ...
        '  Dome:        %5.1f%%\n\n' ...
        'Model: Multi-class SVM\n' ...
        'Kernel: Gaussian (RBF)\n' ...
        'Training: 6-class ECOC'], ...
        data.probs(1), data.probs(2), data.probs(3), ...
        data.probs(4), data.probs(5), data.probs(6)), ...
        'FontSize', 9.5, 'VerticalAlignment', 'top', 'FontWeight', 'bold');
    
    % Add warning if crater/mountain confusion
    if (strcmp(pred_str, 'mountain') && data.crater_confidence > 0.4) || ...
       (strcmp(pred_str, 'crater') && data.crater_confidence < 0.6)
        text(0.5, 0.05, '⚠️ Warning: Potential crater/mountain confusion detected', ...
            'FontSize', 10, 'FontWeight', 'bold', 'Color', [0.8 0.3 0.0], ...
            'HorizontalAlignment', 'center', 'BackgroundColor', [1 0.95 0.8], ...
            'EdgeColor', [0.8 0.3 0.0], 'LineWidth', 2, 'Margin', 5);
    end
end

%% =============================================
%% LOCAL HELPER FUNCTION (Visualization Only)
%% =============================================

function vis_data = computeConcavityVisualizationData(I)
    % This function is ONLY for visualization - not used in classification
    [rows, cols] = size(I);
    [X, Y] = meshgrid(1:cols, 1:rows);
    radius = sqrt((X - cols/2).^2 + (Y - rows/2).^2);
    max_radius = min(rows, cols) / 2;
    
    % Multi-ring visualization
    num_rings = 10;
    ring_img = zeros(size(I));
    ring_profile = zeros(1, num_rings);
    
    for r = 1:num_rings
        inner_r = max_radius * (r-1) / num_rings;
        outer_r = max_radius * r / num_rings;
        ring_mask = (radius >= inner_r) & (radius < outer_r);
        ring_img(ring_mask) = r;
        if sum(ring_mask(:)) > 0
            ring_profile(r) = mean(I(ring_mask));
        end
    end
    
    % Rim edges
    edges = edge(I, 'Canny');
    rim_mask = (radius >= max_radius * 0.6) & (radius <= max_radius * 0.95);
    rim_edges = double(edges) .* double(rim_mask);
    
    % Laplacian
    G = fspecial('gaussian', 9, 2);
    I_smooth = imfilter(I, G, 'replicate');
    laplacian = del2(I_smooth);
    
    vis_data.ring_profile_img = ring_img;
    vis_data.ring_profile = ring_profile;
    vis_data.rim_edges = rim_edges;
    vis_data.laplacian = laplacian;
end