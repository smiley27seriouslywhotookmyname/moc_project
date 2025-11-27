% % LUNAR TERRAIN CLASSIFIER - TEST SCRIPT (6 Classes) - FULLY FIXED
% % MAJOR FIX: Robust multi-method concavity detection

clc; clear; close all;

%% Step 1: Load the trained model
if ~isfile('moonSVMModel_6classes.mat')
    error('❌ Model file not found! Please train the model first.');
end

load('moonSVMModel_6classes.mat', 'SVMModel');

disp('✅ Model loaded successfully!');
disp(' ');

%% Step 2: Select test image
[filename, pathname] = uigetfile({'*.jpg;*.png;*.jpeg', 'Image Files'}, ...
    'Select a lunar surface image to classify');

if filename == 0
    disp('No file selected. Exiting...');
    return;
end

testImagePath = fullfile(pathname, filename);
disp(['Testing image: ', filename]);

%% Step 3: Load and preprocess the image
img = imread(testImagePath);
gray = im2gray(img);
gray = imresize(gray, [256 256]);
grayD = im2double(gray);

%% Step 4: Extract features using shared utility
featVec = lunarFeatureUtils.extractAllFeatures(gray, grayD);

% Also extract concavity for diagnostics
[concavity_score, crater_confidence] = ...
    lunarFeatureUtils.computeImprovedConcavityScore(grayD);

%% Step 5: Predict
[predicted_label, score] = predict(SVMModel, featVec);
pred_str = char(predicted_label);

% Convert scores to probabilities
score_shifted = score - min(score) + 1e-10;
exp_scores = exp(score_shifted);
probs_normalized = exp_scores / sum(exp_scores);

prob_crater = probs_normalized(1);
prob_mare   = probs_normalized(2);
prob_rille  = probs_normalized(3);
prob_mountain = probs_normalized(4);
prob_ridge  = probs_normalized(5);
prob_dome   = probs_normalized(6);

%% Step 6: Display results
figure('Position', [100, 100, 1400, 600]);

% Original image
subplot(1, 3, 1);
imshow(img);
title('Test Image', 'FontSize', 14, 'FontWeight', 'bold');

% Classification result
subplot(1, 3, 2);
axis off;

% Color mapping
color_map = containers.Map(...
    {'crater', 'mare', 'rille', 'mountain', 'ridge', 'dome'}, ...
    {[0.8, 0.2, 0.2], [0.2, 0.2, 0.8], [0.2, 0.6, 0.2], ...
     [0.6, 0.4, 0.2], [0.8, 0.5, 0.0], [0.7, 0.3, 0.7]});

bg_map = containers.Map(...
    {'crater', 'mare', 'rille', 'mountain', 'ridge', 'dome'}, ...
    {[1, 0.9, 0.9], [0.9, 0.9, 1], [0.9, 1, 0.9], ...
     [1, 0.95, 0.9], [1, 0.95, 0.85], [0.98, 0.93, 0.98]});

textColor = color_map(pred_str);
bgColor = bg_map(pred_str);

text(0.5, 0.5, sprintf(['Predicted: %s\n\n' ...
    'Crater: %.1f%%\nMare: %.1f%%\nRille: %.1f%%\n' ...
    'Mountain: %.1f%%\nRidge: %.1f%%\nDome: %.1f%%'], ...
    upper(pred_str), prob_crater*100, prob_mare*100, prob_rille*100, ...
    prob_mountain*100, prob_ridge*100, prob_dome*100), ...
    'FontSize', 14, 'FontWeight', 'bold', ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'Color', textColor, 'BackgroundColor', bgColor);

% Probability bar chart
subplot(1, 3, 3);
cat_names = {'Crater', 'Mare', 'Rille', 'Mountain', 'Ridge', 'Dome'};
probs = [prob_crater, prob_mare, prob_rille, prob_mountain, prob_ridge, prob_dome] * 100;

b = bar(1:6, probs);
b.FaceColor = 'flat';
b.CData(1,:) = [0.8 0.2 0.2]; % Crater - Red
b.CData(2,:) = [0.2 0.2 0.8]; % Mare - Blue
b.CData(3,:) = [0.2 0.6 0.2]; % Rille - Green
b.CData(4,:) = [0.6 0.4 0.2]; % Mountain - Brown
b.CData(5,:) = [0.8 0.5 0.0]; % Ridge - Orange
b.CData(6,:) = [0.7 0.3 0.7]; % Dome - Purple
b.EdgeColor = 'k';
b.LineWidth = 1.5;

hold on;
[max_prob, max_idx] = max(probs);
plot(max_idx, max_prob, 'k*', 'MarkerSize', 20, 'LineWidth', 3);
hold off;

set(gca, 'XTick', 1:6, 'XTickLabel', cat_names);
xtickangle(45);
ylabel('Probability (%)', 'FontSize', 12, 'FontWeight', 'bold');
title('Classification Probabilities', 'FontSize', 14, 'FontWeight', 'bold');
ylim([0 max(110, max_prob+10)]);
xlim([0.5 6.5]);
grid on;
box on;

%% Step 7: Console output with detailed diagnostics
fprintf('\n========================================\n');
fprintf('✅ PREDICTION COMPLETE\n');
fprintf('========================================\n');
fprintf('  Image: %s\n', filename);
fprintf('  Predicted Class: %s\n', upper(pred_str));
fprintf('----------------------------------------\n');
fprintf('  🔍 CONCAVITY ANALYSIS:\n');
fprintf('     Score: %.4f %s\n', concavity_score, ...
    lunarFeatureUtils.ternary(concavity_score > 0, '(CONCAVE/crater-like)', '(CONVEX/mountain-like)'));
fprintf('     Crater Confidence: %.1f%%\n', crater_confidence*100);
fprintf('----------------------------------------\n');
fprintf('  📊 PROBABILITIES:\n');
fprintf('     Crater:   %.1f%%', prob_crater*100);
if strcmp(pred_str, 'crater'), fprintf(' ← PREDICTED'); end
fprintf('\n');
fprintf('     Mare:     %.1f%%', prob_mare*100);
if strcmp(pred_str, 'mare'), fprintf(' ← PREDICTED'); end
fprintf('\n');
fprintf('     Rille:    %.1f%%', prob_rille*100);
if strcmp(pred_str, 'rille'), fprintf(' ← PREDICTED'); end
fprintf('\n');
fprintf('     Mountain: %.1f%%', prob_mountain*100);
if strcmp(pred_str, 'mountain'), fprintf(' ← PREDICTED'); end
fprintf('\n');
fprintf('     Ridge:    %.1f%%', prob_ridge*100);
if strcmp(pred_str, 'ridge'), fprintf(' ← PREDICTED'); end
fprintf('\n');
fprintf('     Dome:     %.1f%%', prob_dome*100);
if strcmp(pred_str, 'dome'), fprintf(' ← PREDICTED'); end
fprintf('\n');
fprintf('========================================\n\n');

% Add warning if crater/mountain confusion detected
if (strcmp(pred_str, 'mountain') && crater_confidence > 0.4) || ...
   (strcmp(pred_str, 'crater') && crater_confidence < 0.6)
    fprintf('⚠️  WARNING: Potential crater/mountain confusion detected!\n');
    fprintf('   Concavity score: %.4f (positive=crater, negative=mountain)\n', concavity_score);
    fprintf('   Crater confidence: %.1f%%\n\n', crater_confidence*100);
end