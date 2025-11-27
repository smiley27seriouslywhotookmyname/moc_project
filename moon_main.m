%===========================================================
% ENHANCED LUNAR TERRAIN CLASSIFIER (6 CLASSES) - FULLY FIXED
% Crater, Mare, Rille, Mountain, Ridge, Dome
% MAJOR FIX: Robust multi-method concavity detection
%===========================================================
clc; clear; close all;

%% Step 1: Define folders and categories
dataDir = fullfile(pwd); % current folder
categories = {'crater', 'mare', 'rille', 'mountain', 'ridge', 'dome'}; % terrain types

%% Step 2: Initialize feature and label arrays
features = [];
labels = {};               % initialize as empty cell array

%% Step 3: Loop through categories
for i = 1:length(categories)
    folder = fullfile(dataDir, categories{i});
    
    % Get all images (JPG or PNG)
    imgFiles = [dir(fullfile(folder, '*.jpg')); dir(fullfile(folder, '*.png'))];
    
    if isempty(imgFiles)
        warning('No images found in folder: %s', folder);
        continue;
    end
    
    for j = 1:length(imgFiles)
        imgPath = fullfile(folder, imgFiles(j).name);
        img = imread(imgPath);
        
        % Convert to grayscale safely
        gray = im2gray(img);
        
        % Resize for consistency
        gray = imresize(gray, [256 256]);
        
        % Convert to double for calculations
        grayD = im2double(gray);
        
      % --------------------
        % ENHANCED FEATURE EXTRACTION (Using Shared Utility)
        % --------------------
        
        % Extract all 49 features using shared utility function
        featVec = lunarFeatureUtils.extractAllFeatures(gray, grayD);
        
        % Append to main arrays
        features = [features; featVec];
        labels = [labels; categories{i}]; % categorical labels
        
        % Progress indicator
        fprintf('Processed %s: %s (%d/%d)\n', categories{i}, imgFiles(j).name, j, length(imgFiles));
    end
end

%% Step 4: Verify data
fprintf('\n========== DATA SUMMARY ==========\n');
fprintf('Total samples: %d\n', size(features, 1));
fprintf('Total features per sample: %d\n', size(features, 2));
fprintf('Crater samples: %d\n', sum(strcmp(labels, 'crater')));
fprintf('Mare samples: %d\n', sum(strcmp(labels, 'mare')));
fprintf('Rille samples: %d\n', sum(strcmp(labels, 'rille')));
fprintf('Mountain samples: %d\n', sum(strcmp(labels, 'mountain')));
fprintf('Ridge samples: %d\n', sum(strcmp(labels, 'ridge')));
fprintf('Dome samples: %d\n', sum(strcmp(labels, 'dome')));
fprintf('==================================\n\n');

%% Step 4b: Diagnostic check for crater vs mountain separation
fprintf('========== CRATER vs MOUNTAIN SEPARATION CHECK ==========\n');
crater_indices = strcmp(labels, 'crater');
mountain_indices = strcmp(labels, 'mountain');

if any(crater_indices) && any(mountain_indices)
    crater_features = features(crater_indices, :);
    mountain_features = features(mountain_indices, :);
    
    % Check concavity score separation (3rd from end)
    crater_concavity = crater_features(:, end-2);
    mountain_concavity = mountain_features(:, end-2);
    
    fprintf('Crater concavity: mean=%.3f, std=%.3f\n', mean(crater_concavity), std(crater_concavity));
    fprintf('Mountain concavity: mean=%.3f, std=%.3f\n', mean(mountain_concavity), std(mountain_concavity));
    fprintf('Separation: %.3f (should be > 1.0)\n', abs(mean(crater_concavity) - mean(mountain_concavity)));
    
    if abs(mean(crater_concavity) - mean(mountain_concavity)) < 1.0
        warning('⚠️  Low separation between crater and mountain features!');
    else
        fprintf('✅ Good separation detected!\n');
    end
end
fprintf('=========================================================\n\n');

%% Step 5: Convert labels to categorical
Y = categorical(labels);
X = features;

%% Step 6: Calculate class weights for balanced training
class_counts = [sum(strcmp(labels, 'crater')), ...
                sum(strcmp(labels, 'mare')), ...
                sum(strcmp(labels, 'rille')), ...
                sum(strcmp(labels, 'mountain')), ...
                sum(strcmp(labels, 'ridge')), ...
                sum(strcmp(labels, 'dome'))];
class_weights = max(class_counts) ./ class_counts;

fprintf('Class weights (to handle imbalance):\n');
fprintf('  Crater: %.2f\n', class_weights(1));
fprintf('  Mare: %.2f\n', class_weights(2));
fprintf('  Rille: %.2f\n', class_weights(3));
fprintf('  Mountain: %.2f\n', class_weights(4));
fprintf('  Ridge: %.2f\n', class_weights(5));
fprintf('  Dome: %.2f\n\n', class_weights(6));

%% Step 7: Train ENHANCED SVM with optimized parameters (Multi-class)
template = templateSVM(...
    'KernelFunction', 'gaussian', ...
    'Standardize', true, ...
    'BoxConstraint', 50, ...  % Increased from 10 for better separation
    'KernelScale', 'auto');

SVMModel = fitcecoc(X, Y, ...
    'Learners', template, ...
    'ClassNames', categories, ...
    'FitPosterior', true, ...
    'Prior', class_weights);

%% Step 8: Cross-validation (5-fold)
CVSVMModel = crossval(SVMModel, 'KFold', 5);
classLoss = kfoldLoss(CVSVMModel);
accuracy = (1 - classLoss) * 100;
fprintf('Cross-validation accuracy: %.2f%%\n', accuracy);
fprintf('Cross-validation loss: %.4f\n\n', classLoss);

%% Step 9: Predict on training data and plot confusion chart
[label_pred, score] = predict(SVMModel, X);

% Ensure both are categorical with same categories
label_pred = categorical(label_pred, categories);
Y = categorical(Y, categories);

figure('Position', [100, 100, 900, 700]);
cm = confusionchart(Y, label_pred, 'RowSummary', 'row-normalized', 'ColumnSummary', 'column-normalized');
title('Enhanced Lunar Terrain Classification (6 Classes) - FULLY FIXED');
cm.FontSize = 11;

%% Step 10: Display classification metrics
fprintf('\n========== CLASSIFICATION REPORT ==========\n');
for cat = 1:length(categories)
    catName = categories{cat};
    idx_true = strcmp(labels, catName);
    idx_pred = (label_pred == categorical({catName}));
    
    TP = sum(idx_true & idx_pred);
    FP = sum(~idx_true & idx_pred);
    FN = sum(idx_true & ~idx_pred);
    
    precision = TP / (TP + FP);
    recall = TP / (TP + FN);
    f1_score = 2 * (precision * recall) / (precision + recall);
    
    fprintf('%s:\n', upper(catName));
    fprintf('  Precision: %.2f%%\n', precision * 100);
    fprintf('  Recall: %.2f%%\n', recall * 100);
    fprintf('  F1-Score: %.4f\n', f1_score);
end
fprintf('==========================================\n\n');

%% Step 11: Save model
save('moonSVMModel_6classes.mat', 'SVMModel');
disp('✅ Enhanced SVM model (6 classes) trained and saved successfully!');

