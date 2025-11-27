%===========================================================
% LUNAR TERRAIN CLASSIFIER - INTERACTIVE GUI
% Shows step-by-step feature extraction and classification
%===========================================================
function lunar_classifier_gui()
    % Create main figure
    fig = uifigure('Name', 'Lunar Terrain Classifier - Interactive Analysis', ...
                   'Position', [50, 50, 1400, 900]);
    
    % Global variables to store data
    img = [];
    gray = [];
    grayD = [];
    featVec = [];
    predicted_label = '';
    probs = [];
    SVMModel = [];
    
    %% UI Layout
    % Main grid layout
    grid = uigridlayout(fig, [4, 4]);
    grid.RowHeight = {40, '1x', '1x', 50};
    grid.ColumnWidth = {'1x', '1x', '1x', '1x'};
    
    %% Top Control Panel
    controlPanel = uipanel(grid, 'Title', 'Controls');
    controlPanel.Layout.Row = 1;
    controlPanel.Layout.Column = [1 4];
    
    controlGrid = uigridlayout(controlPanel, [1, 5]);
    controlGrid.ColumnWidth = {'fit', 'fit', 'fit', '1x', 'fit'};
    
    btnLoad = uibutton(controlGrid, 'Text', '📁 Load Image', ...
                       'ButtonPushedFcn', @(btn,event) loadImage());
    btnLoad.Layout.Column = 1;
    
    btnProcess = uibutton(controlGrid, 'Text', '⚙️ Process Features', ...
                          'ButtonPushedFcn', @(btn,event) processFeatures(), ...
                          'Enable', 'off');
    btnProcess.Layout.Column = 2;
    
    btnClassify = uibutton(controlGrid, 'Text', '🎯 Classify', ...
                           'ButtonPushedFcn', @(btn,event) classifyImage(), ...
                           'Enable', 'off');
    btnClassify.Layout.Column = 3;
    
    lblStatus = uilabel(controlGrid, 'Text', 'Status: Ready. Load a lunar image to begin.', ...
                        'FontColor', [0.2 0.6 0.2]);
    lblStatus.Layout.Column = 4;
    
    btnReset = uibutton(controlGrid, 'Text', '🔄 Reset', ...
                        'ButtonPushedFcn', @(btn,event) resetGUI(), ...
                        'BackgroundColor', [0.95 0.95 0.95]);
    btnReset.Layout.Column = 5;
    
    %% Image Display Panels (Row 2)
    % Original Image
    panelOriginal = uipanel(grid, 'Title', 'Original Image');
    panelOriginal.Layout.Row = 2;
    panelOriginal.Layout.Column = 1;
    axOriginal = uiaxes(panelOriginal, 'Position', [10 10 280 280]);
    axis(axOriginal, 'off');
    
    % Grayscale + Edges
    panelGray = uipanel(grid, 'Title', 'Grayscale & Edge Detection');
    panelGray.Layout.Row = 2;
    panelGray.Layout.Column = 2;
    axGray = uiaxes(panelGray, 'Position', [10 10 280 280]);
    axis(axGray, 'off');
    
    % Gradient Magnitude
    panelGrad = uipanel(grid, 'Title', 'Gradient Magnitude');
    panelGrad.Layout.Row = 2;
    panelGrad.Layout.Column = 3;
    axGrad = uiaxes(panelGrad, 'Position', [10 10 280 280]);
    axis(axGrad, 'off');
    
    % Hessian Visualization
    panelHessian = uipanel(grid, 'Title', 'Hessian Features (σ=2)');
    panelHessian.Layout.Row = 2;
    panelHessian.Layout.Column = 4;
    axHessian = uiaxes(panelHessian, 'Position', [10 10 280 280]);
    axis(axHessian, 'off');
    
    %% Feature Analysis Panels (Row 3)
    % Radial Symmetry
    panelRadial = uipanel(grid, 'Title', 'Radial Symmetry Analysis');
    panelRadial.Layout.Row = 3;
    panelRadial.Layout.Column = 1;
    axRadial = uiaxes(panelRadial, 'Position', [10 10 280 280]);
    
    % Linearity/Directionality
    panelLinearity = uipanel(grid, 'Title', 'Linearity & Direction');
    panelLinearity.Layout.Row = 3;
    panelLinearity.Layout.Column = 2;
    axLinearity = uiaxes(panelLinearity, 'Position', [10 10 280 280]);
    
    % Feature Table
    panelFeatures = uipanel(grid, 'Title', 'Extracted Features (Sample)');
    panelFeatures.Layout.Row = 3;
    panelFeatures.Layout.Column = 3;
    
    tblFeatures = uitable(panelFeatures, 'Position', [10 10 280 280]);
    tblFeatures.ColumnName = {'Feature', 'Value'};
    tblFeatures.ColumnWidth = {180, 90};
    
    % Classification Result
    panelResult = uipanel(grid, 'Title', '🎯 Classification Result');
    panelResult.Layout.Row = 3;
    panelResult.Layout.Column = 4;
    axResult = uiaxes(panelResult, 'Position', [10 10 280 280]);
    
    %% Bottom Info Panel
    infoPanel = uipanel(grid, 'Title', 'Information');
    infoPanel.Layout.Row = 4;
    infoPanel.Layout.Column = [1 4];
    
    lblInfo = uilabel(infoPanel, 'Position', [10 5 1360 35], ...
                      'Text', 'This GUI demonstrates step-by-step feature extraction for lunar terrain classification.', ...
                      'WordWrap', 'on', 'FontSize', 11);
    
    %% Callback Functions
    
    function loadImage()
        [filename, pathname] = uigetfile({'*.jpg;*.png;*.jpeg', 'Image Files'}, ...
                                         'Select a lunar surface image');
        if filename == 0
            return;
        end
        
        try
            % Load image
            img = imread(fullfile(pathname, filename));
            gray = im2gray(img);
            gray = imresize(gray, [256 256]);
            grayD = im2double(gray);
            
            % Display original
            imshow(img, 'Parent', axOriginal);
            title(axOriginal, 'Original Image', 'FontWeight', 'bold');
            
            % Clear other axes
            cla(axGray); cla(axGrad); cla(axHessian);
            cla(axRadial); cla(axLinearity); cla(axResult);
            axis(axGray, 'off'); axis(axGrad, 'off'); axis(axHessian, 'off');
            
            % Update status
            lblStatus.Text = sprintf('Status: Image loaded (%s). Click "Process Features".', filename);
            lblStatus.FontColor = [0.2 0.6 0.2];
            
            % Enable process button
            btnProcess.Enable = 'on';
            btnClassify.Enable = 'off';
            
        catch ME
            uialert(fig, ME.message, 'Error Loading Image');
        end
    end
    
    function processFeatures()
        if isempty(grayD)
            uialert(fig, 'Please load an image first.', 'No Image');
            return;
        end
        
        lblStatus.Text = 'Status: Processing features...';
        lblStatus.FontColor = [0.8 0.5 0];
        drawnow;
        
        try
            %% 1. Show Grayscale + Edges
            edges = edge(gray, 'Canny');
            combined = cat(3, grayD, grayD, grayD);
            combined(:,:,1) = combined(:,:,1) + double(edges)*0.5;
            imshow(combined, 'Parent', axGray);
            title(axGray, 'Grayscale + Canny Edges', 'FontWeight', 'bold');
            
            %% 2. Gradient Magnitude
            [Gx, Gy] = gradient(grayD);
            gradMag = sqrt(Gx.^2 + Gy.^2);
            imshow(gradMag, [], 'Parent', axGrad);
            colormap(axGrad, 'jet');
            title(axGrad, 'Gradient Magnitude', 'FontWeight', 'bold');
            
            %% 3. Hessian Visualization (scale=2)
            sigma = 2;
            [lambda1, lambda2, ~, ~] = computeEnhancedHessian(grayD, sigma);
            hessian_viz = abs(lambda1) + abs(lambda2);
            imshow(hessian_viz, [], 'Parent', axHessian);
            colormap(axHessian, 'hot');
            title(axHessian, 'Hessian Response', 'FontWeight', 'bold');
            
            %% 4. Radial Symmetry Plot
            [radial_var, bin_means] = computeRadialVariance(grayD);
            cla(axRadial);
            polarplot(axRadial, linspace(0, 2*pi, length(bin_means)+1), ...
                      [bin_means, bin_means(1)], 'LineWidth', 2, 'Color', [0.2 0.4 0.8]);
            title(axRadial, sprintf('Radial Profile (Var=%.3f)', radial_var), 'FontWeight', 'bold');
            
            %% 5. Linearity/Direction Visualization
            [dir_std, dir_entropy, grad_direction] = computeDirectionalFeatures(grayD);
            cla(axLinearity);
            histogram(axLinearity, grad_direction(~isnan(grad_direction)), 16, ...
                      'FaceColor', [0.3 0.6 0.3], 'EdgeColor', 'k');
            title(axLinearity, sprintf('Gradient Directions (std=%.2f)', dir_std), 'FontWeight', 'bold');
            xlabel(axLinearity, 'Angle (rad)');
            ylabel(axLinearity, 'Frequency');
            
            %% 6. Extract ALL Features
            % Multi-scale Hessian
            scales = [1, 2, 4, 8];
            hessian_features = [];
            for s = 1:length(scales)
                sigma = scales(s);
                [lambda1, lambda2, gaussCurv, meanCurv] = computeEnhancedHessian(grayD, sigma);
                hessian_features = [hessian_features, ...
                    mean2(lambda1), std2(lambda1), ...
                    mean2(lambda2), std2(lambda2), ...
                    mean2(gaussCurv), std2(gaussCurv), ...
                    mean2(meanCurv), std2(meanCurv)];
            end
            
            % Texture features
            lbp_features = extractLBPFeatures(gray, 'Upright', false);
            lbp_mean = mean(lbp_features);
            lbp_std = std(lbp_features);
            
            % Gradient stats
            grad_mean = mean2(gradMag);
            grad_std = std2(gradMag);
            grad_max = max(gradMag(:));
            
            % Edge density
            edge_density = sum(edges(:)) / numel(edges);
            
            % Entropy and contrast
            feat_entropy = entropy(grayD);
            feat_contrast = std2(grayD) / (mean2(grayD) + eps);
            
            % Linearity score
            linearity_score = computeLinearityScore(grayD);
            
            % Combine all features
            featVec = [hessian_features, ...
                       lbp_mean, lbp_std, ...
                       grad_mean, grad_std, grad_max, ...
                       edge_density, feat_entropy, feat_contrast, ...
                       radial_var, linearity_score, dir_std, dir_entropy];
            
            %% 7. Display Feature Table (sample)
            featureNames = {'Grad Mean', 'Grad Std', 'Edge Density', 'Entropy', ...
                            'Contrast', 'Radial Var', 'Linearity', 'Dir Std', 'Dir Entropy'};
            featureValues = [grad_mean, grad_std, edge_density, feat_entropy, ...
                             feat_contrast, radial_var, linearity_score, dir_std, dir_entropy];
            
            tblData = [featureNames', arrayfun(@(x) sprintf('%.4f', x), featureValues', 'UniformOutput', false)];
            tblFeatures.Data = tblData;
            
            % Update status
            lblStatus.Text = sprintf('Status: Features extracted (%d total). Click "Classify".', length(featVec));
            lblStatus.FontColor = [0.2 0.6 0.2];
            
            % Enable classify button
            btnClassify.Enable = 'on';
            
        catch ME
            uialert(fig, ME.message, 'Error Processing Features');
            lblStatus.Text = 'Status: Error during processing.';
            lblStatus.FontColor = [0.8 0.2 0.2];
        end
    end
    
    function classifyImage()
        if isempty(featVec)
            uialert(fig, 'Please process features first.', 'No Features');
            return;
        end
        
        % Load model if not loaded
        if isempty(SVMModel)
            if ~isfile('moonSVMModel_enhanced.mat')
                uialert(fig, 'Model file not found! Train the model first.', 'Model Missing');
                return;
            end
            load('moonSVMModel_enhanced.mat', 'SVMModel');
        end
        
        lblStatus.Text = 'Status: Classifying...';
        lblStatus.FontColor = [0.8 0.5 0];
        drawnow;
        
        try
            % Predict
            [predicted_label, score] = predict(SVMModel, featVec);
            pred_str = char(predicted_label);
            
            % Convert scores to probabilities
            score_shifted = score - min(score) + 1e-10;
            exp_scores = exp(score_shifted);
            probs = (exp_scores / sum(exp_scores)) * 100;
            
            % Display result as bar chart
            cla(axResult);
            cat_names = {'Crater', 'Mare', 'Rille', 'Mountain'};
            b = bar(axResult, 1:4, probs);
            b.FaceColor = 'flat';
            b.CData(1,:) = [0.8 0.2 0.2];
            b.CData(2,:) = [0.2 0.2 0.8];
            b.CData(3,:) = [0.2 0.6 0.2];
            b.CData(4,:) = [0.6 0.4 0.2];
            b.EdgeColor = 'k';
            b.LineWidth = 1.5;
            
            hold(axResult, 'on');
            [~, max_idx] = max(probs);
            plot(axResult, max_idx, probs(max_idx), 'k*', 'MarkerSize', 15, 'LineWidth', 2);
            hold(axResult, 'off');
            
            set(axResult, 'XTick', 1:4, 'XTickLabel', cat_names);
            ylabel(axResult, 'Probability (%)');
            title(axResult, sprintf('Predicted: %s', upper(pred_str)), 'FontWeight', 'bold', 'FontSize', 12);
            ylim(axResult, [0 max(110, max(probs)+10)]);
            grid(axResult, 'on');
            
            % Update status
            lblStatus.Text = sprintf('Status: Classification complete! Predicted as %s (%.1f%% confidence).', ...
                                     upper(pred_str), max(probs));
            lblStatus.FontColor = [0.2 0.6 0.2];
            
            % Update info label
            lblInfo.Text = sprintf('Result: %s | Crater: %.1f%% | Mare: %.1f%% | Rille: %.1f%% | Mountain: %.1f%%', ...
                                   upper(pred_str), probs(1), probs(2), probs(3), probs(4));
            
        catch ME
            uialert(fig, ME.message, 'Classification Error');
            lblStatus.Text = 'Status: Error during classification.';
            lblStatus.FontColor = [0.8 0.2 0.2];
        end
    end
    
    function resetGUI()
        % Clear all data
        img = [];
        gray = [];
        grayD = [];
        featVec = [];
        
        % Clear all axes
        cla(axOriginal); cla(axGray); cla(axGrad); cla(axHessian);
        cla(axRadial); cla(axLinearity); cla(axResult);
        axis(axOriginal, 'off'); axis(axGray, 'off'); 
        axis(axGrad, 'off'); axis(axHessian, 'off');
        
        % Clear table
        tblFeatures.Data = {};
        
        % Reset status
        lblStatus.Text = 'Status: Ready. Load a lunar image to begin.';
        lblStatus.FontColor = [0.2 0.6 0.2];
        lblInfo.Text = 'This GUI demonstrates step-by-step feature extraction for lunar terrain classification.';
        
        % Disable buttons
        btnProcess.Enable = 'off';
        btnClassify.Enable = 'off';
    end
end

%% ========================
%% HELPER FUNCTIONS
%% ========================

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

function [radial_var, bin_means] = computeRadialVariance(I)
    [rows, cols] = size(I);
    center_x = cols / 2;
    center_y = rows / 2;
    [X, Y] = meshgrid(1:cols, 1:rows);
    angles = atan2(Y - center_y, X - center_x);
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
    edges = edge(I, 'Canny');
    stats = regionprops(edges, 'Eccentricity', 'MajorAxisLength', 'MinorAxisLength');
    
    if isempty(stats)
        linearity_score = 0;
        return;
    end
    
    eccentricities = [stats.Eccentricity];
    avg_eccentricity = mean(eccentricities(~isnan(eccentricities)));
    
    aspect_ratios = [];
    for i = 1:length(stats)
        if stats(i).MinorAxisLength > 0
            aspect_ratios = [aspect_ratios, stats(i).MajorAxisLength / stats(i).MinorAxisLength];
        end
    end
    
    if ~isempty(aspect_ratios)
        avg_aspect_ratio = mean(aspect_ratios);
    else
        avg_aspect_ratio = 1;
    end
    
    linearity_score = avg_eccentricity * min(avg_aspect_ratio, 5) / 5;
end

function [dir_std, dir_entropy, grad_direction] = computeDirectionalFeatures(I)
    [Gx, Gy] = gradient(I);
    grad_direction = atan2(Gy, Gx);
    grad_mag = sqrt(Gx.^2 + Gy.^2);
    threshold = mean(grad_mag(:));
    grad_direction(grad_mag < threshold) = NaN;
    
    valid_dirs = grad_direction(~isnan(grad_direction));
    if ~isempty(valid_dirs)
        dir_std = std(valid_dirs);
    else
        dir_std = 0;
    end
    
    num_bins = 16;
    [counts, ~] = histcounts(valid_dirs, num_bins);
    probs = counts / sum(counts);
    probs = probs(probs > 0);
    dir_entropy = -sum(probs .* log2(probs));
end