%===========================================================
% LUNAR FEATURE UTILITIES - SHARED FUNCTION LIBRARY
% Contains all helper functions used across training/testing/visualization
%===========================================================

classdef lunarFeatureUtils
    methods (Static)
        
        %% MAIN FEATURE EXTRACTION PIPELINE
        function featVec = extractAllFeatures(gray, grayD)
            % Extracts all 49 features from a preprocessed lunar image
            % Input: gray (uint8), grayD (double)
            % Output: featVec (1x49 feature vector)
            
            % 1. MULTI-SCALE HESSIAN FEATURES (32 features)
            scales = [1, 2, 4, 8];
            hessian_features = [];
            for s = 1:length(scales)
                sigma = scales(s);
                [lambda1, lambda2, gaussCurv, meanCurv] = ...
                    lunarFeatureUtils.computeEnhancedHessian(grayD, sigma);
                hessian_features = [hessian_features, ...
                    mean2(lambda1), std2(lambda1), ...
                    mean2(lambda2), std2(lambda2), ...
                    mean2(gaussCurv), std2(gaussCurv), ...
                    mean2(meanCurv), std2(meanCurv)];
            end
            
            % 2. TEXTURE FEATURES (2 features)
            lbp_features = extractLBPFeatures(gray, 'Upright', false);
            lbp_mean = mean(lbp_features);
            lbp_std = std(lbp_features);
            
            % 3. GRADIENT MAGNITUDE (3 features)
            [Gx, Gy] = gradient(grayD);
            gradMag = sqrt(Gx.^2 + Gy.^2);
            grad_mean = mean2(gradMag);
            grad_std = std2(gradMag);
            grad_max = max(gradMag(:));
            
            % 4. EDGE DENSITY (1 feature)
            edges = edge(gray, 'Canny');
            edge_density = sum(edges(:)) / numel(edges);
            
            % 5. ENTROPY AND CONTRAST (2 features)
            feat_entropy = entropy(grayD);
            feat_contrast = std2(grayD) / (mean2(grayD) + eps);
            
            % 6. RADIAL VARIANCE (1 feature)
            radial_var = lunarFeatureUtils.computeRadialVariance(grayD);
            
            % 7. LINEARITY SCORE (1 feature)
            linearity_score = lunarFeatureUtils.computeLinearityScore(grayD);
            
            % 8. DIRECTIONAL GRADIENT (2 features)
            [dir_std, dir_entropy] = lunarFeatureUtils.computeDirectionalFeatures(grayD);
            
            % 9. RIDGE SCORE (1 feature)
            ridge_score = lunarFeatureUtils.computeRidgeScore(grayD);
            
            % 10. DOME SCORE (1 feature)
            dome_score = lunarFeatureUtils.computeDomeScore(grayD);
            
            % 11. CONCAVITY FEATURES (3 features - CRITICAL!)
            [concavity_score, crater_confidence] = ...
                lunarFeatureUtils.computeImprovedConcavityScore(grayD);
            
            % COMBINE ALL 49 FEATURES
            featVec = [hessian_features, lbp_mean, lbp_std, ...
                       grad_mean, grad_std, grad_max, ...
                       edge_density, feat_entropy, feat_contrast, ...
                       radial_var, linearity_score, dir_std, dir_entropy, ...
                       ridge_score, dome_score, ...
                       concavity_score, concavity_score^2, crater_confidence];
        end
        
        %% HESSIAN ANALYSIS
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
        
        %% RADIAL VARIANCE
        function radial_var = computeRadialVariance(I)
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
        
        %% LINEARITY SCORE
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
        
        %% DIRECTIONAL FEATURES
        function [dir_std, dir_entropy] = computeDirectionalFeatures(I)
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
            if isempty(probs)
                dir_entropy = 0;
            else
                dir_entropy = -sum(probs .* log2(probs));
            end
        end
        
        %% RIDGE SCORE
        function ridge_score = computeRidgeScore(I)
            sigma = 3;
            [~, lambda2, ~, ~] = lunarFeatureUtils.computeEnhancedHessian(I, sigma);
            
            ridge_strength = abs(lambda2) .* (lambda2 < 0);
            ridge_score_val = mean2(ridge_strength);
            
            edges = edge(I, 'Canny');
            stats = regionprops(edges, 'Eccentricity');
            
            if ~isempty(stats)
                eccentricities = [stats.Eccentricity];
                avg_ecc = mean(eccentricities(~isnan(eccentricities)));
            else
                avg_ecc = 0;
            end
            
            ridge_score = ridge_score_val * (1 + avg_ecc) / 2;
        end
        
        %% DOME SCORE
        function dome_score = computeDomeScore(I)
            edges = edge(I, 'Canny');
            edge_density = sum(edges(:)) / numel(edges);
            smoothness = exp(-5 * edge_density);
            
            [rows, cols] = size(I);
            center_x = cols / 2;
            center_y = rows / 2;
            
            [X, Y] = meshgrid(1:cols, 1:rows);
            radius = sqrt((X - center_x).^2 + (Y - center_y).^2);
            
            max_radius = min(rows, cols) / 2;
            radial_bins = linspace(0, max_radius, 10);
            radial_profile = zeros(1, length(radial_bins)-1);
            
            for b = 1:length(radial_bins)-1
                mask = (radius >= radial_bins(b)) & (radius < radial_bins(b+1));
                if sum(mask(:)) > 0
                    radial_profile(b) = mean(I(mask));
                end
            end
            
            radial_gradient = diff(radial_profile);
            if isempty(radial_gradient)
                dome_profile_score = 0;
            else
                dome_profile_score = sum(radial_gradient < 0) / length(radial_gradient);
            end
            
            sigma = 4;
            [~, ~, gaussCurv, ~] = lunarFeatureUtils.computeEnhancedHessian(I, sigma);
            positive_curv = mean2(gaussCurv .* (gaussCurv > 0));
            
            dome_score = smoothness * dome_profile_score * (1 + positive_curv);
        end
        
        %% IMPROVED CONCAVITY SCORE (CRITICAL FOR CRATER VS MOUNTAIN)
        function [concavity_score, crater_confidence] = computeImprovedConcavityScore(I)
            [rows, cols] = size(I);
            center_x = cols / 2;
            center_y = rows / 2;
            
            [X, Y] = meshgrid(1:cols, 1:rows);
            radius = sqrt((X - center_x).^2 + (Y - center_y).^2);
            max_radius = min(rows, cols) / 2;
            
            %% METHOD 1: Multi-ring radial intensity profile
            num_rings = 10;
            ring_intensities = zeros(1, num_rings);
            
            for r = 1:num_rings
                inner_r = max_radius * (r-1) / num_rings;
                outer_r = max_radius * r / num_rings;
                ring_mask = (radius >= inner_r) & (radius < outer_r);
                
                if sum(ring_mask(:)) > 0
                    ring_intensities(r) = mean(I(ring_mask));
                end
            end
            
            center_intensity = mean(ring_intensities(1:3));
            mid_intensity = mean(ring_intensities(4:7));
            rim_intensity = mean(ring_intensities(8:10));
            
            crater_signature = (rim_intensity - center_intensity) + ...
                              0.5 * (rim_intensity - mid_intensity);
            
            %% METHOD 2: Edge rim detection
            edges = edge(I, 'Canny');
            
            rim_mask = (radius >= max_radius * 0.6) & (radius <= max_radius * 0.95);
            rim_edge_density = sum(edges(rim_mask)) / sum(rim_mask(:));
            
            center_mask = radius < max_radius * 0.3;
            center_edge_density = sum(edges(center_mask)) / sum(center_mask(:));
            
            rim_edge_score = rim_edge_density / (center_edge_density + 0.01);
            
            %% METHOD 3: Laplacian analysis
            G = fspecial('gaussian', 9, 2);
            I_smooth = imfilter(I, G, 'replicate');
            laplacian = del2(I_smooth);
            
            center_laplacian = mean(laplacian(center_mask));
            rim_laplacian = mean(laplacian(rim_mask));
            
            laplacian_score = -center_laplacian + 0.5 * rim_laplacian;
            
            %% METHOD 4: Shadow analysis
            center_intensities = I(center_mask);
            center_dark_ratio = sum(center_intensities < mean(I(:)) * 0.7) / ...
                               length(center_intensities);
            
            rim_intensities = I(rim_mask);
            rim_bright_ratio = sum(rim_intensities > mean(I(:)) * 1.1) / ...
                              length(rim_intensities);
            
            shadow_score = center_dark_ratio * rim_bright_ratio * 10;
            
            %% METHOD 5: Curvature consistency check
            [Ix, Iy] = gradient(I_smooth);
            [Ixx, Ixy] = gradient(Ix);
            [~, Iyy] = gradient(Iy);
            
            K = Ixx .* Iyy - Ixy.^2;
            center_curvature = mean(K(center_mask));
            curvature_score = center_curvature * 100;
            
            %% Combine all methods with weights
            concavity_score = ...
                1.5 * crater_signature + ...
                0.8 * rim_edge_score + ...
                1.0 * laplacian_score + ...
                0.7 * shadow_score + ...
                0.5 * curvature_score;
            
            concavity_score = max(-5, min(5, concavity_score));
            crater_confidence = 1 / (1 + exp(-concavity_score));
        end
        
        %% UTILITY: TERNARY OPERATOR
        function result = ternary(condition, trueVal, falseVal)
            if condition
                result = trueVal;
            else
                result = falseVal;
            end
        end
        
    end
end