%===========================================================
% LUNAR TERRAIN CLASSIFIER - INTERACTIVE GUI (6 CLASSES)
% Fully self-contained version with nested helper functions
%===========================================================
function moon_gui()
    % Create main figure
    fig = uifigure('Name', 'Lunar Terrain Classifier - Interactive Analysis (6 Classes)', ...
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
    grid = uigridlayout(fig, [4,4]);
    grid.RowHeight = {40, '1x', '1x', 50};
    grid.ColumnWidth = {'1x','1x','1x','1x'};
    
    %% Top Control Panel
    controlPanel = uipanel(grid, 'Title','Controls');
    controlPanel.Layout.Row = 1;
    controlPanel.Layout.Column = [1 4];
    
    btnLoad = uibutton(controlPanel, 'Text','Load Image',...
        'Position',[10 5 120 30], 'ButtonPushedFcn', @(btn,event) loadImage());
    btnProcess = uibutton(controlPanel, 'Text','Process Features',...
        'Position',[140 5 130 30], 'ButtonPushedFcn', @(btn,event) processFeatures(),...
        'Enable','off');
    btnClassify = uibutton(controlPanel,'Text','Classify',...
        'Position',[280 5 100 30],'ButtonPushedFcn',@(btn,event) classifyImage(),...
        'Enable','off');
    btnReset = uibutton(controlPanel,'Text','Reset',...
        'Position',[1250 5 100 30],'ButtonPushedFcn',@(btn,event) resetGUI(),...
        'BackgroundColor',[0.95 0.95 0.95]);
    
    lblStatus = uilabel(controlPanel,'Text','Status: Ready. Load a lunar image to begin.',...
        'Position',[390 5 850 30],'FontColor',[0.2 0.6 0.2]);
    
    %% Image Panels
    panelOriginal = uipanel(grid,'Title','Original Image'); panelOriginal.Layout.Row=2; panelOriginal.Layout.Column=1;
    axOriginal = uiaxes(panelOriginal,'Position',[10 10 280 280]); axis(axOriginal,'off');
    panelGray = uipanel(grid,'Title','Grayscale & Edge Detection'); panelGray.Layout.Row=2; panelGray.Layout.Column=2;
    axGray = uiaxes(panelGray,'Position',[10 10 280 280]); axis(axGray,'off');
    panelGrad = uipanel(grid,'Title','Gradient Magnitude'); panelGrad.Layout.Row=2; panelGrad.Layout.Column=3;
    axGrad = uiaxes(panelGrad,'Position',[10 10 280 280]); axis(axGrad,'off');
    panelHessian = uipanel(grid,'Title','Hessian Features (σ=2)'); panelHessian.Layout.Row=2; panelHessian.Layout.Column=4;
    axHessian = uiaxes(panelHessian,'Position',[10 10 280 280]); axis(axHessian,'off');
    
    %% Feature Panels
    panelRadial = uipanel(grid,'Title','Radial Symmetry Analysis'); panelRadial.Layout.Row=3; panelRadial.Layout.Column=1;
    axRadial = uiaxes(panelRadial,'Position',[10 10 280 280]);
    panelLinearity = uipanel(grid,'Title','Linearity & Direction'); panelLinearity.Layout.Row=3; panelLinearity.Layout.Column=2;
    axLinearity = uiaxes(panelLinearity,'Position',[10 10 280 280]);
    panelFeatures = uipanel(grid,'Title','Extracted Features (Sample)'); panelFeatures.Layout.Row=3; panelFeatures.Layout.Column=3;
    tblFeatures = uitable(panelFeatures,'Position',[10 10 280 280],'ColumnName',{'Feature','Value'},'ColumnWidth',{180,90});
    panelResult = uipanel(grid,'Title','🎯 Classification Result'); panelResult.Layout.Row=3; panelResult.Layout.Column=4;
    axResult = uiaxes(panelResult,'Position',[10 10 280 280]);
    
    %% Info Panel
    infoPanel = uipanel(grid,'Title','Information'); infoPanel.Layout.Row=4; infoPanel.Layout.Column=[1 4];
    lblInfo = uilabel(infoPanel,'Position',[10 5 1360 35],...
        'Text','This GUI demonstrates step-by-step feature extraction for lunar terrain classification (6 classes).',...
        'WordWrap','on','FontSize',11);
    
    %% ==========================
    %% CALLBACK FUNCTIONS
    %% ==========================
    
    function loadImage()
        [filename, pathname] = uigetfile({'*.jpg;*.png;*.jpeg','Image Files'}, 'Select a lunar image');
        if filename==0, return; end
        try
            img = imread(fullfile(pathname, filename));
            gray = im2gray(img);
            gray = imresize(gray,[256 256]);
            grayD = im2double(gray);
            imshow(img,'Parent',axOriginal); title(axOriginal,'Original Image','FontWeight','bold');
            cla(axGray); cla(axGrad); cla(axHessian); cla(axRadial); cla(axLinearity); cla(axResult);
            lblStatus.Text = sprintf('Status: Image loaded (%s). Click "Process Features".',filename);
            lblStatus.FontColor = [0.2 0.6 0.2];
            btnProcess.Enable = 'on'; btnClassify.Enable = 'off';
        catch ME
            uialert(fig, ME.message,'Error Loading Image');
        end
    end

    function processFeatures()
        if isempty(grayD), uialert(fig,'Please load an image first.','No Image'); return; end
        lblStatus.Text = 'Status: Processing features...'; lblStatus.FontColor=[0.8 0.5 0]; drawnow;
        try
            % Grayscale + edges
            edgesI = edge(gray,'Canny');
            combined = cat(3, grayD, grayD, grayD); combined(:,:,1)=combined(:,:,1)+double(edgesI)*0.5;
            imshow(combined,'Parent',axGray); title(axGray,'Grayscale + Canny Edges','FontWeight','bold');

            % Gradient magnitude
            [Gx,Gy]=gradient(grayD); gradMag = sqrt(Gx.^2 + Gy.^2);
            imshow(gradMag,[], 'Parent', axGrad); colormap(axGrad,'jet'); title(axGrad,'Gradient Magnitude','FontWeight','bold');

            % Hessian
            sigma=2; [lam1,lam2,~,~] = computeEnhancedHessian(grayD,sigma);
            hessian_viz = abs(lam1)+abs(lam2);
            imshow(hessian_viz,[], 'Parent', axHessian); colormap(axHessian,'hot'); title(axHessian,'Hessian Response','FontWeight','bold');

            % Radial variance
            radial_data = computeRadialVariance(grayD);
            radial_var = radial_data(1);
            bin_means = radial_data(2:end);
            cla(axRadial); hold(axRadial,'off');
            angles = linspace(0, 360, length(bin_means)+1);
            bin_plot = [bin_means, bin_means(1)]; % close the loop
            plot(axRadial, angles, bin_plot, 'LineWidth', 2, 'Color', [0.2 0.4 0.8]);
            xlabel(axRadial,'Angle (deg)'); 
            ylabel(axRadial,'Mean Intensity');
            title(axRadial,sprintf('Radial Profile (Var=%.3f)',radial_var),'FontWeight','bold'); 
            grid(axRadial,'on');

            % Linearity & Direction
            dir_result = computeDirectionalFeatures(grayD);
            dir_std = dir_result.dir_std;
            dir_entropy = dir_result.dir_entropy;
            grad_direction = dir_result.grad_direction;
            cla(axLinearity); hold(axLinearity,'off');
            valid_dirs = grad_direction(~isnan(grad_direction));
            if ~isempty(valid_dirs)
                histogram(axLinearity, valid_dirs,16,'FaceColor',[0.3 0.6 0.3],'EdgeColor','k');
            end
            title(axLinearity,sprintf('Gradient Directions (std=%.2f)',dir_std),'FontWeight','bold');
            xlabel(axLinearity,'Angle (rad)'); 
            ylabel(axLinearity,'Frequency');

            % Feature vector - MULTI-SCALE HESSIAN
            scales = [1 2 4 8]; hessian_features=[];
            for s=1:length(scales)
                [l1,l2,gC,mC]=computeEnhancedHessian(grayD,scales(s));
                hessian_features=[hessian_features, mean2(l1), std2(l1), mean2(l2), std2(l2), mean2(gC), std2(gC), mean2(mC), std2(mC)];
            end
            
            % Texture features
            lbp_features = extractLBPFeatures(gray,'Upright',false); 
            lbp_mean=mean(lbp_features); 
            lbp_std=std(lbp_features);
            
            % Gradient features
            grad_mean=mean2(gradMag); 
            grad_std=std2(gradMag); 
            grad_max=max(gradMag(:));
            
            % Other features
            edge_density=sum(edgesI(:))/numel(edgesI);
            feat_entropy=entropy(grayD); 
            feat_contrast=std2(grayD)/(mean2(grayD)+eps);
            linearity_score=computeLinearityScore(grayD);
            
            % Ridge and Dome features (NEW for 6-class model)
            ridge_score = computeRidgeScore(grayD);
            dome_score = computeDomeScore(grayD);
            
            % Complete feature vector (must match training script)
            featVec=[hessian_features, lbp_mean, lbp_std, grad_mean, grad_std, grad_max, ...
                     edge_density, feat_entropy, feat_contrast, radial_var, linearity_score, ...
                     dir_std, dir_entropy, ridge_score, dome_score];
            
            % Display sample features
            featureNames = {'Grad Mean'; 'Grad Std'; 'Edge Density'; 'Entropy'; 'Contrast'; 'Radial Var'; 'Linearity'; 'Dir Std'; 'Dir Entropy'; 'Ridge Score'; 'Dome Score'};
            featureValues = {sprintf('%.4f', grad_mean); sprintf('%.4f', grad_std); sprintf('%.4f', edge_density); sprintf('%.4f', feat_entropy); sprintf('%.4f', feat_contrast); sprintf('%.4f', radial_var); sprintf('%.4f', linearity_score); sprintf('%.4f', dir_std); sprintf('%.4f', dir_entropy); sprintf('%.4f', ridge_score); sprintf('%.4f', dome_score)};
            tblFeatures.Data = [featureNames, featureValues];

            lblStatus.Text=sprintf('Status: Features extracted (%d total). Click "Classify".',length(featVec));
            lblStatus.FontColor=[0.2 0.6 0.2]; btnClassify.Enable='on';
        catch ME
            uialert(fig,sprintf('%s\nLine:%d\nFunction:%s',ME.message,ME.stack(1).line,ME.stack(1).name),'Error');
            lblStatus.Text='Status: Error during processing.'; lblStatus.FontColor=[0.8 0.2 0.2];
        end
    end

    function classifyImage()
        if isempty(featVec), uialert(fig,'Please process features first.','No Features'); return; end
        if isempty(SVMModel)
            % Load the correct model file
            if ~isfile('moonSVMModel_6classes.mat'), uialert(fig,'Model file "moonSVMModel_6classes.mat" not found!','Model Missing'); return; end
            load('moonSVMModel_6classes.mat','SVMModel');
        end
        lblStatus.Text='Status: Classifying...'; lblStatus.FontColor=[0.8 0.5 0]; drawnow;
        try
            [predicted_label, score] = predict(SVMModel, featVec);
            pred_str = char(predicted_label);
            
            % Convert scores to probabilities
            score_shifted = score-min(score)+1e-10;
            exp_scores = exp(score_shifted); 
            probs=(exp_scores/sum(exp_scores))*100;

            % Plot results
            cla(axResult); hold(axResult,'off');
            cat_names = {'Crater','Mare','Rille','Mountain','Ridge','Dome'};
            b = bar(axResult,1:6,probs); 
            b.FaceColor='flat'; 
            b.CData=[0.8 0.2 0.2; 0.2 0.2 0.8; 0.2 0.6 0.2; 0.6 0.4 0.2; 0.8 0.5 0.0; 0.7 0.3 0.7]; 
            b.EdgeColor='k'; 
            b.LineWidth=1.5;
            
            hold(axResult,'on'); 
            [~,max_idx]=max(probs); 
            plot(axResult,max_idx,probs(max_idx),'k*','MarkerSize',15,'LineWidth',2); 
            hold(axResult,'off');
            
            set(axResult,'XTick',1:6,'XTickLabel',cat_names); 
            xtickangle(axResult,45);
            ylabel(axResult,'Probability (%)');
            title(axResult,sprintf('Predicted: %s',upper(pred_str)),'FontWeight','bold','FontSize',12);
            ylim(axResult,[0 max(110,max(probs)+10)]); 
            grid(axResult,'on');

            lblStatus.Text=sprintf('Status: Classification complete! Predicted as %s (%.1f%% confidence).',upper(pred_str),max(probs));
            lblStatus.FontColor=[0.2 0.6 0.2];
            lblInfo.Text=sprintf('Result: %s | Crater: %.1f%% | Mare: %.1f%% | Rille: %.1f%% | Mountain: %.1f%% | Ridge: %.1f%% | Dome: %.1f%%',upper(pred_str),probs(1),probs(2),probs(3),probs(4),probs(5),probs(6));
        catch ME
            uialert(fig,ME.message,'Classification Error'); 
            lblStatus.Text='Status: Error during classification.'; 
            lblStatus.FontColor=[0.8 0.2 0.2];
        end
    end

    function resetGUI()
        img=[]; gray=[]; grayD=[]; featVec=[];
        cla(axOriginal); cla(axGray); cla(axGrad); cla(axHessian); cla(axRadial); cla(axLinearity); cla(axResult);
        axis(axOriginal,'off'); axis(axGray,'off'); axis(axGrad,'off'); axis(axHessian,'off');
        tblFeatures.Data={};
        lblStatus.Text='Status: Ready. Load a lunar image to begin.'; lblStatus.FontColor=[0.2 0.6 0.2];
        lblInfo.Text='This GUI demonstrates step-by-step feature extraction for lunar terrain classification (6 classes).';
        btnProcess.Enable='off'; btnClassify.Enable='off';
    end

    %% ========================
    %% NESTED HELPER FUNCTIONS
    %% ========================

    function [lambda1, lambda2, gaussCurv, meanCurv] = computeEnhancedHessian(I,sigma)
        G = fspecial('gaussian', ceil(3*sigma)*2+1, sigma);
        I_smooth = imfilter(I,G,'replicate');
        [Ix,Iy] = gradient(I_smooth);
        [Ixx,Ixy] = gradient(Ix);
        [~,Iyy] = gradient(Iy);
        traceH = Ixx + Iyy;
        tmp = sqrt(max((Ixx - Iyy).^2 + 4*(Ixy.^2),0));
        lambda1 = 0.5*(traceH+tmp); 
        lambda2 = 0.5*(traceH-tmp);
        gaussCurv = lambda1.*lambda2; 
        meanCurv = (lambda1+lambda2)/2;
    end

    function radial_data = computeRadialVariance(I)
        [rows,cols] = size(I); 
        center_x=cols/2; 
        center_y=rows/2;
        [X,Y] = meshgrid(1:cols,1:rows); 
        angles = atan2(Y-center_y,X-center_x);
        num_bins=16; 
        angle_bins=linspace(-pi,pi,num_bins+1); 
        bin_means=zeros(1,num_bins);
        for b=1:num_bins
            mask = (angles>=angle_bins(b)) & (angles<angle_bins(b+1));
            if sum(mask(:))>0, bin_means(b)=mean(I(mask)); end
        end
        radial_var=std(bin_means);
        radial_data = [radial_var, bin_means]; % Return as single array
    end

    function linearity_score = computeLinearityScore(I)
        edgesI=edge(I,'Canny'); 
        stats=regionprops(edgesI,'Eccentricity','MajorAxisLength','MinorAxisLength');
        if isempty(stats), linearity_score=0; return; end
        eccentricities=[stats.Eccentricity]; 
        avg_ecc=mean(eccentricities(~isnan(eccentricities)));
        aspect_ratios=[]; 
        for i=1:length(stats)
            if stats(i).MinorAxisLength>0
                aspect_ratios=[aspect_ratios, stats(i).MajorAxisLength/stats(i).MinorAxisLength]; 
            end
        end
        avg_aspect_ratio = 1; 
        if ~isempty(aspect_ratios), avg_aspect_ratio=mean(aspect_ratios); end
        linearity_score = avg_ecc*min(avg_aspect_ratio,5)/5;
    end

    function [dir_std, dir_entropy, grad_direction] = computeDirectionalFeatures(I)
        [Gx,Gy]=gradient(I); 
        grad_direction=atan2(Gy,Gx); 
        grad_mag=sqrt(Gx.^2 + Gy.^2);
        threshold = mean(grad_mag(:)); 
        grad_direction(grad_mag<threshold)=NaN;
        valid_dirs = grad_direction(~isnan(grad_direction));
        if ~isempty(valid_dirs), dir_std=std(valid_dirs); else dir_std=0; end
        num_bins=16; 
        [counts,~]=histcounts(valid_dirs,num_bins); 
        probs=counts/sum(counts); 
        probs=probs(probs>0);
        if isempty(probs)
            dir_entropy = 0;
        else
            dir_entropy=-sum(probs.*log2(probs));
        end
    end
    
    function ridge_score = computeRidgeScore(I)
        % Ridges are elongated elevated features
        sigma = 3;
        [~, lambda2, ~, ~] = computeEnhancedHessian(I, sigma);
        
        % Ridges have one large negative eigenvalue
        ridge_strength = abs(lambda2) .* (lambda2 < 0);
        ridge_score_val = mean2(ridge_strength);
        
        % Combine with linearity
        edgesI = edge(I, 'Canny');
        stats = regionprops(edgesI, 'Eccentricity');
        
        if ~isempty(stats)
            eccentricities = [stats.Eccentricity];
            avg_ecc = mean(eccentricities(~isnan(eccentricities)));
        else
            avg_ecc = 0;
        end
        
        ridge_score = ridge_score_val * (1 + avg_ecc) / 2;
    end
    
    function dome_score = computeDomeScore(I)
        % Domes are smooth, circular elevated features
        
        % 1. Smoothness (low edge density)
        edgesI = edge(I, 'Canny');
        edge_density = sum(edgesI(:)) / numel(edgesI);
        smoothness = exp(-5 * edge_density);
        
        % 2. Radial symmetry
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
        
        % Dome should have decreasing intensity from center
        radial_gradient = diff(radial_profile);
        dome_profile_score = sum(radial_gradient < 0) / length(radial_gradient);
        
        % 3. Positive Gaussian curvature
        sigma = 4;
        [~, ~, gaussCurv, ~] = computeEnhancedHessian(I, sigma);
        positive_curv = mean2(gaussCurv .* (gaussCurv > 0));
        
        % Combine all dome characteristics
        dome_score = smoothness * dome_profile_score * (1 + positive_curv);
    end

end