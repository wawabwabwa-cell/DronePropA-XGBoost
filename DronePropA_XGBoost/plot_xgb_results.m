function plot_xgb_results()
% DronePropA XGBoost: plot experimentally measured results in MATLAB.
% Run: plot_xgb_results
% CSVs are from the original Python training, NOT MATLAB re-training.

close all; clc;
root = fileparts(mfilename('fullpath'));
dataDir = fullfile(root, 'results');
outDir = fullfile(root, 'figures');
if ~exist(outDir, 'dir'), mkdir(outDir); end

S = readtable(fullfile(dataDir,'summary.csv'), 'VariableNamingRule','preserve');
A = readtable(fullfile(dataDir,'fft_ablation.csv'), 'VariableNamingRule','preserve');
F = readtable(fullfile(dataDir,'fold_results.csv'), 'VariableNamingRule','preserve');
P = readtable(fullfile(dataDir,'oof_predictions.csv'), 'VariableNamingRule','preserve');
I = readtable(fullfile(dataDir,'importance_task2.csv'), 'VariableNamingRule','preserve');
E = readtable(fullfile(dataDir,'external_normal.csv'), 'VariableNamingRule','preserve');

labels = {'Normal / Damaged', 'Damage type (4)', 'Type + Severity (10)'};
tasks = {'task1','task2','task3'};
xgb = zeros(1,3);
for j=1:3
    k = strcmp(string(S.task), tasks{j});
    assert(nnz(k)==1, 'summary.csv task not found');
    xgb(j)=S.accuracy(k)*100;
end
rf = [90.3, 80.1, 70.8];       % From original team rf_results.csv
cnn = [97.7, 95.5, 92.0];     % From original team cnn_results.csv

% Figure 1: Model comparison
f = figure('Color','w','Position',[100 100 950 560]);
b = bar([rf(:), xgb(:), cnn(:)],'grouped');
set(gca,'XTick',1:3,'XTickLabel',labels,'FontSize',11);
ylabel('Accuracy (%)'); ylim([0,105]);
title('DronePropA - Model comparison');
legend({'Random Forest','XGBoost','1D-CNN'},'Location','southoutside','Orientation','horizontal');
grid on;
for j=1:numel(b)
    xx = b(j).XEndPoints; yy=b(j).YEndPoints;
    text(xx,yy+1.1,compose('%.1f%%',yy), 'HorizontalAlignment','center','FontSize',9);
end
saveFigure(f,outDir,'01_model_comparison.png');

% Figure 2: FFT ablation (four-class task)
variants = {'All features (112)','FFT only (81)','Without FFT (31)','Without motor (108)'};
acc=zeros(1,4);acc(1)=xgb(2);
keys={'fft_only','no_fft','no_motor'};
for j=1:3
    k=strcmp(string(A.variant),keys{j});
    assert(nnz(k)==1, 'fft_ablation.csv variant not found');
    acc(j+1)=A.accuracy(k)*100;
end
f=figure('Color','w','Position',[100 100 850 540]);
bb=bar(acc);
set(gca,'XTick',1:4,'XTickLabel',variants,'FontSize',11);
ylabel('Accuracy (%)'); ylim([0,100]); title('XGBoost - Feature ablation (4 classes)');
grid on;
text(1:4,acc+1.2,compose('%.1f%%',acc),'HorizontalAlignment','center');
saveFigure(f,outDir,'02_fft_ablation.png');

% Figure 3: Different held-out paths
f=figure('Color','w','Position',[100 100 850 540]); hold on;
for j=1:3
    k=strcmp(string(F.task),tasks{j});
    r=F.holdout_route(k);a=F.accuracy(k)*100;
    [r,idx]=sort(r); a=a(idx);
    plot(r,a,'-o','LineWidth',1.7,'MarkerSize',6);
end
hold off; xlabel('Held-out flight route'); ylabel('Accuracy (%)');
title('XGBoost - Leave-one-route-out accuracy');
legend(labels,'Location','southwest'); xlim([1,5]); xticks(1:5); ylim([0,105]); grid on;
saveFigure(f,outDir,'03_accuracy_by_route.png');

% Figure 4: Actual out-of-fold confusion matrix (4 classes)
sel=strcmp(string(P.task),'task2');
y=double(P.actual(sel)); yp=double(P.predicted(sel));
assert(all(y>=0 & y<=3) && all(yp>=0 & yp<=3),'task2 labels must be 0..3');
C=accumarray([y+1,yp+1],1,[4 4],@sum,0);
C=bsxfun(@rdivide,C,max(sum(C,2),1))*100;
classNames={'Normal','Edge cut','Crack','Surface cut'};
f=figure('Color','w','Position',[100 100 700 630]);
imagesc(C,[0 100]); colormap(parula); colorbar; axis square;
set(gca,'XTick',1:4,'XTickLabel',classNames,'YTick',1:4,'YTickLabel',classNames,'FontSize',11);
xlabel('Predicted'); ylabel('Actual');title('XGBoost - Confusion matrix (4 classes, row %)');
for i=1:4
    for j=1:4
        txtColor='k'; if C(i,j)>60, txtColor='w'; end
        text(j,i,sprintf('%.1f%%',C(i,j)),'HorizontalAlignment','center', ...
            'Color',txtColor,'FontWeight','bold','FontSize',10);
    end
end
saveFigure(f,outDir,'04_confusion_task2.png');

% Figure 5: Average XGBoost feature importance from five folds
k=min(15,height(I));
feat=flipud(cellstr(string(I.feature(1:k))));
values=flipud(I.importance(1:k));
f=figure('Color','w','Position',[100 100 1000 690]);
barh(values); set(gca,'YTick',1:k,'YTickLabel',feat,'TickLabelInterpreter','none','FontSize',10);
xlabel('Feature importance'); title('XGBoost - Top 15 features (4 classes)'); grid on;
set(gca,'Position',[0.28 0.11 0.68 0.80]);
saveFigure(f,outDir,'05_feature_importance.png');

% Figure 6: Out-of-drone test (normal recall only)
normalRate=zeros(3,2);
for j=1:3
    for d=2:3
        k=strcmp(string(E.task),tasks{j}) & (E.drone==d);
        assert(nnz(k)==1,'external_normal.csv entry not found');
        normalRate(j,d-1)=100*E.normal_prediction_rate(k);
    end
end
f=figure('Color','w','Position',[100 100 850 540]);
bar(normalRate,'grouped');set(gca,'XTick',1:3,'XTickLabel',labels,'FontSize',11);
ylabel('Predicted as normal (%)');title('XGBoost - Unseen normal drones');
legend({'Drone 2','Drone 3'},'Location','northeast');ylim([0,100]);grid on;
saveFigure(f,outDir,'06_external_normal.png');

fprintf('Saved 6 figures to: %s\n',outDir);
fprintf('XGBoost 2/4/10 class accuracy: %.2f%% / %.2f%% / %.2f%%\n',xgb);
end

function saveFigure(fig,outDir,name)
    exportgraphics(fig, fullfile(outDir,name),'Resolution',250);
end
