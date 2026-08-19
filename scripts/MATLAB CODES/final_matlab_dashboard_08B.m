clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 08B - FINAL MATLAB EXECUTIVE DASHBOARD
%
% Purpose:
% Create a presentation-grade synthesis of the validated
% MATLAB research stack.
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 08B - FINAL MATLAB EXECUTIVE DASHBOARD");
disp("======================================================");

resultsFolder = "results";
figuresFolder = "figures";

if ~isfolder(figuresFolder)
    mkdir(figuresFolder);
end

%% =========================================================
% LOAD MASTER OUTPUTS
%% =========================================================

VALIDATION = readtable(fullfile( ...
    resultsFolder, ...
    "Master_Model_Validation_Scorecard.csv"));

OOS = readtable(fullfile( ...
    resultsFolder, ...
    "OOS_Backtest_Performance_Summary.csv"));

TAIL = readtable(fullfile( ...
    resultsFolder, ...
    "Tail_Risk_Model_Summary.csv"));

SELECTION = readtable(fullfile( ...
    resultsFolder, ...
    "Final_Model_Selection.csv"));

FINDINGS = readtable(fullfile( ...
    resultsFolder, ...
    "MATLAB_Core_Research_Findings.csv"));

%% Normalize text

VALIDATION.ValidationLayer = string(VALIDATION.ValidationLayer);
VALIDATION.Status = string(VALIDATION.Status);

OOS.Strategy = string(OOS.Strategy);

TAIL.Model = string(TAIL.Model);

SELECTION.ResearchLayer = string(SELECTION.ResearchLayer);
SELECTION.SelectedApproach = string(SELECTION.SelectedApproach);

FINDINGS.Finding = string(FINDINGS.Finding);

%% =========================================================
% IDENTIFY KEY STRATEGIES
%% =========================================================

portfolioRows = ...
    OOS(OOS.Strategy~="NIFTY Pharma Benchmark",:);

[~,bestGrowthIdx] = ...
    max(portfolioRows.CAGR);

BEST = ...
    portfolioRows(bestGrowthIdx,:);

BENCH = ...
    OOS(OOS.Strategy=="NIFTY Pharma Benchmark",:);

assert(height(BENCH)==1);

%% =========================================================
% FIGURE 50 - FINAL EXECUTIVE DASHBOARD
%% =========================================================

fig = figure( ...
    'Position',[60 40 1550 950]);

tiledlayout( ...
    2,2, ...
    'TileSpacing','compact', ...
    'Padding','compact');

%% ---------------------------------------------------------
% PANEL 1 - VALIDATION SCORES
%% ---------------------------------------------------------

nexttile;

bar( ...
    categorical(VALIDATION.ValidationLayer), ...
    VALIDATION.Score);

hold on;

yline(90,'--');
yline(80,':');

ylim([0 105]);

grid on;

ylabel("Score / 100");

title("Model Validation & Governance");

xtickangle(25);

hold off;

%% ---------------------------------------------------------
% PANEL 2 - OOS STRATEGY PERFORMANCE
%% ---------------------------------------------------------

nexttile;

comparisonStrategies = [ ...
    "Equal Weight"
    "Rolling GMV"
    "Rolling Sample Max Sharpe"
    "Rolling Shrinkage Max Sharpe"
    "NIFTY Pharma Benchmark"];

rows = ...
    OOS(ismember(OOS.Strategy,comparisonStrategies),:);

yyaxis left

bar( ...
    categorical(rows.Strategy), ...
    rows.CAGR*100);

ylabel("OOS CAGR (%)");

yyaxis right

plot( ...
    categorical(rows.Strategy), ...
    rows.SharpeRatio, ...
    '-o', ...
    'LineWidth',1.8);

ylabel("OOS Sharpe Ratio");

grid on;

title("Out-of-Sample Performance");

xtickangle(25);

%% ---------------------------------------------------------
% PANEL 3 - TAIL MODEL COVERAGE
%% ---------------------------------------------------------

nexttile;

bar( ...
    categorical(TAIL.Model), ...
    TAIL.CoverageRate);

hold on;

yline(90,'--');

ylim([0 105]);

grid on;

ylabel("Coverage Pass Rate (%)");

title("Tail-Risk Model Validation");

xtickangle(20);

hold off;

%% ---------------------------------------------------------
% PANEL 4 - EXECUTIVE FINDINGS
%% ---------------------------------------------------------

nexttile;

axis off;

text( ...
    0,0.96, ...
    "Research Conclusions", ...
    'FontSize',16, ...
    'FontWeight','bold');

y = 0.86;

for i = 1:min(6,height(FINDINGS))

    text( ...
        0.02,y, ...
        sprintf("%d. %s", ...
        FINDINGS.FindingID(i), ...
        FINDINGS.Finding(i)), ...
        'FontSize',11, ...
        'Interpreter','none');

    y = y-0.125;

end

%% Overall heading

sgtitle( ...
    "PharmaQuant Research Lab | MATLAB Quantitative Research Dashboard", ...
    'FontSize',18, ...
    'FontWeight','bold');

exportgraphics( ...
    fig, ...
    fullfile(figuresFolder, ...
    "50_Final_MATLAB_Executive_Dashboard.png"), ...
    'Resolution',300);

%% =========================================================
% FIGURE 51 - FINAL MODEL ARCHITECTURE
%% =========================================================

fig2 = figure( ...
    'Position',[100 100 1400 800]);

axis off;

stages = [ ...
    "Bloomberg Data Audit"
    "Return & Performance Engine"
    "Beta Replication"
    "Portfolio Optimization"
    "Robustness Testing"
    "Strict OOS Backtest"
    "VaR / Stress Testing"
    "GARCH / EWMA"
    "Heavy-Tail Risk"
    "Model Governance"];

nStages = numel(stages);

x = 0.08;
y = 0.88;

for i = 1:nStages

    rectangle( ...
        'Position',[x y 0.38 0.065], ...
        'Curvature',0.08, ...
        'LineWidth',1.5);

    text( ...
        x+0.19, ...
        y+0.0325, ...
        stages(i), ...
        'HorizontalAlignment','center', ...
        'FontWeight','bold');

    if i<nStages

        annotation( ...
            fig2, ...
            'arrow', ...
            [x+0.19 x+0.19], ...
            [y-0.012 y-0.045]);

    end

    y = y-0.082;

end

text( ...
    0.55,0.88, ...
    "Selected Research Stack", ...
    'FontSize',16, ...
    'FontWeight','bold');

y2 = 0.79;

for i = 1:height(SELECTION)

    text( ...
        0.55,y2, ...
        SELECTION.ResearchLayer(i) + ":", ...
        'FontWeight','bold', ...
        'FontSize',11);

    text( ...
        0.55,y2-0.04, ...
        SELECTION.SelectedApproach(i), ...
        'FontSize',11);

    y2 = y2-0.13;

end

title( ...
    "PharmaQuant MATLAB Research Architecture");

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "51_MATLAB_Research_Architecture.png"), ...
    'Resolution',300);

%% =========================================================
% EXECUTIVE SUMMARY TABLE
%% =========================================================

Metric = [ ...
    "Best OOS Strategy"
    "Best OOS CAGR"
    "Best OOS Sharpe"
    "Benchmark CAGR"
    "Benchmark Sharpe"
    "Best Tail Model"
    "Best Tail Coverage Rate"];

Value = [ ...
    string(BEST.Strategy)
    sprintf("%.2f%%",BEST.CAGR*100)
    sprintf("%.3f",BEST.SharpeRatio)
    sprintf("%.2f%%",BENCH.CAGR*100)
    sprintf("%.3f",BENCH.SharpeRatio)
    string(TAIL.Model( ...
        find(TAIL.CoverageRate==max(TAIL.CoverageRate),1)))
    sprintf("%.1f%%",max(TAIL.CoverageRate))];

EXECUTIVE_SUMMARY = table( ...
    Metric, ...
    Value);

writetable( ...
    EXECUTIVE_SUMMARY, ...
    fullfile(resultsFolder, ...
    "Final_MATLAB_Executive_Summary.csv"));

%% =========================================================
% FINAL OUTPUT
%% =========================================================

disp(" ");
disp("======================================================");
disp(" FINAL MATLAB EXECUTIVE SUMMARY");
disp("======================================================");

disp(EXECUTIVE_SUMMARY);

disp(" ");
disp("======================================================");
disp(" PHASE 08B COMPLETE");
disp("======================================================");

disp("Final MATLAB dashboard created:");
disp("figures/50_Final_MATLAB_Executive_Dashboard.png");
disp("figures/51_MATLAB_Research_Architecture.png");

disp(" ");
disp("MATLAB QUANT RESEARCH STACK: COMPLETE");
disp("NEXT MAJOR STAGE: PYTHON FUNDAMENTAL & INTERACTIVE ANALYTICS");