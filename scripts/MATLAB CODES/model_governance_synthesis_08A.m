clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 08A - MASTER MODEL GOVERNANCE & RESEARCH SYNTHESIS
%
% Consolidates validated outputs from Phases 01-07C into:
% - master validation scorecard
% - model-selection decisions
% - key research findings
% - executive governance dashboard
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 08A - MASTER MODEL GOVERNANCE SYNTHESIS");
disp("======================================================");

resultsFolder = "results";
figuresFolder = "figures";

if ~isfolder(figuresFolder)
    mkdir(figuresFolder);
end

%% =========================================================
% 1. LOAD REQUIRED VALIDATION OUTPUTS
%% =========================================================

BETA = readtable(fullfile( ...
    resultsFolder, ...
    "Controlled_Beta_Stability_Summary.csv"));

PORTROB = readtable(fullfile( ...
    resultsFolder, ...
    "Portfolio_Robustness_Summary.csv"));

RETROB = readtable(fullfile( ...
    resultsFolder, ...
    "Expected_Return_Robustness_Summary.csv"));

OOS = readtable(fullfile( ...
    resultsFolder, ...
    "OOS_Backtest_Performance_Summary.csv"));

GARCH_GOV = readtable(fullfile( ...
    resultsFolder, ...
    "GARCH_Model_Governance_Scorecard.csv"));

HEAVY = readtable(fullfile( ...
    resultsFolder, ...
    "Heavy_Tail_Model_Ranking.csv"));

IMPROVEMENT = readtable(fullfile( ...
    resultsFolder, ...
    "Heavy_Tail_99Pct_Improvement.csv"));

%% String normalization

if ismember("Strategy",string(OOS.Properties.VariableNames))
    OOS.Strategy = string(OOS.Strategy);
end

if ismember("Series",string(GARCH_GOV.Properties.VariableNames))
    GARCH_GOV.Series = string(GARCH_GOV.Series);
end

HEAVY.Series = string(HEAVY.Series);
HEAVY.Model  = string(HEAVY.Model);

%% =========================================================
% 2. EXTRACT CORE VALIDATION SCORES
%% =========================================================

betaScore = ...
    BETA.ControlledStabilityScore(1);

portfolioCovScore = ...
    PORTROB.PortfolioRobustnessScore(1);

sampleReturnScore = ...
    RETROB.ExpectedReturnRobustnessScore( ...
    string(RETROB.CovarianceModel)=="Sample");

shrinkReturnScore = ...
    RETROB.ExpectedReturnRobustnessScore( ...
    string(RETROB.CovarianceModel)=="Shrinkage");

%% =========================================================
% 3. OUT-OF-SAMPLE STRATEGY SELECTION
%% =========================================================

portfolioRows = ...
    OOS(OOS.Strategy~="NIFTY Pharma Benchmark",:);

[bestCAGR,bestCAGRidx] = ...
    max(portfolioRows.CAGR);

bestGrowthStrategy = ...
    portfolioRows.Strategy(bestCAGRidx);

[bestSharpe,bestSharpeIdx] = ...
    max(portfolioRows.SharpeRatio);

bestSharpeStrategy = ...
    portfolioRows.Strategy(bestSharpeIdx);

benchmarkRow = ...
    OOS(OOS.Strategy=="NIFTY Pharma Benchmark",:);

rollingSampleRow = ...
    OOS(OOS.Strategy=="Rolling Sample Max Sharpe",:);

assert(height(benchmarkRow)==1);
assert(height(rollingSampleRow)==1);

%% =========================================================
% 4. GARCH GOVERNANCE SUMMARY
%% =========================================================

garchRobustCount = ...
    sum(GARCH_GOV.Status=="ROBUST");

garchMonitorCount = ...
    sum(GARCH_GOV.Status=="ACCEPTABLE WITH MONITORING");

garchCautionCount = ...
    sum(GARCH_GOV.Status=="REQUIRES CAUTION");

garchGovernanceRate = ...
    100 * ...
    (garchRobustCount + garchMonitorCount) / ...
    height(GARCH_GOV);

%% =========================================================
% 5. HEAVY-TAIL MODEL PERFORMANCE
%% =========================================================

models = unique(HEAVY.Model,'stable');

Model = strings(numel(models),1);
CoveragePasses = zeros(numel(models),1);
PossibleCoverageTests = zeros(numel(models),1);
CoverageRate = zeros(numel(models),1);
MeanBreachError = zeros(numel(models),1);

for i = 1:numel(models)

    rows = HEAVY(HEAVY.Model==models(i),:);

    Model(i) = models(i);

    CoveragePasses(i) = ...
        sum(rows.CoveragePassesOutOf2);

    PossibleCoverageTests(i) = ...
        2*height(rows);

    CoverageRate(i) = ...
        100*CoveragePasses(i)/PossibleCoverageTests(i);

    MeanBreachError(i) = ...
        mean(rows.MeanAbsoluteBreachRatioError);

end

TAIL_MODEL_SUMMARY = table( ...
    Model, ...
    CoveragePasses, ...
    PossibleCoverageTests, ...
    CoverageRate, ...
    MeanBreachError);

%% Select strongest overall tail model:
% Highest pass rate; breach error breaks ties.

sortTable = sortrows( ...
    TAIL_MODEL_SUMMARY, ...
    {'CoverageRate','MeanBreachError'}, ...
    {'descend','ascend'});

bestTailModel = sortTable.Model(1);

%% =========================================================
% 6. MASTER VALIDATION SCORECARD
%% =========================================================

ValidationLayer = [ ...
    "Beta estimation stability"
    "Covariance-model robustness"
    "Expected-return robustness - Sample"
    "Expected-return robustness - Shrinkage"
    "GARCH estimation governance"];

Score = [ ...
    betaScore
    portfolioCovScore
    sampleReturnScore
    shrinkReturnScore
    garchGovernanceRate];

Status = strings(size(Score));

for i = 1:numel(Score)

    if Score(i)>=90
        Status(i) = "STRONG";

    elseif Score(i)>=80
        Status(i) = "ACCEPTABLE";

    elseif Score(i)>=70
        Status(i) = "MONITOR";

    else
        Status(i) = "WEAK";
    end

end

MASTER_SCORECARD = table( ...
    ValidationLayer, ...
    Score, ...
    Status);

%% =========================================================
% 7. MODEL-SELECTION DECISIONS
%% =========================================================

ResearchLayer = [ ...
    "Beta estimation"
    "Portfolio covariance"
    "Portfolio implementation"
    "Volatility forecasting"
    "Extreme-tail risk"];

SelectedApproach = [ ...
    "2Y Weekly NIFTY Pharma beta"
    "Sample + shrinkage sensitivity"
    bestGrowthStrategy
    "EWMA / GARCH conditional comparison"
    bestTailModel];

Reason = [ ...
    "Closest independent Bloomberg replication"
    "Shrinkage improves conditioning; sample remains OOS competitive"
    "Highest realized OOS CAGR among portfolio strategies"
    "Conditional volatility materially improves constant-risk modelling"
    "Best aggregate conditional VaR coverage"];

MODEL_SELECTION = table( ...
    ResearchLayer, ...
    SelectedApproach, ...
    Reason);

%% =========================================================
% 8. CORE RESEARCH FINDINGS
%% =========================================================

FindingID = (1:8)';

Finding = [ ...
    "Glenmark sector beta replicates Bloomberg closely."
    "Beta is most sensitive to benchmark choice and lookback horizon."
    "Covariance shrinkage improves numerical conditioning."
    "Expected-return uncertainty remains more material than covariance-model uncertainty."
    "Rolling Sample Max-Sharpe generated the strongest OOS portfolio growth."
    "NIFTY Pharma remained highly competitive on risk-adjusted performance and drawdown."
    "Gaussian constant-volatility VaR materially underestimates several optimized portfolio tails."
    "Filtered Historical Simulation provides the strongest overall heavy-tail VaR coverage."];

FINDINGS = table( ...
    FindingID, ...
    Finding);

%% =========================================================
% 9. EXECUTIVE METRICS
%% =========================================================

Metric = [ ...
    "Controlled beta stability"
    "Portfolio covariance robustness"
    "Expected-return robustness - sample"
    "Expected-return robustness - shrinkage"
    "Rolling Sample Max-Sharpe OOS CAGR"
    "Rolling Sample Max-Sharpe OOS Sharpe"
    "NIFTY Pharma OOS CAGR"
    "NIFTY Pharma OOS Sharpe"];

Value = [ ...
    betaScore
    portfolioCovScore
    sampleReturnScore
    shrinkReturnScore
    rollingSampleRow.CAGR*100
    rollingSampleRow.SharpeRatio
    benchmarkRow.CAGR*100
    benchmarkRow.SharpeRatio];

Unit = [ ...
    "/100"
    "/100"
    "/100"
    "/100"
    "%"
    "ratio"
    "%"
    "ratio"];

EXECUTIVE_METRICS = table( ...
    Metric, ...
    Value, ...
    Unit);

%% =========================================================
% 10. DISPLAY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" MASTER VALIDATION SCORECARD");
disp("======================================================");

disp(MASTER_SCORECARD);

disp(" ");
disp("======================================================");
disp(" MODEL-SELECTION DECISIONS");
disp("======================================================");

disp(MODEL_SELECTION);

disp(" ");
disp("======================================================");
disp(" TAIL-RISK MODEL SUMMARY");
disp("======================================================");

disp(TAIL_MODEL_SUMMARY);

disp(" ");
disp("======================================================");
disp(" CORE RESEARCH FINDINGS");
disp("======================================================");

disp(FINDINGS);

%% =========================================================
% 11. SAVE RESULTS
%% =========================================================

writetable( ...
    MASTER_SCORECARD, ...
    fullfile(resultsFolder, ...
    "Master_Model_Validation_Scorecard.csv"));

writetable( ...
    MODEL_SELECTION, ...
    fullfile(resultsFolder, ...
    "Final_Model_Selection.csv"));

writetable( ...
    FINDINGS, ...
    fullfile(resultsFolder, ...
    "MATLAB_Core_Research_Findings.csv"));

writetable( ...
    TAIL_MODEL_SUMMARY, ...
    fullfile(resultsFolder, ...
    "Tail_Risk_Model_Summary.csv"));

writetable( ...
    EXECUTIVE_METRICS, ...
    fullfile(resultsFolder, ...
    "MATLAB_Executive_Metrics.csv"));

%% =========================================================
% 12. FIGURE 47 - MASTER VALIDATION DASHBOARD
%% =========================================================

fig1 = figure( ...
    'Position',[100 100 1200 700]);

bar( ...
    categorical(MASTER_SCORECARD.ValidationLayer), ...
    MASTER_SCORECARD.Score);

hold on;

yline(90,'--');
yline(80,':');

ylim([0 105]);

grid on;

ylabel("Validation / Robustness Score");

title("PharmaQuant Master Model Validation");

subtitle( ...
    "Cross-model governance after Phases 01–07C");

xtickangle(25);

hold off;

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "47_Master_Model_Validation.png"), ...
    'Resolution',300);

%% =========================================================
% 13. FIGURE 48 - OOS STRATEGY PERFORMANCE
%% =========================================================

fig2 = figure( ...
    'Position',[100 100 1250 700]);

bar( ...
    categorical(OOS.Strategy), ...
    [ ...
    OOS.CAGR*100 ...
    OOS.SharpeRatio*20]);

grid on;

ylabel("Indexed Comparison");

title("Out-of-Sample Strategy Performance");

subtitle( ...
    "CAGR (%) and Sharpe ×20 for visual comparison");

legend( ...
    "CAGR (%)", ...
    "Sharpe ×20", ...
    'Location','best');

xtickangle(30);

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "48_OOS_Strategy_Performance.png"), ...
    'Resolution',300);

%% =========================================================
% 14. FIGURE 49 - TAIL MODEL COVERAGE
%% =========================================================

fig3 = figure( ...
    'Position',[100 100 1100 650]);

bar( ...
    categorical(TAIL_MODEL_SUMMARY.Model), ...
    TAIL_MODEL_SUMMARY.CoverageRate);

ylim([0 105]);

grid on;

ylabel("VaR Coverage Pass Rate (%)");

title("Conditional Tail-Risk Model Validation");

subtitle( ...
    "Aggregate 95% and 99% coverage across portfolio universe");

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "49_Tail_Risk_Model_Coverage.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 08A COMPLETE");
disp("======================================================");

fprintf("Best OOS growth strategy:        %s\n", ...
    bestGrowthStrategy);

fprintf("Best OOS portfolio CAGR:         %.2f %%\n", ...
    bestCAGR*100);

fprintf("Best portfolio Sharpe strategy:  %s\n", ...
    bestSharpeStrategy);

fprintf("Best portfolio Sharpe:           %.3f\n", ...
    bestSharpe);

fprintf("Best overall tail-risk model:    %s\n", ...
    bestTailModel);

fprintf("GARCH governance success rate:   %.1f %%\n", ...
    garchGovernanceRate);

disp(" ");
disp("MATLAB MODEL STACK STATUS: INSTITUTIONALLY SYNTHESIZED");

disp(" ");
disp("NEXT:");
disp("Phase 08B - Final MATLAB Research Dashboard / Export Layer");
disp("or transition into Python fundamental analytics.");