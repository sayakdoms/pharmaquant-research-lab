clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 04B - CONTROLLED BETA SENSITIVITY
%
% Objective:
% Hold a Bloomberg-like baseline specification constant and
% change ONE modelling assumption at a time.
%
% Baseline:
% Benchmark      = NIFTY Pharma
% Lookback       = 2 years
% Frequency      = Weekly
% Return type    = Log
% Excess returns = No
% Winsorization  = No
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 04B - CONTROLLED BETA SENSITIVITY");
disp("======================================================");

%% SETTINGS

processedFolder = fullfile("data","processed");
resultsFolder   = "results";
figuresFolder   = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

% Bloomberg reference
BBG_RAW_BETA = 1.183;

%% =========================================================
% 1. LOAD DATA
%% =========================================================

MASTER = readtable( ...
    fullfile(processedFolder, ...
    "pharma_master_market_data.csv"));

RET = readtable( ...
    fullfile(processedFolder, ...
    "pharma_daily_simple_returns.csv"));

LOGRET = readtable( ...
    fullfile(processedFolder, ...
    "pharma_daily_log_returns.csv"));

MASTER.Date = datetime(MASTER.Date);
RET.Date    = datetime(RET.Date);
LOGRET.Date = datetime(LOGRET.Date);

%% =========================================================
% 2. BUILD RETURN SERIES
%% =========================================================

dates = RET.Date(:);

gSimple = RET.Glenmark(:);
gLog    = LOGRET.Glenmark(:);

n50Simple = RET.NIFTY50(:);
nphSimple = RET.NIFTYPharma(:);

n50Log = diff(log(MASTER.NIFTY50(:)));
nphLog = diff(log(MASTER.NIFTYPharma(:)));

rfDaily = RET.RiskFreeDailyProxy(:);

nObs = numel(dates);

%% Validation

assert(all([ ...
    numel(gSimple), ...
    numel(gLog), ...
    numel(n50Simple), ...
    numel(nphSimple), ...
    numel(n50Log), ...
    numel(nphLog), ...
    numel(rfDaily)] == nObs), ...
    "FAIL: Phase 04B base-series dimension mismatch.");

disp("Base series validated.");

%% =========================================================
% 3. BASELINE SPECIFICATION
%% =========================================================

BASELINE.Benchmark      = "NIFTYPharma";
BASELINE.Lookback       = 2;
BASELINE.Frequency      = "Weekly";
BASELINE.ReturnType     = "Log";
BASELINE.UseExcess      = false;
BASELINE.UseWinsor      = false;

baseline = estimateSpec( ...
    dates, ...
    gSimple,gLog, ...
    n50Simple,n50Log, ...
    nphSimple,nphLog, ...
    rfDaily, ...
    BASELINE.Benchmark, ...
    BASELINE.Lookback, ...
    BASELINE.Frequency, ...
    BASELINE.ReturnType, ...
    BASELINE.UseExcess, ...
    BASELINE.UseWinsor);

baselineBeta = baseline.Beta;

fprintf("\nControlled-analysis baseline beta: %.4f\n",baselineBeta);
fprintf("Bloomberg reference beta:          %.4f\n",BBG_RAW_BETA);
fprintf("Baseline Bloomberg gap:            %.4f\n", ...
    baselineBeta-BBG_RAW_BETA);

%% =========================================================
% 4. CONTROLLED EXPERIMENTS
%% =========================================================

RESULTS = table();

%% ---------------------------------------------------------
% A. LOOKBACK SENSITIVITY
%% ---------------------------------------------------------

lookbacks = [1 2 3 5];

for x = lookbacks

    R = estimateSpec( ...
        dates,gSimple,gLog, ...
        n50Simple,n50Log, ...
        nphSimple,nphLog,rfDaily, ...
        BASELINE.Benchmark, ...
        x, ...
        BASELINE.Frequency, ...
        BASELINE.ReturnType, ...
        BASELINE.UseExcess, ...
        BASELINE.UseWinsor);

    RESULTS = appendResult( ...
        RESULTS, ...
        "Lookback", ...
        string(x)+"Y", ...
        R, ...
        baselineBeta);

end

%% ---------------------------------------------------------
% B. FREQUENCY SENSITIVITY
%% ---------------------------------------------------------

frequencies = ["Daily","Weekly","Monthly"];

for x = frequencies

    R = estimateSpec( ...
        dates,gSimple,gLog, ...
        n50Simple,n50Log, ...
        nphSimple,nphLog,rfDaily, ...
        BASELINE.Benchmark, ...
        BASELINE.Lookback, ...
        x, ...
        BASELINE.ReturnType, ...
        BASELINE.UseExcess, ...
        BASELINE.UseWinsor);

    RESULTS = appendResult( ...
        RESULTS, ...
        "Frequency", ...
        x, ...
        R, ...
        baselineBeta);

end

%% ---------------------------------------------------------
% C. RETURN-DEFINITION SENSITIVITY
%% ---------------------------------------------------------

returnTypes = ["Simple","Log"];

for x = returnTypes

    R = estimateSpec( ...
        dates,gSimple,gLog, ...
        n50Simple,n50Log, ...
        nphSimple,nphLog,rfDaily, ...
        BASELINE.Benchmark, ...
        BASELINE.Lookback, ...
        BASELINE.Frequency, ...
        x, ...
        BASELINE.UseExcess, ...
        BASELINE.UseWinsor);

    RESULTS = appendResult( ...
        RESULTS, ...
        "Return Type", ...
        x, ...
        R, ...
        baselineBeta);

end

%% ---------------------------------------------------------
% D. EXCESS-RETURN SENSITIVITY
%% ---------------------------------------------------------

for x = [false true]

    R = estimateSpec( ...
        dates,gSimple,gLog, ...
        n50Simple,n50Log, ...
        nphSimple,nphLog,rfDaily, ...
        BASELINE.Benchmark, ...
        BASELINE.Lookback, ...
        BASELINE.Frequency, ...
        BASELINE.ReturnType, ...
        x, ...
        BASELINE.UseWinsor);

    RESULTS = appendResult( ...
        RESULTS, ...
        "Excess Returns", ...
        string(x), ...
        R, ...
        baselineBeta);

end

%% ---------------------------------------------------------
% E. OUTLIER / WINSORIZATION SENSITIVITY
%% ---------------------------------------------------------

for x = [false true]

    R = estimateSpec( ...
        dates,gSimple,gLog, ...
        n50Simple,n50Log, ...
        nphSimple,nphLog,rfDaily, ...
        BASELINE.Benchmark, ...
        BASELINE.Lookback, ...
        BASELINE.Frequency, ...
        BASELINE.ReturnType, ...
        BASELINE.UseExcess, ...
        x);

    RESULTS = appendResult( ...
        RESULTS, ...
        "Winsorization", ...
        string(x), ...
        R, ...
        baselineBeta);

end

%% ---------------------------------------------------------
% F. BENCHMARK SENSITIVITY
%% ---------------------------------------------------------

benchmarks = ["NIFTYPharma","NIFTY50"];

for x = benchmarks

    R = estimateSpec( ...
        dates,gSimple,gLog, ...
        n50Simple,n50Log, ...
        nphSimple,nphLog,rfDaily, ...
        x, ...
        BASELINE.Lookback, ...
        BASELINE.Frequency, ...
        BASELINE.ReturnType, ...
        BASELINE.UseExcess, ...
        BASELINE.UseWinsor);

    RESULTS = appendResult( ...
        RESULTS, ...
        "Benchmark", ...
        x, ...
        R, ...
        baselineBeta);

end

%% =========================================================
% 5. CONTROLLED VULNERABILITY SCORECARD
%% =========================================================

testNames = unique(RESULTS.Test,'stable');

nTests = numel(testNames);

Test = strings(nTests,1);
MinBeta = zeros(nTests,1);
MaxBeta = zeros(nTests,1);
BetaRange = zeros(nTests,1);
MaxAbsoluteDeviation = zeros(nTests,1);
Severity = strings(nTests,1);

for i = 1:nTests

    currentTest = testNames(i);

    rows = RESULTS(RESULTS.Test==currentTest,:);

    Test(i) = currentTest;

    MinBeta(i) = min(rows.Beta);
    MaxBeta(i) = max(rows.Beta);

    BetaRange(i) = ...
        MaxBeta(i) - MinBeta(i);

    MaxAbsoluteDeviation(i) = ...
        max(abs(rows.Beta - baselineBeta));

    d = MaxAbsoluteDeviation(i);

    if d < 0.05
        Severity(i) = "LOW";

    elseif d < 0.15
        Severity(i) = "MEDIUM";

    else
        Severity(i) = "HIGH";
    end

end

SCORECARD = table( ...
    Test, ...
    MinBeta, ...
    MaxBeta, ...
    BetaRange, ...
    MaxAbsoluteDeviation, ...
    Severity);

%% =========================================================
% 6. OVERALL CONTROLLED STABILITY SCORE
%
% Heuristic:
% Larger deviations from the baseline reduce stability.
%% =========================================================

meanDeviation = mean(MaxAbsoluteDeviation);

ControlledStabilityScore = ...
    max(0,100*(1 - meanDeviation/abs(baselineBeta)));

SUMMARY = table( ...
    baselineBeta, ...
    BBG_RAW_BETA, ...
    baselineBeta-BBG_RAW_BETA, ...
    meanDeviation, ...
    ControlledStabilityScore, ...
    'VariableNames', ...
    { ...
    'BaselineBeta', ...
    'BloombergBeta', ...
    'BloombergGap', ...
    'MeanControlledDeviation', ...
    'ControlledStabilityScore' ...
    });

%% =========================================================
% 7. DISPLAY RESULTS
%% =========================================================

disp(" ");
disp("======================================================");
disp(" CONTROLLED SENSITIVITY RESULTS");
disp("======================================================");

disp(RESULTS);

disp(" ");
disp("======================================================");
disp(" CONTROLLED VULNERABILITY SCORECARD");
disp("======================================================");

disp(SCORECARD);

disp(" ");
disp("======================================================");
disp(" CONTROLLED STABILITY SUMMARY");
disp("======================================================");

disp(SUMMARY);

%% =========================================================
% 8. SAVE RESULTS
%% =========================================================

writetable( ...
    RESULTS, ...
    fullfile(resultsFolder, ...
    "Controlled_Beta_Sensitivity.csv"));

writetable( ...
    SCORECARD, ...
    fullfile(resultsFolder, ...
    "Controlled_Beta_Vulnerability_Scorecard.csv"));

writetable( ...
    SUMMARY, ...
    fullfile(resultsFolder, ...
    "Controlled_Beta_Stability_Summary.csv"));

%% =========================================================
% 9. FIGURE — CONTROLLED BETA DEVIATIONS
%% =========================================================

fig1 = figure( ...
    'Position',[100 100 1250 700]);

bar( ...
    categorical(SCORECARD.Test), ...
    SCORECARD.MaxAbsoluteDeviation);

grid on;

title("Controlled Glenmark Beta Vulnerability");

subtitle( ...
    "One modelling assumption changed at a time");

ylabel("Maximum Absolute Beta Deviation");

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "09_Controlled_Beta_Vulnerability.png"), ...
    'Resolution',300);

%% =========================================================
% 10. FIGURE — ALL CONTROLLED SPECIFICATIONS
%% =========================================================

fig2 = figure( ...
    'Position',[100 100 1350 700]);

x = 1:height(RESULTS);

scatter( ...
    x, ...
    RESULTS.Beta, ...
    70, ...
    'filled');

hold on;

yline( ...
    baselineBeta, ...
    '--', ...
    'Baseline');

yline( ...
    BBG_RAW_BETA, ...
    ':', ...
    'Bloomberg');

grid on;

xticks(x);

xticklabels( ...
    RESULTS.Test + ": " + RESULTS.Setting);

xtickangle(55);

ylabel("Estimated Beta");

title("Controlled Beta Specification Comparison");

hold off;

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "10_Controlled_Beta_Specifications.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 04B COMPLETE");
disp("======================================================");

fprintf("Baseline beta:                %.3f\n",baselineBeta);
fprintf("Bloomberg beta:               %.3f\n",BBG_RAW_BETA);
fprintf("Absolute replication gap:     %.3f\n", ...
    abs(baselineBeta-BBG_RAW_BETA));

fprintf("\nControlled stability score:   %.1f / 100\n", ...
    ControlledStabilityScore);

disp(" ");
disp("OUTPUT STATUS: CONTROLLED VULNERABILITY VALIDATED");
disp("Next: Phase 05 - Portfolio Optimization.");

%% =========================================================
% LOCAL FUNCTION - ESTIMATE SPECIFICATION
%% =========================================================

function R = estimateSpec( ...
    dates, ...
    gSimple,gLog, ...
    n50Simple,n50Log, ...
    nphSimple,nphLog, ...
    rfDaily, ...
    benchmark, ...
    lookbackYears, ...
    frequency, ...
    returnType, ...
    useExcess, ...
    useWinsor)

    %% Choose return definition

    if returnType == "Simple"

        y = gSimple;

        if benchmark == "NIFTY50"
            x = n50Simple;
        else
            x = nphSimple;
        end

    else

        y = gLog;

        if benchmark == "NIFTY50"
            x = n50Log;
        else
            x = nphLog;
        end

    end

    d = dates(:);
    y = y(:);
    x = x(:);
    rf = rfDaily(:);

    %% Lookback

    cutoff = d(end) - calyears(lookbackYears);

    idx = d >= cutoff;

    d  = d(idx);
    y  = y(idx);
    x  = x(idx);
    rf = rf(idx);

    %% Aggregate frequency

    [~,y,x,rf] = aggregateFrequency( ...
        d,y,x,rf,frequency,returnType);

    %% Excess returns

    if useExcess
        y = y-rf;
        x = x-rf;
    end

    %% Winsorization

    if useWinsor

        y = winsorizeSeries(y,0.01);
        x = winsorizeSeries(x,0.01);

    end

    %% Regression

    valid = ...
        isfinite(y) & isfinite(x);

    y = y(valid);
    x = x(valid);

    n = numel(y);

    assert(n >= 12, ...
        "Insufficient observations for regression.");

    X = [ones(n,1),x];

    b = X\y;

    fitted = X*b;

    SSE = sum((y-fitted).^2);
    SST = sum((y-mean(y)).^2);

    beta = b(2);

    if SST > 0
        r2 = 1-SSE/SST;
    else
        r2 = NaN;
    end

    C = corrcoef(y,x);

    if numel(C) >= 4
        corrValue = C(1,2);
    else
        corrValue = NaN;
    end

    R = struct;

    R.Beta = beta;
    R.AdjustedBeta = (2/3)*beta + 1/3;
    R.R2 = r2;
    R.Correlation = corrValue;
    R.N = n;

end

%% =========================================================
% LOCAL FUNCTION - FREQUENCY AGGREGATION
%% =========================================================

function [datesOut,yOut,xOut,rfOut] = ...
    aggregateFrequency( ...
    dates,y,x,rf,frequency,returnType)

    dates = dates(:);
    y = y(:);
    x = x(:);
    rf = rf(:);

    if frequency == "Daily"

        datesOut = dates;
        yOut = y;
        xOut = x;
        rfOut = rf;
        return;

    end

    T = table( ...
        dates,y,x,rf, ...
        'VariableNames', ...
        {'Date','Y','X','RF'});

    TT = table2timetable( ...
        T, ...
        'RowTimes','Date');

    if frequency == "Weekly"
        newTimeStep = "weekly";
    else
        newTimeStep = "monthly";
    end

    if returnType == "Simple"

        aggregationFunction = ...
            @(z) prod(1+z)-1;

    else

        aggregationFunction = ...
            @(z) sum(z);

    end

    YTT = retime( ...
        TT(:,"Y"), ...
        newTimeStep, ...
        aggregationFunction);

    XTT = retime( ...
        TT(:,"X"), ...
        newTimeStep, ...
        aggregationFunction);

    RFTT = retime( ...
        TT(:,"RF"), ...
        newTimeStep, ...
        @(z) prod(1+z)-1);

    S = synchronize( ...
        YTT,XTT,RFTT, ...
        "intersection");

    datesOut = ...
        S.Properties.RowTimes;

    yOut  = S.Y;
    xOut  = S.X;
    rfOut = S.RF;

end

%% =========================================================
% LOCAL FUNCTION - WINSORIZATION
%% =========================================================

function x = winsorizeSeries(x,p)

    x = x(:);

    valid = isfinite(x);

    xv = x(valid);

    lo = quantile(xv,p);
    hi = quantile(xv,1-p);

    x(x<lo) = lo;
    x(x>hi) = hi;

end

%% =========================================================
% LOCAL FUNCTION - APPEND RESULT
%% =========================================================

function T = appendResult( ...
    T,testName,setting,R,baselineBeta)

    newRow = table( ...
        string(testName), ...
        string(setting), ...
        R.N, ...
        R.Beta, ...
        R.AdjustedBeta, ...
        R.R2, ...
        R.Correlation, ...
        R.Beta-baselineBeta, ...
        abs(R.Beta-baselineBeta), ...
        'VariableNames', ...
        { ...
        'Test', ...
        'Setting', ...
        'Observations', ...
        'Beta', ...
        'AdjustedBeta', ...
        'R2', ...
        'Correlation', ...
        'BetaChange', ...
        'AbsoluteBetaChange' ...
        });

    if isempty(T)
        T = newRow;
    else
        T = [T;newRow];
    end

end