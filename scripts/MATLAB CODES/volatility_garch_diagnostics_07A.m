clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 07A - VOLATILITY CLUSTERING & GARCH ELIGIBILITY
%
% Objective:
% Diagnose whether conditional-volatility modeling is
% statistically justified before fitting GARCH.
%
% Tests:
% 1) Return autocorrelation
% 2) Squared-return autocorrelation
% 3) Absolute-return autocorrelation
% 4) Ljung-Box-style portmanteau tests
% 5) ARCH-effect diagnostics
% 6) Rolling volatility instability
% 7) High/low volatility regime separation
% 8) GARCH eligibility scorecard
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 07A - VOLATILITY / GARCH DIAGNOSTICS");
disp("======================================================");

%% =========================================================
% SETTINGS
%% =========================================================

TDAYS = 252;

ROLLING_VOL_WINDOW = 60;

ACF_LAGS = 20;

LB_LAGS = [5 10 20];

ARCH_LAGS = [5 10];

resultsFolder = "results";
figuresFolder = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

%% =========================================================
% 1. LOAD PHASE-05E OOS RETURNS
%% =========================================================

OOS = readtable( ...
    fullfile(resultsFolder, ...
    "OOS_Daily_Returns.csv"));

OOS.Date = datetime(OOS.Date);

allVars = string(OOS.Properties.VariableNames);

excludeVars = [ ...
    "Date", ...
    "RiskFreeDaily"];

seriesVars = ...
    allVars(~ismember(allVars,excludeVars));

assert(~isempty(seriesVars), ...
    "FAIL: No OOS return series detected.");

R = ...
    OOS{:,cellstr(seriesVars)};

dates = OOS.Date(:);

nObs = size(R,1);
nSeries = size(R,2);

assert(all(isfinite(R),"all"), ...
    "FAIL: Non-finite OOS returns detected.");

fprintf("\nSeries detected: %d\n",nSeries);
fprintf("Observations:    %d\n",nObs);

%% Friendly labels

seriesLabels = seriesVars(:);

seriesLabels(seriesVars=="NIFTYPharma") = ...
    "NIFTY Pharma Benchmark";

seriesLabels(seriesVars=="EqualWeight") = ...
    "Equal Weight";

seriesLabels(seriesVars=="RollingGMV") = ...
    "Rolling GMV";

seriesLabels(seriesVars=="RollingSampleMaxSharpe") = ...
    "Rolling Sample Max Sharpe";

seriesLabels(seriesVars=="RollingShrinkageMaxSharpe") = ...
    "Rolling Shrinkage Max Sharpe";

seriesLabels(seriesVars=="ExpandingSampleMaxSharpe") = ...
    "Expanding Sample Max Sharpe";

seriesLabels(seriesVars=="ExpandingShrinkageMaxSharpe") = ...
    "Expanding Shrinkage Max Sharpe";

%% =========================================================
% 2. PREALLOCATE OUTPUTS
%% =========================================================

DIAGNOSTICS = table();

ACF_OUTPUT = table();

LB_OUTPUT = table();

ARCH_OUTPUT = table();

REGIME_OUTPUT = table();

rollingVolMatrix = ...
    NaN(nObs,nSeries);

%% =========================================================
% 3. SERIES-BY-SERIES DIAGNOSTICS
%% =========================================================

for s = 1:nSeries

    r = R(:,s);

    mu = mean(r);
    sigma = std(r);

    demeaned = ...
        r-mu;

    squared = ...
        demeaned.^2;

    absolute = ...
        abs(demeaned);

    %% -----------------------------------------------------
    % ACF
    %% -----------------------------------------------------

    acfReturns = ...
        manualACF(demeaned,ACF_LAGS);

    acfSquared = ...
        manualACF(squared,ACF_LAGS);

    acfAbsolute = ...
        manualACF(absolute,ACF_LAGS);

    for lag = 1:ACF_LAGS

        newRow = table( ...
            seriesLabels(s), ...
            lag, ...
            acfReturns(lag), ...
            acfSquared(lag), ...
            acfAbsolute(lag), ...
            'VariableNames', ...
            { ...
            'Series', ...
            'Lag', ...
            'ReturnACF', ...
            'SquaredReturnACF', ...
            'AbsoluteReturnACF'});

        if isempty(ACF_OUTPUT)
            ACF_OUTPUT = newRow;
        else
            ACF_OUTPUT = [ACF_OUTPUT;newRow];
        end

    end

    %% -----------------------------------------------------
    % LJUNG-BOX STYLE PORTMANTEAU TESTS
    %% -----------------------------------------------------

    returnLBReject = false;
    squaredLBReject = false;

    for lag = LB_LAGS

        [Qret,pRet] = ...
            ljungBoxManual(demeaned,lag);

        [Qsq,pSq] = ...
            ljungBoxManual(squared,lag);

        returnReject = ...
            pRet < 0.05;

        squaredReject = ...
            pSq < 0.05;

        returnLBReject = ...
            returnLBReject || returnReject;

        squaredLBReject = ...
            squaredLBReject || squaredReject;

        newRow = table( ...
            seriesLabels(s), ...
            lag, ...
            Qret, ...
            pRet, ...
            returnReject, ...
            Qsq, ...
            pSq, ...
            squaredReject, ...
            'VariableNames', ...
            { ...
            'Series', ...
            'Lag', ...
            'ReturnQ', ...
            'ReturnPValue', ...
            'ReturnReject', ...
            'SquaredReturnQ', ...
            'SquaredReturnPValue', ...
            'SquaredReturnReject'});

        if isempty(LB_OUTPUT)
            LB_OUTPUT = newRow;
        else
            LB_OUTPUT = [LB_OUTPUT;newRow];
        end

    end

    %% -----------------------------------------------------
    % ARCH-LM STYLE DIAGNOSTICS
    %% -----------------------------------------------------

    archRejectAny = false;
    strongestARCHP = 1;

    for lag = ARCH_LAGS

        [LM,pARCH,R2arch] = ...
            archLMManual(demeaned,lag);

        reject = ...
            pARCH < 0.05;

        archRejectAny = ...
            archRejectAny || reject;

        strongestARCHP = ...
            min(strongestARCHP,pARCH);

        newRow = table( ...
            seriesLabels(s), ...
            lag, ...
            LM, ...
            pARCH, ...
            R2arch, ...
            reject, ...
            'VariableNames', ...
            { ...
            'Series', ...
            'Lag', ...
            'ARCH_LM', ...
            'ARCH_PValue', ...
            'ARCH_R2', ...
            'RejectNoARCH'});

        if isempty(ARCH_OUTPUT)
            ARCH_OUTPUT = newRow;
        else
            ARCH_OUTPUT = [ARCH_OUTPUT;newRow];
        end

    end

    %% -----------------------------------------------------
    % ROLLING VOLATILITY
    %% -----------------------------------------------------

    rollingVol = ...
        movstd( ...
        r, ...
        [ROLLING_VOL_WINDOW-1 0], ...
        0) ...
        * sqrt(TDAYS);

    rollingVol(1:ROLLING_VOL_WINDOW-1) = NaN;

    rollingVolMatrix(:,s) = ...
        rollingVol;

    validRolling = ...
        rollingVol(isfinite(rollingVol));

    meanRollingVol = ...
        mean(validRolling);

    minRollingVol = ...
        min(validRolling);

    maxRollingVol = ...
        max(validRolling);

    rollingVolRatio = ...
        maxRollingVol/minRollingVol;

    %% -----------------------------------------------------
    % VOLATILITY REGIME SPLIT
    %
    % High-volatility regime:
    % rolling volatility above 75th percentile
    %
    % Low-volatility regime:
    % below 25th percentile
    %% -----------------------------------------------------

    q25 = quantile(validRolling,0.25);
    q75 = quantile(validRolling,0.75);

    highRegime = ...
        rollingVol >= q75;

    lowRegime = ...
        rollingVol <= q25;

    highReturns = ...
        r(highRegime & isfinite(rollingVol));

    lowReturns = ...
        r(lowRegime & isfinite(rollingVol));

    highVolRealized = ...
        std(highReturns)*sqrt(TDAYS);

    lowVolRealized = ...
        std(lowReturns)*sqrt(TDAYS);

    regimeVolRatio = ...
        highVolRealized/lowVolRealized;

    newRow = table( ...
        seriesLabels(s), ...
        q25, ...
        q75, ...
        lowVolRealized, ...
        highVolRealized, ...
        regimeVolRatio, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'RollingVolP25', ...
        'RollingVolP75', ...
        'LowRegimeAnnualVol', ...
        'HighRegimeAnnualVol', ...
        'HighLowVolRatio'});

    if isempty(REGIME_OUTPUT)
        REGIME_OUTPUT = newRow;
    else
        REGIME_OUTPUT = ...
            [REGIME_OUTPUT;newRow];
    end

    %% -----------------------------------------------------
    % SIMPLE GARCH-ELIGIBILITY FLAGS
    %% -----------------------------------------------------

    squaredACFStrength = ...
        mean(abs(acfSquared(1:min(10,ACF_LAGS))));

    absoluteACFStrength = ...
        mean(abs(acfAbsolute(1:min(10,ACF_LAGS))));

    clusteringFlag = ...
        squaredACFStrength > 0.05 || ...
        absoluteACFStrength > 0.05;

    rollingInstabilityFlag = ...
        rollingVolRatio > 1.50;

    regimeFlag = ...
        regimeVolRatio > 1.50;

    %% Score:
    % 25 points each:
    % squared-return dependence
    % ARCH effect
    % rolling volatility instability
    % regime separation

    score = 0;

    if squaredLBReject
        score = score + 25;
    end

    if archRejectAny
        score = score + 25;
    end

    if rollingInstabilityFlag
        score = score + 25;
    end

    if regimeFlag
        score = score + 25;
    end

    if score >= 75
        recommendation = "STRONG";
    elseif score >= 50
        recommendation = "MODERATE";
    elseif score >= 25
        recommendation = "WEAK";
    else
        recommendation = "NOT JUSTIFIED";
    end

    %% -----------------------------------------------------
    % MAIN DIAGNOSTIC ROW
    %% -----------------------------------------------------

    newRow = table( ...
        seriesLabels(s), ...
        mu*TDAYS, ...
        sigma*sqrt(TDAYS), ...
        squaredACFStrength, ...
        absoluteACFStrength, ...
        returnLBReject, ...
        squaredLBReject, ...
        archRejectAny, ...
        strongestARCHP, ...
        meanRollingVol, ...
        minRollingVol, ...
        maxRollingVol, ...
        rollingVolRatio, ...
        regimeVolRatio, ...
        score, ...
        recommendation, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'AnnualizedMeanReturn', ...
        'AnnualizedVolatility', ...
        'MeanAbsSquaredACF_1_10', ...
        'MeanAbsAbsoluteACF_1_10', ...
        'ReturnSerialCorrelationFlag', ...
        'SquaredReturnDependenceFlag', ...
        'ARCHEffectFlag', ...
        'MinimumARCHPValue', ...
        'MeanRolling60DVol', ...
        'MinimumRolling60DVol', ...
        'MaximumRolling60DVol', ...
        'RollingVolMaxMinRatio', ...
        'HighLowRegimeVolRatio', ...
        'GARCHEligibilityScore', ...
        'GARCHRecommendation'});

    if isempty(DIAGNOSTICS)
        DIAGNOSTICS = newRow;
    else
        DIAGNOSTICS = ...
            [DIAGNOSTICS;newRow];
    end

end

%% =========================================================
% 4. DISPLAY MAIN RESULTS
%% =========================================================

disp(" ");
disp("======================================================");
disp(" GARCH ELIGIBILITY SCORECARD");
disp("======================================================");

disp(DIAGNOSTICS);

disp(" ");
disp("======================================================");
disp(" VOLATILITY REGIME SUMMARY");
disp("======================================================");

disp(REGIME_OUTPUT);

disp(" ");
disp("======================================================");
disp(" ARCH EFFECT TESTS");
disp("======================================================");

disp(ARCH_OUTPUT);

%% =========================================================
% 5. SAVE RESULTS
%% =========================================================

writetable( ...
    DIAGNOSTICS, ...
    fullfile(resultsFolder, ...
    "GARCH_Eligibility_Scorecard.csv"));

writetable( ...
    ACF_OUTPUT, ...
    fullfile(resultsFolder, ...
    "Volatility_ACF_Diagnostics.csv"));

writetable( ...
    LB_OUTPUT, ...
    fullfile(resultsFolder, ...
    "Ljung_Box_Volatility_Diagnostics.csv"));

writetable( ...
    ARCH_OUTPUT, ...
    fullfile(resultsFolder, ...
    "ARCH_LM_Diagnostics.csv"));

writetable( ...
    REGIME_OUTPUT, ...
    fullfile(resultsFolder, ...
    "Volatility_Regime_Summary.csv"));

%% Rolling volatility table

ROLLING_VOL = ...
    array2table( ...
    rollingVolMatrix, ...
    'VariableNames', ...
    cellstr(seriesVars));

ROLLING_VOL = [ ...
    table(dates,'VariableNames',{'Date'}) ...
    ROLLING_VOL];

writetable( ...
    ROLLING_VOL, ...
    fullfile(resultsFolder, ...
    "Rolling_60D_Volatility_Regimes.csv"));

disp("All Phase-07A diagnostic outputs saved.");

%% =========================================================
% 6. FIGURE 33 — ROLLING VOLATILITY
%% =========================================================

fig1 = figure( ...
    'Position',[80 60 1350 760]);

plot( ...
    dates, ...
    rollingVolMatrix*100, ...
    'LineWidth',1.25);

grid on;

xlabel("Date");
ylabel("Annualized 60-Day Volatility (%)");

title("Out-of-Sample Rolling Volatility");

subtitle( ...
    "Volatility clustering and regime variation");

legend( ...
    seriesLabels, ...
    'Location','best');

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "33_Rolling_Volatility_Regimes.png"), ...
    'Resolution',300);

%% =========================================================
% 7. FIGURE 34 — SQUARED-RETURN ACF
%% =========================================================

focusSeries = ...
    "Rolling Sample Max Sharpe";

focusACF = ...
    ACF_OUTPUT( ...
    ACF_OUTPUT.Series==focusSeries,:);

if ~isempty(focusACF)

    fig2 = figure( ...
        'Position',[100 100 1100 680]);

    bar( ...
        focusACF.Lag, ...
        focusACF.SquaredReturnACF);

    hold on;

    approximateBound = ...
        1.96/sqrt(nObs);

    yline( ...
        approximateBound, ...
        '--');

    yline( ...
        -approximateBound, ...
        '--');

    grid on;

    xlabel("Lag");
    ylabel("Autocorrelation");

    title("Squared-Return Autocorrelation");

    subtitle( ...
        "Rolling Sample Max-Sharpe");

    hold off;

    exportgraphics( ...
        fig2, ...
        fullfile(figuresFolder, ...
        "34_Squared_Return_ACF.png"), ...
        'Resolution',300);

end

%% =========================================================
% 8. FIGURE 35 — GARCH ELIGIBILITY SCORE
%% =========================================================

fig3 = figure( ...
    'Position',[100 100 1200 680]);

bar( ...
    categorical(DIAGNOSTICS.Series), ...
    DIAGNOSTICS.GARCHEligibilityScore);

hold on;

yline(50,'--');
yline(75,':');

ylim([0 105]);

grid on;

ylabel("Eligibility Score / 100");

title("Conditional-Volatility Model Eligibility");

subtitle( ...
    "Higher scores indicate stronger evidence for dynamic volatility");

xtickangle(30);

hold off;

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "35_GARCH_Eligibility_Score.png"), ...
    'Resolution',300);

%% =========================================================
% 9. FIGURE 36 — VOLATILITY REGIME CONTRAST
%% =========================================================

fig4 = figure( ...
    'Position',[100 100 1200 680]);

bar( ...
    categorical(REGIME_OUTPUT.Series), ...
    [ ...
    REGIME_OUTPUT.LowRegimeAnnualVol ...
    REGIME_OUTPUT.HighRegimeAnnualVol]*100);

grid on;

ylabel("Annualized Volatility (%)");

title("Low vs High Volatility Regimes");

legend( ...
    "Low-Volatility Regime", ...
    "High-Volatility Regime", ...
    'Location','best');

xtickangle(30);

exportgraphics( ...
    fig4, ...
    fullfile(figuresFolder, ...
    "36_Volatility_Regime_Contrast.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 07A COMPLETE");
disp("======================================================");

fprintf("Series analyzed:              %d\n",nSeries);
fprintf("Observations per series:      %d\n",nObs);
fprintf("Rolling volatility window:    %d days\n",ROLLING_VOL_WINDOW);
fprintf("ACF lags tested:              %d\n",ACF_LAGS);

strongCount = ...
    sum(DIAGNOSTICS.GARCHRecommendation=="STRONG");

moderateCount = ...
    sum(DIAGNOSTICS.GARCHRecommendation=="MODERATE");

fprintf("\nStrong GARCH candidates:      %d\n",strongCount);
fprintf("Moderate GARCH candidates:    %d\n",moderateCount);

disp(" ");
disp("MODEL STATUS: VOLATILITY DIAGNOSTICS VALIDATED");

if strongCount>0 || moderateCount>0

    disp(" ");
    disp("NEXT:");
    disp("Phase 07B - Conditional Volatility Model Comparison:");
    disp("EWMA vs GARCH(1,1) vs constant volatility, followed");
    disp("by conditional VaR backtesting.");

else

    disp(" ");
    disp("RESULT:");
    disp("Conditional-volatility modelling is not sufficiently");
    disp("supported. GARCH phase should be skipped.");

end

%% =========================================================
% LOCAL FUNCTION — MANUAL ACF
%% =========================================================

function acf = manualACF(x,maxLag)

    x = x(:);

    x = x-mean(x);

    denominator = ...
        sum(x.^2);

    acf = NaN(maxLag,1);

    if denominator<=0
        return;
    end

    n = numel(x);

    for lag = 1:maxLag

        acf(lag) = ...
            sum( ...
            x(1:n-lag).* ...
            x(1+lag:n)) / ...
            denominator;

    end

end

%% =========================================================
% LOCAL FUNCTION — LJUNG-BOX STYLE TEST
%% =========================================================

function [Q,pValue] = ...
    ljungBoxManual(x,m)

    x = x(:);

    n = numel(x);

    acf = ...
        manualACF(x,m);

    lags = ...
        (1:m)';

    Q = ...
        n*(n+2) * ...
        sum( ...
        (acf.^2) ./ ...
        (n-lags));

    % Chi-square survival probability.
    %
    % gammainc(x,a,'upper') gives upper-tail probability.

    pValue = ...
        gammainc(Q/2,m/2,'upper');

end

%% =========================================================
% LOCAL FUNCTION — ARCH-LM TEST
%% =========================================================

function [LM,pValue,R2] = ...
    archLMManual(residuals,q)

    e = residuals(:);

    yAll = e.^2;

    n = numel(yAll);

    assert(n>q+5, ...
        "Insufficient observations for ARCH test.");

    y = ...
        yAll(q+1:end);

    X = ...
        ones(n-q,q+1);

    for lag = 1:q

        X(:,lag+1) = ...
            yAll(q+1-lag:n-lag);

    end

    b = X\y;

    fitted = X*b;

    SSE = ...
        sum((y-fitted).^2);

    SST = ...
        sum((y-mean(y)).^2);

    if SST>0
        R2 = 1-SSE/SST;
    else
        R2 = 0;
    end

    LM = ...
        numel(y)*R2;

    pValue = ...
        gammainc(LM/2,q/2,'upper');

end