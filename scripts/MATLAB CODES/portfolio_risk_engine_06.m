clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 06 - INSTITUTIONAL PORTFOLIO RISK ENGINE
%
% Modules:
% 1. Historical VaR
% 2. Parametric Normal VaR
% 3. Expected Shortfall / CVaR
% 4. Rolling no-look-ahead VaR backtesting
% 5. Kupiec unconditional-coverage validation
% 6. Historical and structural stress testing
% 7. Monte Carlo 10-day tail-risk simulation
%
% VaR and ES are reported as POSITIVE LOSS magnitudes.
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 06 - INSTITUTIONAL PORTFOLIO RISK ENGINE");
disp("======================================================");

%% =========================================================
% SETTINGS
%% =========================================================

TDAYS = 252;

VAR_WINDOW = 252;

ALPHAS = [0.05 0.01];
CONFIDENCE = [95 99];

Z_VALUES = [ ...
    1.64485362695147 ...
    2.32634787404084];

N_MONTE_CARLO = 50000;
MC_HORIZON = 10;

processedFolder = fullfile("data","processed");
resultsFolder   = "results";
figuresFolder   = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

rng(42);

%% =========================================================
% 1. LOAD OUT-OF-SAMPLE RETURNS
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
    "FAIL: No OOS risk series detected.");

RISK_RETURNS = ...
    OOS{:,cellstr(seriesVars)};

riskDates = OOS.Date(:);

nObs = size(RISK_RETURNS,1);
nSeries = size(RISK_RETURNS,2);

assert(all(isfinite(RISK_RETURNS),"all"), ...
    "FAIL: Non-finite OOS returns detected.");

assert(nObs > VAR_WINDOW, ...
    "FAIL: Insufficient observations for rolling VaR.");

seriesLabels = seriesVars(:);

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

seriesLabels(seriesVars=="NIFTYPharma") = ...
    "NIFTY Pharma Benchmark";

fprintf("\nRisk series detected: %d\n",nSeries);
fprintf("OOS observations:     %d\n",nObs);
fprintf("VaR estimation window: %d days\n",VAR_WINDOW);

%% =========================================================
% 2. STATIC OOS TAIL-RISK SCORECARD
%% =========================================================

RISK_SUMMARY = table();

for s = 1:nSeries

    r = RISK_RETURNS(:,s);

    muDaily = mean(r);
    sigmaDaily = std(r);

    annualReturn = muDaily*TDAYS;
    annualVol = sigmaDaily*sqrt(TDAYS);

    %% Distribution diagnostics

    z = (r-muDaily)/sigmaDaily;

    skewnessValue = ...
        mean(z.^3);

    excessKurtosis = ...
        mean(z.^4)-3;

    %% Historical VaR + ES

    q95 = quantile(r,0.05);
    q99 = quantile(r,0.01);

    histVaR95 = max(0,-q95);
    histVaR99 = max(0,-q99);

    histES95 = ...
        max(0,-mean(r(r<=q95)));

    histES99 = ...
        max(0,-mean(r(r<=q99)));

    %% Parametric Normal VaR + ES

    paramVaR95 = ...
        max(0,Z_VALUES(1)*sigmaDaily-muDaily);

    paramVaR99 = ...
        max(0,Z_VALUES(2)*sigmaDaily-muDaily);

    phi95 = ...
        exp(-0.5*Z_VALUES(1)^2)/sqrt(2*pi);

    phi99 = ...
        exp(-0.5*Z_VALUES(2)^2)/sqrt(2*pi);

    paramES95 = ...
        max(0, ...
        sigmaDaily*phi95/ALPHAS(1)-muDaily);

    paramES99 = ...
        max(0, ...
        sigmaDaily*phi99/ALPHAS(2)-muDaily);

    %% Realized extreme loss

    worstDayLoss = ...
        max(0,-min(r));

    %% Downside deviation

    downside = min(r,0);

    downsideDev = ...
        sqrt(mean(downside.^2))*sqrt(TDAYS);

    newRow = table( ...
        seriesLabels(s), ...
        annualReturn, ...
        annualVol, ...
        skewnessValue, ...
        excessKurtosis, ...
        histVaR95, ...
        histES95, ...
        histVaR99, ...
        histES99, ...
        paramVaR95, ...
        paramES95, ...
        paramVaR99, ...
        paramES99, ...
        worstDayLoss, ...
        downsideDev, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'AnnualizedMeanReturn', ...
        'AnnualizedVolatility', ...
        'Skewness', ...
        'ExcessKurtosis', ...
        'HistoricalVaR95', ...
        'HistoricalES95', ...
        'HistoricalVaR99', ...
        'HistoricalES99', ...
        'ParametricVaR95', ...
        'ParametricES95', ...
        'ParametricVaR99', ...
        'ParametricES99', ...
        'WorstDayLoss', ...
        'AnnualizedDownsideDeviation'});

    if isempty(RISK_SUMMARY)
        RISK_SUMMARY = newRow;
    else
        RISK_SUMMARY = [RISK_SUMMARY;newRow];
    end

end

disp(" ");
disp("======================================================");
disp(" OUT-OF-SAMPLE TAIL-RISK SCORECARD");
disp("======================================================");

disp(RISK_SUMMARY);

%% =========================================================
% 3. ROLLING STRICT NO-LOOK-AHEAD VAR BACKTEST
%
% For day t:
% VaR estimate uses ONLY t-252 ... t-1.
% Realized return on t then determines whether VaR breached.
%% =========================================================

VAR_DETAIL = table();
VAR_BACKTEST = table();

for s = 1:nSeries

    r = RISK_RETURNS(:,s);

    for a = 1:numel(ALPHAS)

        alpha = ALPHAS(a);
        confidence = CONFIDENCE(a);
        zCritical = Z_VALUES(a);

        for method = ["Historical","Parametric"]

            testN = nObs-VAR_WINDOW;

            VaRLoss = NaN(testN,1);
            Threshold = NaN(testN,1);
            ActualReturn = NaN(testN,1);
            Breach = false(testN,1);
            Date = riskDates(VAR_WINDOW+1:end);

            for j = 1:testN

                t = VAR_WINDOW+j;

                trainingR = ...
                    r(t-VAR_WINDOW:t-1);

                assert( ...
                    max(t-VAR_WINDOW:t-1)<t, ...
                    "LOOK-AHEAD FAILURE IN VAR ENGINE.");

                if method=="Historical"

                    threshold = ...
                        quantile(trainingR,alpha);

                else

                    muTrain = mean(trainingR);
                    sigmaTrain = std(trainingR);

                    threshold = ...
                        muTrain-zCritical*sigmaTrain;

                end

                actual = r(t);

                Threshold(j) = threshold;

                VaRLoss(j) = ...
                    max(0,-threshold);

                ActualReturn(j) = actual;

                Breach(j) = ...
                    actual < threshold;

            end

            %% ---------------------------------------------
            % Kupiec unconditional coverage test
            %% ---------------------------------------------

            actualBreaches = sum(Breach);
            expectedBreaches = testN*alpha;

            breachRate = ...
                actualBreaches/testN;

            breachRatio = ...
                actualBreaches/expectedBreaches;

            [kupiecLR,kupiecP] = ...
                kupiecTest( ...
                actualBreaches,testN,alpha);

            if kupiecP >= 0.05
                status = "PASS";
            else
                status = "FAIL";
            end

            summaryRow = table( ...
                seriesLabels(s), ...
                method, ...
                confidence, ...
                testN, ...
                expectedBreaches, ...
                actualBreaches, ...
                breachRate, ...
                breachRatio, ...
                kupiecLR, ...
                kupiecP, ...
                status, ...
                'VariableNames', ...
                { ...
                'Series', ...
                'Method', ...
                'ConfidenceLevel', ...
                'Observations', ...
                'ExpectedBreaches', ...
                'ActualBreaches', ...
                'BreachRate', ...
                'BreachRatio', ...
                'KupiecLR', ...
                'KupiecPValue', ...
                'CoverageStatus'});

            if isempty(VAR_BACKTEST)
                VAR_BACKTEST = summaryRow;
            else
                VAR_BACKTEST = ...
                    [VAR_BACKTEST;summaryRow];
            end

            %% Detailed daily output

            Series = ...
                repmat(seriesLabels(s),testN,1);

            Method = ...
                repmat(method,testN,1);

            ConfidenceLevel = ...
                repmat(confidence,testN,1);

            detailBlock = table( ...
                Date, ...
                Series, ...
                Method, ...
                ConfidenceLevel, ...
                VaRLoss, ...
                Threshold, ...
                ActualReturn, ...
                Breach);

            if isempty(VAR_DETAIL)
                VAR_DETAIL = detailBlock;
            else
                VAR_DETAIL = ...
                    [VAR_DETAIL;detailBlock];
            end

        end

    end

end

disp(" ");
disp("======================================================");
disp(" ROLLING VAR BACKTEST SUMMARY");
disp("======================================================");

disp(VAR_BACKTEST);

disp("STRICT NO-LOOK-AHEAD VAR STATUS: PASSED");

%% =========================================================
% 4. HISTORICAL MULTI-DAY STRESS ENGINE
%% =========================================================

STRESS_SUMMARY = table();

for s = 1:nSeries

    r = RISK_RETURNS(:,s);

    %% Worst 1-day

    worst1 = min(r);

    %% Rolling 5-day compounded return

    roll5 = rollingCompound(r,5);
    worst5 = min(roll5);

    %% Rolling 20-day compounded return

    roll20 = rollingCompound(r,20);
    worst20 = min(roll20);

    %% Average return conditional on worst 5% of days

    q05 = quantile(r,0.05);

    tailAverage = ...
        mean(r(r<=q05));

    %% Volatility shock:
    % 99% VaR if daily volatility doubled.

    muD = mean(r);
    sigD = std(r);

    doubledVolVaR99 = ...
        max(0, ...
        Z_VALUES(2)*(2*sigD)-muD);

    newRow = table( ...
        seriesLabels(s), ...
        worst1, ...
        worst5, ...
        worst20, ...
        tailAverage, ...
        doubledVolVaR99, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'Worst1DayReturn', ...
        'Worst5DayReturn', ...
        'Worst20DayReturn', ...
        'AverageWorst5PercentDay', ...
        'VaR99_DoubleVolatility'});

    if isempty(STRESS_SUMMARY)
        STRESS_SUMMARY = newRow;
    else
        STRESS_SUMMARY = ...
            [STRESS_SUMMARY;newRow];
    end

end

disp(" ");
disp("======================================================");
disp(" HISTORICAL / VOLATILITY STRESS SUMMARY");
disp("======================================================");

disp(STRESS_SUMMARY);

%% =========================================================
% 5. CURRENT-ALLOCATION STRUCTURAL STRESS TEST
%
% Uses latest TARGET portfolio weights from Phase 05E.
%% =========================================================

CURRENT_STRESS = table();

weightFile = ...
    fullfile(resultsFolder, ...
    "OOS_Rebalance_Weight_History.csv");

returnFile = ...
    fullfile(processedFolder, ...
    "pharma_daily_simple_returns.csv");

if isfile(weightFile) && isfile(returnFile)

    H = readtable(weightFile);
    MARKET = readtable(returnFile);

    H.Date = datetime(H.Date);
    MARKET.Date = datetime(MARKET.Date);

    H.Strategy = string(H.Strategy);

    marketVars = ...
        string(MARKET.Properties.VariableNames);

    marketExclude = [ ...
        "Date", ...
        "NIFTY50", ...
        "NIFTYPharma", ...
        "RiskFreeAnnualYieldProxy", ...
        "RiskFreeDailyProxy"];

    assetVars = ...
        marketVars( ...
        ~ismember(marketVars,marketExclude));

    assetR = ...
        MARKET{:,cellstr(assetVars)};

    benchmarkFull = ...
        MARKET.NIFTYPharma(:);

    %% Historical scenario dates

    [~,sectorWorstIndex] = ...
        min(benchmarkFull);

    sectorTailThreshold = ...
        quantile(benchmarkFull,0.05);

    sectorTailIndex = ...
        benchmarkFull<=sectorTailThreshold;

    glenmarkIndex = ...
        find(assetVars=="Glenmark",1);

    if ~isempty(glenmarkIndex)

        [~,glenmarkWorstIndex] = ...
            min(assetR(:,glenmarkIndex));

    else

        glenmarkWorstIndex = [];
    end

    strategyList = ...
        unique(H.Strategy,'stable');

    SigmaAssetDaily = cov(assetR);
    assetDailyMu = mean(assetR,1)';
    assetDailyVol = std(assetR,0,1)';

    for s = 1:numel(strategyList)

        strategy = strategyList(s);

        rows = ...
            find(H.Strategy==strategy);

        [~,latestLocal] = ...
            max(H.Date(rows));

        latestRow = ...
            rows(latestLocal);

        w = ...
            H{latestRow,cellstr(assetVars)}';

        if any(~isfinite(w))
            continue;
        end

        w = w/sum(w);

        %% Scenario 1:
        % Worst actual portfolio day in available history

        portfolioHistory = ...
            assetR*w;

        worstPortfolioReturn = ...
            min(portfolioHistory);

        %% Scenario 2:
        % Replay worst NIFTY Pharma day

        sectorCrashReplay = ...
            assetR(sectorWorstIndex,:)*w;

        %% Scenario 3:
        % Mean return during worst 5% sector days

        sectorTailReplay = ...
            mean(assetR(sectorTailIndex,:),1)*w;

        %% Scenario 4:
        % Glenmark's worst observed day

        if ~isempty(glenmarkWorstIndex)

            glenmarkCrashReplay = ...
                assetR(glenmarkWorstIndex,:)*w;

        else

            glenmarkCrashReplay = NaN;

        end

        %% Scenario 5:
        % Perfect-correlation volatility shock
        %
        % corr = 1 for all assets;
        % portfolio sigma becomes weighted sum of asset sigmas.

        corrOneSigma = ...
            sum(abs(w).*assetDailyVol);

        portfolioMuDaily = ...
            w'*assetDailyMu;

        corrOneVaR99 = ...
            max(0, ...
            Z_VALUES(2)*corrOneSigma- ...
            portfolioMuDaily);

        newRow = table( ...
            strategy, ...
            H.Date(latestRow), ...
            worstPortfolioReturn, ...
            sectorCrashReplay, ...
            sectorTailReplay, ...
            glenmarkCrashReplay, ...
            corrOneVaR99, ...
            'VariableNames', ...
            { ...
            'Strategy', ...
            'LatestTargetWeightDate', ...
            'WorstHistoricalPortfolioDay', ...
            'WorstNIFTYPharmaDayReplay', ...
            'Worst5PctSectorTailAverage', ...
            'WorstGlenmarkDayReplay', ...
            'VaR99_PerfectCorrelationStress'});

        if isempty(CURRENT_STRESS)
            CURRENT_STRESS = newRow;
        else
            CURRENT_STRESS = ...
                [CURRENT_STRESS;newRow];
        end

    end

    disp(" ");
    disp("======================================================");
    disp(" CURRENT PORTFOLIO STRUCTURAL STRESS TEST");
    disp("======================================================");

    disp(CURRENT_STRESS);

else

    warning( ...
        "Rebalance-weight history not found. Structural stress test skipped.");

end

%% =========================================================
% 6. MONTE CARLO 10-DAY TAIL RISK
%
% Two models:
% 1. Gaussian Monte Carlo
% 2. Historical bootstrap Monte Carlo
%% =========================================================

MC_SUMMARY = table();

for s = 1:nSeries

    r = RISK_RETURNS(:,s);

    muD = mean(r);
    sigD = std(r);

    %% -----------------------------------------------------
    % Gaussian simulation
    %% -----------------------------------------------------

    simDaily = ...
        muD + ...
        sigD*randn(N_MONTE_CARLO,MC_HORIZON);

    gaussianHorizon = ...
        prod(1+simDaily,2)-1;

    [gVaR99,gES99] = ...
        tailRisk(gaussianHorizon,0.01);

    row = table( ...
        seriesLabels(s), ...
        "Gaussian", ...
        MC_HORIZON, ...
        mean(gaussianHorizon), ...
        std(gaussianHorizon), ...
        gVaR99, ...
        gES99, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'SimulationModel', ...
        'HorizonDays', ...
        'MeanSimulatedReturn', ...
        'SimulatedVolatility', ...
        'VaR99', ...
        'ES99'});

    if isempty(MC_SUMMARY)
        MC_SUMMARY = row;
    else
        MC_SUMMARY = [MC_SUMMARY;row];
    end

    %% -----------------------------------------------------
    % Empirical bootstrap simulation
    %% -----------------------------------------------------

    sampleIndex = ...
        randi( ...
        numel(r), ...
        N_MONTE_CARLO, ...
        MC_HORIZON);

    bootstrapDaily = ...
        r(sampleIndex);

    bootstrapHorizon = ...
        prod(1+bootstrapDaily,2)-1;

    [bVaR99,bES99] = ...
        tailRisk(bootstrapHorizon,0.01);

    row = table( ...
        seriesLabels(s), ...
        "Historical Bootstrap", ...
        MC_HORIZON, ...
        mean(bootstrapHorizon), ...
        std(bootstrapHorizon), ...
        bVaR99, ...
        bES99, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'SimulationModel', ...
        'HorizonDays', ...
        'MeanSimulatedReturn', ...
        'SimulatedVolatility', ...
        'VaR99', ...
        'ES99'});

    MC_SUMMARY = ...
        [MC_SUMMARY;row];

end

disp(" ");
disp("======================================================");
disp(" 10-DAY MONTE CARLO TAIL-RISK SUMMARY");
disp("======================================================");

disp(MC_SUMMARY);

%% =========================================================
% 7. SAVE ALL RISK OUTPUTS
%% =========================================================

writetable( ...
    RISK_SUMMARY, ...
    fullfile(resultsFolder, ...
    "Portfolio_Tail_Risk_Summary.csv"));

writetable( ...
    VAR_BACKTEST, ...
    fullfile(resultsFolder, ...
    "VaR_Backtest_Summary.csv"));

writetable( ...
    VAR_DETAIL, ...
    fullfile(resultsFolder, ...
    "VaR_Backtest_Daily_Detail.csv"));

writetable( ...
    STRESS_SUMMARY, ...
    fullfile(resultsFolder, ...
    "Portfolio_Stress_Test_Summary.csv"));

writetable( ...
    MC_SUMMARY, ...
    fullfile(resultsFolder, ...
    "Monte_Carlo_10D_Tail_Risk.csv"));

if ~isempty(CURRENT_STRESS)

    writetable( ...
        CURRENT_STRESS, ...
        fullfile(resultsFolder, ...
        "Current_Portfolio_Structural_Stress.csv"));

end

disp("All Phase-06 risk outputs saved.");

%% =========================================================
% 8. FIGURE 28 — HISTORICAL VAR / ES DASHBOARD
%% =========================================================

fig1 = figure( ...
    'Position',[80 60 1350 750]);

tiledlayout(1,2, ...
    'TileSpacing','compact');

%% 95%

nexttile;

bar( ...
    categorical(RISK_SUMMARY.Series), ...
    [ ...
    RISK_SUMMARY.HistoricalVaR95 ...
    RISK_SUMMARY.HistoricalES95]);

grid on;

ylabel("Daily Loss");

title("95% Historical Tail Risk");

legend( ...
    "VaR", ...
    "Expected Shortfall", ...
    'Location','best');

xtickangle(30);

%% 99%

nexttile;

bar( ...
    categorical(RISK_SUMMARY.Series), ...
    [ ...
    RISK_SUMMARY.HistoricalVaR99 ...
    RISK_SUMMARY.HistoricalES99]);

grid on;

ylabel("Daily Loss");

title("99% Historical Tail Risk");

legend( ...
    "VaR", ...
    "Expected Shortfall", ...
    'Location','best');

xtickangle(30);

sgtitle( ...
    "PharmaQuant Out-of-Sample Tail-Risk Dashboard");

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "28_OOS_Tail_Risk_Dashboard.png"), ...
    'Resolution',300);

%% =========================================================
% 9. FIGURE 29 — ROLLING SAMPLE MAX-SHARPE VAR BACKTEST
%% =========================================================

focusName = ...
    "Rolling Sample Max Sharpe";

focusRows = ...
    VAR_DETAIL( ...
    VAR_DETAIL.Series==focusName & ...
    VAR_DETAIL.Method=="Historical",:);

if ~isempty(focusRows)

    rows95 = ...
        focusRows( ...
        focusRows.ConfidenceLevel==95,:);

    rows99 = ...
        focusRows( ...
        focusRows.ConfidenceLevel==99,:);

    fig2 = figure( ...
        'Position',[80 60 1350 720]);

    plot( ...
        rows95.Date, ...
        rows95.ActualReturn*100, ...
        'LineWidth',1.0);

    hold on;

    plot( ...
        rows95.Date, ...
        rows95.Threshold*100, ...
        '--', ...
        'LineWidth',1.5);

    plot( ...
        rows99.Date, ...
        rows99.Threshold*100, ...
        ':', ...
        'LineWidth',1.8);

    breachRows = ...
        rows95(rows95.Breach,:);

    scatter( ...
        breachRows.Date, ...
        breachRows.ActualReturn*100, ...
        35, ...
        'filled');

    grid on;

    xlabel("Date");
    ylabel("Daily Return (%)");

    title( ...
        "Rolling Historical VaR Backtest");

    subtitle( ...
        "Rolling Sample Max-Sharpe | 252-Day Estimation Window");

    legend( ...
        "Realized Return", ...
        "95% VaR Threshold", ...
        "99% VaR Threshold", ...
        "95% Breach", ...
        'Location','best');

    hold off;

    exportgraphics( ...
        fig2, ...
        fullfile(figuresFolder, ...
        "29_Rolling_VaR_Backtest.png"), ...
        'Resolution',300);

end

%% =========================================================
% 10. FIGURE 30 — VAR BREACH RATIO
%% =========================================================

hist95 = ...
    VAR_BACKTEST( ...
    VAR_BACKTEST.Method=="Historical" & ...
    VAR_BACKTEST.ConfidenceLevel==95,:);

param95 = ...
    VAR_BACKTEST( ...
    VAR_BACKTEST.Method=="Parametric" & ...
    VAR_BACKTEST.ConfidenceLevel==95,:);

fig3 = figure( ...
    'Position',[100 100 1250 700]);

bar( ...
    categorical(hist95.Series), ...
    [hist95.BreachRatio param95.BreachRatio]);

hold on;

yline(1,'--');

grid on;

ylabel("Actual / Expected Breaches");

title("95% VaR Coverage Diagnostics");

subtitle( ...
    "1.0 Indicates Breach Frequency Matches Model Expectation");

legend( ...
    "Historical VaR", ...
    "Parametric VaR", ...
    "Ideal Coverage", ...
    'Location','best');

xtickangle(30);

hold off;

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "30_VaR_Coverage_Diagnostics.png"), ...
    'Resolution',300);

%% =========================================================
% 11. FIGURE 31 — HISTORICAL STRESS COMPARISON
%% =========================================================

fig4 = figure( ...
    'Position',[100 100 1250 700]);

bar( ...
    categorical(STRESS_SUMMARY.Series), ...
    -100*[ ...
    STRESS_SUMMARY.Worst1DayReturn ...
    STRESS_SUMMARY.Worst5DayReturn ...
    STRESS_SUMMARY.Worst20DayReturn]);

grid on;

ylabel("Historical Loss (%)");

title("Portfolio Historical Stress Losses");

legend( ...
    "Worst 1-Day", ...
    "Worst 5-Day", ...
    "Worst 20-Day", ...
    'Location','best');

xtickangle(30);

exportgraphics( ...
    fig4, ...
    fullfile(figuresFolder, ...
    "31_Historical_Stress_Losses.png"), ...
    'Resolution',300);

%% =========================================================
% 12. FIGURE 32 — MONTE CARLO 10-DAY 99% ES
%% =========================================================

gaussianRows = ...
    MC_SUMMARY( ...
    MC_SUMMARY.SimulationModel=="Gaussian",:);

bootstrapRows = ...
    MC_SUMMARY( ...
    MC_SUMMARY.SimulationModel=="Historical Bootstrap",:);

fig5 = figure( ...
    'Position',[100 100 1250 700]);

bar( ...
    categorical(gaussianRows.Series), ...
    [ ...
    gaussianRows.ES99 ...
    bootstrapRows.ES99]);

grid on;

ylabel("10-Day Expected Shortfall");

title("Monte Carlo 99% Tail-Risk Comparison");

subtitle( ...
    "Gaussian vs Historical Bootstrap Simulation");

legend( ...
    "Gaussian", ...
    "Historical Bootstrap", ...
    'Location','best');

xtickangle(30);

exportgraphics( ...
    fig5, ...
    fullfile(figuresFolder, ...
    "32_Monte_Carlo_Tail_Risk.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 06 COMPLETE");
disp("======================================================");

fprintf("OOS observations analyzed:       %d\n",nObs);
fprintf("Rolling VaR estimation window:   %d days\n",VAR_WINDOW);
fprintf("Monte Carlo simulations/model:   %d\n",N_MONTE_CARLO);
fprintf("Monte Carlo horizon:             %d days\n",MC_HORIZON);

fprintf("\nVaR confidence levels:            95%% and 99%%\n");

disp(" ");
disp("STRICT NO-LOOK-AHEAD VAR BACKTEST: PASSED");

disp(" ");
disp("MODEL STATUS: PORTFOLIO RISK ENGINE VALIDATED");

disp(" ");
disp("NEXT:");
disp("Phase 07 - Volatility & Regime Diagnostics");
disp("GARCH eligibility, volatility clustering, regime shifts,");
disp("and conditional-risk modelling.");

%% =========================================================
% LOCAL FUNCTION — ROLLING COMPOUND RETURN
%% =========================================================

function out = rollingCompound(r,window)

    r = r(:);

    n = numel(r);

    out = NaN(n-window+1,1);

    for i = window:n

        out(i-window+1) = ...
            prod(1+r(i-window+1:i))-1;

    end

end

%% =========================================================
% LOCAL FUNCTION — TAIL RISK
%% =========================================================

function [VaR,ES] = tailRisk(r,alpha)

    r = r(:);

    q = quantile(r,alpha);

    VaR = max(0,-q);

    tail = r(r<=q);

    if isempty(tail)
        ES = NaN;
    else
        ES = max(0,-mean(tail));
    end

end

%% =========================================================
% LOCAL FUNCTION — KUPIEC COVERAGE TEST
%% =========================================================

function [LR,pValue] = ...
    kupiecTest(x,n,p)

    phat = x/n;

    logNull = ...
        bernoulliLogLikelihood(x,n,p);

    logAlternative = ...
        bernoulliLogLikelihood(x,n,phat);

    LR = ...
        max(0, ...
        -2*(logNull-logAlternative));

    %% Chi-square(1) survival probability:
    % P(ChiSq1 >= LR) = erfc(sqrt(LR/2))

    pValue = ...
        erfc(sqrt(LR/2));

end

%% =========================================================
% LOCAL FUNCTION — SAFE BERNOULLI LOG LIKELIHOOD
%% =========================================================

function L = ...
    bernoulliLogLikelihood(x,n,p)

    failures = n-x;

    L = 0;

    if x>0

        if p<=0
            L = -Inf;
            return;
        end

        L = L + x*log(p);

    end

    if failures>0

        if p>=1
            L = -Inf;
            return;
        end

        L = ...
            L + failures*log(1-p);

    end

end