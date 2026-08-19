clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 07B - CONDITIONAL VOLATILITY MODEL COMPARISON
%
% Models:
% 1. Constant rolling volatility
% 2. EWMA volatility
% 3. Official MATLAB GARCH(1,1)
%
% Evaluation:
% - strict one-step-ahead forecasts
% - 95% / 99% conditional VaR
% - Kupiec coverage test
% - volatility forecast loss
% - GARCH persistence diagnostics
%
% GARCH is estimated using official Econometrics Toolbox.
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 07B - CONDITIONAL VOLATILITY MODELS");
disp("======================================================");

%% =========================================================
% SETTINGS
%% =========================================================

WINDOW = 252;

EWMA_LAMBDA = 0.94;

ALPHAS = [0.05 0.01];
CONFIDENCE = [95 99];

Z = [ ...
    1.64485362695147 ...
    2.32634787404084];

resultsFolder = "results";
figuresFolder = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

%% =========================================================
% 1. VERIFY ECONOMETRICS TOOLBOX
%% =========================================================

assert(exist("garch","file")==2, ...
    "FAIL: official MATLAB garch function is unavailable.");

assert(license("test","Econometrics_Toolbox")==1, ...
    "FAIL: Econometrics Toolbox license unavailable.");

disp("Official MATLAB GARCH engine detected.");

%% =========================================================
% 2. LOAD OUT-OF-SAMPLE RETURNS
%% =========================================================

OOS = readtable( ...
    fullfile(resultsFolder,"OOS_Daily_Returns.csv"));

OOS.Date = datetime(OOS.Date);

vars = string(OOS.Properties.VariableNames);

exclude = ["Date","RiskFreeDaily"];

seriesVars = ...
    vars(~ismember(vars,exclude));

R = ...
    OOS{:,cellstr(seriesVars)};

dates = OOS.Date(:);

nObs = size(R,1);
nSeries = size(R,2);

assert(all(isfinite(R),"all"), ...
    "FAIL: Invalid return observations.");

assert(nObs>WINDOW, ...
    "FAIL: Insufficient observations.");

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

fprintf("\nSeries detected: %d\n",nSeries);
fprintf("Observations:    %d\n",nObs);
fprintf("Training window: %d days\n",WINDOW);

%% =========================================================
% 3. FORECAST PERIOD
%% =========================================================

testDates = ...
    dates(WINDOW+1:end);

nTest = numel(testDates);

models = [ ...
    "Constant"
    "EWMA"
    "GARCH"];

nModels = numel(models);

%% Forecast arrays:
% rows = forecast dates
% columns = series

VAR_CONSTANT = NaN(nTest,nSeries);
VAR_EWMA     = NaN(nTest,nSeries);
VAR_GARCH    = NaN(nTest,nSeries);

MEAN_CONSTANT = NaN(nTest,nSeries);
MEAN_EWMA     = NaN(nTest,nSeries);
MEAN_GARCH    = NaN(nTest,nSeries);

%% =========================================================
% 4. GARCH PARAMETER HISTORY
%% =========================================================

garchBlocks = {};

%% =========================================================
% 5. SERIES LOOP
%% =========================================================

for s = 1:nSeries

    fprintf("\n======================================================\n");
    fprintf("Series: %s\n",seriesLabels(s));
    fprintf("======================================================\n");

    r = R(:,s);

    currentGARCH = [];

    currentFitMean = NaN;

    %% -----------------------------------------------------
    % DAILY FORECAST LOOP
    %% -----------------------------------------------------

    for j = 1:nTest

        t = WINDOW+j;

        trainingIndex = ...
            (t-WINDOW):(t-1);

        assert(max(trainingIndex)<t, ...
            "LOOK-AHEAD FAILURE.");

        train = ...
            r(trainingIndex);

        rollingMean = ...
            mean(train);

        %% =================================================
        % CONSTANT VOLATILITY
        %% =================================================

        MEAN_CONSTANT(j,s) = ...
            rollingMean;

        VAR_CONSTANT(j,s) = ...
            var(train,1);

        %% =================================================
        % EWMA VOLATILITY
        %% =================================================

        MEAN_EWMA(j,s) = ...
            rollingMean;

        residualTrain = ...
            train-rollingMean;

        VAR_EWMA(j,s) = ...
            ewmaForecastVariance( ...
            residualTrain, ...
            EWMA_LAMBDA);

        %% =================================================
        % GARCH MONTHLY REFIT RULE
        %% =================================================

        isFirstForecast = ...
            j==1;

        newMonth = false;

        if j>1

            newMonth = ...
                month(testDates(j)) ~= ...
                month(testDates(j-1)) || ...
                year(testDates(j)) ~= ...
                year(testDates(j-1));

        end

        if isFirstForecast || newMonth

            %% Official GARCH(1,1)
            %
            % Offset is estimated rather than forced to zero.

            template = garch( ...
                "GARCHLags",1, ...
                "ARCHLags",1, ...
                "Offset",NaN);

            try

                [estimatedModel,~,logL,info] = ...
                    estimate( ...
                    template, ...
                    train, ...
                    "Display","off");

                %% Accept converged model

                if info.exitflag > 0

                    currentGARCH = ...
                        estimatedModel;

                    currentFitMean = ...
                        estimatedModel.Offset;

                    omega = ...
                        estimatedModel.Constant;

                    beta = ...
                        estimatedModel.GARCH{1};

                    alpha = ...
                        estimatedModel.ARCH{1};

                    persistence = ...
                        alpha+beta;

                    newRow = table( ...
                        testDates(j), ...
                        seriesLabels(s), ...
                        omega, ...
                        alpha, ...
                        beta, ...
                        persistence, ...
                        currentFitMean, ...
                        logL, ...
                        info.exitflag, ...
                        'VariableNames', ...
                        { ...
                        'RefitDate', ...
                        'Series', ...
                        'Omega', ...
                        'ARCHAlpha', ...
                        'GARCHBeta', ...
                        'Persistence', ...
                        'Offset', ...
                        'LogLikelihood', ...
                        'ExitFlag'});

                    garchBlocks{end+1,1} = ...
                        newRow; %#ok<SAGROW>

                else

                    warning( ...
                        "GARCH estimation did not converge for %s on %s.", ...
                        seriesLabels(s), ...
                        string(testDates(j)));

                end

            catch ME

                warning( ...
                    "GARCH estimation issue for %s on %s: %s", ...
                    seriesLabels(s), ...
                    string(testDates(j)), ...
                    ME.message);

            end

        end

        %% =================================================
        % GARCH ONE-STEP-AHEAD FORECAST
        %% =================================================

        if isempty(currentGARCH)

            % Only possible if first fit failed.
            % Conservative fallback = EWMA.

            VAR_GARCH(j,s) = ...
                VAR_EWMA(j,s);

            MEAN_GARCH(j,s) = ...
                rollingMean;

        else

            %% Supply historical returns up to t-1 only.
            %
            % forecast() continues conditional variance from
            % the presample response history.

            vForecast = forecast( ...
                currentGARCH, ...
                1, ...
                train);

            VAR_GARCH(j,s) = ...
                vForecast(1);

            MEAN_GARCH(j,s) = ...
                currentFitMean;

        end

        %% Safety

        assert(VAR_CONSTANT(j,s)>0);
        assert(VAR_EWMA(j,s)>0);
        assert(VAR_GARCH(j,s)>0);

    end

end

%% =========================================================
% 6. PARAMETER HISTORY
%% =========================================================

GARCH_PARAMETERS = ...
    vertcat(garchBlocks{:});

disp(" ");
disp("======================================================");
disp(" GARCH PARAMETER HISTORY");
disp("======================================================");

disp(GARCH_PARAMETERS);

%% =========================================================
% 7. FORECAST ACCURACY
%
% QLIKE is widely useful for volatility forecast comparison.
%
% Lower loss = better.
%% =========================================================

MODEL_ACCURACY = table();

for s = 1:nSeries

    actual = ...
        R(WINDOW+1:end,s);

    V = [ ...
        VAR_CONSTANT(:,s) ...
        VAR_EWMA(:,s) ...
        VAR_GARCH(:,s)];

    M = [ ...
        MEAN_CONSTANT(:,s) ...
        MEAN_EWMA(:,s) ...
        MEAN_GARCH(:,s)];

    for m = 1:nModels

        innovation = ...
            actual-M(:,m);

        realizedVarianceProxy = ...
            innovation.^2;

        forecastVariance = ...
            V(:,m);

        mse = ...
            mean( ...
            (forecastVariance- ...
             realizedVarianceProxy).^2);

        qlike = ...
            mean( ...
            log(forecastVariance) + ...
            realizedVarianceProxy ./ ...
            forecastVariance);

        row = table( ...
            seriesLabels(s), ...
            models(m), ...
            mse, ...
            qlike, ...
            'VariableNames', ...
            { ...
            'Series', ...
            'Model', ...
            'VarianceMSE', ...
            'QLIKELoss'});

        if isempty(MODEL_ACCURACY)
            MODEL_ACCURACY = row;
        else
            MODEL_ACCURACY = ...
                [MODEL_ACCURACY;row];
        end

    end

end

%% =========================================================
% 8. CONDITIONAL VAR BACKTEST
%% =========================================================

VAR_RESULTS = table();

VAR_DETAIL = table();

for s = 1:nSeries

    actual = ...
        R(WINDOW+1:end,s);

    V = { ...
        VAR_CONSTANT(:,s), ...
        VAR_EWMA(:,s), ...
        VAR_GARCH(:,s)};

    M = { ...
        MEAN_CONSTANT(:,s), ...
        MEAN_EWMA(:,s), ...
        MEAN_GARCH(:,s)};

    for m = 1:nModels

        varianceForecast = ...
            V{m};

        meanForecast = ...
            M{m};

        sigmaForecast = ...
            sqrt(varianceForecast);

        for a = 1:numel(ALPHAS)

            alpha = ...
                ALPHAS(a);

            confidence = ...
                CONFIDENCE(a);

            threshold = ...
                meanForecast - ...
                Z(a)*sigmaForecast;

            breach = ...
                actual < threshold;

            actualBreaches = ...
                sum(breach);

            expectedBreaches = ...
                nTest*alpha;

            breachRate = ...
                actualBreaches/nTest;

            breachRatio = ...
                actualBreaches/expectedBreaches;

            [kupiecLR,kupiecP] = ...
                kupiecTest( ...
                actualBreaches, ...
                nTest, ...
                alpha);

            %% Independence test

            [indLR,indP] = ...
                christoffersenIndependence(breach);

            %% Conditional coverage

            ccLR = ...
                kupiecLR+indLR;

            ccP = ...
                1-gammainc( ...
                ccLR/2, ...
                2/2);

            %% Status

            if kupiecP>=0.05 && ...
               indP>=0.05 && ...
               ccP>=0.05

                status = "PASS";

            else

                status = "FAIL";

            end

            row = table( ...
                seriesLabels(s), ...
                models(m), ...
                confidence, ...
                nTest, ...
                expectedBreaches, ...
                actualBreaches, ...
                breachRate, ...
                breachRatio, ...
                kupiecP, ...
                indP, ...
                ccP, ...
                status, ...
                'VariableNames', ...
                { ...
                'Series', ...
                'Model', ...
                'ConfidenceLevel', ...
                'Observations', ...
                'ExpectedBreaches', ...
                'ActualBreaches', ...
                'BreachRate', ...
                'BreachRatio', ...
                'KupiecPValue', ...
                'IndependencePValue', ...
                'ConditionalCoveragePValue', ...
                'OverallStatus'});

            if isempty(VAR_RESULTS)

                VAR_RESULTS = row;

            else

                VAR_RESULTS = ...
                    [VAR_RESULTS;row];

            end

            %% Daily detail

            block = table( ...
                testDates, ...
                repmat(seriesLabels(s),nTest,1), ...
                repmat(models(m),nTest,1), ...
                repmat(confidence,nTest,1), ...
                meanForecast, ...
                sigmaForecast, ...
                threshold, ...
                actual, ...
                breach, ...
                'VariableNames', ...
                { ...
                'Date', ...
                'Series', ...
                'Model', ...
                'ConfidenceLevel', ...
                'ForecastMean', ...
                'ForecastVolatility', ...
                'VaRThreshold', ...
                'ActualReturn', ...
                'Breach'});

            if isempty(VAR_DETAIL)

                VAR_DETAIL = block;

            else

                VAR_DETAIL = ...
                    [VAR_DETAIL;block];

            end

        end

    end

end

%% =========================================================
% 9. MODEL RANKING
%% =========================================================

MODEL_RANKING = table();

for s = 1:nSeries

    rowsA = ...
        MODEL_ACCURACY( ...
        MODEL_ACCURACY.Series==seriesLabels(s),:);

    rowsV = ...
        VAR_RESULTS( ...
        VAR_RESULTS.Series==seriesLabels(s),:);

    for m = 1:nModels

        model = models(m);

        a = ...
            rowsA(rowsA.Model==model,:);

        v = ...
            rowsV(rowsV.Model==model,:);

        coveragePasses = ...
            sum(v.OverallStatus=="PASS");

        meanBreachError = ...
            mean(abs(v.BreachRatio-1));

        row = table( ...
            seriesLabels(s), ...
            model, ...
            a.QLIKELoss, ...
            a.VarianceMSE, ...
            coveragePasses, ...
            meanBreachError, ...
            'VariableNames', ...
            { ...
            'Series', ...
            'Model', ...
            'QLIKELoss', ...
            'VarianceMSE', ...
            'CoveragePassesOutOf2', ...
            'MeanAbsoluteBreachRatioError'});

        if isempty(MODEL_RANKING)
            MODEL_RANKING = row;
        else
            MODEL_RANKING = ...
                [MODEL_RANKING;row];
        end

    end

end

%% =========================================================
% 10. GARCH PERSISTENCE SUMMARY
%% =========================================================

uniqueSeries = ...
    unique(GARCH_PARAMETERS.Series,'stable');

PERSISTENCE_SUMMARY = table();

for i = 1:numel(uniqueSeries)

    rows = ...
        GARCH_PARAMETERS( ...
        GARCH_PARAMETERS.Series==uniqueSeries(i),:);

    meanPersistence = ...
        mean(rows.Persistence);

    minPersistence = ...
        min(rows.Persistence);

    maxPersistence = ...
        max(rows.Persistence);

    meanAlpha = ...
        mean(rows.ARCHAlpha);

    meanBeta = ...
        mean(rows.GARCHBeta);

    nearIntegratedShare = ...
        mean(rows.Persistence>=0.98);

    row = table( ...
        uniqueSeries(i), ...
        meanAlpha, ...
        meanBeta, ...
        meanPersistence, ...
        minPersistence, ...
        maxPersistence, ...
        nearIntegratedShare, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'MeanARCHAlpha', ...
        'MeanGARCHBeta', ...
        'MeanPersistence', ...
        'MinimumPersistence', ...
        'MaximumPersistence', ...
        'SharePersistenceAbove098'});

    if isempty(PERSISTENCE_SUMMARY)
        PERSISTENCE_SUMMARY = row;
    else
        PERSISTENCE_SUMMARY = ...
            [PERSISTENCE_SUMMARY;row];
    end

end

%% =========================================================
% 11. DISPLAY RESULTS
%% =========================================================

disp(" ");
disp("======================================================");
disp(" VOLATILITY FORECAST ACCURACY");
disp("======================================================");

disp(MODEL_ACCURACY);

disp(" ");
disp("======================================================");
disp(" CONDITIONAL VAR BACKTEST");
disp("======================================================");

disp(VAR_RESULTS);

disp(" ");
disp("======================================================");
disp(" GARCH PERSISTENCE SUMMARY");
disp("======================================================");

disp(PERSISTENCE_SUMMARY);

disp(" ");
disp("======================================================");
disp(" MODEL RANKING");
disp("======================================================");

disp(MODEL_RANKING);

%% =========================================================
% 12. VALIDATION
%% =========================================================

assert(all(isfinite(VAR_CONSTANT),"all"));
assert(all(isfinite(VAR_EWMA),"all"));
assert(all(isfinite(VAR_GARCH),"all"));

assert(all(VAR_CONSTANT>0,"all"));
assert(all(VAR_EWMA>0,"all"));
assert(all(VAR_GARCH>0,"all"));

assert(all( ...
    GARCH_PARAMETERS.Persistence>0));

disp(" ");
disp("All conditional-volatility forecasts VALIDATED.");

%% =========================================================
% 13. SAVE OUTPUTS
%% =========================================================

writetable( ...
    MODEL_ACCURACY, ...
    fullfile(resultsFolder, ...
    "Volatility_Model_Accuracy.csv"));

writetable( ...
    VAR_RESULTS, ...
    fullfile(resultsFolder, ...
    "Conditional_VaR_Backtest.csv"));

writetable( ...
    VAR_DETAIL, ...
    fullfile(resultsFolder, ...
    "Conditional_VaR_Daily_Detail.csv"));

writetable( ...
    GARCH_PARAMETERS, ...
    fullfile(resultsFolder, ...
    "GARCH_Parameter_History.csv"));

writetable( ...
    PERSISTENCE_SUMMARY, ...
    fullfile(resultsFolder, ...
    "GARCH_Persistence_Summary.csv"));

writetable( ...
    MODEL_RANKING, ...
    fullfile(resultsFolder, ...
    "Conditional_Volatility_Model_Ranking.csv"));

%% Forecast panel

FORECAST_PANEL = table(testDates, ...
    'VariableNames',{'Date'});

focus = find( ...
    seriesVars=="RollingSampleMaxSharpe",1);

if ~isempty(focus)

    FORECAST_PANEL.ConstantVol = ...
        sqrt(VAR_CONSTANT(:,focus));

    FORECAST_PANEL.EWMAVol = ...
        sqrt(VAR_EWMA(:,focus));

    FORECAST_PANEL.GARCHVol = ...
        sqrt(VAR_GARCH(:,focus));

end

writetable( ...
    FORECAST_PANEL, ...
    fullfile(resultsFolder, ...
    "GARCH_Forecast_Panel.csv"));

disp("All Phase-07B outputs saved.");

%% =========================================================
% 14. FIGURE 37 - VOLATILITY FORECAST COMPARISON
%% =========================================================

if ~isempty(focus)

    fig1 = figure( ...
        'Position',[80 60 1350 740]);

    plot( ...
        testDates, ...
        sqrt(VAR_CONSTANT(:,focus))*sqrt(252)*100, ...
        'LineWidth',1.2);

    hold on;

    plot( ...
        testDates, ...
        sqrt(VAR_EWMA(:,focus))*sqrt(252)*100, ...
        'LineWidth',1.3);

    plot( ...
        testDates, ...
        sqrt(VAR_GARCH(:,focus))*sqrt(252)*100, ...
        'LineWidth',1.4);

    grid on;

    xlabel("Date");
    ylabel("Annualized Volatility Forecast (%)");

    title("Conditional Volatility Model Comparison");

    subtitle("Rolling Sample Max-Sharpe");

    legend( ...
        "Constant", ...
        "EWMA", ...
        "GARCH(1,1)", ...
        'Location','best');

    hold off;

    exportgraphics( ...
        fig1, ...
        fullfile(figuresFolder, ...
        "37_Conditional_Volatility_Comparison.png"), ...
        'Resolution',300);

end

%% =========================================================
% 15. FIGURE 38 - CONDITIONAL VAR COVERAGE
%% =========================================================

focusVaR = ...
    VAR_RESULTS( ...
    VAR_RESULTS.Series== ...
    "Rolling Sample Max Sharpe" & ...
    VAR_RESULTS.ConfidenceLevel==99,:);

if ~isempty(focusVaR)

    fig2 = figure( ...
        'Position',[100 100 1000 650]);

    bar( ...
        categorical(focusVaR.Model), ...
        focusVaR.BreachRatio);

    hold on;

    yline(1,'--');

    grid on;

    ylabel("Actual / Expected Breaches");

    title("99% Conditional VaR Coverage");

    subtitle("Rolling Sample Max-Sharpe");

    hold off;

    exportgraphics( ...
        fig2, ...
        fullfile(figuresFolder, ...
        "38_Conditional_VaR_Coverage.png"), ...
        'Resolution',300);

end

%% =========================================================
% 16. FIGURE 39 - GARCH PERSISTENCE
%% =========================================================

fig3 = figure( ...
    'Position',[100 100 1200 680]);

bar( ...
    categorical(PERSISTENCE_SUMMARY.Series), ...
    PERSISTENCE_SUMMARY.MeanPersistence);

hold on;

yline(1,'--');

grid on;

ylabel("Mean α + β");

title("GARCH(1,1) Volatility Persistence");

subtitle( ...
    "Values near 1 indicate slowly decaying volatility shocks");

xtickangle(30);

hold off;

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "39_GARCH_Persistence.png"), ...
    'Resolution',300);

%% =========================================================
% 17. FIGURE 40 - QLIKE MODEL COMPARISON
%% =========================================================

focusAccuracy = ...
    MODEL_ACCURACY( ...
    MODEL_ACCURACY.Series== ...
    "Rolling Sample Max Sharpe",:);

if ~isempty(focusAccuracy)

    fig4 = figure( ...
        'Position',[100 100 1000 650]);

    bar( ...
        categorical(focusAccuracy.Model), ...
        focusAccuracy.QLIKELoss);

    grid on;

    ylabel("QLIKE Loss (Lower is Better)");

    title("Volatility Forecast Accuracy");

    subtitle("Rolling Sample Max-Sharpe");

    exportgraphics( ...
        fig4, ...
        fullfile(figuresFolder, ...
        "40_Volatility_Forecast_QLIKE.png"), ...
        'Resolution',300);

end

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 07B COMPLETE");
disp("======================================================");

fprintf("Forecast observations:        %d\n",nTest);
fprintf("Series tested:                %d\n",nSeries);
fprintf("Volatility models compared:   %d\n",nModels);
fprintf("EWMA lambda:                  %.2f\n",EWMA_LAMBDA);

disp(" ");
disp("GARCH ENGINE: OFFICIAL MATLAB ECONOMETRICS TOOLBOX");

disp(" ");
disp("STRICT ONE-STEP-AHEAD STATUS: PASSED");

disp(" ");
disp("MODEL STATUS: CONDITIONAL VOLATILITY COMPARISON COMPLETE");

disp(" ");
disp("NEXT DECISION:");
disp("Use VaR coverage + QLIKE results to determine whether");
disp("GARCH materially improves risk forecasting.");

%% =========================================================
% LOCAL FUNCTION - EWMA VARIANCE
%% =========================================================

function v = ewmaForecastVariance(e,lambda)

    e = e(:);

    assert(numel(e)>=2);

    v = var(e,1);

    for i = 2:numel(e)

        v = ...
            lambda*v + ...
            (1-lambda)*e(i-1)^2;

    end

    %% One-step update using most recent shock

    v = ...
        lambda*v + ...
        (1-lambda)*e(end)^2;

    v = max(v,eps);

end

%% =========================================================
% LOCAL FUNCTION - KUPIEC TEST
%% =========================================================

function [LR,pValue] = ...
    kupiecTest(x,n,p)

    phat = x/n;

    logNull = ...
        bernoulliLL(x,n,p);

    logAlternative = ...
        bernoulliLL(x,n,phat);

    LR = ...
        max(0,-2*(logNull-logAlternative));

    pValue = ...
        erfc(sqrt(LR/2));

end

%% =========================================================
% LOCAL FUNCTION - BERNOULLI LOG LIKELIHOOD
%% =========================================================

function L = bernoulliLL(x,n,p)

    failures = n-x;

    L = 0;

    if x>0

        if p<=0
            L = -Inf;
            return;
        end

        L = L+x*log(p);

    end

    if failures>0

        if p>=1
            L = -Inf;
            return;
        end

        L = ...
            L+failures*log(1-p);

    end

end

%% =========================================================
% LOCAL FUNCTION - CHRISTOFFERSEN INDEPENDENCE TEST
%% =========================================================

function [LR,pValue] = ...
    christoffersenIndependence(breach)

    b = breach(:);

    n00 = 0;
    n01 = 0;
    n10 = 0;
    n11 = 0;

    for i = 2:numel(b)

        if ~b(i-1) && ~b(i)
            n00 = n00+1;

        elseif ~b(i-1) && b(i)
            n01 = n01+1;

        elseif b(i-1) && ~b(i)
            n10 = n10+1;

        else
            n11 = n11+1;
        end

    end

    total1 = n01+n11;
    total0 = n00+n10;

    pi = ...
        total1 / ...
        max(1,total0+total1);

    pi01 = ...
        n01 / ...
        max(1,n00+n01);

    pi11 = ...
        n11 / ...
        max(1,n10+n11);

    LL0 = ...
        safeTransitionLL( ...
        n00+n10, ...
        n01+n11, ...
        pi);

    LL1 = ...
        safeTransitionLL(n00,n01,pi01) + ...
        safeTransitionLL(n10,n11,pi11);

    LR = ...
        max(0,-2*(LL0-LL1));

    pValue = ...
        erfc(sqrt(LR/2));

end

%% =========================================================
% LOCAL FUNCTION - SAFE TRANSITION LIKELIHOOD
%% =========================================================

function L = ...
    safeTransitionLL(n0,n1,p)

    L = 0;

    if n0>0

        if p>=1
            L = -Inf;
            return;
        end

        L = ...
            L+n0*log(1-p);

    end

    if n1>0

        if p<=0
            L = -Inf;
            return;
        end

        L = ...
            L+n1*log(p);

    end

end