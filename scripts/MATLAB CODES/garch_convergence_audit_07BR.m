clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 07B-R - GARCH CONVERGENCE & ROBUSTNESS AUDIT
%
% Purpose:
% Audit the reliability of official MATLAB GARCH(1,1)
% estimation used in Phase 07B.
%
% Tests:
% 1. Multiple starting-value sets
% 2. Best converged likelihood selection
% 3. Convergence-rate reporting
% 4. Repeated-parameter-pattern detection
% 5. Parameter dispersion across initializations
% 6. Persistence / stationarity validation
% 7. Explicit fallback governance
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 07B-R - GARCH CONVERGENCE AUDIT");
disp("======================================================");

%% SETTINGS

WINDOW = 252;

resultsFolder = "results";
figuresFolder = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

assert(exist("garch","file")==2, ...
    "Official MATLAB GARCH function unavailable.");

assert(license("test","Econometrics_Toolbox")==1, ...
    "Econometrics Toolbox license unavailable.");

%% =========================================================
% 1. LOAD OOS RETURNS
%% =========================================================

OOS = readtable( ...
    fullfile(resultsFolder,"OOS_Daily_Returns.csv"));

OOS.Date = datetime(OOS.Date);

vars = string(OOS.Properties.VariableNames);

seriesVars = ...
    vars(~ismember(vars,["Date","RiskFreeDaily"]));

R = OOS{:,cellstr(seriesVars)};
dates = OOS.Date(:);

nObs = size(R,1);
nSeries = size(R,2);

assert(all(isfinite(R),"all"));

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

fprintf("\nSeries:       %d\n",nSeries);
fprintf("Observations: %d\n",nObs);

%% =========================================================
% 2. MONTHLY REFIT DATES
%% =========================================================

testDates = dates(WINDOW+1:end);

refitMask = false(numel(testDates),1);

refitMask(1) = true;

for j = 2:numel(testDates)

    refitMask(j) = ...
        month(testDates(j)) ~= month(testDates(j-1)) || ...
        year(testDates(j))  ~= year(testDates(j-1));

end

refitIndices = find(refitMask);

fprintf("Monthly refits per series: %d\n",numel(refitIndices));

%% =========================================================
% 3. STARTING-VALUE GRID
%
% All satisfy alpha >= 0, beta >= 0, alpha+beta < 1.
%% =========================================================

STARTS = [ ...
    0.05 0.90
    0.10 0.80
    0.15 0.70
    0.20 0.60
    0.30 0.50
    0.10 0.50];

nStarts = size(STARTS,1);

%% =========================================================
% 4. AUDIT STORAGE
%% =========================================================

ATTEMPTS = table();
BEST_FITS = table();

attemptBlocks = {};
bestBlocks = {};

attemptCounter = 0;
bestCounter = 0;

%% =========================================================
% 5. AUDIT EACH MONTHLY REFIT
%% =========================================================

for s = 1:nSeries

    fprintf("\nAuditing: %s\n",seriesLabels(s));

    r = R(:,s);

    previousValidModel = [];

    for k = 1:numel(refitIndices)

        j = refitIndices(k);

        t = WINDOW+j;

        idx = (t-WINDOW):(t-1);

        assert(max(idx)<t, ...
            "LOOK-AHEAD FAILURE.");

        train = r(idx);

        sampleVar = var(train,1);
        sampleMean = mean(train);

        bestLogL = -Inf;
        bestModel = [];
        bestInfo = [];
        bestStart = NaN;

        convergedCount = 0;

        %% -------------------------------------------------
        % MULTI-START ESTIMATION
        %% -------------------------------------------------

        for q = 1:nStarts

            alpha0 = STARTS(q,1);
            beta0  = STARTS(q,2);

            % Approximate unconditional-variance-consistent
            % starting constant.
            omega0 = ...
                max( ...
                eps, ...
                sampleVar*(1-alpha0-beta0));

            template = garch( ...
                "GARCHLags",1, ...
                "ARCHLags",1, ...
                "Offset",NaN);

            converged = false;

            logL = NaN;
            exitflag = NaN;

            omega = NaN;
            alpha = NaN;
            beta = NaN;
            persistence = NaN;
            offset = NaN;

            try

                [Mdl,~,logL,info] = estimate( ...
                    template, ...
                    train, ...
                    "Constant0",omega0, ...
                    "ARCH0",alpha0, ...
                    "GARCH0",beta0, ...
                    "Offset0",sampleMean, ...
                    "Display","off");

                exitflag = info.exitflag;

                if exitflag > 0

                    omega = Mdl.Constant;
                    alpha = Mdl.ARCH{1};
                    beta  = Mdl.GARCH{1};
                    offset = Mdl.Offset;

                    persistence = alpha+beta;

                    converged = ...
                        isfinite(logL) && ...
                        omega>0 && ...
                        alpha>=0 && ...
                        beta>=0 && ...
                        persistence<1;

                end

            catch
                % Audit records failure below.
            end

            if converged

                convergedCount = ...
                    convergedCount+1;

                if logL > bestLogL

                    bestLogL = logL;
                    bestModel = Mdl;
                    bestInfo = info;
                    bestStart = q;

                end

            end

            attemptCounter = attemptCounter+1;

            attemptBlocks{attemptCounter,1} = table( ...
                testDates(j), ...
                seriesLabels(s), ...
                q, ...
                alpha0, ...
                beta0, ...
                omega0, ...
                sampleMean, ...
                converged, ...
                exitflag, ...
                logL, ...
                omega, ...
                alpha, ...
                beta, ...
                persistence, ...
                offset, ...
                'VariableNames', ...
                { ...
                'RefitDate', ...
                'Series', ...
                'StartID', ...
                'StartAlpha', ...
                'StartBeta', ...
                'StartOmega', ...
                'StartOffset', ...
                'Converged', ...
                'ExitFlag', ...
                'LogLikelihood', ...
                'Omega', ...
                'ARCHAlpha', ...
                'GARCHBeta', ...
                'Persistence', ...
                'Offset'});

        end

        %% -------------------------------------------------
        % GOVERNANCE DECISION
        %% -------------------------------------------------

        fallbackUsed = false;
        modelSource = "MultiStartMLE";

        if isempty(bestModel)

            if ~isempty(previousValidModel)

                bestModel = previousValidModel;
                fallbackUsed = true;
                modelSource = "PreviousValidGARCH";

            else

                modelSource = "NoValidGARCH";

            end

        else

            previousValidModel = bestModel;

        end

        %% -------------------------------------------------
        % RECORD BEST FIT
        %% -------------------------------------------------

        if ~isempty(bestModel)

            omega = bestModel.Constant;
            alpha = bestModel.ARCH{1};
            beta = bestModel.GARCH{1};
            persistence = alpha+beta;
            offset = bestModel.Offset;

        else

            omega = NaN;
            alpha = NaN;
            beta = NaN;
            persistence = NaN;
            offset = NaN;

        end

        bestCounter = bestCounter+1;

        bestBlocks{bestCounter,1} = table( ...
            testDates(j), ...
            seriesLabels(s), ...
            convergedCount, ...
            nStarts, ...
            bestStart, ...
            bestLogL, ...
            omega, ...
            alpha, ...
            beta, ...
            persistence, ...
            offset, ...
            fallbackUsed, ...
            modelSource, ...
            'VariableNames', ...
            { ...
            'RefitDate', ...
            'Series', ...
            'ConvergedStarts', ...
            'TotalStarts', ...
            'BestStartID', ...
            'BestLogLikelihood', ...
            'Omega', ...
            'ARCHAlpha', ...
            'GARCHBeta', ...
            'Persistence', ...
            'Offset', ...
            'FallbackUsed', ...
            'ModelSource'});

    end

end

ATTEMPTS = vertcat(attemptBlocks{:});
BEST_FITS = vertcat(bestBlocks{:});

%% =========================================================
% 6. CONVERGENCE SUMMARY
%% =========================================================

CONVERGENCE_SUMMARY = table();

summaryBlocks = cell(nSeries,1);

for s = 1:nSeries

    rows = ...
        BEST_FITS(BEST_FITS.Series==seriesLabels(s),:);

    totalRefits = height(rows);

    refitsWithAtLeastOneConvergence = ...
        sum(rows.ConvergedStarts>0);

    fullFailureCount = ...
        sum(rows.ConvergedStarts==0);

    fallbackCount = ...
        sum(rows.FallbackUsed);

    convergenceRate = ...
        refitsWithAtLeastOneConvergence/totalRefits;

    meanSuccessfulStarts = ...
        mean(rows.ConvergedStarts);

    meanPersistence = ...
        mean(rows.Persistence,"omitnan");

    maxPersistence = ...
        max(rows.Persistence,[],"omitnan");

    summaryBlocks{s} = table( ...
        seriesLabels(s), ...
        totalRefits, ...
        refitsWithAtLeastOneConvergence, ...
        fullFailureCount, ...
        fallbackCount, ...
        convergenceRate, ...
        meanSuccessfulStarts, ...
        meanPersistence, ...
        maxPersistence, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'TotalRefits', ...
        'SuccessfulRefits', ...
        'CompleteFailures', ...
        'FallbackCount', ...
        'RefitConvergenceRate', ...
        'MeanConvergedStarts', ...
        'MeanPersistence', ...
        'MaximumPersistence'});

end

CONVERGENCE_SUMMARY = ...
    vertcat(summaryBlocks{:});

%% =========================================================
% 7. STARTING-VALUE SENSITIVITY
%
% Compare parameter dispersion among successful starts for
% each series/date.
%% =========================================================

SENSITIVITY = table();

sensitivityBlocks = {};

counter = 0;

for s = 1:nSeries

    seriesRows = ...
        ATTEMPTS( ...
        ATTEMPTS.Series==seriesLabels(s) & ...
        ATTEMPTS.Converged,:);

    uniqueDates = ...
        unique(seriesRows.RefitDate);

    for d = 1:numel(uniqueDates)

        rows = ...
            seriesRows( ...
            seriesRows.RefitDate==uniqueDates(d),:);

        if isempty(rows)
            continue;
        end

        counter = counter+1;

        sensitivityBlocks{counter,1} = table( ...
            uniqueDates(d), ...
            seriesLabels(s), ...
            height(rows), ...
            range(rows.ARCHAlpha), ...
            range(rows.GARCHBeta), ...
            range(rows.Persistence), ...
            range(rows.LogLikelihood), ...
            'VariableNames', ...
            { ...
            'RefitDate', ...
            'Series', ...
            'ConvergedStarts', ...
            'AlphaRange', ...
            'BetaRange', ...
            'PersistenceRange', ...
            'LogLikelihoodRange'});

    end

end

if ~isempty(sensitivityBlocks)
    SENSITIVITY = vertcat(sensitivityBlocks{:});
end

%% =========================================================
% 8. REPEATED PARAMETER PATTERN AUDIT
%
% Detect values close to the recurring 0.05 / 0.90 pattern.
%% =========================================================

BEST_FITS.Near_005_090 = ...
    abs(BEST_FITS.ARCHAlpha-0.05)<1e-4 & ...
    abs(BEST_FITS.GARCHBeta-0.90)<1e-4;

PATTERN_SUMMARY = table();

patternBlocks = cell(nSeries,1);

for s = 1:nSeries

    rows = ...
        BEST_FITS(BEST_FITS.Series==seriesLabels(s),:);

    valid = ...
        isfinite(rows.ARCHAlpha) & ...
        isfinite(rows.GARCHBeta);

    validRows = rows(valid,:);

    repeatedCount = ...
        sum(validRows.Near_005_090);

    repeatedShare = ...
        repeatedCount/max(1,height(validRows));

    patternBlocks{s} = table( ...
        seriesLabels(s), ...
        height(validRows), ...
        repeatedCount, ...
        repeatedShare, ...
        'VariableNames', ...
        { ...
        'Series', ...
        'ValidFits', ...
        'Near005_090Count', ...
        'Near005_090Share'});

end

PATTERN_SUMMARY = ...
    vertcat(patternBlocks{:});

%% =========================================================
% 9. GOVERNANCE FLAGS
%% =========================================================

AUDIT_SCORECARD = CONVERGENCE_SUMMARY;

AUDIT_SCORECARD.PatternShare = ...
    PATTERN_SUMMARY.Near005_090Share;

AUDIT_SCORECARD.Status = ...
    strings(height(AUDIT_SCORECARD),1);

for i = 1:height(AUDIT_SCORECARD)

    rate = ...
        AUDIT_SCORECARD.RefitConvergenceRate(i);

    fallback = ...
        AUDIT_SCORECARD.FallbackCount(i);

    patternShare = ...
        AUDIT_SCORECARD.PatternShare(i);

    persistence = ...
        AUDIT_SCORECARD.MaximumPersistence(i);

    if rate>=0.95 && ...
       fallback==0 && ...
       patternShare<0.50 && ...
       persistence<0.995

        AUDIT_SCORECARD.Status(i) = ...
            "ROBUST";

    elseif rate>=0.85 && ...
           persistence<0.999

        AUDIT_SCORECARD.Status(i) = ...
            "ACCEPTABLE WITH MONITORING";

    else

        AUDIT_SCORECARD.Status(i) = ...
            "REQUIRES CAUTION";

    end

end

%% =========================================================
% 10. VALIDATION
%% =========================================================

validPersistence = ...
    BEST_FITS.Persistence( ...
    isfinite(BEST_FITS.Persistence));

assert(all(validPersistence>=0));
assert(all(validPersistence<1));

assert(all( ...
    BEST_FITS.ConvergedStarts>=0));

disp(" ");
disp("All GARCH audit constraints VALIDATED.");

%% =========================================================
% 11. DISPLAY RESULTS
%% =========================================================

disp(" ");
disp("======================================================");
disp(" GARCH CONVERGENCE SUMMARY");
disp("======================================================");

disp(CONVERGENCE_SUMMARY);

disp(" ");
disp("======================================================");
disp(" REPEATED PARAMETER PATTERN SUMMARY");
disp("======================================================");

disp(PATTERN_SUMMARY);

disp(" ");
disp("======================================================");
disp(" GARCH MODEL-GOVERNANCE SCORECARD");
disp("======================================================");

disp(AUDIT_SCORECARD);

%% =========================================================
% 12. SAVE OUTPUTS
%% =========================================================

writetable( ...
    ATTEMPTS, ...
    fullfile(resultsFolder, ...
    "GARCH_MultiStart_Attempts.csv"));

writetable( ...
    BEST_FITS, ...
    fullfile(resultsFolder, ...
    "GARCH_MultiStart_Best_Fits.csv"));

writetable( ...
    CONVERGENCE_SUMMARY, ...
    fullfile(resultsFolder, ...
    "GARCH_Convergence_Summary.csv"));

if ~isempty(SENSITIVITY)

    writetable( ...
        SENSITIVITY, ...
        fullfile(resultsFolder, ...
        "GARCH_Starting_Value_Sensitivity.csv"));

end

writetable( ...
    PATTERN_SUMMARY, ...
    fullfile(resultsFolder, ...
    "GARCH_Repeated_Parameter_Audit.csv"));

writetable( ...
    AUDIT_SCORECARD, ...
    fullfile(resultsFolder, ...
    "GARCH_Model_Governance_Scorecard.csv"));

%% =========================================================
% 13. FIGURE 41 - CONVERGENCE RATE
%% =========================================================

fig1 = figure( ...
    'Position',[100 100 1200 680]);

bar( ...
    categorical(CONVERGENCE_SUMMARY.Series), ...
    CONVERGENCE_SUMMARY.RefitConvergenceRate*100);

hold on;

yline(95,'--');

ylim([0 105]);

grid on;

ylabel("Successful Monthly Refits (%)");

title("GARCH Multi-Start Convergence Audit");

subtitle( ...
    "At least one converged solution across six initializations");

xtickangle(30);

hold off;

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "41_GARCH_Convergence_Audit.png"), ...
    'Resolution',300);

%% =========================================================
% 14. FIGURE 42 - PARAMETER PATTERN AUDIT
%% =========================================================

fig2 = figure( ...
    'Position',[100 100 1200 680]);

bar( ...
    categorical(PATTERN_SUMMARY.Series), ...
    PATTERN_SUMMARY.Near005_090Share*100);

grid on;

ylabel("Refits Near (α=0.05, β=0.90) (%)");

title("Repeated GARCH Parameter Pattern Audit");

xtickangle(30);

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "42_GARCH_Parameter_Pattern_Audit.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 07B-R COMPLETE");
disp("======================================================");

fprintf("Series audited:             %d\n",nSeries);
fprintf("Starting values/refit:      %d\n",nStarts);
fprintf("Monthly refits/series:      %d\n",numel(refitIndices));
fprintf("Total optimization attempts:%d\n",height(ATTEMPTS));

totalFailures = ...
    sum(CONVERGENCE_SUMMARY.CompleteFailures);

totalFallbacks = ...
    sum(CONVERGENCE_SUMMARY.FallbackCount);

fprintf("\nComplete multi-start failures: %d\n", ...
    totalFailures);

fprintf("Fallback events:              %d\n", ...
    totalFallbacks);

disp(" ");
disp("MODEL STATUS: GARCH CONVERGENCE AUDIT COMPLETE");

disp(" ");
disp("NEXT:");
disp("If audit is satisfactory -> Phase 07C");
disp("Student-t GARCH + filtered historical simulation.");