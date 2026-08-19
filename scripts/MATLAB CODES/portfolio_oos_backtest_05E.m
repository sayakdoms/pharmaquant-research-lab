clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 05E - ROLLING OUT-OF-SAMPLE PORTFOLIO BACKTEST
%
% Strategies:
% 1. Equal Weight
% 2. Rolling GMV
% 3. Rolling Sample Max-Sharpe
% 4. Rolling Shrinkage Max-Sharpe
% 5. Expanding Sample Max-Sharpe
% 6. Expanding Shrinkage Max-Sharpe
% 7. NIFTY Pharma Benchmark
%
% Methodology:
% - 2-year rolling estimation window
% - expanding-window comparison
% - monthly rebalancing
% - long only
% - 40% maximum weight
% - strict no-look-ahead
% - drift-adjusted turnover
% - transaction-cost sensitivity
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 05E - OUT-OF-SAMPLE PORTFOLIO BACKTEST");
disp("======================================================");

%% =========================================================
% SETTINGS
%% =========================================================

TDAYS = 252;

ROLLING_WINDOW = 504;      % approximately 2 trading years
MAX_WEIGHT     = 0.40;
N_FRONTIER     = 70;

BASE_COST_BPS = 10;
COST_GRID_BPS = [0 10 25];

processedFolder = fullfile("data","processed");
resultsFolder   = "results";
figuresFolder   = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

%% =========================================================
% 1. LOAD PHASE-03 RETURN PANEL
%% =========================================================

RET = readtable( ...
    fullfile(processedFolder, ...
    "pharma_daily_simple_returns.csv"));

RET.Date = datetime(RET.Date);

dates = RET.Date(:);

allVars = string(RET.Properties.VariableNames);

excludeVars = [ ...
    "Date", ...
    "NIFTY50", ...
    "NIFTYPharma", ...
    "RiskFreeAnnualYieldProxy", ...
    "RiskFreeDailyProxy"];

assetVars = ...
    allVars(~ismember(allVars,excludeVars));

assert(~isempty(assetVars), ...
    "FAIL: No portfolio assets detected.");

R = RET{:,cellstr(assetVars)};

assetNames = assetVars(:);

assetLabels = assetNames;
assetLabels(assetNames=="SunPharma") = "Sun Pharma";
assetLabels(assetNames=="DrReddys")  = "Dr Reddy's";

benchmarkR = RET.NIFTYPharma(:);
rfDaily    = RET.RiskFreeDailyProxy(:);
rfAnnual   = RET.RiskFreeAnnualYieldProxy(:)/100;

nObs    = size(R,1);
nAssets = size(R,2);

assert(all(isfinite(R),"all"), ...
    "FAIL: Non-finite asset returns.");

assert(numel(dates)==nObs && ...
       numel(benchmarkR)==nObs && ...
       numel(rfDaily)==nObs, ...
       "FAIL: Backtest series dimension mismatch.");

assert(MAX_WEIGHT*nAssets >= 1-1e-12, ...
    "FAIL: Position constraint infeasible.");

assert(nObs > ROLLING_WINDOW, ...
    "FAIL: Insufficient data for rolling backtest.");

fprintf("\nAssets:              %d\n",nAssets);
fprintf("Total observations:  %d\n",nObs);
fprintf("Rolling window:       %d trading days\n",ROLLING_WINDOW);
fprintf("Maximum position:     %.0f %%\n",MAX_WEIGHT*100);
fprintf("Baseline cost:        %d bps\n",BASE_COST_BPS);

%% =========================================================
% 2. OPTIMIZER CHECK
%% =========================================================

assert(exist("quadprog","file")==2, ...
    "FAIL: Optimization Toolbox / quadprog required.");

options = optimoptions( ...
    "quadprog", ...
    "Display","off");

disp("Exact quadratic-programming engine available.");

%% =========================================================
% 3. DEFINE STRICT OUT-OF-SAMPLE PERIOD
%% =========================================================

oosStart = ROLLING_WINDOW + 1;

%% First OOS observation is forcibly a rebalance.
% Thereafter rebalance on first trading observation
% of every new calendar month.

rebalanceFlag = false(nObs,1);

rebalanceFlag(oosStart) = true;

for t = oosStart+1:nObs

    if month(dates(t)) ~= month(dates(t-1)) || ...
       year(dates(t))  ~= year(dates(t-1))

        rebalanceFlag(t) = true;

    end

end

rebalanceRows = find(rebalanceFlag);

nRebalances = numel(rebalanceRows);

fprintf("\nOOS start:           %s\n", ...
    string(dates(oosStart)));

fprintf("OOS end:             %s\n", ...
    string(dates(end)));

fprintf("Monthly rebalances:  %d\n", ...
    nRebalances);

%% =========================================================
% 4. STRATEGY DEFINITIONS
%% =========================================================

strategyKeys = [ ...
    "EqualWeight"
    "RollingGMV"
    "RollingSampleMaxSharpe"
    "RollingShrinkageMaxSharpe"
    "ExpandingSampleMaxSharpe"
    "ExpandingShrinkageMaxSharpe"];

strategyLabels = [ ...
    "Equal Weight"
    "Rolling GMV"
    "Rolling Sample Max Sharpe"
    "Rolling Shrinkage Max Sharpe"
    "Expanding Sample Max Sharpe"
    "Expanding Shrinkage Max Sharpe"];

nStrategies = numel(strategyKeys);

weightsCell = cell(nStrategies,1);

for s = 1:nStrategies
    weightsCell{s} = NaN(nRebalances,nAssets);
end

%% Equal-weight targets

weightsCell{1}(:,:) = ...
    repmat(ones(1,nAssets)/nAssets,nRebalances,1);

%% =========================================================
% 5. WALK-FORWARD PARAMETER ESTIMATION
%
% CRITICAL:
% For rebalance at observation t:
%
% rolling information = t-504 ... t-1
% expanding information = 1 ... t-1
%
% Observation t itself is NEVER used for estimation.
%% =========================================================

disp(" ");
disp("Building no-look-ahead rebalance portfolios...");

shrinkageHistoryRolling   = NaN(nRebalances,1);
shrinkageHistoryExpanding = NaN(nRebalances,1);

for k = 1:nRebalances

    t = rebalanceRows(k);

    %% ------------------------------------------------------
    % ROLLING INFORMATION SET
    %% ------------------------------------------------------

    idxRolling = ...
        (t-ROLLING_WINDOW):(t-1);

    assert(max(idxRolling)<t, ...
        "LOOK-AHEAD FAILURE: rolling window.");

    Rroll = R(idxRolling,:);

    muRoll = ...
        mean(Rroll,1)'*TDAYS;

    rfRoll = ...
        mean(rfAnnual(idxRolling),"omitnan");

    SigmaRoll = ...
        stabilizeCovariance( ...
        cov(Rroll)*TDAYS);

    [SigmaRollShrink,lambdaRoll] = ...
        shrinkCovariance(Rroll,TDAYS);

    shrinkageHistoryRolling(k) = lambdaRoll;

    %% Rolling GMV

    weightsCell{2}(k,:) = ...
        constrainedGMV( ...
        SigmaRoll,MAX_WEIGHT,options)';

    %% Rolling Sample Max-Sharpe

    weightsCell{3}(k,:) = ...
        constrainedTangency( ...
        muRoll,SigmaRoll,rfRoll, ...
        MAX_WEIGHT,options,N_FRONTIER)';

    %% Rolling Shrinkage Max-Sharpe

    weightsCell{4}(k,:) = ...
        constrainedTangency( ...
        muRoll,SigmaRollShrink,rfRoll, ...
        MAX_WEIGHT,options,N_FRONTIER)';

    %% ------------------------------------------------------
    % EXPANDING INFORMATION SET
    %% ------------------------------------------------------

    idxExpanding = 1:(t-1);

    assert(max(idxExpanding)<t, ...
        "LOOK-AHEAD FAILURE: expanding window.");

    Rexpand = R(idxExpanding,:);

    muExpand = ...
        mean(Rexpand,1)'*TDAYS;

    rfExpand = ...
        mean(rfAnnual(idxExpanding),"omitnan");

    SigmaExpand = ...
        stabilizeCovariance( ...
        cov(Rexpand)*TDAYS);

    [SigmaExpandShrink,lambdaExpand] = ...
        shrinkCovariance(Rexpand,TDAYS);

    shrinkageHistoryExpanding(k) = lambdaExpand;

    %% Expanding Sample Max-Sharpe

    weightsCell{5}(k,:) = ...
        constrainedTangency( ...
        muExpand,SigmaExpand,rfExpand, ...
        MAX_WEIGHT,options,N_FRONTIER)';

    %% Expanding Shrinkage Max-Sharpe

    weightsCell{6}(k,:) = ...
        constrainedTangency( ...
        muExpand,SigmaExpandShrink,rfExpand, ...
        MAX_WEIGHT,options,N_FRONTIER)';

    fprintf( ...
        "Rebalance %2d/%2d | %s\n", ...
        k,nRebalances,string(dates(t)));

end

%% =========================================================
% 6. VALIDATE EVERY REBALANCE WEIGHT
%% =========================================================

for s = 1:nStrategies

    validateWeights( ...
        weightsCell{s}, ...
        MAX_WEIGHT);

end

disp("All walk-forward portfolio weights VALIDATED.");

%% =========================================================
% 7. BASELINE BACKTEST — 10 BPS
%% =========================================================

baselineCost = BASE_COST_BPS/10000;

oosDates = dates(oosStart:end);

nOOS = numel(oosDates);

strategyReturns = ...
    NaN(nOOS,nStrategies);

strategyTurnover = ...
    NaN(nOOS,nStrategies);

for s = 1:nStrategies

    [netR,turnover] = runBacktest( ...
        R, ...
        oosStart, ...
        rebalanceRows, ...
        weightsCell{s}, ...
        baselineCost);

    strategyReturns(:,s) = netR;
    strategyTurnover(:,s) = turnover;

end

benchmarkOOS = ...
    benchmarkR(oosStart:end);

rfOOS = ...
    rfDaily(oosStart:end);

assert(all(isfinite(strategyReturns),"all"), ...
    "FAIL: Non-finite OOS strategy return.");

%% =========================================================
% 8. BASELINE PERFORMANCE SUMMARY
%% =========================================================

SUMMARY = table();

for s = 1:nStrategies

    r = strategyReturns(:,s);

    metrics = backtestMetrics( ...
        r, ...
        benchmarkOOS, ...
        rfOOS, ...
        oosDates, ...
        strategyTurnover(:,s));

    %% Gross version for transaction-cost drag

    grossR = runBacktest( ...
        R, ...
        oosStart, ...
        rebalanceRows, ...
        weightsCell{s}, ...
        0);

    grossWealth = prod(1+grossR);
    netWealth   = prod(1+r);

    costDrag = ...
        1 - netWealth/grossWealth;

    SUMMARY = appendSummary( ...
        SUMMARY, ...
        strategyLabels(s), ...
        metrics, ...
        netWealth, ...
        costDrag);

end

%% NIFTY Pharmacy benchmark

zeroTurnover = zeros(nOOS,1);

bmMetrics = backtestMetrics( ...
    benchmarkOOS, ...
    benchmarkOOS, ...
    rfOOS, ...
    oosDates, ...
    zeroTurnover);

SUMMARY = appendSummary( ...
    SUMMARY, ...
    "NIFTY Pharma Benchmark", ...
    bmMetrics, ...
    prod(1+benchmarkOOS), ...
    0);

disp(" ");
disp("======================================================");
disp(" OUT-OF-SAMPLE PERFORMANCE SUMMARY");
disp("======================================================");

disp(SUMMARY);

%% =========================================================
% 9. TRANSACTION-COST SENSITIVITY
%
% Build result rows in a cell array and concatenate once.
%% =========================================================

nCostRows = ...
    numel(COST_GRID_BPS) * nStrategies;

costBlocks = cell(nCostRows,1);

rowCounter = 0;

for c = 1:numel(COST_GRID_BPS)

    bps = COST_GRID_BPS(c);

    costRate = bps/10000;

    for s = 1:nStrategies

        [r,turn] = runBacktest( ...
            R, ...
            oosStart, ...
            rebalanceRows, ...
            weightsCell{s}, ...
            costRate);

        m = backtestMetrics( ...
            r, ...
            benchmarkOOS, ...
            rfOOS, ...
            oosDates, ...
            turn);

        rowCounter = rowCounter + 1;

        costBlocks{rowCounter} = table( ...
            strategyLabels(s), ...
            bps, ...
            m.CAGR, ...
            m.Volatility, ...
            m.Sharpe, ...
            m.Sortino, ...
            m.MaxDrawdown, ...
            prod(1+r), ...
            m.CumulativeTurnover, ...
            'VariableNames', ...
            { ...
            'Strategy', ...
            'TransactionCostBps', ...
            'CAGR', ...
            'Volatility', ...
            'SharpeRatio', ...
            'SortinoRatio', ...
            'MaximumDrawdown', ...
            'TerminalWealth', ...
            'CumulativeTurnover'});

    end

end

COST_RESULTS = ...
    vertcat(costBlocks{:});
%% =========================================================
% 10. REBALANCE WEIGHT HISTORY
%
% Build blocks first, concatenate once for efficiency.
%% =========================================================

historyBlocks = cell(nStrategies,1);

for s = 1:nStrategies

    WT = array2table( ...
        weightsCell{s}, ...
        'VariableNames', ...
        cellstr(assetNames));

    prefix = table( ...
        dates(rebalanceRows), ...
        repmat(strategyLabels(s),nRebalances,1), ...
        'VariableNames', ...
        {'Date','Strategy'});

    historyBlocks{s} = ...
        [prefix WT];

end

REBALANCE_HISTORY = ...
    vertcat(historyBlocks{:});
%% =========================================================
% 11. DAILY OOS RETURN PANEL
%% =========================================================

returnNames = ...
    matlab.lang.makeValidName(strategyKeys);

STRATEGY_TABLE = ...
    array2table( ...
    strategyReturns, ...
    'VariableNames', ...
    cellstr(returnNames));

DAILY_OOS = [ ...
    table( ...
        oosDates, ...
        benchmarkOOS, ...
        rfOOS, ...
        'VariableNames', ...
        {'Date','NIFTYPharma','RiskFreeDaily'}), ...
    STRATEGY_TABLE];

%% =========================================================
% 12. TURNOVER SUMMARY
%% =========================================================

yearsOOS = ...
    days(oosDates(end)-oosDates(1))/365.25;

if yearsOOS<=0
    yearsOOS = nOOS/TDAYS;
end

Strategy = strategyLabels;

CumulativeTurnover = ...
    sum(strategyTurnover,1)';

AnnualizedTurnover = ...
    CumulativeTurnover/yearsOOS;

AverageRebalanceTurnover = ...
    zeros(nStrategies,1);

for s = 1:nStrategies

    x = strategyTurnover(:,s);
    x = x(x>0);

    if isempty(x)
        AverageRebalanceTurnover(s) = 0;
    else
        AverageRebalanceTurnover(s) = mean(x);
    end

end

TURNOVER_SUMMARY = table( ...
    Strategy, ...
    CumulativeTurnover, ...
    AnnualizedTurnover, ...
    AverageRebalanceTurnover);

%% =========================================================
% 13. MODEL DIAGNOSTICS
%% =========================================================

DIAGNOSTICS = table( ...
    ROLLING_WINDOW, ...
    MAX_WEIGHT, ...
    nRebalances, ...
    mean(shrinkageHistoryRolling), ...
    mean(shrinkageHistoryExpanding), ...
    min(shrinkageHistoryRolling), ...
    max(shrinkageHistoryRolling), ...
    BASE_COST_BPS, ...
    'VariableNames', ...
    { ...
    'RollingWindowDays', ...
    'MaximumWeight', ...
    'Rebalances', ...
    'MeanRollingShrinkage', ...
    'MeanExpandingShrinkage', ...
    'MinRollingShrinkage', ...
    'MaxRollingShrinkage', ...
    'BaselineTransactionCostBps'});

%% =========================================================
% 14. SAVE RESULTS
%% =========================================================

writetable( ...
    SUMMARY, ...
    fullfile(resultsFolder, ...
    "OOS_Backtest_Performance_Summary.csv"));

writetable( ...
    COST_RESULTS, ...
    fullfile(resultsFolder, ...
    "OOS_Transaction_Cost_Sensitivity.csv"));

writetable( ...
    TURNOVER_SUMMARY, ...
    fullfile(resultsFolder, ...
    "OOS_Turnover_Summary.csv"));

writetable( ...
    REBALANCE_HISTORY, ...
    fullfile(resultsFolder, ...
    "OOS_Rebalance_Weight_History.csv"));

writetable( ...
    DAILY_OOS, ...
    fullfile(resultsFolder, ...
    "OOS_Daily_Returns.csv"));

writetable( ...
    DIAGNOSTICS, ...
    fullfile(resultsFolder, ...
    "OOS_Backtest_Diagnostics.csv"));

disp("All Phase-05E outputs saved.");

%% =========================================================
% 15. FIGURE 23 — OOS CUMULATIVE WEALTH
%% =========================================================

wealth = ...
    cumprod(1+strategyReturns,1);

benchmarkWealth = ...
    cumprod(1+benchmarkOOS);

fig1 = figure( ...
    'Position',[80 60 1350 760]);

plot( ...
    oosDates, ...
    wealth, ...
    'LineWidth',1.45);

hold on;

plot( ...
    oosDates, ...
    benchmarkWealth, ...
    '--', ...
    'LineWidth',2.0);

grid on;

xlabel("Date");
ylabel("₹1 Initial Wealth");

title("Strict Out-of-Sample Portfolio Performance");

subtitle( ...
    "Monthly Rebalancing | 40% Cap | 10 bps Trading Cost");

legend( ...
    [strategyLabels;"NIFTY Pharma"], ...
    'Location','best');

hold off;

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "23_OOS_Cumulative_Wealth.png"), ...
    'Resolution',300);

%% =========================================================
% 16. FIGURE 24 — OOS DRAWDOWNS
%% =========================================================

allReturns = ...
    [strategyReturns benchmarkOOS];

allLabels = ...
    [strategyLabels;"NIFTY Pharma"];

drawdownMatrix = ...
    NaN(nOOS,nStrategies+1);

for s = 1:nStrategies+1

    W = cumprod(1+allReturns(:,s));

    peak = cummax(W);

    drawdownMatrix(:,s) = ...
        W./peak - 1;

end

fig2 = figure( ...
    'Position',[80 60 1350 760]);

plot( ...
    oosDates, ...
    drawdownMatrix*100, ...
    'LineWidth',1.3);

grid on;

xlabel("Date");
ylabel("Drawdown (%)");

title("Out-of-Sample Drawdown Comparison");

legend( ...
    allLabels, ...
    'Location','best');

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "24_OOS_Drawdown_Comparison.png"), ...
    'Resolution',300);

%% =========================================================
% 17. FIGURE 25 — ROLLING SHRINKAGE ALLOCATION HISTORY
%% =========================================================

Wrobust = weightsCell{4};

fig3 = figure( ...
    'Position',[100 100 1250 700]);

area( ...
    dates(rebalanceRows), ...
    Wrobust);

ylim([0 1]);

grid on;

xlabel("Rebalance Date");
ylabel("Portfolio Weight");

title("Rolling Shrinkage Max-Sharpe Allocation History");

subtitle( ...
    "Only information available before each date is used");

legend( ...
    assetLabels, ...
    'Location','best');

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "25_OOS_Robust_Allocation_History.png"), ...
    'Resolution',300);

%% =========================================================
% 18. FIGURE 26 — TRANSACTION COST SENSITIVITY
%% =========================================================

fig4 = figure( ...
    'Position',[100 100 1200 700]);

hold on;

for s = 1:nStrategies

    rows = COST_RESULTS( ...
        COST_RESULTS.Strategy==strategyLabels(s),:);

    plot( ...
        rows.TransactionCostBps, ...
        rows.TerminalWealth, ...
        '-o', ...
        'LineWidth',1.6);

end

grid on;

xlabel("Transaction Cost (bps per unit turnover)");
ylabel("Terminal Wealth from ₹1");

title("Transaction-Cost Sensitivity");

legend( ...
    strategyLabels, ...
    'Location','best');

hold off;

exportgraphics( ...
    fig4, ...
    fullfile(figuresFolder, ...
    "26_OOS_Transaction_Cost_Sensitivity.png"), ...
    'Resolution',300);

%% =========================================================
% 19. FIGURE 27 — TURNOVER COMPARISON
%% =========================================================

fig5 = figure( ...
    'Position',[100 100 1100 650]);

bar( ...
    categorical(strategyLabels), ...
    AnnualizedTurnover);

grid on;

ylabel("Annualized One-Way Turnover");

title("Out-of-Sample Portfolio Turnover");

xtickangle(25);

exportgraphics( ...
    fig5, ...
    fullfile(figuresFolder, ...
    "27_OOS_Turnover_Comparison.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 05E COMPLETE");
disp("======================================================");

fprintf("OOS observations:        %d\n",nOOS);
fprintf("Monthly rebalances:      %d\n",nRebalances);
fprintf("Baseline trading cost:   %d bps\n",BASE_COST_BPS);
fprintf("Position limit:          %.0f %%\n",MAX_WEIGHT*100);

disp(" ");
disp("STRICT NO-LOOK-AHEAD STATUS: PASSED");

disp(" ");
disp("MODEL STATUS: WALK-FORWARD BACKTEST COMPLETE");

disp(" ");
disp("NEXT:");
disp("Phase 06 - Portfolio Risk Engine: VaR, Expected Shortfall,");
disp("stress testing and VaR backtesting.");

%% =========================================================
% LOCAL FUNCTION — SHRINKAGE COVARIANCE
%% =========================================================

function [SigmaShrink,lambda] = ...
    shrinkCovariance(R,tdays)

    dailyCov = cov(R);

    target = diag(diag(dailyCov));

    offDiagonal = ...
        dailyCov-target;

    totalMagnitude = ...
        norm(dailyCov,"fro");

    if totalMagnitude>0

        lambda = min( ...
            0.50, ...
            max( ...
            0.05, ...
            norm(offDiagonal,"fro") / ...
            totalMagnitude));

    else

        lambda = 0.25;

    end

    shrinkDaily = ...
        (1-lambda)*dailyCov + ...
        lambda*target;

    SigmaShrink = ...
        stabilizeCovariance( ...
        shrinkDaily*tdays);

end

%% =========================================================
% LOCAL FUNCTION — COVARIANCE STABILIZATION
%% =========================================================

function S = stabilizeCovariance(S)

    S = (S+S')/2;

    if min(eig(S))<=1e-10

        ridge = max( ...
            1e-8, ...
            1e-6*mean(diag(S)));

        S = S + ridge*eye(size(S));

    end

    assert(all(eig(S)>0), ...
        "Covariance stabilization failed.");

end

%% =========================================================
% LOCAL FUNCTION — CONSTRAINED GMV
%% =========================================================

function w = constrainedGMV( ...
    Sigma,maxWeight,options)

    n = size(Sigma,1);

    [w,~,flag] = quadprog( ...
        2*Sigma, ...
        zeros(n,1), ...
        [],[], ...
        ones(1,n),1, ...
        zeros(n,1), ...
        maxWeight*ones(n,1), ...
        [], ...
        options);

    assert(flag>0 && ~isempty(w), ...
        "GMV optimization failed.");

    w(abs(w)<1e-12)=0;

    assert(abs(sum(w)-1)<1e-7, ...
        "GMV budget constraint failed.");

end

%% =========================================================
% LOCAL FUNCTION — CONSTRAINED MAX-SHARPE
%% =========================================================

function bestW = constrainedTangency( ...
    mu,Sigma,rf,maxWeight,options,nFrontier)

    mu = mu(:);

    n = numel(mu);

    wMin = extremePortfolio( ...
        mu,maxWeight,false);

    wMax = extremePortfolio( ...
        mu,maxWeight,true);

    rMin = wMin'*mu;
    rMax = wMax'*mu;

    %% Degenerate feasible set

    if abs(rMax-rMin)<1e-10
        bestW = wMin;
        return;
    end

    targets = ...
        linspace(rMin,rMax,nFrontier);

    bestSharpe = -Inf;
    bestW = [];

    for i = 1:numel(targets)

        Aeq = [ ...
            ones(1,n);
            mu'];

        beq = [ ...
            1;
            targets(i)];

        [w,~,flag] = quadprog( ...
            2*Sigma, ...
            zeros(n,1), ...
            [],[], ...
            Aeq,beq, ...
            zeros(n,1), ...
            maxWeight*ones(n,1), ...
            [], ...
            options);

        if flag<=0 || isempty(w)
            continue;
        end

        vol = sqrt(w'*Sigma*w);

        if ~isfinite(vol) || vol<=0
            continue;
        end

        ret = w'*mu;

        sharpe = ...
            (ret-rf)/vol;

        if sharpe>bestSharpe

            bestSharpe = sharpe;
            bestW = w;

        end

    end

    %% Defensive feasible fallback

    if isempty(bestW)

        candidateW = [wMin wMax];

        sharpe = NaN(2,1);

        for j = 1:2

            ret = candidateW(:,j)'*mu;

            vol = sqrt( ...
                candidateW(:,j)'*Sigma* ...
                candidateW(:,j));

            sharpe(j) = ...
                (ret-rf)/vol;

        end

        [~,j] = max(sharpe);

        bestW = candidateW(:,j);

    end

    bestW(abs(bestW)<1e-12)=0;

    assert(abs(sum(bestW)-1)<1e-7, ...
        "Max-Sharpe budget constraint failed.");

    assert(all(bestW>=-1e-8), ...
        "Negative Max-Sharpe weight.");

    assert(all(bestW<=maxWeight+1e-7), ...
        "Max-Sharpe position limit failed.");

end

%% =========================================================
% LOCAL FUNCTION — EXTREME FEASIBLE PORTFOLIO
%% =========================================================

function w = ...
    extremePortfolio(mu,maxWeight,maximizeReturn)

    mu = mu(:);

    n = numel(mu);

    assert(maxWeight*n>=1-1e-12, ...
        "Infeasible maximum-weight constraint.");

    w = zeros(n,1);

    if maximizeReturn
        [~,order] = sort(mu,'descend');
    else
        [~,order] = sort(mu,'ascend');
    end

    remaining = 1;

    for i = 1:n

        allocation = ...
            min(maxWeight,remaining);

        w(order(i)) = allocation;

        remaining = ...
            remaining-allocation;

        if remaining<=1e-12
            break;
        end

    end

    assert(abs(sum(w)-1)<1e-10, ...
        "Extreme portfolio construction failed.");

end

%% =========================================================
% LOCAL FUNCTION — DAILY DRIFT-AWARE BACKTEST
%% =========================================================

function [netReturns,turnoverSeries] = ...
    runBacktest( ...
    R,startIndex,rebalanceRows,targetWeights,costRate)

    nObs = size(R,1);

    nOOS = nObs-startIndex+1;

    netReturns = zeros(nOOS,1);
    turnoverSeries = zeros(nOOS,1);

    currentW = [];

    rebalanceCounter = 1;

    for t = startIndex:nObs

        outIndex = ...
            t-startIndex+1;

        %% Rebalance at beginning of trading day

        if rebalanceCounter<=numel(rebalanceRows) && ...
           t==rebalanceRows(rebalanceCounter)

            targetW = ...
                targetWeights(rebalanceCounter,:)';

            if isempty(currentW)

                % Initial establishment of portfolio
                turnover = 1;

            else

                % One-way turnover
                turnover = ...
                    0.5*sum(abs(targetW-currentW));

            end

            currentW = targetW;

            rebalanceCounter = ...
                rebalanceCounter+1;

        else

            turnover = 0;

        end

        %% Today's future return occurs AFTER weights chosen

        dailyAssetReturn = ...
            R(t,:)';

        grossReturn = ...
            currentW'*dailyAssetReturn;

        %% Transaction cost applied at start of day

        tradingCost = ...
            costRate*turnover;

        netReturn = ...
            (1-tradingCost)*(1+grossReturn)-1;

        netReturns(outIndex) = netReturn;

        turnoverSeries(outIndex) = turnover;

        %% Drift weights after market movement

        denominator = ...
            1+grossReturn;

        assert(denominator>0, ...
            "Portfolio wealth became non-positive.");

        currentW = ...
            currentW .* ...
            (1+dailyAssetReturn) ./ ...
            denominator;

    end

end

%% =========================================================
% LOCAL FUNCTION — PERFORMANCE METRICS
%% =========================================================

function M = backtestMetrics( ...
    r,benchmark,rfDaily,dates,turnover)

    r = r(:);
    benchmark = benchmark(:);
    rfDaily = rfDaily(:);

    tdays = 252;

    wealth = cumprod(1+r);

    years = ...
        days(dates(end)-dates(1))/365.25;

    if years<=0
        years = numel(r)/tdays;
    end

    CAGR = ...
        wealth(end)^(1/years)-1;

    volatility = ...
        std(r)*sqrt(tdays);

    excess = ...
        r-rfDaily;

    sharpe = ...
        mean(excess)*tdays / volatility;

    downside = ...
        min(excess,0);

    downsideDev = ...
        sqrt(mean(downside.^2))*sqrt(tdays);

    if downsideDev>0
        sortino = ...
            mean(excess)*tdays/downsideDev;
    else
        sortino = NaN;
    end

    runningPeak = ...
        cummax(wealth);

    DD = ...
        wealth./runningPeak - 1;

    maxDD = ...
        min(DD);

    hitRate = ...
        mean(r>benchmark);

    cumulativeTurnover = ...
        sum(turnover);

    annualTurnover = ...
        cumulativeTurnover/years;

    M = struct;

    M.CAGR = CAGR;
    M.Volatility = volatility;
    M.Sharpe = sharpe;
    M.Sortino = sortino;
    M.MaxDrawdown = maxDD;
    M.HitRateVsBenchmark = hitRate;
    M.CumulativeTurnover = cumulativeTurnover;
    M.AnnualizedTurnover = annualTurnover;

end

%% =========================================================
% LOCAL FUNCTION — APPEND SUMMARY
%% =========================================================

function T = appendSummary( ...
    T,strategy,M,terminalWealth,costDrag)

    newRow = table( ...
        string(strategy), ...
        M.CAGR, ...
        M.Volatility, ...
        M.Sharpe, ...
        M.Sortino, ...
        M.MaxDrawdown, ...
        M.HitRateVsBenchmark, ...
        M.CumulativeTurnover, ...
        M.AnnualizedTurnover, ...
        terminalWealth, ...
        costDrag, ...
        'VariableNames', ...
        { ...
        'Strategy', ...
        'CAGR', ...
        'Volatility', ...
        'SharpeRatio', ...
        'SortinoRatio', ...
        'MaximumDrawdown', ...
        'DailyHitRateVsNIFTYPharma', ...
        'CumulativeTurnover', ...
        'AnnualizedTurnover', ...
        'TerminalWealth', ...
        'TransactionCostDrag'});

    if isempty(T)
        T = newRow;
    else
        T = [T;newRow];
    end

end

%% =========================================================
% LOCAL FUNCTION — WEIGHT VALIDATION
%% =========================================================

function validateWeights(W,maxWeight)

    assert(all(isfinite(W),"all"), ...
        "Non-finite target weight.");

    assert(all(abs(sum(W,2)-1)<1e-7), ...
        "Target portfolio does not sum to one.");

    assert(all(W>=-1e-8,"all"), ...
        "Negative target weight.");

    assert(all(W<=maxWeight+1e-7,"all"), ...
        "Target weight exceeds maximum position.");

end