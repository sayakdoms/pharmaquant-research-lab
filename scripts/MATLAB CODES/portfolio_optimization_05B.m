clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 05B - PRACTICAL CONSTRAINED PORTFOLIO OPTIMIZATION
%
% Investment mandate:
%   Fully invested
%   Long only
%   Maximum 40% per asset
%
% Builds:
%   Constrained GMV
%   Constrained efficient frontier
%   Constrained maximum-Sharpe portfolio
%   Equal-weight benchmark
%   Concentration diagnostics
%   Comparison with Phase 05A unconstrained portfolios
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 05B - CONSTRAINED PORTFOLIO OPTIMIZATION");
disp("======================================================");

%% SETTINGS

TDAYS      = 252;
MAX_WEIGHT = 0.40;
N_FRONTIER = 120;
N_MC       = 150000;

processedFolder = fullfile("data","processed");
resultsFolder   = "results";
figuresFolder   = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

rng(42);

%% =========================================================
% 1. LOAD RETURN PANEL
%% =========================================================

RET = readtable( ...
    fullfile(processedFolder, ...
    "pharma_daily_simple_returns.csv"));

RET.Date = datetime(RET.Date);

vars = string(RET.Properties.VariableNames);

exclude = [ ...
    "Date", ...
    "NIFTY50", ...
    "NIFTYPharma", ...
    "RiskFreeAnnualYieldProxy", ...
    "RiskFreeDailyProxy"];

assetVars = vars(~ismember(vars,exclude));

assert(~isempty(assetVars), ...
    "No portfolio assets detected.");

R = RET{:,cellstr(assetVars)};

assetNames = assetVars(:);

assetLabels = assetNames;
assetLabels(assetNames=="SunPharma") = "Sun Pharma";
assetLabels(assetNames=="DrReddys")  = "Dr Reddy's";

nAssets = size(R,2);

assert(MAX_WEIGHT*nAssets >= 1, ...
    "MAX_WEIGHT makes a fully invested portfolio impossible.");

assert(all(isfinite(R),"all"), ...
    "Non-finite returns detected.");

fprintf("\nAssets detected: %d\n",nAssets);
fprintf("Observations:    %d\n",size(R,1));

%% =========================================================
% 2. MODEL INPUTS
%% =========================================================

mu = mean(R,1)' * TDAYS;

Sigma = cov(R) * TDAYS;
Sigma = (Sigma + Sigma')/2;

%% Numerical protection

if min(eig(Sigma)) <= 1e-10
    Sigma = Sigma + ...
        1e-6*mean(diag(Sigma))*eye(nAssets);
end

assert(all(eig(Sigma)>0), ...
    "Covariance matrix is not positive definite.");

rf = mean( ...
    RET.RiskFreeAnnualYieldProxy/100, ...
    "omitnan");

fprintf("Temporary RF proxy: %.3f %%\n",rf*100);
fprintf("Maximum asset weight: %.0f %%\n",MAX_WEIGHT*100);

%% =========================================================
% 3. CONSTRAINTS
%% =========================================================

lb = zeros(nAssets,1);
ub = MAX_WEIGHT*ones(nAssets,1);

AeqBudget = ones(1,nAssets);
beqBudget = 1;

hasQuadprog = ...
    exist("quadprog","file")==2;

if hasQuadprog
    disp("Exact quadratic-programming engine available.");
else
    disp("Optimization Toolbox not detected.");
    disp("Monte-Carlo constrained fallback will be used.");
end

%% =========================================================
% 4. GENERATE FEASIBLE MONTE-CARLO UNIVERSE
%
% Used for validation AND as fallback.
%% =========================================================

disp("Generating feasible constrained portfolio universe...");

Wmc = zeros(N_MC,nAssets);

count = 0;
batchSize = 50000;

while count < N_MC

    raw = -log(rand(batchSize,nAssets));
    candidate = raw ./ sum(raw,2);

    valid = ...
        all(candidate <= MAX_WEIGHT + 1e-12,2);

    candidate = candidate(valid,:);

    take = min( ...
        size(candidate,1), ...
        N_MC-count);

    if take > 0
        Wmc(count+1:count+take,:) = ...
            candidate(1:take,:);

        count = count + take;
    end

end

mcReturn = Wmc*mu;

mcVariance = ...
    sum((Wmc*Sigma).*Wmc,2);

mcVol = sqrt(mcVariance);

mcSharpe = ...
    (mcReturn-rf)./mcVol;

disp("Feasible Monte-Carlo universe generated.");

%% =========================================================
% 5. CONSTRAINED GLOBAL MINIMUM VARIANCE
%% =========================================================

if hasQuadprog

    options = optimoptions( ...
        "quadprog", ...
        "Display","off");

    [wGMV,~,exitflagGMV] = quadprog( ...
        2*Sigma, ...
        zeros(nAssets,1), ...
        [],[], ...
        AeqBudget,beqBudget, ...
        lb,ub, ...
        [], ...
        options);

    assert(exitflagGMV > 0, ...
        "Exact constrained GMV optimization failed.");

else

    [~,iGMV] = min(mcVol);
    wGMV = Wmc(iGMV,:)';

end

gmvReturn = wGMV'*mu;
gmvVol    = sqrt(wGMV'*Sigma*wGMV);
gmvSharpe = (gmvReturn-rf)/gmvVol;

%% =========================================================
% 6. CONSTRAINED EFFICIENT FRONTIER
%% =========================================================

if hasQuadprog

    %% Determine feasible return range

    [~,iMinMu] = min(mcReturn);
    [~,iMaxMu] = max(mcReturn);

    minTarget = mcReturn(iMinMu);
    maxTarget = mcReturn(iMaxMu);

    targets = linspace( ...
        minTarget,maxTarget,N_FRONTIER)';

    frontierW   = NaN(N_FRONTIER,nAssets);
    frontierVol = NaN(N_FRONTIER,1);

    for i = 1:N_FRONTIER

        target = targets(i);

        Aeq = [ ...
            ones(1,nAssets);
            mu'];

        beq = [ ...
            1;
            target];

        [w,~,flag] = quadprog( ...
            2*Sigma, ...
            zeros(nAssets,1), ...
            [],[], ...
            Aeq,beq, ...
            lb,ub, ...
            [], ...
            options);

        if flag > 0

            frontierW(i,:) = w';

            frontierVol(i) = ...
                sqrt(w'*Sigma*w);

        end

    end

    feasible = ...
        all(isfinite(frontierW),2) & ...
        isfinite(frontierVol);

    frontierW   = frontierW(feasible,:);
    frontierVol = frontierVol(feasible);
    targets     = targets(feasible);

else

    %% Approximate frontier using return bins

    edges = linspace( ...
        min(mcReturn), ...
        max(mcReturn), ...
        N_FRONTIER+1);

    frontierW   = [];
    frontierVol = [];
    targets     = [];

    for i = 1:N_FRONTIER

        idx = ...
            mcReturn >= edges(i) & ...
            mcReturn < edges(i+1);

        if any(idx)

            localIndices = find(idx);

            [~,k] = min(mcVol(idx));

            selected = localIndices(k);

            frontierW(end+1,:) = ...
                Wmc(selected,:); %#ok<SAGROW>

            frontierVol(end+1,1) = ...
                mcVol(selected); %#ok<SAGROW>

            targets(end+1,1) = ...
                mcReturn(selected); %#ok<SAGROW>

        end

    end

end

assert(~isempty(frontierVol), ...
    "No constrained efficient frontier generated.");

%% =========================================================
% 7. CONSTRAINED MAXIMUM-SHARPE PORTFOLIO
%
% Select maximum Sharpe point from constrained frontier.
%% =========================================================

frontierSharpe = ...
    (targets-rf)./frontierVol;

[bestSharpe,idxTan] = ...
    max(frontierSharpe);

wTangency = ...
    frontierW(idxTan,:)';

tanReturn = ...
    targets(idxTan);

tanVol = ...
    frontierVol(idxTan);

tanSharpe = ...
    bestSharpe;

%% Monte-Carlo cross-check

[bestMCSharpe,iBestMC] = ...
    max(mcSharpe);

wBestMC = ...
    Wmc(iBestMC,:)';

fprintf("\nFrontier max Sharpe: %.4f\n",tanSharpe);
fprintf("Monte-Carlo max Sharpe: %.4f\n",bestMCSharpe);

%% =========================================================
% 8. EQUAL-WEIGHT BENCHMARK
%% =========================================================

wEqual = ...
    ones(nAssets,1)/nAssets;

eqReturn = ...
    wEqual'*mu;

eqVol = ...
    sqrt(wEqual'*Sigma*wEqual);

eqSharpe = ...
    (eqReturn-rf)/eqVol;

%% =========================================================
% 9. PORTFOLIO DIAGNOSTICS
%% =========================================================

portfolioMetrics = @(w) [ ...
    sum(w.^2), ...
    1/sum(w.^2), ...
    max(w), ...
    sum(w>1e-6)];

gmvDiag = portfolioMetrics(wGMV);
tanDiag = portfolioMetrics(wTangency);
eqDiag  = portfolioMetrics(wEqual);

%% =========================================================
% 10. HARD CONSTRAINT VALIDATION
%% =========================================================

Wcheck = [wGMV wTangency wEqual];

assert(all(abs(sum(Wcheck,1)-1)<1e-8), ...
    "Portfolio weights do not sum to one.");

assert(all(Wcheck(:,1:2)>=-1e-10,"all"), ...
    "Negative constrained weight detected.");

assert(all(Wcheck(:,1:2)<=MAX_WEIGHT+1e-8,"all"), ...
    "Maximum-weight constraint violated.");

disp("All constrained portfolio validation tests PASSED.");

%% =========================================================
% 11. PORTFOLIO SUMMARY
%% =========================================================

Portfolio = [ ...
    "Constrained GMV";
    "Constrained Max Sharpe";
    "Equal Weight"];

ExpectedReturn = [ ...
    gmvReturn;
    tanReturn;
    eqReturn];

Volatility = [ ...
    gmvVol;
    tanVol;
    eqVol];

SharpeRatio = [ ...
    gmvSharpe;
    tanSharpe;
    eqSharpe];

HHI = [ ...
    gmvDiag(1);
    tanDiag(1);
    eqDiag(1)];

EffectiveAssets = [ ...
    gmvDiag(2);
    tanDiag(2);
    eqDiag(2)];

MaximumWeight = [ ...
    gmvDiag(3);
    tanDiag(3);
    eqDiag(3)];

ActiveAssets = [ ...
    gmvDiag(4);
    tanDiag(4);
    eqDiag(4)];

SUMMARY = table( ...
    Portfolio, ...
    ExpectedReturn, ...
    Volatility, ...
    SharpeRatio, ...
    HHI, ...
    EffectiveAssets, ...
    MaximumWeight, ...
    ActiveAssets);

disp(" ");
disp("======================================================");
disp(" PRACTICAL PORTFOLIO SUMMARY");
disp("======================================================");

disp(SUMMARY);

%% =========================================================
% 12. WEIGHT TABLE
%% =========================================================

Asset = assetLabels(:);

ConstrainedGMV = wGMV(:);
ConstrainedMaxSharpe = wTangency(:);
EqualWeight = wEqual(:);
BestMonteCarlo = wBestMC(:);

WEIGHTS = table( ...
    Asset, ...
    ConstrainedGMV, ...
    ConstrainedMaxSharpe, ...
    EqualWeight, ...
    BestMonteCarlo);

disp(" ");
disp("======================================================");
disp(" PRACTICAL PORTFOLIO WEIGHTS");
disp("======================================================");

disp(WEIGHTS);

%% =========================================================
% 13. CONSTRAINT BINDING ANALYSIS
%% =========================================================

atUpperGMV = ...
    abs(wGMV-MAX_WEIGHT)<1e-5;

atUpperTan = ...
    abs(wTangency-MAX_WEIGHT)<1e-5;

atZeroGMV = ...
    wGMV<1e-5;

atZeroTan = ...
    wTangency<1e-5;

CONSTRAINT_STATUS = table( ...
    Asset, ...
    wGMV, ...
    atZeroGMV, ...
    atUpperGMV, ...
    wTangency, ...
    atZeroTan, ...
    atUpperTan, ...
    'VariableNames', ...
    { ...
    'Asset', ...
    'GMVWeight', ...
    'GMV_AtZero', ...
    'GMV_AtMaximum', ...
    'MaxSharpeWeight', ...
    'MaxSharpe_AtZero', ...
    'MaxSharpe_AtMaximum'});

%% =========================================================
% 14. SAVE RESULTS
%% =========================================================

writetable( ...
    SUMMARY, ...
    fullfile(resultsFolder, ...
    "Constrained_Portfolio_Summary.csv"));

writetable( ...
    WEIGHTS, ...
    fullfile(resultsFolder, ...
    "Constrained_Portfolio_Weights.csv"));

writetable( ...
    CONSTRAINT_STATUS, ...
    fullfile(resultsFolder, ...
    "Portfolio_Constraint_Status.csv"));

FRONTIER = array2table( ...
    frontierW, ...
    'VariableNames',cellstr(assetNames));

FRONTIER = [ ...
    table( ...
        targets, ...
        frontierVol, ...
        frontierSharpe, ...
        'VariableNames', ...
        { ...
        'ExpectedReturn', ...
        'Volatility', ...
        'SharpeRatio'}), ...
    FRONTIER];

writetable( ...
    FRONTIER, ...
    fullfile(resultsFolder, ...
    "Constrained_Efficient_Frontier.csv"));

%% =========================================================
% 15. FIGURE 14 — CONSTRAINED EFFICIENT FRONTIER
%% =========================================================

fig1 = figure( ...
    'Position',[80 60 1250 750]);

scatter( ...
    mcVol*100, ...
    mcReturn*100, ...
    7, ...
    mcSharpe, ...
    'filled');

hold on;

plot( ...
    frontierVol*100, ...
    targets*100, ...
    'LineWidth',2.5);

scatter( ...
    gmvVol*100, ...
    gmvReturn*100, ...
    160, ...
    'filled');

scatter( ...
    tanVol*100, ...
    tanReturn*100, ...
    180, ...
    'filled');

scatter( ...
    eqVol*100, ...
    eqReturn*100, ...
    150, ...
    'filled');

grid on;
colorbar;

xlabel("Annualized Volatility (%)");
ylabel("Expected Annual Return (%)");

title("Practical Constrained Efficient Frontier");

subtitle( ...
    "Long Only | Fully Invested | Maximum 40% per Asset");

legend( ...
    "Feasible Portfolios", ...
    "Constrained Frontier", ...
    "GMV", ...
    "Maximum Sharpe", ...
    "Equal Weight", ...
    'Location','best');

hold off;

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "14_Constrained_Efficient_Frontier.png"), ...
    'Resolution',300);

%% =========================================================
% 16. FIGURE 15 — PORTFOLIO WEIGHT COMPARISON
%% =========================================================

fig2 = figure( ...
    'Position',[100 100 1200 680]);

bar( ...
    categorical(assetLabels), ...
    [wGMV wTangency wEqual]);

grid on;

ylabel("Portfolio Weight");

title("Practical Portfolio Allocation Comparison");

subtitle( ...
    "GMV vs Maximum Sharpe vs Equal Weight");

legend( ...
    "Constrained GMV", ...
    "Constrained Max Sharpe", ...
    "Equal Weight", ...
    'Location','best');

yline(MAX_WEIGHT,'--');

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "15_Constrained_Portfolio_Weights.png"), ...
    'Resolution',300);

%% =========================================================
% 17. FIGURE 16 — RISK-RETURN COMPARISON
%% =========================================================

fig3 = figure( ...
    'Position',[100 100 1000 680]);

scatter( ...
    [gmvVol tanVol eqVol]*100, ...
    [gmvReturn tanReturn eqReturn]*100, ...
    170, ...
    'filled');

grid on;

xlabel("Annualized Volatility (%)");
ylabel("Expected Annual Return (%)");

title("Optimized Portfolio Risk-Return Comparison");

labels = [ ...
    "GMV", ...
    "Max Sharpe", ...
    "Equal Weight"];

comparisonVol = [gmvVol tanVol eqVol];
comparisonReturn = [gmvReturn tanReturn eqReturn];

for i = 1:3

    text( ...
        comparisonVol(i)*100, ...
        comparisonReturn(i)*100, ...
        "  "+labels(i), ...
        'FontWeight','bold');
end

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "16_Practical_Portfolio_Risk_Return.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 05B COMPLETE");
disp("======================================================");

fprintf("\nCONSTRAINED GMV\n");
fprintf("Expected return:      %.2f %%\n",gmvReturn*100);
fprintf("Volatility:           %.2f %%\n",gmvVol*100);
fprintf("Sharpe:               %.3f\n",gmvSharpe);
fprintf("Effective assets:     %.2f\n",gmvDiag(2));

fprintf("\nCONSTRAINED MAX SHARPE\n");
fprintf("Expected return:      %.2f %%\n",tanReturn*100);
fprintf("Volatility:           %.2f %%\n",tanVol*100);
fprintf("Sharpe:               %.3f\n",tanSharpe);
fprintf("Effective assets:     %.2f\n",tanDiag(2));

fprintf("\nEQUAL WEIGHT\n");
fprintf("Expected return:      %.2f %%\n",eqReturn*100);
fprintf("Volatility:           %.2f %%\n",eqVol*100);
fprintf("Sharpe:               %.3f\n",eqSharpe);

fprintf("\nMaximum permitted position: %.0f %%\n",MAX_WEIGHT*100);

if hasQuadprog
    disp("Optimization method: EXACT CONVEX QP");
else
    disp("Optimization method: MONTE-CARLO APPROXIMATION");
end

disp(" ");
disp("MODEL STATUS: PRACTICAL CONSTRAINED OPTIMIZATION VALIDATED");

disp(" ");
disp("NEXT:");
disp("Phase 05C - Robust Portfolio Estimation & Constraint Stress Tests.");