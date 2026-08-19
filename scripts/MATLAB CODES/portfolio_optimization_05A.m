clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 05A - MARKOWITZ PORTFOLIO OPTIMIZATION FOUNDATION
%
% Builds:
% - annualized expected returns
% - covariance engine
% - covariance diagnostics
% - Global Minimum Variance portfolio
% - Maximum-Sharpe / Tangency portfolio
% - analytical efficient frontier
% - Monte Carlo portfolio universe
% - concentration diagnostics
%
% NOTE:
% India 10Y sovereign yield remains a TEMPORARY
% risk-free proxy and will later be replaced / stress-tested.
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 05A - MARKOWITZ PORTFOLIO ENGINE");
disp("======================================================");

%% SETTINGS

TDAYS = 252;
N_FRONTIER = 150;
N_RANDOM = 30000;

processedFolder = fullfile("data","processed");
resultsFolder   = "results";
figuresFolder   = "figures";

if ~isfolder(resultsFolder), mkdir(resultsFolder); end
if ~isfolder(figuresFolder), mkdir(figuresFolder); end

rng(42);   % reproducible Monte Carlo simulation

%% =========================================================
% 1. LOAD PHASE-03 RETURN ENGINE OUTPUT
%% =========================================================

RET = readtable( ...
    fullfile(processedFolder, ...
    "pharma_daily_simple_returns.csv"));

RET.Date = datetime(RET.Date);

allVars = string(RET.Properties.VariableNames);

excludeVars = [ ...
    "Date", ...
    "NIFTY50", ...
    "NIFTYPharma", ...
    "RiskFreeAnnualYieldProxy", ...
    "RiskFreeDailyProxy"];

assetVars = allVars(~ismember(allVars,excludeVars));

if isempty(assetVars)
    error("No portfolio asset return columns detected.");
end

R = RET{:,cellstr(assetVars)};

assetNames = assetVars(:);

assetLabels = assetNames;
assetLabels(assetNames=="SunPharma") = "Sun Pharma";
assetLabels(assetNames=="DrReddys")  = "Dr Reddy's";

nAssets = size(R,2);
nObs    = size(R,1);

fprintf("\nAssets detected:      %d\n",nAssets);
fprintf("Return observations: %d\n",nObs);

%% =========================================================
% 2. DATA VALIDATION
%% =========================================================

assert(nAssets >= 2, ...
    "At least two assets are required.");

assert(all(isfinite(R),"all"), ...
    "FAIL: Non-finite asset returns detected.");

assert(size(R,1)==height(RET), ...
    "FAIL: Return matrix row mismatch.");

disp("Portfolio return panel validated.");

%% =========================================================
% 3. EXPECTED RETURN & COVARIANCE ENGINE
%% =========================================================

% Arithmetic annualized expected returns
mu = mean(R,1)' * TDAYS;

% Annualized covariance matrix
Sigma = cov(R) * TDAYS;

% Force exact numerical symmetry
Sigma = (Sigma + Sigma')/2;

%% Covariance diagnostics

eigenValues = eig(Sigma);

minEigen = min(eigenValues);
maxEigen = max(eigenValues);

conditionNumber = cond(Sigma);
reciprocalCondition = rcond(Sigma);

fprintf("\nCovariance minimum eigenvalue: %.8f\n",minEigen);
fprintf("Covariance condition number:   %.3f\n",conditionNumber);

%% Defensive numerical regularization only if needed

regularized = false;
ridgeAdded = 0;

if minEigen <= 1e-10 || reciprocalCondition < 1e-10

    ridgeAdded = max(1e-8, ...
        1e-6 * mean(diag(Sigma)));

    Sigma = Sigma + ridgeAdded*eye(nAssets);

    regularized = true;

    disp("Covariance matrix required numerical regularization.");

else

    disp("Covariance matrix is numerically well-conditioned.");

end

assert(all(eig(Sigma) > 0), ...
    "FAIL: Covariance matrix is not positive definite.");

%% =========================================================
% 4. TEMPORARY RISK-FREE RATE
%% =========================================================

rfAnnualSeries = ...
    RET.RiskFreeAnnualYieldProxy(:)/100;

rf = mean(rfAnnualSeries,"omitnan");

fprintf("Temporary annual RF proxy:       %.3f %%\n",rf*100);

%% =========================================================
% 5. GLOBAL MINIMUM VARIANCE PORTFOLIO
%% =========================================================

one = ones(nAssets,1);

SigmaInvOne = Sigma \ one;

wGMV = ...
    SigmaInvOne / ...
    (one' * SigmaInvOne);

gmvReturn = ...
    wGMV' * mu;

gmvVol = ...
    sqrt(wGMV' * Sigma * wGMV);

gmvSharpe = ...
    (gmvReturn-rf)/gmvVol;

%% =========================================================
% 6. TANGENCY / MAXIMUM-SHARPE PORTFOLIO
%% =========================================================

excessMu = ...
    mu - rf*one;

rawTangency = ...
    Sigma \ excessMu;

tangencyDenominator = ...
    one' * rawTangency;

if abs(tangencyDenominator) < 1e-12
    error("Tangency portfolio denominator is numerically unstable.");
end

wTangency = ...
    rawTangency / tangencyDenominator;

tanReturn = ...
    wTangency' * mu;

tanVol = ...
    sqrt(wTangency' * Sigma * wTangency);

tanSharpe = ...
    (tanReturn-rf)/tanVol;

%% =========================================================
% 7. ANALYTICAL MARKOWITZ EFFICIENT FRONTIER
%% =========================================================

SinvOne = ...
    Sigma \ one;

SinvMu = ...
    Sigma \ mu;

A = one' * SinvOne;
B = one' * SinvMu;
C = mu'  * SinvMu;

D = A*C - B^2;

assert(D > 1e-12, ...
    "FAIL: Efficient-frontier system is degenerate.");

%% Target return range

returnPadding = ...
    0.15 * (max(mu)-min(mu));

targetReturns = linspace( ...
    min(mu)-returnPadding, ...
    max(mu)+returnPadding, ...
    N_FRONTIER)';

frontierVol = zeros(N_FRONTIER,1);
frontierWeights = zeros(N_FRONTIER,nAssets);

M = [A B; B C];

for i = 1:N_FRONTIER

    target = targetReturns(i);

    lambda = ...
        M \ [1;target];

    w = ...
        Sigma \ ...
        (lambda(1)*one + lambda(2)*mu);

    frontierWeights(i,:) = w';

    frontierVol(i) = ...
        sqrt(w' * Sigma * w);

end

%% =========================================================
% 8. MONTE CARLO LONG-ONLY PORTFOLIO UNIVERSE
%
% Random portfolios are long-only and fully invested.
% Used as a visual comparison against the analytical frontier.
%% =========================================================

randomRaw = ...
    -log(rand(N_RANDOM,nAssets));

randomWeights = ...
    randomRaw ./ sum(randomRaw,2);

randomReturns = ...
    randomWeights * mu;

randomVariances = ...
    sum((randomWeights * Sigma) .* randomWeights,2);

randomVol = ...
    sqrt(randomVariances);

randomSharpe = ...
    (randomReturns-rf) ./ randomVol;

%% Best random Sharpe portfolio

[bestRandomSharpe,bestRandomIndex] = ...
    max(randomSharpe);

wBestRandom = ...
    randomWeights(bestRandomIndex,:)';

%% Lowest-volatility random portfolio

[lowestRandomVol,lowestRandomIndex] = ...
    min(randomVol);

wLowestRandom = ...
    randomWeights(lowestRandomIndex,:)';

%% =========================================================
% 9. CONCENTRATION / DIVERSIFICATION DIAGNOSTICS
%% =========================================================

gmvHHI = sum(wGMV.^2);
tanHHI = sum(wTangency.^2);

gmvEffectiveN = 1/gmvHHI;
tanEffectiveN = 1/tanHHI;

gmvGrossExposure = sum(abs(wGMV));
tanGrossExposure = sum(abs(wTangency));

gmvShortExposure = sum(abs(wGMV(wGMV<0)));
tanShortExposure = sum(abs(wTangency(wTangency<0)));

%% =========================================================
% 10. WEIGHT VALIDATION
%% =========================================================

gmvSumError = abs(sum(wGMV)-1);
tanSumError = abs(sum(wTangency)-1);

assert(gmvSumError < 1e-10, ...
    "FAIL: GMV weights do not sum to one.");

assert(tanSumError < 1e-10, ...
    "FAIL: Tangency weights do not sum to one.");

assert(isfinite(gmvVol) && gmvVol>0, ...
    "FAIL: Invalid GMV volatility.");

assert(isfinite(tanVol) && tanVol>0, ...
    "FAIL: Invalid tangency volatility.");

disp("Portfolio mathematics validation PASSED.");

%% =========================================================
% 11. PORTFOLIO SUMMARY
%% =========================================================

Portfolio = [ ...
    "Global Minimum Variance"
    "Tangency / Max Sharpe"];

ExpectedReturn = [ ...
    gmvReturn
    tanReturn];

Volatility = [ ...
    gmvVol
    tanVol];

SharpeRatio = [ ...
    gmvSharpe
    tanSharpe];

HHI = [ ...
    gmvHHI
    tanHHI];

EffectiveNumberAssets = [ ...
    gmvEffectiveN
    tanEffectiveN];

GrossExposure = [ ...
    gmvGrossExposure
    tanGrossExposure];

ShortExposure = [ ...
    gmvShortExposure
    tanShortExposure];

PORTFOLIO_SUMMARY = table( ...
    Portfolio, ...
    ExpectedReturn, ...
    Volatility, ...
    SharpeRatio, ...
    HHI, ...
    EffectiveNumberAssets, ...
    GrossExposure, ...
    ShortExposure);

disp(" ");
disp("======================================================");
disp(" OPTIMAL PORTFOLIO SUMMARY");
disp("======================================================");

disp(PORTFOLIO_SUMMARY);

%% =========================================================
% 12. OPTIMAL WEIGHTS TABLE
%% =========================================================

Asset = assetLabels;

GMVWeight = wGMV;
TangencyWeight = wTangency;
BestRandomSharpeWeight = wBestRandom;
LowestRandomVolWeight = wLowestRandom;

WEIGHTS = table( ...
    Asset, ...
    GMVWeight, ...
    TangencyWeight, ...
    BestRandomSharpeWeight, ...
    LowestRandomVolWeight);

disp(" ");
disp("======================================================");
disp(" PORTFOLIO WEIGHTS");
disp("======================================================");

disp(WEIGHTS);

%% =========================================================
% 13. INPUT ASSUMPTION TABLE
%% =========================================================

ExpectedReturn = mu;
StandaloneVolatility = sqrt(diag(Sigma));

INPUTS = table( ...
    Asset, ...
    ExpectedReturn, ...
    StandaloneVolatility);

%% =========================================================
% 14. MODEL DIAGNOSTICS
%% =========================================================

Metric = [ ...
    "Observations"
    "Assets"
    "Minimum covariance eigenvalue"
    "Covariance condition number"
    "Covariance regularized"
    "Ridge adjustment"
    "Risk-free proxy"];

Value = [ ...
    nObs
    nAssets
    minEigen
    conditionNumber
    double(regularized)
    ridgeAdded
    rf];

DIAGNOSTICS = table(Metric,Value);

%% =========================================================
% 15. SAVE RESULTS
%% =========================================================

writetable( ...
    PORTFOLIO_SUMMARY, ...
    fullfile(resultsFolder, ...
    "Portfolio_Optimization_Summary.csv"));

writetable( ...
    WEIGHTS, ...
    fullfile(resultsFolder, ...
    "Portfolio_Optimal_Weights.csv"));

writetable( ...
    INPUTS, ...
    fullfile(resultsFolder, ...
    "Portfolio_Model_Inputs.csv"));

writetable( ...
    DIAGNOSTICS, ...
    fullfile(resultsFolder, ...
    "Portfolio_Covariance_Diagnostics.csv"));

%% Frontier output

FRONTIER = array2table( ...
    frontierWeights, ...
    'VariableNames',cellstr(assetNames));

FRONTIER = [ ...
    table( ...
        targetReturns, ...
        frontierVol, ...
        'VariableNames', ...
        {'ExpectedReturn','Volatility'}), ...
    FRONTIER];

writetable( ...
    FRONTIER, ...
    fullfile(resultsFolder, ...
    "Analytical_Efficient_Frontier.csv"));

%% Monte Carlo output
%
% Save a representative sample rather than all 30,000 rows.

sampleN = min(5000,N_RANDOM);

sampleIndex = round(linspace(1,N_RANDOM,sampleN));

MC = table( ...
    randomReturns(sampleIndex), ...
    randomVol(sampleIndex), ...
    randomSharpe(sampleIndex), ...
    'VariableNames', ...
    {'ExpectedReturn','Volatility','SharpeRatio'});

writetable( ...
    MC, ...
    fullfile(resultsFolder, ...
    "Monte_Carlo_Portfolio_Sample.csv"));

disp("All Phase-05A analytical outputs saved.");

%% =========================================================
% 16. FIGURE 11 — EFFICIENT FRONTIER
%% =========================================================

fig1 = figure( ...
    'Position',[80 70 1250 750]);

scatter( ...
    randomVol*100, ...
    randomReturns*100, ...
    8, ...
    randomSharpe, ...
    'filled');

hold on;

plot( ...
    frontierVol*100, ...
    targetReturns*100, ...
    'LineWidth',2.4);

scatter( ...
    gmvVol*100, ...
    gmvReturn*100, ...
    140, ...
    'filled');

scatter( ...
    tanVol*100, ...
    tanReturn*100, ...
    160, ...
    'filled');

grid on;
colorbar;

xlabel("Annualized Volatility (%)");
ylabel("Expected Annual Return (%)");

title("PharmaQuant Markowitz Efficient Frontier");

subtitle( ...
    "Random Long-Only Portfolios + Analytical Frontier");

legend( ...
    "Random Long-Only Portfolios", ...
    "Analytical Efficient Frontier", ...
    "Global Minimum Variance", ...
    "Tangency Portfolio", ...
    'Location','best');

hold off;

exportgraphics( ...
    fig1, ...
    fullfile(figuresFolder, ...
    "11_Markowitz_Efficient_Frontier.png"), ...
    'Resolution',300);

%% =========================================================
% 17. FIGURE 12 — OPTIMAL PORTFOLIO WEIGHTS
%% =========================================================

fig2 = figure( ...
    'Position',[100 100 1150 650]);

bar( ...
    categorical(assetLabels), ...
    [wGMV wTangency]);

hold on;
yline(0,'--');

grid on;

ylabel("Portfolio Weight");

title("Analytical Optimal Portfolio Weights");

subtitle( ...
    "Unconstrained GMV vs Maximum-Sharpe Portfolio");

legend( ...
    "GMV", ...
    "Tangency", ...
    'Location','best');

hold off;

exportgraphics( ...
    fig2, ...
    fullfile(figuresFolder, ...
    "12_Optimal_Portfolio_Weights.png"), ...
    'Resolution',300);

%% =========================================================
% 18. FIGURE 13 — ASSET / PORTFOLIO RISK-RETURN MAP
%% =========================================================

fig3 = figure( ...
    'Position',[100 100 1100 700]);

assetVol = sqrt(diag(Sigma));

scatter( ...
    assetVol*100, ...
    mu*100, ...
    100, ...
    'filled');

hold on;

for j = 1:nAssets

    text( ...
        assetVol(j)*100, ...
        mu(j)*100, ...
        "  " + assetLabels(j), ...
        'FontWeight','bold');

end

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

grid on;

xlabel("Annualized Volatility (%)");
ylabel("Expected Annual Return (%)");

title("PharmaQuant Asset and Portfolio Opportunity Set");

legend( ...
    "Individual Pharma Equities", ...
    "GMV Portfolio", ...
    "Tangency Portfolio", ...
    'Location','best');

hold off;

exportgraphics( ...
    fig3, ...
    fullfile(figuresFolder, ...
    "13_Portfolio_Risk_Return_Map.png"), ...
    'Resolution',300);

%% =========================================================
% FINAL INTERPRETIVE SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 05A COMPLETE");
disp("======================================================");

fprintf("\nGLOBAL MINIMUM VARIANCE PORTFOLIO\n");
fprintf("Expected return:      %.2f %%\n",gmvReturn*100);
fprintf("Volatility:           %.2f %%\n",gmvVol*100);
fprintf("Sharpe ratio:         %.3f\n",gmvSharpe);
fprintf("Effective assets:     %.2f\n",gmvEffectiveN);
fprintf("Short exposure:       %.2f %%\n",gmvShortExposure*100);

fprintf("\nTANGENCY PORTFOLIO\n");
fprintf("Expected return:      %.2f %%\n",tanReturn*100);
fprintf("Volatility:           %.2f %%\n",tanVol*100);
fprintf("Sharpe ratio:         %.3f\n",tanSharpe);
fprintf("Effective assets:     %.2f\n",tanEffectiveN);
fprintf("Gross exposure:       %.2f\n",tanGrossExposure);
fprintf("Short exposure:       %.2f %%\n",tanShortExposure*100);

fprintf("\nBEST RANDOM LONG-ONLY SHARPE\n");
fprintf("Sharpe ratio:         %.3f\n",bestRandomSharpe);

fprintf("\nLOWEST RANDOM LONG-ONLY VOLATILITY\n");
fprintf("Volatility:           %.2f %%\n",lowestRandomVol*100);

disp(" ");
disp("MODEL STATUS: ANALYTICAL MARKOWITZ FOUNDATION VALIDATED");

disp(" ");
disp("IMPORTANT:");
disp("GMV and tangency portfolios are currently unconstrained.");
disp("Extreme or negative weights are evidence of estimation");
disp("sensitivity, not a coding error.");

disp(" ");
disp("NEXT:");
disp("Phase 05B - Practical constrained portfolio optimization.");