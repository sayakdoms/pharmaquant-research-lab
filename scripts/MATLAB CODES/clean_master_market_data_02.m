clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 02 - CLEAN MASTER MARKET DATASET
%
% Purpose:
% Construct the canonical market dataset used by all
% subsequent return, risk and portfolio models.
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 02 - CLEAN MASTER MARKET DATASET");
disp("======================================================");
disp(" ");

%% ---------------------------------------------------------
% Paths
%% ---------------------------------------------------------

processedFolder = fullfile("data","processed");
resultsFolder   = "results";

%% ---------------------------------------------------------
% Load Phase-01 standardized datasets
%% ---------------------------------------------------------

disp("Loading Phase-01 standardized datasets...");

PRICES = readtable( ...
    fullfile(processedFolder,"parsed_prices.csv"));

VOLUME = readtable( ...
    fullfile(processedFolder,"parsed_volume.csv"));

BENCH = readtable( ...
    fullfile(processedFolder,"parsed_benchmarks.csv"));

RF = readtable( ...
    fullfile(processedFolder,"parsed_risk_free.csv"));

%% Convert dates

PRICES.Date = datetime(PRICES.Date);
VOLUME.Date = datetime(VOLUME.Date);
BENCH.Date  = datetime(BENCH.Date);
RF.Date     = datetime(RF.Date);

%% ---------------------------------------------------------
% Load stale-date audit
%% ---------------------------------------------------------

staleFile = ...
    fullfile(resultsFolder,"Stale_Date_Report.csv");

if ~isfile(staleFile)

    error( ...
        "Stale_Date_Report.csv not found. Run Phase 01 first.");

end

STALE = readtable(staleFile);

STALE.Date = datetime(STALE.Date);

%% Keep ONLY fully confirmed stale dates

confirmedStaleDates = ...
    STALE.Date(STALE.FullyConfirmedStale == 1);

fprintf("Confirmed stale dates received from audit: %d\n", ...
    numel(confirmedStaleDates));

%% =========================================================
% PRE-CLEANING COUNTS
%% =========================================================

rawPriceRows  = height(PRICES);
rawVolumeRows = height(VOLUME);
rawBenchRows  = height(BENCH);

%% =========================================================
% REMOVE CONFIRMED NON-TRADING OBSERVATIONS
%% =========================================================

PRICES_CLEAN = ...
    PRICES(~ismember(PRICES.Date,confirmedStaleDates),:);

VOLUME_CLEAN = ...
    VOLUME(~ismember(VOLUME.Date,confirmedStaleDates),:);

BENCH_CLEAN = ...
    BENCH(~ismember(BENCH.Date,confirmedStaleDates),:);

%% =========================================================
% VERIFY COMMON TRADING CALENDAR
%% =========================================================

commonDates = ...
    intersect( ...
        intersect(PRICES_CLEAN.Date,VOLUME_CLEAN.Date), ...
        BENCH_CLEAN.Date);

PRICES_CLEAN = ...
    PRICES_CLEAN(ismember(PRICES_CLEAN.Date,commonDates),:);

VOLUME_CLEAN = ...
    VOLUME_CLEAN(ismember(VOLUME_CLEAN.Date,commonDates),:);

BENCH_CLEAN = ...
    BENCH_CLEAN(ismember(BENCH_CLEAN.Date,commonDates),:);

%% Sort

PRICES_CLEAN = sortrows(PRICES_CLEAN,"Date");
VOLUME_CLEAN = sortrows(VOLUME_CLEAN,"Date");
BENCH_CLEAN  = sortrows(BENCH_CLEAN,"Date");

%% =========================================================
% HARD VALIDATION TESTS
%% =========================================================

assert( ...
    isequal(PRICES_CLEAN.Date,VOLUME_CLEAN.Date), ...
    "FAIL: Price and volume dates are not identical.");

assert( ...
    isequal(PRICES_CLEAN.Date,BENCH_CLEAN.Date), ...
    "FAIL: Price and benchmark dates are not identical.");

assert( ...
    height(PRICES_CLEAN) == height(VOLUME_CLEAN), ...
    "FAIL: Price-volume row count mismatch.");

assert( ...
    height(PRICES_CLEAN) == height(BENCH_CLEAN), ...
    "FAIL: Price-benchmark row count mismatch.");

assert( ...
    numel(unique(PRICES_CLEAN.Date)) == height(PRICES_CLEAN), ...
    "FAIL: Duplicate dates remain.");

assert( ...
    ~any(ismember(PRICES_CLEAN.Date,confirmedStaleDates)), ...
    "FAIL: Confirmed stale observations remain.");

assert( ...
    all(PRICES_CLEAN{:,2:end} > 0,"all"), ...
    "FAIL: Invalid price found after cleaning.");

assert( ...
    all(VOLUME_CLEAN{:,2:end} >= 0,"all"), ...
    "FAIL: Invalid volume found after cleaning.");

disp("All post-cleaning validation tests PASSED.");

%% =========================================================
% BUILD MASTER MARKET DATASET
%% =========================================================

MASTER = table(PRICES_CLEAN.Date, ...
    'VariableNames',{'Date'});

%% Prices

MASTER.Glenmark_Price  = PRICES_CLEAN.Glenmark;
MASTER.SunPharma_Price = PRICES_CLEAN.SunPharma;
MASTER.Cipla_Price     = PRICES_CLEAN.Cipla;
MASTER.DrReddys_Price  = PRICES_CLEAN.DrReddys;
MASTER.Lupin_Price     = PRICES_CLEAN.Lupin;

%% Volumes

MASTER.Glenmark_Volume  = VOLUME_CLEAN.Glenmark;
MASTER.SunPharma_Volume = VOLUME_CLEAN.SunPharma;
MASTER.Cipla_Volume     = VOLUME_CLEAN.Cipla;
MASTER.DrReddys_Volume  = VOLUME_CLEAN.DrReddys;
MASTER.Lupin_Volume     = VOLUME_CLEAN.Lupin;

%% Benchmarks

MASTER.NIFTY50 = ...
    BENCH_CLEAN.NIFTY50;

MASTER.NIFTYPharma = ...
    BENCH_CLEAN.NIFTYPharma;

%% =========================================================
% FINAL STALE CHECK AFTER CLEANING
%% =========================================================

cleanPriceMatrix = ...
    [ ...
    MASTER.Glenmark_Price, ...
    MASTER.SunPharma_Price, ...
    MASTER.Cipla_Price, ...
    MASTER.DrReddys_Price, ...
    MASTER.Lupin_Price ...
    ];

cleanPriceDiff = ...
    diff(cleanPriceMatrix,1,1);

remainingAllPriceStale = ...
    sum(all(abs(cleanPriceDiff) < 1e-12,2));

%% =========================================================
% CLEANING RECONCILIATION
%% =========================================================

cleanRows = ...
    height(MASTER);

removedRows = ...
    rawPriceRows - cleanRows;

retentionPct = ...
    100 * cleanRows/rawPriceRows;

RECONCILIATION = table( ...
    rawPriceRows, ...
    cleanRows, ...
    removedRows, ...
    retentionPct, ...
    numel(confirmedStaleDates), ...
    remainingAllPriceStale, ...
    'VariableNames', ...
    { ...
    'RawObservations', ...
    'CleanObservations', ...
    'RemovedObservations', ...
    'RetentionPercent', ...
    'ConfirmedStaleRemoved', ...
    'RemainingAllPriceStale' ...
    });

disp(" ");
disp("======================================================");
disp(" CLEANING RECONCILIATION");
disp("======================================================");

disp(RECONCILIATION);

%% =========================================================
% RISK-FREE DATA PRESERVATION
%
% Do not force onto equity calendar yet.
%% =========================================================

RF_CLEAN = ...
    sortrows(RF,"Date");

%% Remove duplicate dates defensively

[~,uniqueRF] = ...
    unique(RF_CLEAN.Date,"stable");

RF_CLEAN = ...
    RF_CLEAN(uniqueRF,:);

%% =========================================================
% SAVE CANONICAL DATASETS
%% =========================================================

writetable( ...
    MASTER, ...
    fullfile( ...
        processedFolder, ...
        "pharma_master_market_data.csv"));

writetable( ...
    PRICES_CLEAN, ...
    fullfile( ...
        processedFolder, ...
        "clean_prices.csv"));

writetable( ...
    VOLUME_CLEAN, ...
    fullfile( ...
        processedFolder, ...
        "clean_volume.csv"));

writetable( ...
    BENCH_CLEAN, ...
    fullfile( ...
        processedFolder, ...
        "clean_benchmarks.csv"));

writetable( ...
    RF_CLEAN, ...
    fullfile( ...
        processedFolder, ...
        "clean_government_yield.csv"));

writetable( ...
    RECONCILIATION, ...
    fullfile( ...
        resultsFolder, ...
        "Cleaning_Reconciliation.csv"));

%% =========================================================
% SAVE REMOVED-DATE REGISTER
%% =========================================================

REMOVED_DATES = table( ...
    confirmedStaleDates, ...
    repmat( ...
        "Bloomberg carry-forward / confirmed non-trading date", ...
        numel(confirmedStaleDates),1), ...
    'VariableNames', ...
    {'Date','RemovalReason'});

writetable( ...
    REMOVED_DATES, ...
    fullfile( ...
        resultsFolder, ...
        "Removed_Trading_Dates.csv"));

%% =========================================================
% FINAL DISPLAY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHASE 02 COMPLETE");
disp("======================================================");

fprintf("Raw market observations:   %d\n",rawPriceRows);
fprintf("Removed stale observations:%d\n",removedRows);
fprintf("Clean trading observations:%d\n",cleanRows);
fprintf("Data retained:              %.2f %%\n",retentionPct);

fprintf("\nClean sample begins: %s\n", ...
    string(MASTER.Date(1)));

fprintf("Clean sample ends:   %s\n", ...
    string(MASTER.Date(end)));

fprintf("\nRemaining whole-market stale observations: %d\n", ...
    remainingAllPriceStale);

disp(" ");
disp("Canonical dataset created:");
disp("data/processed/pharma_master_market_data.csv");

disp(" ");
disp("MASTER MARKET DATASET STATUS: VALIDATED");