clc;
clear;
close all;

%% =========================================================
% PHARMAQUANT RESEARCH LAB
% PHASE 01 - INSTITUTIONAL DATA AUDIT
%
% Dynamic Bloomberg CSV ingestion + market-data validation
%
% Author: Sayak Pranab Ghosh
%% =========================================================

disp("======================================================");
disp(" PHARMAQUANT RESEARCH LAB");
disp(" PHASE 01 - INSTITUTIONAL DATA AUDIT");
disp("======================================================");
disp(" ");

%% =========================================================
% PROJECT PATHS
%% =========================================================

rawFolder       = fullfile("data","raw");
processedFolder = fullfile("data","processed");
resultsFolder   = "results";

if ~isfolder(processedFolder)
    mkdir(processedFolder);
end

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

%% =========================================================
% REQUIRED INPUT FILES
%% =========================================================

priceFile = fullfile( ...
    rawFolder, ...
    "pharma_prices_5y.csv");

volumeFile = fullfile( ...
    rawFolder, ...
    "pharma_volume_5y.csv");

benchmarkFile = fullfile( ...
    rawFolder, ...
    "market_sector_benchmarks_5y.csv");

riskFreeFile = fullfile( ...
    rawFolder, ...
    "india_risk_free_rate.csv");

fundamentalFile = fullfile( ...
    rawFolder, ...
    "pharma_peer_fundamentals.csv");

requiredFiles = [ ...
    priceFile
    volumeFile
    benchmarkFile
    riskFreeFile
    fundamentalFile
    ];

disp("Checking required input files...");

for i = 1:numel(requiredFiles)

    if ~isfile(requiredFiles(i))

        error( ...
            "Required file not found: %s", ...
            requiredFiles(i));

    end

end

disp("All required input files located.");
disp(" ");

%% =========================================================
% IMPORT BLOOMBERG EXPORTS
%% =========================================================

disp("Loading Bloomberg price dataset...");
PRICES = readBloombergTimeSeries(priceFile);

disp("Loading Bloomberg volume dataset...");
VOLUME = readBloombergTimeSeries(volumeFile);

disp("Loading Bloomberg benchmark dataset...");
BENCH = readBloombergTimeSeries(benchmarkFile);

disp("Loading Bloomberg government yield dataset...");
RF = readBloombergTimeSeries(riskFreeFile);

disp("Loading Bloomberg peer fundamentals...");
FUND = readBloombergFundamentals(fundamentalFile);

disp(" ");
disp("All datasets imported successfully.");
disp(" ");

%% =========================================================
% DISPLAY DATASET STRUCTURE
%% =========================================================

fprintf("PRICE observations:       %d\n",height(PRICES));
fprintf("VOLUME observations:      %d\n",height(VOLUME));
fprintf("BENCHMARK observations:   %d\n",height(BENCH));
fprintf("RISK-FREE observations:   %d\n",height(RF));
fprintf("FUNDAMENTAL observations: %d\n",height(FUND));

disp(" ");

disp("PRICE VARIABLES");
disp(PRICES.Properties.VariableNames');

disp("VOLUME VARIABLES");
disp(VOLUME.Properties.VariableNames');

disp("BENCHMARK VARIABLES");
disp(BENCH.Properties.VariableNames');

disp("RISK-FREE VARIABLES");
disp(RF.Properties.VariableNames');

disp("FUNDAMENTAL VARIABLES");
disp(FUND.Properties.VariableNames');

%% =========================================================
% SORT ALL TIME SERIES CHRONOLOGICALLY
%% =========================================================

PRICES = sortrows(PRICES,"Date");
VOLUME = sortrows(VOLUME,"Date");
BENCH  = sortrows(BENCH,"Date");
RF     = sortrows(RF,"Date");

%% =========================================================
% EXTRACT NUMERIC MATRICES
%% =========================================================

priceMatrix  = PRICES{:,2:end};
volumeMatrix = VOLUME{:,2:end};
benchMatrix  = BENCH{:,2:end};
rfMatrix     = RF{:,2:end};

%% =========================================================
% DATE COVERAGE
%% =========================================================

priceStart = min(PRICES.Date);
priceEnd   = max(PRICES.Date);

volumeStart = min(VOLUME.Date);
volumeEnd   = max(VOLUME.Date);

benchStart = min(BENCH.Date);
benchEnd   = max(BENCH.Date);

rfStart = min(RF.Date);
rfEnd   = max(RF.Date);

fprintf("\nPrice coverage:     %s to %s\n", ...
    string(priceStart),string(priceEnd));

fprintf("Volume coverage:    %s to %s\n", ...
    string(volumeStart),string(volumeEnd));

fprintf("Benchmark coverage: %s to %s\n", ...
    string(benchStart),string(benchEnd));

fprintf("Yield coverage:     %s to %s\n", ...
    string(rfStart),string(rfEnd));

%% =========================================================
% DUPLICATE DATE AUDIT
%% =========================================================

priceDuplicates = ...
    height(PRICES) - numel(unique(PRICES.Date));

volumeDuplicates = ...
    height(VOLUME) - numel(unique(VOLUME.Date));

benchmarkDuplicates = ...
    height(BENCH) - numel(unique(BENCH.Date));

riskFreeDuplicates = ...
    height(RF) - numel(unique(RF.Date));

%% =========================================================
% MISSING VALUE AUDIT
%% =========================================================

missingPrices = ...
    sum(isnan(priceMatrix),"all");

missingVolumes = ...
    sum(isnan(volumeMatrix),"all");

missingBenchmarks = ...
    sum(isnan(benchMatrix),"all");

missingRiskFree = ...
    sum(isnan(rfMatrix),"all");

%% =========================================================
% BASIC INTEGRITY TESTS
%% =========================================================

invalidPrices = ...
    sum(priceMatrix <= 0,"all");

negativeVolumes = ...
    sum(volumeMatrix < 0,"all");

zeroVolumes = ...
    sum(volumeMatrix == 0,"all");

invalidBenchmarks = ...
    sum(benchMatrix <= 0,"all");

%% =========================================================
% PRICE-VOLUME CALENDAR ALIGNMENT
%% =========================================================

commonPriceVolumeDates = ...
    intersect(PRICES.Date,VOLUME.Date);

priceVolumeAlignmentPct = ...
    100 * numel(commonPriceVolumeDates) / ...
    numel(union(PRICES.Date,VOLUME.Date));

%% =========================================================
% PRICE-BENCHMARK CALENDAR ALIGNMENT
%% =========================================================

commonBenchmarkDates = ...
    intersect(PRICES.Date,BENCH.Date);

benchmarkAlignmentPct = ...
    100 * numel(commonBenchmarkDates) / ...
    numel(union(PRICES.Date,BENCH.Date));

%% =========================================================
% DATE-SET DIFFERENCES
%% =========================================================

priceOnlyDates = ...
    setdiff(PRICES.Date,VOLUME.Date);

volumeOnlyDates = ...
    setdiff(VOLUME.Date,PRICES.Date);

priceWithoutBench = ...
    setdiff(PRICES.Date,BENCH.Date);

benchWithoutPrice = ...
    setdiff(BENCH.Date,PRICES.Date);

%% =========================================================
% WEEKEND OBSERVATION TEST
%% =========================================================

dayNumber = weekday(PRICES.Date);

weekendMask = ...
    dayNumber == 1 | ...
    dayNumber == 7;

weekendDates = ...
    PRICES.Date(weekendMask);

numWeekendRows = ...
    numel(weekendDates);

%% =========================================================
% STALE MARKET DETECTION
%
% Candidate stale date:
% ALL stock prices unchanged from previous observation.
%
% Strong confirmation:
% ALL prices AND ALL volumes AND ALL benchmark values unchanged.
%% =========================================================

priceDiff = ...
    diff(priceMatrix,1,1);

allPricesUnchanged = ...
    all(abs(priceDiff) < 1e-12,2);

priceStaleDates = ...
    PRICES.Date(2:end);

priceStaleDates = ...
    priceStaleDates(allPricesUnchanged);

%% Volume stale detection

volumeDiff = ...
    diff(volumeMatrix,1,1);

allVolumesUnchanged = ...
    all(abs(volumeDiff) < 1e-12,2);

volumeStaleDates = ...
    VOLUME.Date(2:end);

volumeStaleDates = ...
    volumeStaleDates(allVolumesUnchanged);

%% Benchmark stale detection

benchDiff = ...
    diff(benchMatrix,1,1);

allBenchUnchanged = ...
    all(abs(benchDiff) < 1e-12,2);

benchStaleDates = ...
    BENCH.Date(2:end);

benchStaleDates = ...
    benchStaleDates(allBenchUnchanged);

%% Price + volume confirmed

priceVolumeStaleDates = ...
    intersect( ...
        priceStaleDates, ...
        volumeStaleDates);

%% Price + volume + benchmark confirmed

fullyConfirmedStaleDates = ...
    intersect( ...
        priceVolumeStaleDates, ...
        benchStaleDates);

numPriceStale = ...
    numel(priceStaleDates);

numPriceVolumeStale = ...
    numel(priceVolumeStaleDates);

numFullyConfirmedStale = ...
    numel(fullyConfirmedStaleDates);

%% =========================================================
% EXTREME RETURN DETECTION
%
% Flag only. Never automatically delete.
%% =========================================================

logReturns = ...
    diff(log(priceMatrix));

extremeThreshold = 0.20;

extremeMask = ...
    abs(logReturns) >= extremeThreshold;

[rowExtreme,colExtreme] = ...
    find(extremeMask);

numExtremeReturnFlags = ...
    numel(rowExtreme);

assetNames = ...
    string(PRICES.Properties.VariableNames(2:end));

if numExtremeReturnFlags > 0

    extremeDates = ...
        PRICES.Date(rowExtreme + 1);

    extremeAssets = ...
        assetNames(colExtreme)';

    extremeLogReturns = ...
        logReturns(extremeMask);

    extremeSimpleReturns = ...
        exp(extremeLogReturns) - 1;

    EXTREME_RETURN_FLAGS = table( ...
        extremeDates, ...
        extremeAssets, ...
        extremeLogReturns, ...
        extremeSimpleReturns, ...
        'VariableNames', ...
        { ...
        'Date', ...
        'Asset', ...
        'LogReturn', ...
        'SimpleReturn' ...
        });

else

    EXTREME_RETURN_FLAGS = table();

end

%% =========================================================
% SINGLE-ASSET ZERO-RETURN COUNTS
%
% Useful for detecting unusually stale securities.
%% =========================================================

zeroReturnCounts = ...
    sum(abs(logReturns) < 1e-12,1)';

ZERO_RETURN_REPORT = table( ...
    assetNames', ...
    zeroReturnCounts, ...
    'VariableNames', ...
    {'Asset','ZeroReturnDays'});

%% =========================================================
% VOLUME STATISTICS
%% =========================================================

averageVolume = ...
    mean(volumeMatrix,1,"omitnan")';

medianVolume = ...
    median(volumeMatrix,1,"omitnan")';

maxVolume = ...
    max(volumeMatrix,[],1)';

VOLUME_PROFILE = table( ...
    assetNames', ...
    averageVolume, ...
    medianVolume, ...
    maxVolume, ...
    'VariableNames', ...
    { ...
    'Asset', ...
    'AverageVolume', ...
    'MedianVolume', ...
    'MaximumVolume' ...
    });

%% =========================================================
% FUNDAMENTAL DATA VALIDATION
%% =========================================================

fundNumericMask = ...
    varfun( ...
    @isnumeric, ...
    FUND, ...
    'OutputFormat','uniform');

fundNumeric = ...
    FUND{:,fundNumericMask};

fundMissing = ...
    sum(isnan(fundNumeric),"all");

fundamentalDuplicateTickers = ...
    height(FUND) - ...
    numel(unique(FUND.Ticker));

%% =========================================================
% RISK-FREE / GOVERNMENT YIELD SANITY CHECK
%% =========================================================

rfMinimum = ...
    min(rfMatrix,[],"all","omitnan");

rfMaximum = ...
    max(rfMatrix,[],"all","omitnan");

rfMean = ...
    mean(rfMatrix,"all","omitnan");

%% =========================================================
% CREATE STALE DATE REPORT
%% =========================================================

if ~isempty(priceStaleDates)

    priceVolumeConfirmed = ...
        ismember(priceStaleDates,volumeStaleDates);

    benchmarkConfirmed = ...
        ismember(priceStaleDates,benchStaleDates);

    fullyConfirmed = ...
        priceVolumeConfirmed & benchmarkConfirmed;

    STALE_DATE_REPORT = table( ...
        priceStaleDates, ...
        priceVolumeConfirmed, ...
        benchmarkConfirmed, ...
        fullyConfirmed, ...
        'VariableNames', ...
        { ...
        'Date', ...
        'VolumeAlsoUnchanged', ...
        'BenchmarkAlsoUnchanged', ...
        'FullyConfirmedStale' ...
        });

else

    STALE_DATE_REPORT = table();

end

%% =========================================================
% DATA QUALITY SCORE
%
% Transparent heuristic used only as a QA indicator.
%% =========================================================

qualityScore = 100;

%% Critical issues

if priceDuplicates > 0
    qualityScore = qualityScore - 15;
end

if missingPrices > 0
    qualityScore = qualityScore - 15;
end

if invalidPrices > 0
    qualityScore = qualityScore - 20;
end

if negativeVolumes > 0
    qualityScore = qualityScore - 15;
end

%% Alignment issues

if priceVolumeAlignmentPct < 99
    qualityScore = qualityScore - 10;
end

if benchmarkAlignmentPct < 99
    qualityScore = qualityScore - 10;
end

%% Review flags

if numFullyConfirmedStale > 0
    qualityScore = qualityScore - 3;
end

if numExtremeReturnFlags > 0
    qualityScore = qualityScore - 3;
end

if fundMissing > 0
    qualityScore = qualityScore - 5;
end

qualityScore = ...
    max(0,min(100,qualityScore));

%% Status

if qualityScore >= 90
    qualityStatus = "PASS WITH AUDIT FLAGS";
elseif qualityScore >= 80
    qualityStatus = "PASS WITH REVIEW";
elseif qualityScore >= 65
    qualityStatus = "CAUTION";
else
    qualityStatus = "FAIL";
end

%% =========================================================
% MASTER DATA QUALITY REPORT
%% =========================================================

Metric = [ ...
    "Price observations"
    "Volume observations"
    "Benchmark observations"
    "Risk-free observations"
    "Fundamental observations"
    "Price duplicate dates"
    "Volume duplicate dates"
    "Benchmark duplicate dates"
    "Risk-free duplicate dates"
    "Missing price values"
    "Missing volume values"
    "Missing benchmark values"
    "Missing risk-free values"
    "Invalid/non-positive prices"
    "Invalid benchmark values"
    "Negative volume values"
    "Zero volume values"
    "Price-volume calendar alignment (%)"
    "Price-benchmark calendar alignment (%)"
    "Price-only calendar dates"
    "Volume-only calendar dates"
    "Price dates absent from benchmark"
    "Benchmark dates absent from prices"
    "Weekend observations"
    "All-price stale candidates"
    "Price-volume stale candidates"
    "Fully confirmed stale dates"
    "Extreme return flags"
    "Fundamental missing values"
    "Fundamental duplicate tickers"
    "Government yield minimum (%)"
    "Government yield mean (%)"
    "Government yield maximum (%)"
    "Data quality score"
    ];

Value = [ ...
    height(PRICES)
    height(VOLUME)
    height(BENCH)
    height(RF)
    height(FUND)
    priceDuplicates
    volumeDuplicates
    benchmarkDuplicates
    riskFreeDuplicates
    missingPrices
    missingVolumes
    missingBenchmarks
    missingRiskFree
    invalidPrices
    invalidBenchmarks
    negativeVolumes
    zeroVolumes
    priceVolumeAlignmentPct
    benchmarkAlignmentPct
    numel(priceOnlyDates)
    numel(volumeOnlyDates)
    numel(priceWithoutBench)
    numel(benchWithoutPrice)
    numWeekendRows
    numPriceStale
    numPriceVolumeStale
    numFullyConfirmedStale
    numExtremeReturnFlags
    fundMissing
    fundamentalDuplicateTickers
    rfMinimum
    rfMean
    rfMaximum
    qualityScore
    ];

DATA_QUALITY_REPORT = table( ...
    Metric, ...
    Value);

%% =========================================================
% DISPLAY AUDIT SUMMARY
%% =========================================================

disp(" ");
disp("======================================================");
disp(" PHARMAQUANT DATA QUALITY REPORT");
disp("======================================================");

disp(DATA_QUALITY_REPORT);

fprintf("\nOVERALL DATA QUALITY SCORE: %.0f / 100\n", ...
    qualityScore);

fprintf("STATUS: %s\n", ...
    qualityStatus);

fprintf("\nAll-price stale candidates: %d\n", ...
    numPriceStale);

fprintf("Price-volume stale candidates: %d\n", ...
    numPriceVolumeStale);

fprintf("Fully confirmed stale dates: %d\n", ...
    numFullyConfirmedStale);

fprintf("Extreme return observations flagged: %d\n", ...
    numExtremeReturnFlags);

fprintf("Weekend observations: %d\n", ...
    numWeekendRows);

fprintf("\nPrice-volume alignment: %.2f %%\n", ...
    priceVolumeAlignmentPct);

fprintf("Price-benchmark alignment: %.2f %%\n", ...
    benchmarkAlignmentPct);

disp(" ");

%% =========================================================
% SAVE AUDIT OUTPUTS
%% =========================================================

writetable( ...
    DATA_QUALITY_REPORT, ...
    fullfile( ...
        resultsFolder, ...
        "Data_Quality_Report.csv"));

writetable( ...
    ZERO_RETURN_REPORT, ...
    fullfile( ...
        resultsFolder, ...
        "Zero_Return_Report.csv"));

writetable( ...
    VOLUME_PROFILE, ...
    fullfile( ...
        resultsFolder, ...
        "Volume_Profile.csv"));

if ~isempty(STALE_DATE_REPORT)

    writetable( ...
        STALE_DATE_REPORT, ...
        fullfile( ...
            resultsFolder, ...
            "Stale_Date_Report.csv"));

end

if ~isempty(EXTREME_RETURN_FLAGS)

    writetable( ...
        EXTREME_RETURN_FLAGS, ...
        fullfile( ...
            resultsFolder, ...
            "Extreme_Return_Flags.csv"));

end

%% Parsed/standardized datasets

writetable( ...
    PRICES, ...
    fullfile( ...
        processedFolder, ...
        "parsed_prices.csv"));

writetable( ...
    VOLUME, ...
    fullfile( ...
        processedFolder, ...
        "parsed_volume.csv"));

writetable( ...
    BENCH, ...
    fullfile( ...
        processedFolder, ...
        "parsed_benchmarks.csv"));

writetable( ...
    RF, ...
    fullfile( ...
        processedFolder, ...
        "parsed_risk_free.csv"));

writetable( ...
    FUND, ...
    fullfile( ...
        processedFolder, ...
        "parsed_fundamentals.csv"));

%% =========================================================
% FINAL MESSAGE
%% =========================================================

disp("======================================================");
disp(" PHASE 01 COMPLETE");
disp("======================================================");

disp("Institutional data audit completed successfully.");

disp(" ");
disp("Generated audit outputs:");

disp("results/Data_Quality_Report.csv");
disp("results/Zero_Return_Report.csv");
disp("results/Volume_Profile.csv");
disp("results/Stale_Date_Report.csv (if flags exist)");
disp("results/Extreme_Return_Flags.csv (if flags exist)");

disp(" ");
disp("Generated standardized datasets:");

disp("data/processed/parsed_prices.csv");
disp("data/processed/parsed_volume.csv");
disp("data/processed/parsed_benchmarks.csv");
disp("data/processed/parsed_risk_free.csv");
disp("data/processed/parsed_fundamentals.csv");

disp(" ");
disp("NEXT STEP: review audit findings before cleaning data.");

%% =========================================================
% LOCAL FUNCTION
% READ BLOOMBERG TIME-SERIES CSV
%% =========================================================

function T = readBloombergTimeSeries(filename)

    raw = readcell( ...
        filename, ...
        'TextType','string');

    nRows = size(raw,1);
    nCols = size(raw,2);

    %% -----------------------------------------------------
    % Locate true Bloomberg field header
    % Example:
    %
    % Dates,PX_LAST,PX_LAST,...
    %% -----------------------------------------------------

    fieldRow = NaN;

    maxSearch = min(50,nRows);

    for r = 1:maxSearch

        firstValue = normalizeCellText(raw{r,1});

        if strcmpi(firstValue,"Date") || ...
           strcmpi(firstValue,"Dates")

            fieldRow = r;
            break;

        end

    end

    if isnan(fieldRow)

        error( ...
            "Could not locate 'Dates' header in Bloomberg file: %s", ...
            filename);

    end

    %% -----------------------------------------------------
    % Locate ticker row dynamically
    %
    % Search upward from field row for the first row
    % containing meaningful identifiers in columns 2+
    %% -----------------------------------------------------

    tickerRow = NaN;

    for r = fieldRow-1:-1:1

        rowStrings = strings(1,nCols-1);

        for c = 2:nCols

            rowStrings(c-1) = ...
                normalizeCellText(raw{r,c});

        end

        nonEmpty = ...
            strlength(strtrim(rowStrings)) > 0;

        if sum(nonEmpty) >= 1

            containsSecurityMarker = ...
                any(contains( ...
                upper(rowStrings), ...
                ["EQUITY","INDEX","CURNCY","COMDTY"]));

            if containsSecurityMarker

                tickerRow = r;
                break;

            end

        end

    end

    %% Fallback
    if isnan(tickerRow)
        tickerRow = fieldRow - 2;
    end

    %% -----------------------------------------------------
    % Determine useful number of columns
    %% -----------------------------------------------------

    fieldCodes = strings(1,nCols-1);

    for c = 2:nCols

        fieldCodes(c-1) = ...
            normalizeCellText(raw{fieldRow,c});

    end

    activeColumns = ...
        find(strlength(strtrim(fieldCodes)) > 0);

    if isempty(activeColumns)

        error( ...
            "No Bloomberg data fields detected in: %s", ...
            filename);

    end

    lastDataColumn = ...
        max(activeColumns) + 1;

    %% -----------------------------------------------------
    % Extract ticker names
    %% -----------------------------------------------------

    tickers = strings(1,lastDataColumn-1);

    for c = 2:lastDataColumn

        tickers(c-1) = ...
            normalizeCellText(raw{tickerRow,c});

    end

    %% If ticker is blank, fall back to field code

    for j = 1:numel(tickers)

        if strlength(strtrim(tickers(j))) == 0

            tickers(j) = ...
                fieldCodes(j) + "_" + string(j);

        end

    end

    %% -----------------------------------------------------
    % Build clean MATLAB variable names
    %% -----------------------------------------------------

    cleanNames = strings(size(tickers));

    for j = 1:numel(tickers)

        cleanNames(j) = ...
            cleanSecurityName(tickers(j));

    end

    cleanNames = ...
        matlab.lang.makeUniqueStrings(cleanNames);

    %% -----------------------------------------------------
    % Extract data rows
    %% -----------------------------------------------------

    dataRaw = ...
        raw(fieldRow+1:end,1:lastDataColumn);

    %% Remove completely empty rows

    keepRows = false(size(dataRaw,1),1);

    for r = 1:size(dataRaw,1)

        rowHasData = false;

        for c = 1:size(dataRaw,2)

            val = dataRaw{r,c};

            if ~( ...
                isempty(val) || ...
                (isstring(val) && ismissing(val)) || ...
                (isstring(val) && strlength(strtrim(val)) == 0) )

                rowHasData = true;
                break;

            end

        end

        keepRows(r) = rowHasData;

    end

    dataRaw = ...
        dataRaw(keepRows,:);

    %% -----------------------------------------------------
    % Parse dates FLEXIBLY
    %% -----------------------------------------------------

    dates = ...
        parseBloombergDates(dataRaw(:,1));

    %% -----------------------------------------------------
    % Parse numerical values
    %% -----------------------------------------------------

    numericData = ...
        NaN(size(dataRaw,1),lastDataColumn-1);

    for c = 2:lastDataColumn

        numericData(:,c-1) = ...
            cellColumnToDouble(dataRaw(:,c));

    end

    %% -----------------------------------------------------
    % Remove rows whose date could not be parsed
    %% -----------------------------------------------------

    validDate = ...
        ~isnat(dates);

    dates = ...
        dates(validDate);

    numericData = ...
        numericData(validDate,:);

    %% -----------------------------------------------------
    % Construct table cleanly
    %% -----------------------------------------------------

    T = array2table( ...
        numericData, ...
        'VariableNames', ...
        cellstr(cleanNames));

    T = addvars( ...
        T, ...
        dates, ...
        'Before',1, ...
        'NewVariableNames',"Date");

    fprintf( ...
        "  Parsed %s: %d observations, %d market series\n", ...
        filename, ...
        height(T), ...
        width(T)-1);

end

%% =========================================================
% LOCAL FUNCTION
% READ BLOOMBERG FUNDAMENTALS
%% =========================================================

function T = readBloombergFundamentals(filename)

    raw = readcell( ...
        filename, ...
        'TextType','string');

    nCols = size(raw,2);

    %% Bloomberg convention:
    % Row 1 descriptive labels
    % Row 2 field mnemonics
    % Row 3+ security observations

    descriptive = strings(1,nCols);
    fieldCodes = strings(1,nCols);

    for c = 1:nCols

        descriptive(c) = ...
            normalizeCellText(raw{1,c});

        if size(raw,1) >= 2

            fieldCodes(c) = ...
                normalizeCellText(raw{2,c});

        end

    end

    %% First column represents ticker/security

    variableNames = strings(1,nCols);

    variableNames(1) = "Ticker";

    for c = 2:nCols

        if strlength(strtrim(fieldCodes(c))) > 0

            candidate = fieldCodes(c);

        elseif strlength(strtrim(descriptive(c))) > 0

            candidate = descriptive(c);

        else

            candidate = "Field_" + string(c);

        end

        candidate = ...
            matlab.lang.makeValidName(candidate);

        variableNames(c) = candidate;

    end

    variableNames = ...
        matlab.lang.makeUniqueStrings(variableNames);

    %% Data

    dataRaw = raw(3:end,:);

    %% Remove empty rows

    keepRows = false(size(dataRaw,1),1);

    for r = 1:size(dataRaw,1)

        tickerText = ...
            normalizeCellText(dataRaw{r,1});

        keepRows(r) = ...
            strlength(strtrim(tickerText)) > 0;

    end

    dataRaw = ...
        dataRaw(keepRows,:);

    ticker = strings(size(dataRaw,1),1);

    for r = 1:size(dataRaw,1)

        ticker(r) = ...
            normalizeCellText(dataRaw{r,1});

    end

    %% Construct result table

    T = table(ticker, ...
        'VariableNames',{'Ticker'});

    for c = 2:nCols

        numericColumn = ...
            cellColumnToDouble(dataRaw(:,c));

        T.(variableNames(c)) = ...
            numericColumn;

    end

    fprintf( ...
        "  Parsed %s: %d companies, %d fundamental fields\n", ...
        filename, ...
        height(T), ...
        width(T)-1);

end

%% =========================================================
% LOCAL FUNCTION
% FLEXIBLE BLOOMBERG DATE PARSER
%% =========================================================

function dates = parseBloombergDates(column)

    n = numel(column);

    dates = NaT(n,1);

    formats = [ ...
        "M/d/yyyy"
        "MM/dd/yyyy"
        "M/d/yy"
        "MM/dd/yy"
        "yyyy-MM-dd"
        "d-MMM-yyyy"
        "dd-MMM-yyyy"
        "d-MMM-yy"
        "dd-MMM-yy"
        ];

    for i = 1:n

        value = column{i};

        %% Already datetime
        if isdatetime(value)

            dates(i) = value;
            continue;

        end

        %% Excel serial number
        if isnumeric(value) && isscalar(value) && ~isnan(value)

            try
                dates(i) = datetime( ...
                    value, ...
                    'ConvertFrom','excel');

                continue;
            catch
            end

        end

        textValue = ...
            normalizeCellText(value);

        if strlength(textValue) == 0
            continue;
        end

        parsed = false;

        for f = 1:numel(formats)

            try

                candidate = datetime( ...
                    textValue, ...
                    'InputFormat',formats(f), ...
                    'Locale','en_US');

                if ~isnat(candidate)

                    dates(i) = candidate;
                    parsed = true;
                    break;

                end

            catch
            end

        end

        %% MATLAB auto-detection as last resort

        if ~parsed

            try

                candidate = datetime( ...
                    textValue, ...
                    'Locale','en_US');

                if ~isnat(candidate)
                    dates(i) = candidate;
                end

            catch
            end

        end

    end

end

%% =========================================================
% LOCAL FUNCTION
% MIXED BLOOMBERG CELL -> DOUBLE
%% =========================================================

function x = cellColumnToDouble(column)

    n = numel(column);

    x = NaN(n,1);

    for i = 1:n

        value = column{i};

        if isnumeric(value)

            if isscalar(value)
                x(i) = double(value);
            end

        elseif islogical(value)

            x(i) = double(value);

        else

            textValue = ...
                normalizeCellText(value);

            if strlength(textValue) == 0
                continue;
            end

            %% Remove formatting characters

            textValue = erase(textValue,",");
            textValue = erase(textValue,"%");

            %% Bloomberg missing-value symbols

            if any(strcmpi( ...
                    textValue, ...
                    ["N/A","NA","#N/A","-","--","NM"]))

                continue;

            end

            valueNumeric = ...
                str2double(textValue);

            if ~isnan(valueNumeric)
                x(i) = valueNumeric;
            end

        end

    end

end

%% =========================================================
% LOCAL FUNCTION
% SECURITY NAME CLEANER
%% =========================================================

function cleanName = cleanSecurityName(rawName)

    name = string(rawName);

    name = strtrim(name);

    %% Known Bloomberg mappings

    mappingFrom = [ ...
        "GNP IN Equity"
        "SUNP IN Equity"
        "CIPLA IN Equity"
        "DRRD IN Equity"
        "LPC IN Equity"
        "NIFTY Index"
        "NSEPHRM Index"
        "GIND10YR Index"
        ];

    mappingTo = [ ...
        "Glenmark"
        "SunPharma"
        "Cipla"
        "DrReddys"
        "Lupin"
        "NIFTY50"
        "NIFTYPharma"
        "India10Y"
        ];

    idx = ...
        find(strcmpi(name,mappingFrom),1);

    if ~isempty(idx)

        cleanName = mappingTo(idx);
        return;

    end

    %% Generic cleaner for future Bloomberg exports

    name = regexprep( ...
        name, ...
        '\s+(Equity|Index|Curncy|Comdty)$', ...
        '', ...
        'ignorecase');

    cleanName = ...
        matlab.lang.makeValidName(name);

end

%% =========================================================
% LOCAL FUNCTION
% NORMALIZE MIXED CELL CONTENT
%% =========================================================

function output = normalizeCellText(value)

    if isempty(value)

        output = "";
        return;

    end

    if ismissing(value)

        output = "";
        return;

    end

    if isstring(value)

        output = strtrim(value);
        return;

    end

    if ischar(value)

        output = strtrim(string(value));
        return;

    end

    if isnumeric(value)

        if isscalar(value)

            output = string(value);

        else

            output = "";

        end

        return;

    end

    try
        output = strtrim(string(value));
    catch
        output = "";
    end

end