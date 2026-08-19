from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 02
# PEER FUNDAMENTAL ANALYTICS & KPI ENGINE
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

COMPANY_ORDER = [
    "Glenmark",
    "Sun Pharma",
    "Cipla",
    "Dr Reddy's",
    "Lupin",
]

COLORS = {
    "Glenmark": "#2563EB",
    "Sun Pharma": "#F59E0B",
    "Cipla": "#10B981",
    "Dr Reddy's": "#EF4444",
    "Lupin": "#8B5CF6",
}


# ============================================================
# FIELD-MATCHING LIBRARY
#
# Bloomberg exports occasionally differ in human-readable
# metric names. We therefore prefer mnemonics but allow
# descriptive fallbacks.
# ============================================================

FIELD_MAP = {

    "Revenue": {
        "mnemonics": [
            "SALES_REV_TURN",
            "REVENUE",
        ],
        "keywords": [
            "revenue",
            "sales/revenue",
            "sales revenue",
        ],
    },

    "EBITDA": {
        "mnemonics": [
            "EBITDA",
        ],
        "keywords": [
            "ebitda",
        ],
        "exclude": [
            "margin",
        ],
    },

    "EBITDA_Margin": {
        "mnemonics": [
            "EBITDA_MARGIN",
        ],
        "keywords": [
            "ebitda margin",
        ],
    },

    "EPS": {
        "mnemonics": [
            "IS_EPS",
            "TRAIL_12M_EPS",
            "BEST_EPS",
        ],
        "keywords": [
            "eps",
            "earnings per share",
        ],
        "exclude": [
            "growth",
            "estimate",
            "diluted shares",
        ],
    },

    "Net_Income": {
        "mnemonics": [
            "NET_INCOME",
            "NET_INC",
            "NET_INCOME_ADJ",
        ],
        "keywords": [
            "net income",
            "adjusted net income",
        ],
    },

    "ROE": {
        "mnemonics": [
            "RETURN_COM_EQY",
        ],
        "keywords": [
            "return on common equity",
            "return on equity",
            "roe",
        ],
    },

    "ROCE": {
        "mnemonics": [
            "NORMALIZED_ROCE",
            "RETURN_ON_CAPITAL",
        ],
        "keywords": [
            "return on capital employed",
            "roce",
            "return on capital",
        ],
    },

    "RND": {
        "mnemonics": [
            "IS_RD_EXPEND",
            "R_D_EXPENSE",
        ],
        "keywords": [
            "research & development",
            "research and development",
            "r&d",
        ],
    },

    "Cash": {
        "mnemonics": [
            "BS_CASH_NEAR_CASH_ITEM",
            "CASH_AND_EQUIVALENTS",
        ],
        "keywords": [
            "cash and equivalents",
            "cash & equivalents",
            "cash and near cash",
        ],
    },

    "Total_Debt": {
        "mnemonics": [
            "SHORT_AND_LONG_TERM_DEBT",
            "TOTAL_DEBT",
        ],
        "keywords": [
            "total debt",
            "short and long term debt",
        ],
    },

    "Net_Debt": {
        "mnemonics": [
            "NET_DEBT",
        ],
        "keywords": [
            "net debt",
        ],
    },

    "Current_Ratio": {
        "mnemonics": [
            "CUR_RATIO",
        ],
        "keywords": [
            "current ratio",
        ],
    },

    "Operating_Cash_Flow": {
        "mnemonics": [
            "CF_CASH_FROM_OPER",
            "CASH_FROM_OPER",
        ],
        "keywords": [
            "cash from operating activities",
            "operating cash flow",
        ],
    },

    "Free_Cash_Flow": {
        "mnemonics": [
            "FREE_CASH_FLOW",
            "CF_FREE_CASH_FLOW",
        ],
        "keywords": [
            "free cash flow",
        ],
    },
}


# ============================================================
# LOAD DATA
# ============================================================

def load_csv(name: str) -> pd.DataFrame:

    path = PROCESSED / name

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


fund = load_csv("peer_fundamentals_long.csv")
income = load_csv("peer_income_statement_long.csv")
balance = load_csv("peer_balance_sheet_long.csv")
cashflow = load_csv("peer_cash_flow_long.csv")
peer_comps = load_csv("peer_comps_snapshot_clean.csv")


# ============================================================
# BASIC VALIDATION
# ============================================================

required = {
    "fundamentals": fund,
    "income": income,
    "balance": balance,
}

for name, df in required.items():

    if df.empty:
        raise RuntimeError(
            f"Required processed dataset missing: {name}"
        )

    needed = {
        "Company",
        "Metric",
        "FieldMnemonic",
        "PeriodType",
        "FiscalYear",
        "Value",
    }

    missing = needed - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{name} missing columns: {sorted(missing)}"
        )


# ============================================================
# CLEAN NUMERIC REPRESENTATION
# ============================================================

def normalize(df: pd.DataFrame) -> pd.DataFrame:

    x = df.copy()

    x["Company"] = x["Company"].astype(str)
    x["Metric"] = x["Metric"].astype(str)
    x["FieldMnemonic"] = x["FieldMnemonic"].fillna("").astype(str)

    x["FiscalYear"] = pd.to_numeric(
        x["FiscalYear"],
        errors="coerce",
    )

    x["NumericValue"] = pd.to_numeric(
        x["Value"],
        errors="coerce",
    )

    return x


fund = normalize(fund)
income = normalize(income)
balance = normalize(balance)

if not cashflow.empty:
    cashflow = normalize(cashflow)


# ============================================================
# FIELD EXTRACTION
# ============================================================

def field_rows(
    df: pd.DataFrame,
    field_key: str,
) -> pd.DataFrame:

    spec = FIELD_MAP[field_key]

    mnemonic = (
        df["FieldMnemonic"]
        .str.upper()
        .isin(
            [
                x.upper()
                for x in spec.get(
                    "mnemonics",
                    []
                )
            ]
        )
    )

    metric_lower = (
        df["Metric"]
        .str.lower()
    )

    keyword_match = pd.Series(
        False,
        index=df.index,
    )

    for keyword in spec.get(
        "keywords",
        []
    ):
        keyword_match |= metric_lower.str.contains(
            re.escape(keyword.lower()),
            na=False,
        )

    matched = mnemonic | keyword_match

    for excluded in spec.get(
        "exclude",
        []
    ):
        matched &= ~metric_lower.str.contains(
            re.escape(excluded.lower()),
            na=False,
        )

    output = df[
        matched
        & df["NumericValue"].notna()
    ].copy()

    return output


def extract_metric(
    datasets: list[pd.DataFrame],
    field_key: str,
    period_type: str | None = None,
) -> pd.DataFrame:

    blocks = []

    for df in datasets:

        if df.empty:
            continue

        rows = field_rows(
            df,
            field_key,
        )

        if period_type is not None:

            rows = rows[
                rows["PeriodType"]
                == period_type
            ]

        blocks.append(rows)

    if not blocks:

        return pd.DataFrame()

    x = pd.concat(
        blocks,
        ignore_index=True,
    )

    # Prefer one clean value per company/year.
    # Existing dataset order means highlights generally
    # appears before detailed statement fallbacks.
    x = (
        x
        .sort_values(
            [
                "Company",
                "FiscalYear",
            ]
        )
        .drop_duplicates(
            [
                "Company",
                "FiscalYear",
            ],
            keep="first",
        )
    )

    return x


# ============================================================
# CAGR
# ============================================================

def calculate_cagr(
    series: pd.DataFrame,
    start_year: int,
    end_year: int,
):

    result = {}

    for company in COMPANY_ORDER:

        c = series[
            series["Company"] == company
        ]

        start = c[
            c["FiscalYear"] == start_year
        ]["NumericValue"]

        end = c[
            c["FiscalYear"] == end_year
        ]["NumericValue"]

        if start.empty or end.empty:
            result[company] = np.nan
            continue

        a = float(start.iloc[0])
        b = float(end.iloc[0])

        years = end_year - start_year

        if (
            years <= 0
            or not np.isfinite(a)
            or not np.isfinite(b)
            or a <= 0
            or b <= 0
        ):
            result[company] = np.nan
            continue

        result[company] = (
            (b / a) ** (1 / years)
            - 1
        )

    return result


# ============================================================
# LATEST / FORWARD VALUE
# ============================================================

def value_for_period(
    rows: pd.DataFrame,
    company: str,
    fiscal_year: int,
):

    x = rows[
        (rows["Company"] == company)
        &
        (rows["FiscalYear"] == fiscal_year)
    ]

    if x.empty:
        return np.nan

    return float(
        x["NumericValue"].iloc[0]
    )


# ============================================================
# EXTRACT CORE METRICS
# ============================================================

revenue_actual = extract_metric(
    [fund, income],
    "Revenue",
    "Actual",
)

revenue_est = extract_metric(
    [fund, income],
    "Revenue",
    "Estimate",
)

ebitda_actual = extract_metric(
    [fund, income],
    "EBITDA",
    "Actual",
)

ebitda_est = extract_metric(
    [fund, income],
    "EBITDA",
    "Estimate",
)

margin_actual = extract_metric(
    [fund, income],
    "EBITDA_Margin",
    "Actual",
)

margin_est = extract_metric(
    [fund, income],
    "EBITDA_Margin",
    "Estimate",
)

eps_actual = extract_metric(
    [fund, income],
    "EPS",
    "Actual",
)

eps_est = extract_metric(
    [fund, income],
    "EPS",
    "Estimate",
)

rnd_actual = extract_metric(
    [income],
    "RND",
    "Actual",
)

roe_actual = extract_metric(
    [fund, income, balance],
    "ROE",
    "Actual",
)

roce_actual = extract_metric(
    [fund, income, balance],
    "ROCE",
    "Actual",
)

cash_actual = extract_metric(
    [balance],
    "Cash",
    "Actual",
)

debt_actual = extract_metric(
    [balance],
    "Total_Debt",
    "Actual",
)

net_debt_actual = extract_metric(
    [balance],
    "Net_Debt",
    "Actual",
)

current_ratio_actual = extract_metric(
    [balance],
    "Current_Ratio",
    "Actual",
)

fcf_actual = extract_metric(
    [cashflow],
    "Free_Cash_Flow",
    "Actual",
)

ocf_actual = extract_metric(
    [cashflow],
    "Operating_Cash_Flow",
    "Actual",
)


# ============================================================
# KPI ENGINE
# ============================================================

revenue_cagr = calculate_cagr(
    revenue_actual,
    2022,
    2026,
)

ebitda_cagr = calculate_cagr(
    ebitda_actual,
    2022,
    2026,
)

eps_cagr = calculate_cagr(
    eps_actual,
    2022,
    2026,
)


rows = []

for company in COMPANY_ORDER:

    rev26 = value_for_period(
        revenue_actual,
        company,
        2026,
    )

    rev27 = value_for_period(
        revenue_est,
        company,
        2027,
    )

    rev28 = value_for_period(
        revenue_est,
        company,
        2028,
    )

    ebitda26 = value_for_period(
        ebitda_actual,
        company,
        2026,
    )

    ebitda27 = value_for_period(
        ebitda_est,
        company,
        2027,
    )

    margin26 = value_for_period(
        margin_actual,
        company,
        2026,
    )

    margin27 = value_for_period(
        margin_est,
        company,
        2027,
    )

    eps26 = value_for_period(
        eps_actual,
        company,
        2026,
    )

    eps27 = value_for_period(
        eps_est,
        company,
        2027,
    )

    rnd26 = value_for_period(
        rnd_actual,
        company,
        2026,
    )

    roe26 = value_for_period(
        roe_actual,
        company,
        2026,
    )

    roce26 = value_for_period(
        roce_actual,
        company,
        2026,
    )

    cash26 = value_for_period(
        cash_actual,
        company,
        2026,
    )

    debt26 = value_for_period(
        debt_actual,
        company,
        2026,
    )

    net_debt26 = value_for_period(
        net_debt_actual,
        company,
        2026,
    )

    current_ratio26 = value_for_period(
        current_ratio_actual,
        company,
        2026,
    )

    fcf26 = value_for_period(
        fcf_actual,
        company,
        2026,
    )

    ocf26 = value_for_period(
        ocf_actual,
        company,
        2026,
    )

    revenue_growth_27 = (
        rev27 / rev26 - 1
        if (
            np.isfinite(rev26)
            and np.isfinite(rev27)
            and rev26 != 0
        )
        else np.nan
    )

    revenue_growth_28 = (
        rev28 / rev27 - 1
        if (
            np.isfinite(rev27)
            and np.isfinite(rev28)
            and rev27 != 0
        )
        else np.nan
    )

    ebitda_growth_27 = (
        ebitda27 / ebitda26 - 1
        if (
            np.isfinite(ebitda26)
            and np.isfinite(ebitda27)
            and ebitda26 != 0
        )
        else np.nan
    )

    eps_growth_27 = (
        eps27 / eps26 - 1
        if (
            np.isfinite(eps26)
            and np.isfinite(eps27)
            and eps26 != 0
        )
        else np.nan
    )

    rnd_intensity = (
        rnd26 / rev26
        if (
            np.isfinite(rnd26)
            and np.isfinite(rev26)
            and rev26 != 0
        )
        else np.nan
    )

    net_debt_to_ebitda = (
        net_debt26 / ebitda26
        if (
            np.isfinite(net_debt26)
            and np.isfinite(ebitda26)
            and ebitda26 != 0
        )
        else np.nan
    )

    fcf_margin = (
        fcf26 / rev26
        if (
            np.isfinite(fcf26)
            and np.isfinite(rev26)
            and rev26 != 0
        )
        else np.nan
    )

    ocf_margin = (
        ocf26 / rev26
        if (
            np.isfinite(ocf26)
            and np.isfinite(rev26)
            and rev26 != 0
        )
        else np.nan
    )

    rows.append(
        {
            "Company": company,

            "Revenue_FY26": rev26,
            "Revenue_CAGR_FY22_26":
                revenue_cagr.get(
                    company,
                    np.nan,
                ),

            "Revenue_Growth_FY27E":
                revenue_growth_27,

            "Revenue_Growth_FY28E":
                revenue_growth_28,

            "EBITDA_FY26":
                ebitda26,

            "EBITDA_CAGR_FY22_26":
                ebitda_cagr.get(
                    company,
                    np.nan,
                ),

            "EBITDA_Growth_FY27E":
                ebitda_growth_27,

            "EBITDA_Margin_FY26":
                margin26,

            "EBITDA_Margin_FY27E":
                margin27,

            "EPS_FY26":
                eps26,

            "EPS_CAGR_FY22_26":
                eps_cagr.get(
                    company,
                    np.nan,
                ),

            "EPS_Growth_FY27E":
                eps_growth_27,

            "RND_FY26":
                rnd26,

            "RND_Intensity_FY26":
                rnd_intensity,

            "ROE_FY26":
                roe26,

            "ROCE_FY26":
                roce26,

            "Cash_FY26":
                cash26,

            "Debt_FY26":
                debt26,

            "Net_Debt_FY26":
                net_debt26,

            "Net_Debt_to_EBITDA":
                net_debt_to_ebitda,

            "Current_Ratio_FY26":
                current_ratio26,

            "FCF_FY26":
                fcf26,

            "FCF_Margin_FY26":
                fcf_margin,

            "OCF_Margin_FY26":
                ocf_margin,
        }
    )


KPI = pd.DataFrame(rows)


# ============================================================
# CURRENT VALUATION SNAPSHOT
# ============================================================

VALUATION = pd.DataFrame(
    {"Company": COMPANY_ORDER}
)


if not peer_comps.empty:

    peer_comps["Company"] = (
        peer_comps["Company"]
        .astype(str)
    )

    candidate_map = {

        "Price": [
            "PX_LAST",
        ],

        "MarketCap": [
            "CUR_MKT_CAP",
        ],

        "ForwardPE": [
            "BEST_PE_RATIO",
        ],

        "ForwardEV_EBITDA": [
            "BEST_EV_TO_BEST_EBITDA",
        ],

        "PriceToBook": [
            "PX_TO_BOOK_RATIO",
        ],

        "DebtToEquity": [
            "TOT_DEBT_TO_TOT_EQY",
        ],

        "CurrentROE": [
            "RETURN_COM_EQY",
        ],

        "ROC_WACC": [
            "ROC_WACC_RATIO",
        ],
    }

    for output_col, candidates in candidate_map.items():

        selected = None

        for candidate in candidates:

            if candidate in peer_comps.columns:
                selected = candidate
                break

        if selected is None:
            continue

        temp = peer_comps[
            [
                "Company",
                selected,
            ]
        ].copy()

        temp[selected] = pd.to_numeric(
            temp[selected],
            errors="coerce",
        )

        temp = temp.rename(
            columns={
                selected:
                    output_col
            }
        )

        VALUATION = VALUATION.merge(
            temp,
            on="Company",
            how="left",
        )


# Existing clean Bloomberg peer snapshot from MATLAB pull
old_snapshot_path = (
    PROCESSED
    / "parsed_fundamentals.csv"
)

if old_snapshot_path.exists():

    previous = pd.read_csv(
        old_snapshot_path
    )

    if "Ticker" in previous.columns:

        ticker_company = {
            "GNP IN Equity": "Glenmark",
            "SUNP IN Equity": "Sun Pharma",
            "CIPLA IN Equity": "Cipla",
            "DRRD IN Equity": "Dr Reddy's",
            "LPC IN Equity": "Lupin",
        }

        previous["Company"] = (
            previous["Ticker"]
            .map(ticker_company)
        )

        fallback_fields = {
            "PE_RATIO": "PE",
            "EBITDA_MARGIN":
                "Snapshot_EBITDA_Margin",
            "RETURN_COM_EQY":
                "Snapshot_ROE",
            "NORMALIZED_ROCE":
                "Snapshot_ROCE",
            "CUR_MKT_CAP":
                "Snapshot_MarketCap",
        }

        keep = [
            "Company",
        ]

        rename = {}

        for source, target in fallback_fields.items():

            if source in previous.columns:

                keep.append(source)
                rename[source] = target

        previous = (
            previous[keep]
            .rename(
                columns=rename
            )
        )

        VALUATION = VALUATION.merge(
            previous,
            on="Company",
            how="left",
        )


# ============================================================
# MERGED MASTER PEER ANALYTICS TABLE
# ============================================================

MASTER = KPI.merge(
    VALUATION,
    on="Company",
    how="left",
)


# ============================================================
# SCORING ENGINE
#
# Percentile ranks are cross-sectional within five peers.
# Higher = better, unless explicitly inverted.
# ============================================================

def percentile_score(
    series: pd.Series,
    higher_is_better: bool = True,
) -> pd.Series:

    x = pd.to_numeric(
        series,
        errors="coerce",
    )

    ranked = x.rank(
        pct=True,
        method="average",
    )

    if not higher_is_better:
        ranked = 1 - ranked + (
            1 / max(
                1,
                x.notna().sum(),
            )
        )

    return ranked * 100


# Growth
MASTER["Score_Revenue_CAGR"] = percentile_score(
    MASTER["Revenue_CAGR_FY22_26"]
)

MASTER["Score_Forward_Revenue"] = percentile_score(
    MASTER["Revenue_Growth_FY27E"]
)

MASTER["Score_Forward_EBITDA"] = percentile_score(
    MASTER["EBITDA_Growth_FY27E"]
)

MASTER["Score_Forward_EPS"] = percentile_score(
    MASTER["EPS_Growth_FY27E"]
)


# Profitability
MASTER["Score_EBITDA_Margin"] = percentile_score(
    MASTER["EBITDA_Margin_FY26"]
)

roe_source = (
    MASTER["ROE_FY26"]
    if MASTER["ROE_FY26"].notna().any()
    else MASTER.get(
        "Snapshot_ROE",
        pd.Series(
            np.nan,
            index=MASTER.index,
        ),
    )
)

roce_source = (
    MASTER["ROCE_FY26"]
    if MASTER["ROCE_FY26"].notna().any()
    else MASTER.get(
        "Snapshot_ROCE",
        pd.Series(
            np.nan,
            index=MASTER.index,
        ),
    )
)

MASTER["Score_ROE"] = percentile_score(
    roe_source
)

MASTER["Score_ROCE"] = percentile_score(
    roce_source
)


# Balance-sheet strength:
# lower net debt / EBITDA is preferable.
MASTER["Score_Leverage"] = percentile_score(
    MASTER["Net_Debt_to_EBITDA"],
    higher_is_better=False,
)

MASTER["Score_Current_Ratio"] = percentile_score(
    MASTER["Current_Ratio_FY26"]
)


# Valuation:
# Lower P/E or forward P/E is preferable.
pe_source = None

if (
    "ForwardPE" in MASTER.columns
    and MASTER["ForwardPE"]
    .notna()
    .any()
):
    pe_source = MASTER["ForwardPE"]

elif (
    "PE" in MASTER.columns
):
    pe_source = MASTER["PE"]

else:
    pe_source = pd.Series(
        np.nan,
        index=MASTER.index,
    )


MASTER["Score_Valuation_PE"] = percentile_score(
    pe_source,
    higher_is_better=False,
)


# ============================================================
# COMPONENT SCORES
# ============================================================

def row_mean(columns):

    return (
        MASTER[columns]
        .mean(
            axis=1,
            skipna=True,
        )
    )


MASTER["GrowthScore"] = row_mean(
    [
        "Score_Revenue_CAGR",
        "Score_Forward_Revenue",
        "Score_Forward_EBITDA",
        "Score_Forward_EPS",
    ]
)


MASTER["ProfitabilityScore"] = row_mean(
    [
        "Score_EBITDA_Margin",
        "Score_ROE",
        "Score_ROCE",
    ]
)


MASTER["BalanceSheetScore"] = row_mean(
    [
        "Score_Leverage",
        "Score_Current_Ratio",
    ]
)


MASTER["ValuationScore"] = row_mean(
    [
        "Score_Valuation_PE",
    ]
)


# ============================================================
# PHARMAQUANT FUNDAMENTAL SCORE
#
# Transparent weights:
#
# Growth          35%
# Profitability   30%
# Balance sheet   20%
# Valuation       15%
#
# If a component is unavailable, weights are dynamically
# renormalized rather than assigning zero.
# ============================================================

COMPONENT_WEIGHTS = {
    "GrowthScore": 0.35,
    "ProfitabilityScore": 0.30,
    "BalanceSheetScore": 0.20,
    "ValuationScore": 0.15,
}


def weighted_score(row):

    numerator = 0.0
    denominator = 0.0

    for column, weight in COMPONENT_WEIGHTS.items():

        value = row[column]

        if pd.notna(value):

            numerator += (
                value
                * weight
            )

            denominator += weight

    if denominator == 0:
        return np.nan

    return (
        numerator
        / denominator
    )


MASTER["FundamentalScore"] = MASTER.apply(
    weighted_score,
    axis=1,
)


MASTER["FundamentalRank"] = (
    MASTER["FundamentalScore"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype("Int64")
)


MASTER = MASTER.sort_values(
    "FundamentalRank"
)


# ============================================================
# SAVE TABLES
# ============================================================

MASTER.to_csv(
    RESULTS
    / "Python_Peer_Fundamental_KPI_Scorecard.csv",
    index=False,
)


score_columns = [
    "Company",
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "ValuationScore",
    "FundamentalScore",
    "FundamentalRank",
]


MASTER[
    score_columns
].to_csv(
    RESULTS
    / "Python_Peer_Fundamental_Ranking.csv",
    index=False,
)


# ============================================================
# TREND DATA FOR VISUALS
# ============================================================

trend_metrics = {
    "Revenue": revenue_actual,
    "EBITDA": ebitda_actual,
    "EBITDA Margin": margin_actual,
    "EPS": eps_actual,
}


TREND = []

for metric_name, dataset in trend_metrics.items():

    if dataset.empty:
        continue

    for _, row in dataset.iterrows():

        TREND.append(
            {
                "Company":
                    row["Company"],

                "Metric":
                    metric_name,

                "FiscalYear":
                    row["FiscalYear"],

                "Value":
                    row["NumericValue"],
            }
        )


TREND = pd.DataFrame(
    TREND
)

TREND.to_csv(
    RESULTS
    / "Python_Peer_Fundamental_Trends.csv",
    index=False,
)


# ============================================================
# FIGURE P01 — REVENUE GROWTH
# ============================================================

rev_plot = revenue_actual[
    revenue_actual["FiscalYear"]
    .between(
        2022,
        2026,
    )
].copy()


fig = px.line(
    rev_plot,
    x="FiscalYear",
    y="NumericValue",
    color="Company",
    markers=True,
    title=(
        "Indian Pharma Peer Revenue Evolution "
        "| FY2022–FY2026"
    ),
    color_discrete_map=COLORS,
)

fig.update_layout(
    template="plotly_white",
    xaxis_title="Fiscal Year",
    yaxis_title="Revenue",
    legend_title="Company",
)

fig.write_html(
    FIGURES
    / "P01_Peer_Revenue_Growth.html"
)


# ============================================================
# FIGURE P02 — EBITDA MARGIN
# ============================================================

if not margin_actual.empty:

    margin_plot = margin_actual[
        margin_actual["FiscalYear"]
        .between(
            2022,
            2026,
        )
    ].copy()

    fig = px.line(
        margin_plot,
        x="FiscalYear",
        y="NumericValue",
        color="Company",
        markers=True,
        title=(
            "EBITDA Margin Evolution "
            "| Indian Pharma Peers"
        ),
        color_discrete_map=COLORS,
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Fiscal Year",
        yaxis_title="EBITDA Margin",
    )

    fig.write_html(
        FIGURES
        / "P02_Peer_EBITDA_Margin.html"
    )


# ============================================================
# FIGURE P03 — FORWARD GROWTH vs PROFITABILITY
# ============================================================

plot_data = MASTER[
    [
        "Company",
        "Revenue_Growth_FY27E",
        "EBITDA_Margin_FY26",
        "Revenue_FY26",
        "FundamentalScore",
    ]
].copy()


fig = px.scatter(
    plot_data,
    x="Revenue_Growth_FY27E",
    y="EBITDA_Margin_FY26",
    size="Revenue_FY26",
    color="FundamentalScore",
    text="Company",
    hover_name="Company",
    title=(
        "Forward Growth vs Current Profitability"
    ),
)

fig.update_traces(
    textposition="top center"
)

fig.update_layout(
    template="plotly_white",
    xaxis_title="FY2027E Revenue Growth",
    yaxis_title="FY2026 EBITDA Margin",
)

fig.write_html(
    FIGURES
    / "P03_Growth_vs_Profitability.html"
)


# ============================================================
# FIGURE P04 — FUNDAMENTAL COMPONENT SCORECARD
# ============================================================

score_long = MASTER[
    [
        "Company",
        "GrowthScore",
        "ProfitabilityScore",
        "BalanceSheetScore",
        "ValuationScore",
    ]
].melt(
    id_vars="Company",
    var_name="Component",
    value_name="Score",
)


fig = px.bar(
    score_long,
    x="Company",
    y="Score",
    color="Component",
    barmode="group",
    title=(
        "PharmaQuant Fundamental Component Scores"
    ),
)

fig.update_layout(
    template="plotly_white",
    yaxis_title="Peer Percentile Score / 100",
)

fig.write_html(
    FIGURES
    / "P04_Fundamental_Component_Scores.html"
)


# ============================================================
# FIGURE P05 — OVERALL FUNDAMENTAL RANKING
# ============================================================

rank_plot = MASTER.sort_values(
    "FundamentalScore",
    ascending=True,
)


fig = px.bar(
    rank_plot,
    x="FundamentalScore",
    y="Company",
    orientation="h",
    text="FundamentalScore",
    title=(
        "PharmaQuant Fundamental Ranking"
    ),
    color="FundamentalScore",
)

fig.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)

fig.update_layout(
    template="plotly_white",
    xaxis_title="Fundamental Score / 100",
    yaxis_title="",
)

fig.write_html(
    FIGURES
    / "P05_Fundamental_Ranking.html"
)


# ============================================================
# FIGURE P06 — R&D INTENSITY
# ============================================================

rnd_plot = MASTER[
    [
        "Company",
        "RND_Intensity_FY26",
    ]
].dropna()


if not rnd_plot.empty:

    fig = px.bar(
        rnd_plot,
        x="Company",
        y="RND_Intensity_FY26",
        text="RND_Intensity_FY26",
        title=(
            "FY2026 R&D Intensity "
            "| Pharma Innovation Investment"
        ),
        color="Company",
        color_discrete_map=COLORS,
    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside",
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_tickformat=".1%",
        yaxis_title="R&D / Revenue",
        showlegend=False,
    )

    fig.write_html(
        FIGURES
        / "P06_RND_Intensity.html"
    )


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("=" * 68)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 02 - PEER FUNDAMENTAL ANALYTICS")
print("=" * 68)

display_cols = [
    "Company",
    "Revenue_CAGR_FY22_26",
    "Revenue_Growth_FY27E",
    "EBITDA_Margin_FY26",
    "EPS_Growth_FY27E",
    "RND_Intensity_FY26",
    "Net_Debt_to_EBITDA",
    "FundamentalScore",
    "FundamentalRank",
]

print("\nPEER KPI & FUNDAMENTAL RANKING\n")

print(
    MASTER[
        display_cols
    ].to_string(
        index=False
    )
)


print("\n" + "=" * 68)
print(" FUNDAMENTAL COMPONENT SCORES")
print("=" * 68)

print(
    MASTER[
        score_columns
    ].to_string(
        index=False
    )
)


best_company = (
    MASTER
    .sort_values(
        "FundamentalScore",
        ascending=False,
    )
    .iloc[0]
)


print("\n" + "=" * 68)
print(" PHASE 02 COMPLETE")
print("=" * 68)

print(
    f"Highest Fundamental Score: "
    f"{best_company['Company']}"
)

print(
    f"Score: "
    f"{best_company['FundamentalScore']:.1f} / 100"
)

print(
    f"Companies analyzed: "
    f"{len(MASTER)}"
)

print("\nOutputs saved:")

print(
    "results/"
    "Python_Peer_Fundamental_KPI_Scorecard.csv"
)

print(
    "results/"
    "Python_Peer_Fundamental_Ranking.csv"
)

print(
    "results/"
    "Python_Peer_Fundamental_Trends.csv"
)

print("\nInteractive Plotly figures:")

print(
    "P01_Peer_Revenue_Growth.html"
)

print(
    "P02_Peer_EBITDA_Margin.html"
)

print(
    "P03_Growth_vs_Profitability.html"
)

print(
    "P04_Fundamental_Component_Scores.html"
)

print(
    "P05_Fundamental_Ranking.html"
)

print(
    "P06_RND_Intensity.html"
)

print("\nNEXT:")
print(
    "Python Phase 03 - "
    "Valuation Regime & Glenmark Rerating Analytics"
)