from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.covariance import LedoitWolf


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 11
# STOCHASTIC FUNDAMENTAL & VALUATION SIMULATION LAB
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES = PROJECT_ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 20260819

N_STOCHASTIC_PATHS = 50_000
N_WEIGHT_SIMULATIONS = 100_000

CONVERGENCE_CHECKPOINTS = [
    1_000,
    5_000,
    10_000,
    20_000,
    50_000,
    100_000,
]

# Partial mean reversion:
# 0.00 = no pull toward historical valuation regimes
# 1.00 = fully draw a historical P/E regime
PE_MEAN_REVERSION_STRENGTH = 0.50


PILLARS = [
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "IntegratedValuationScore",
    "QuantPerformanceScore",
    "RiskScore",
]


PILLAR_WEIGHTS = np.array(
    [
        0.20,
        0.20,
        0.15,
        0.15,
        0.20,
        0.10,
    ],
    dtype=float,
)


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "integrated":
        RESULTS
        / "Integrated_Quant_Fundamental_Master.csv",

    "kpi":
        RESULTS
        / "Python_Peer_Fundamental_KPI_Scorecard.csv",

    "expectations":
        RESULTS
        / "Consensus_Expectations_Intelligence.csv",

    "consensus":
        RESULTS
        / "Consensus_Visualization_Master.csv",

    "trends":
        RESULTS
        / "Python_Peer_Fundamental_Trends.csv",

    "valuation_long":
        PROCESSED
        / "glenmark_valuation_history_long.csv",
}


for name, path in FILES.items():

    if not path.exists():

        raise FileNotFoundError(
            f"Required Phase 11 input missing: "
            f"{name} -> {path}"
        )


# ============================================================
# LOAD
# ============================================================

MASTER = pd.read_csv(
    FILES["integrated"]
)

KPI = pd.read_csv(
    FILES["kpi"]
)

EXPECTATIONS = pd.read_csv(
    FILES["expectations"]
)

CONSENSUS = pd.read_csv(
    FILES["consensus"]
)

TRENDS = pd.read_csv(
    FILES["trends"]
)

VALUATION_LONG = pd.read_csv(
    FILES["valuation_long"]
)


# ============================================================
# NUMERIC CLEANING
# ============================================================

def coerce_numeric(
    df: pd.DataFrame,
    columns,
):

    for column in columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )


coerce_numeric(
    MASTER,
    [
        *PILLARS,
        "IntegratedResearchScore",
    ],
)


coerce_numeric(
    KPI,
    [
        "Revenue_CAGR_FY22_26",
        "Revenue_Growth_FY27E",
        "EBITDA_Growth_FY27E",
        "EPS_Growth_FY27E",
        "EBITDA_Margin_FY26",
        "EBITDA_Margin_FY27E",
    ],
)


coerce_numeric(
    EXPECTATIONS,
    [
        "Revenue_Growth_FY27E",
        "EBITDA_Growth_FY27E",
        "EPS_Growth_FY27E",
        "EBITDA_Margin_Change_FY27E",
    ],
)


coerce_numeric(
    CONSENSUS,
    [
        "CurrentPrice",
        "ConsensusTargetPrice",
        "TargetPriceUpside",
    ],
)


coerce_numeric(
    TRENDS,
    [
        "FiscalYear",
        "Value",
    ],
)


coerce_numeric(
    VALUATION_LONG,
    [
        "Value",
        "Price",
    ],
)


# ============================================================
# COMPANY VALIDATION
# ============================================================

EXPECTED_COMPANIES = {
    "Glenmark",
    "Sun Pharma",
    "Cipla",
    "Dr Reddy's",
    "Lupin",
}


actual_companies = set(
    MASTER[
        "Company"
    ]
    .astype(str)
)


if actual_companies != EXPECTED_COMPANIES:

    raise RuntimeError(
        "Unexpected company universe. "
        f"Observed: {sorted(actual_companies)}"
    )


COMPANIES = (
    MASTER[
        "Company"
    ]
    .astype(str)
    .tolist()
)


GLENMARK_INDEX = (
    COMPANIES.index(
        "Glenmark"
    )
)


rng = np.random.default_rng(
    RANDOM_SEED
)


# ============================================================
# PART A
# MONTE CARLO RANK-CONVERGENCE TEST
# ============================================================

score_matrix = (
    MASTER[
        PILLARS
    ]
    .to_numpy(
        dtype=float
    )
)


if not np.isfinite(
    score_matrix
).all():

    raise RuntimeError(
        "Phase 11 convergence test requires "
        "complete integrated pillar scores."
    )


# Same broad, non-pathological Dirichlet specification
# used in Phase 09.
random_weights = rng.dirichlet(
    np.full(
        len(PILLARS),
        2.0,
    ),
    size=N_WEIGHT_SIMULATIONS,
)


# Matrix multiplication:
# 100,000 simulations × 6 pillars
# multiplied by
# 6 pillars × 5 companies
#
# => 100,000 × 5 simulated company scores
WEIGHT_SCORES = (
    random_weights
    @ score_matrix.T
)


rank1_matrix = np.zeros(
    (
        N_WEIGHT_SIMULATIONS,
        len(COMPANIES),
    ),
    dtype=bool,
)


leaders = np.argmax(
    WEIGHT_SCORES,
    axis=1,
)


rank1_matrix[
    np.arange(
        N_WEIGHT_SIMULATIONS
    ),
    leaders,
] = True


convergence_rows = []


for checkpoint in (
    CONVERGENCE_CHECKPOINTS
):

    if checkpoint > N_WEIGHT_SIMULATIONS:
        continue

    probabilities = (
        rank1_matrix[
            :checkpoint
        ]
        .mean(
            axis=0
        )
    )


    for company_index, company in enumerate(
        COMPANIES
    ):

        convergence_rows.append(
            {
                "Simulations":
                    checkpoint,

                "Company":
                    company,

                "ProbabilityRank1":
                    probabilities[
                        company_index
                    ],
            }
        )


CONVERGENCE = pd.DataFrame(
    convergence_rows
)


# Final 100k rank probabilities
final_leadership = (
    rank1_matrix.mean(
        axis=0
    )
)


LEADERSHIP_100K = pd.DataFrame(
    {
        "Company":
            COMPANIES,

        "ProbabilityRank1_100K":
            final_leadership,
    }
).sort_values(
    "ProbabilityRank1_100K",
    ascending=False,
)


# Convergence diagnostic:
# maximum absolute probability change
# between 50k and 100k.
checkpoint_50k = (
    CONVERGENCE[
        CONVERGENCE[
            "Simulations"
        ]
        == 50_000
    ]
    .set_index(
        "Company"
    )[
        "ProbabilityRank1"
    ]
)


checkpoint_100k = (
    CONVERGENCE[
        CONVERGENCE[
            "Simulations"
        ]
        == 100_000
    ]
    .set_index(
        "Company"
    )[
        "ProbabilityRank1"
    ]
)


convergence_change = (
    checkpoint_100k
    - checkpoint_50k
).abs()


MAX_CONVERGENCE_CHANGE = float(
    convergence_change.max()
)


if MAX_CONVERGENCE_CHANGE <= 0.005:

    CONVERGENCE_STATUS = (
        "STRONGLY CONVERGED"
    )

elif MAX_CONVERGENCE_CHANGE <= 0.010:

    CONVERGENCE_STATUS = (
        "CONVERGED"
    )

else:

    CONVERGENCE_STATUS = (
        "MONITOR"
    )


# ============================================================
# PART B
# BUILD EMPIRICAL FUNDAMENTAL SHOCK HISTORY
#
# Uses the actual peer-history trend file rather than
# inventing a fundamental covariance matrix.
# ============================================================

trend_wide = (
    TRENDS
    .pivot_table(
        index=[
            "Company",
            "FiscalYear",
        ],
        columns="Metric",
        values="Value",
        aggfunc="first",
    )
    .reset_index()
)


required_trend_metrics = [
    "Revenue",
    "EBITDA",
    "EBITDA Margin",
    "EPS",
]


missing_trend_metrics = [
    metric
    for metric
    in required_trend_metrics
    if metric
    not in trend_wide.columns
]


if missing_trend_metrics:

    raise RuntimeError(
        "Fundamental trend history missing: "
        f"{missing_trend_metrics}"
    )


trend_wide = (
    trend_wide
    .sort_values(
        [
            "Company",
            "FiscalYear",
        ]
    )
    .reset_index(
        drop=True
    )
)


# Revenue, EBITDA and EPS:
# annual percentage changes.
trend_wide[
    "RevenueGrowth"
] = (
    trend_wide
    .groupby(
        "Company"
    )[
        "Revenue"
    ]
    .pct_change(
        fill_method=None
    )
)


trend_wide[
    "EBITDAGrowth"
] = (
    trend_wide
    .groupby(
        "Company"
    )[
        "EBITDA"
    ]
    .pct_change(
        fill_method=None
    )
)


trend_wide[
    "EPSGrowth"
] = (
    trend_wide
    .groupby(
        "Company"
    )[
        "EPS"
    ]
    .pct_change(
        fill_method=None
    )
)


# EBITDA margin values are percentage points,
# therefore use difference rather than percentage change.
trend_wide[
    "MarginChange"
] = (
    trend_wide
    .groupby(
        "Company"
    )[
        "EBITDA Margin"
    ]
    .diff()
)


FUNDAMENTAL_FACTORS = [
    "RevenueGrowth",
    "EBITDAGrowth",
    "EPSGrowth",
    "MarginChange",
]


HISTORICAL_SHOCKS = (
    trend_wide[
        [
            "Company",
            "FiscalYear",
            *FUNDAMENTAL_FACTORS,
        ]
    ]
    .dropna()
    .copy()
)


if len(
    HISTORICAL_SHOCKS
) < 10:

    raise RuntimeError(
        "Insufficient complete historical peer "
        "observations for stochastic calibration."
    )


historical_matrix = (
    HISTORICAL_SHOCKS[
        FUNDAMENTAL_FACTORS
    ]
    .to_numpy(
        dtype=float
    )
)


# ============================================================
# CENTER THE HISTORICAL DISTRIBUTION
#
# We are modelling uncertainty around current consensus,
# therefore use historical covariance but zero-mean shocks.
# ============================================================

historical_center = (
    historical_matrix.mean(
        axis=0
    )
)


centered_historical = (
    historical_matrix
    - historical_center
)


# ============================================================
# LEDOIT-WOLF COVARIANCE
#
# Unlike the earlier transparent diagonal-target sensitivity
# in MATLAB, this is the canonical sklearn Ledoit-Wolf
# covariance estimator.
#
# Helpful here because annual peer observations are limited.
# ============================================================

lw = LedoitWolf(
    assume_centered=True
)

lw.fit(
    centered_historical
)


fundamental_covariance = (
    lw.covariance_
)


shrinkage_intensity = float(
    lw.shrinkage_
)


# ============================================================
# FUNDAMENTAL CORRELATION MATRIX
# ============================================================

std = np.sqrt(
    np.diag(
        fundamental_covariance
    )
)


fundamental_correlation = (
    fundamental_covariance
    /
    np.outer(
        std,
        std,
    )
)


CORRELATION_DF = pd.DataFrame(
    fundamental_correlation,
    index=FUNDAMENTAL_FACTORS,
    columns=FUNDAMENTAL_FACTORS,
)


# ============================================================
# GLENMARK BASE EXPECTATIONS
# ============================================================

glenmark_expectation = (
    EXPECTATIONS[
        EXPECTATIONS[
            "Company"
        ]
        == "Glenmark"
    ]
    .iloc[0]
)


BASE_VECTOR = np.array(
    [
        glenmark_expectation[
            "Revenue_Growth_FY27E"
        ],

        glenmark_expectation[
            "EBITDA_Growth_FY27E"
        ],

        glenmark_expectation[
            "EPS_Growth_FY27E"
        ],

        glenmark_expectation[
            "EBITDA_Margin_Change_FY27E"
        ],
    ],
    dtype=float,
)


if not np.isfinite(
    BASE_VECTOR
).all():

    raise RuntimeError(
        "Glenmark forward expectations contain "
        "missing stochastic calibration inputs."
    )


# ============================================================
# 50,000 JOINT FUNDAMENTAL PATHS
# ============================================================

fundamental_shocks = (
    rng.multivariate_normal(
        mean=np.zeros(
            len(
                FUNDAMENTAL_FACTORS
            )
        ),
        cov=fundamental_covariance,
        size=N_STOCHASTIC_PATHS,
    )
)


SIM_FUNDAMENTALS = (
    BASE_VECTOR
    + fundamental_shocks
)


# ============================================================
# PLAUSIBILITY GUARDRAILS
#
# These prevent extreme covariance draws from creating
# economically nonsensical accounting outcomes.
# Limits are intentionally broad.
# ============================================================

BOUNDS = {
    "RevenueGrowth":
        (-0.30, 0.50),

    "EBITDAGrowth":
        (-0.60, 1.00),

    "EPSGrowth":
        (-0.80, 2.00),

    "MarginChange":
        (-10.0, 10.0),
}


clipping_count = 0


for factor_index, factor in enumerate(
    FUNDAMENTAL_FACTORS
):

    low, high = BOUNDS[
        factor
    ]

    before = (
        SIM_FUNDAMENTALS[
            :,
            factor_index
        ]
        .copy()
    )


    SIM_FUNDAMENTALS[
        :,
        factor_index
    ] = np.clip(
        before,
        low,
        high,
    )


    clipping_count += int(
        np.sum(
            before
            !=
            SIM_FUNDAMENTALS[
                :,
                factor_index
            ]
        )
    )


CLIPPING_RATE = (
    clipping_count
    /
    (
        N_STOCHASTIC_PATHS
        *
        len(
            FUNDAMENTAL_FACTORS
        )
    )
)


# ============================================================
# PART C
# GLENMARK EMPIRICAL P/E MEAN-REVERSION SIMULATION
# ============================================================

pe_history = (
    VALUATION_LONG[
        VALUATION_LONG[
            "ValuationMetric"
        ]
        .astype(str)
        .str.upper()
        .str.contains(
            "PE_RATIO",
            na=False,
        )
    ][
        [
            "Date",
            "Value",
        ]
    ]
    .copy()
)


if pe_history.empty:

    raise RuntimeError(
        "Glenmark historical P/E series not found."
    )


pe_history[
    "Date"
] = pd.to_datetime(
    pe_history[
        "Date"
    ],
    errors="coerce",
)


pe_history[
    "Value"
] = pd.to_numeric(
    pe_history[
        "Value"
    ],
    errors="coerce",
)


pe_history = (
    pe_history
    .dropna()
    .query(
        "Value > 0"
    )
    .sort_values(
        "Date"
    )
    .reset_index(
        drop=True
    )
)


if len(
    pe_history
) < 24:

    raise RuntimeError(
        "Insufficient historical P/E observations."
    )


CURRENT_PE = float(
    pe_history[
        "Value"
    ]
    .iloc[-1]
)


HISTORICAL_PE_MEDIAN = float(
    pe_history[
        "Value"
    ]
    .median()
)


# Randomly sample empirical historical valuation regimes.
sampled_historical_pe = (
    rng.choice(
        pe_history[
            "Value"
        ]
        .to_numpy(
            dtype=float
        ),
        size=N_STOCHASTIC_PATHS,
        replace=True,
    )
)


# Partial mean reversion:
#
# PE_future =
# (1-kappa)*current PE
# +
# kappa*random historical regime
#
# kappa = 0.50 baseline.
SIMULATED_PE = (
    (
        1
        -
        PE_MEAN_REVERSION_STRENGTH
    )
    *
    CURRENT_PE
    +
    PE_MEAN_REVERSION_STRENGTH
    *
    sampled_historical_pe
)


# ============================================================
# CURRENT PRICE
# ============================================================

glenmark_consensus = (
    CONSENSUS[
        CONSENSUS[
            "Company"
        ]
        == "Glenmark"
    ]
    .iloc[0]
)


CURRENT_PRICE = float(
    glenmark_consensus[
        "CurrentPrice"
    ]
)


# ============================================================
# IMPLIED PRICE PATHS
#
# P1 = P0 * (1 + EPS growth) * (PE1 / PE0)
#
# This is a mechanical P/E scenario relationship,
# not a target-price forecast.
# ============================================================

SIMULATED_EPS_GROWTH = (
    SIM_FUNDAMENTALS[
        :,
        2
    ]
)


SIMULATED_PRICE = (
    CURRENT_PRICE
    *
    (
        1
        +
        SIMULATED_EPS_GROWTH
    )
    *
    (
        SIMULATED_PE
        /
        CURRENT_PE
    )
)


SIMULATED_RETURN = (
    SIMULATED_PRICE
    /
    CURRENT_PRICE
    -
    1
)


# ============================================================
# PART D
# STOCHASTIC SCORE RECOMPUTATION
#
# Recalculate Glenmark's forward-growth positioning
# relative to the four peers rather than applying arbitrary
# score-point shocks.
# ============================================================

def percentile_for_value(
    values: np.ndarray,
    target_index: int,
):

    # Equivalent to pandas average percentile ranking,
    # expressed as 0-100.
    target = values[
        target_index
    ]

    less = np.sum(
        values
        <
        target
    )

    equal = np.sum(
        values
        ==
        target
    )

    average_rank = (
        less
        +
        (
            equal
            + 1
        )
        / 2
    )

    return (
        average_rank
        /
        len(
            values
        )
        *
        100
    )


kpi_company_index = {
    company:
        index
    for index, company
    in enumerate(
        KPI[
            "Company"
        ]
        .astype(str)
        .tolist()
    )
}


if "Glenmark" not in kpi_company_index:

    raise RuntimeError(
        "Glenmark missing from Phase 02 KPI table."
    )


glenmark_kpi_index = (
    kpi_company_index[
        "Glenmark"
    ]
)


# Fixed historical revenue CAGR score.
base_revenue_cagr = (
    KPI[
        "Revenue_CAGR_FY22_26"
    ]
    .to_numpy(
        dtype=float
    )
)


FIXED_REVENUE_CAGR_SCORE = (
    percentile_for_value(
        base_revenue_cagr,
        glenmark_kpi_index,
    )
)


# Peer forward expectations remain at consensus base;
# only Glenmark is stochastically shocked.
PEER_REVENUE = (
    KPI[
        "Revenue_Growth_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


PEER_EBITDA = (
    KPI[
        "EBITDA_Growth_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


PEER_EPS = (
    KPI[
        "EPS_Growth_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


# Margin-change data comes from expectations table.
margin_company_index = {
    company:
        index
    for index, company
    in enumerate(
        EXPECTATIONS[
            "Company"
        ]
        .astype(str)
        .tolist()
    )
}


glenmark_margin_index = (
    margin_company_index[
        "Glenmark"
    ]
)


PEER_MARGIN_CHANGE = (
    EXPECTATIONS[
        "EBITDA_Margin_Change_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


BASE_MARGIN_PERCENTILE = (
    percentile_for_value(
        PEER_MARGIN_CHANGE,
        glenmark_margin_index,
    )
)


# ============================================================
# CURRENT P/E ATTRACTIVENESS
# ============================================================

historical_pe_values = (
    pe_history[
        "Value"
    ]
    .to_numpy(
        dtype=float
    )
)


def empirical_percentile(
    historical_values,
    value,
):

    return (
        np.mean(
            historical_values
            <= value
        )
        *
        100
    )


CURRENT_PE_PERCENTILE = (
    empirical_percentile(
        historical_pe_values,
        CURRENT_PE,
    )
)


CURRENT_PE_ATTRACTIVENESS = (
    100
    -
    CURRENT_PE_PERCENTILE
)


# ============================================================
# BASE GLENMARK PILLARS
# ============================================================

glenmark_master = (
    MASTER[
        MASTER[
            "Company"
        ]
        == "Glenmark"
    ]
    .iloc[0]
)


BASE_GROWTH_SCORE = float(
    glenmark_master[
        "GrowthScore"
    ]
)


BASE_PROFITABILITY_SCORE = float(
    glenmark_master[
        "ProfitabilityScore"
    ]
)


BASE_BALANCE_SCORE = float(
    glenmark_master[
        "BalanceSheetScore"
    ]
)


BASE_VALUATION_SCORE = float(
    glenmark_master[
        "IntegratedValuationScore"
    ]
)


BASE_QUANT_SCORE = float(
    glenmark_master[
        "QuantPerformanceScore"
    ]
)


BASE_RISK_SCORE = float(
    glenmark_master[
        "RiskScore"
    ]
)


# ============================================================
# PATH-BY-PATH SCORE CALCULATION
# ============================================================

SIMULATED_INTEGRATED_SCORE = np.empty(
    N_STOCHASTIC_PATHS
)


SIMULATED_GROWTH_SCORE = np.empty(
    N_STOCHASTIC_PATHS
)


SIMULATED_PROFITABILITY_SCORE = np.empty(
    N_STOCHASTIC_PATHS
)


SIMULATED_VALUATION_SCORE = np.empty(
    N_STOCHASTIC_PATHS
)


SIMULATED_RANK = np.empty(
    N_STOCHASTIC_PATHS,
    dtype=int,
)


peer_integrated_scores = (
    MASTER[
        [
            "Company",
            "IntegratedResearchScore",
        ]
    ]
    .set_index(
        "Company"
    )[
        "IntegratedResearchScore"
    ]
)


for i in range(
    N_STOCHASTIC_PATHS
):

    # --------------------------------------------
    # Growth
    # --------------------------------------------

    revenue_values = (
        PEER_REVENUE.copy()
    )

    revenue_values[
        glenmark_kpi_index
    ] = (
        SIM_FUNDAMENTALS[
            i,
            0
        ]
    )


    ebitda_values = (
        PEER_EBITDA.copy()
    )

    ebitda_values[
        glenmark_kpi_index
    ] = (
        SIM_FUNDAMENTALS[
            i,
            1
        ]
    )


    eps_values = (
        PEER_EPS.copy()
    )

    eps_values[
        glenmark_kpi_index
    ] = (
        SIM_FUNDAMENTALS[
            i,
            2
        ]
    )


    revenue_score = (
        percentile_for_value(
            revenue_values,
            glenmark_kpi_index,
        )
    )


    ebitda_score = (
        percentile_for_value(
            ebitda_values,
            glenmark_kpi_index,
        )
    )


    eps_score = (
        percentile_for_value(
            eps_values,
            glenmark_kpi_index,
        )
    )


    growth_score = np.mean(
        [
            FIXED_REVENUE_CAGR_SCORE,
            revenue_score,
            ebitda_score,
            eps_score,
        ]
    )


    # --------------------------------------------
    # Profitability
    #
    # Preserve the Phase-04 current profitability
    # score at the base expectation.
    #
    # 25% sensitivity to forward margin positioning.
    # --------------------------------------------

    margin_values = (
        PEER_MARGIN_CHANGE.copy()
    )

    margin_values[
        glenmark_margin_index
    ] = (
        SIM_FUNDAMENTALS[
            i,
            3
        ]
    )


    simulated_margin_percentile = (
        percentile_for_value(
            margin_values,
            glenmark_margin_index,
        )
    )


    profitability_score = np.clip(
        BASE_PROFITABILITY_SCORE
        +
        0.25
        *
        (
            simulated_margin_percentile
            -
            BASE_MARGIN_PERCENTILE
        ),
        0,
        100,
    )


    # --------------------------------------------
    # Valuation
    #
    # Preserve Phase-04 composite valuation score
    # at today's P/E, then adjust it by the change
    # in P/E historical attractiveness.
    # --------------------------------------------

    future_pe_percentile = (
        empirical_percentile(
            historical_pe_values,
            SIMULATED_PE[
                i
            ],
        )
    )


    future_pe_attractiveness = (
        100
        -
        future_pe_percentile
    )


    valuation_score = np.clip(
        BASE_VALUATION_SCORE
        +
        (
            future_pe_attractiveness
            -
            CURRENT_PE_ATTRACTIVENESS
        ),
        0,
        100,
    )


    # --------------------------------------------
    # Integrated score
    # --------------------------------------------

    pillar_vector = np.array(
        [
            growth_score,
            profitability_score,
            BASE_BALANCE_SCORE,
            valuation_score,
            BASE_QUANT_SCORE,
            BASE_RISK_SCORE,
        ],
        dtype=float,
    )


    integrated_score = float(
        np.dot(
            pillar_vector,
            PILLAR_WEIGHTS,
        )
    )


    SIMULATED_GROWTH_SCORE[
        i
    ] = growth_score


    SIMULATED_PROFITABILITY_SCORE[
        i
    ] = profitability_score


    SIMULATED_VALUATION_SCORE[
        i
    ] = valuation_score


    SIMULATED_INTEGRATED_SCORE[
        i
    ] = integrated_score


    # --------------------------------------------
    # Relative peer rank
    # Peers retain current integrated scores.
    # --------------------------------------------

    comparison_scores = (
        peer_integrated_scores
        .copy()
    )


    comparison_scores.loc[
        "Glenmark"
    ] = integrated_score


    rank = int(
        comparison_scores
        .rank(
            ascending=False,
            method="min",
        )
        .loc[
            "Glenmark"
        ]
    )


    SIMULATED_RANK[
        i
    ] = rank


# ============================================================
# BUILD PATH DATASET
# ============================================================

PATHS = pd.DataFrame(
    {
        "RevenueGrowth":
            SIM_FUNDAMENTALS[
                :,
                0
            ],

        "EBITDAGrowth":
            SIM_FUNDAMENTALS[
                :,
                1
            ],

        "EPSGrowth":
            SIM_FUNDAMENTALS[
                :,
                2
            ],

        "MarginChange":
            SIM_FUNDAMENTALS[
                :,
                3
            ],

        "FuturePE":
            SIMULATED_PE,

        "GrowthScore":
            SIMULATED_GROWTH_SCORE,

        "ProfitabilityScore":
            SIMULATED_PROFITABILITY_SCORE,

        "ValuationScore":
            SIMULATED_VALUATION_SCORE,

        "IntegratedScore":
            SIMULATED_INTEGRATED_SCORE,

        "PeerRank":
            SIMULATED_RANK,

        "ImpliedPrice":
            SIMULATED_PRICE,

        "ImpliedReturn":
            SIMULATED_RETURN,
    }
)


# ============================================================
# STOCHASTIC SUMMARY
# ============================================================

def quantile(
    series,
    q,
):

    return float(
        np.quantile(
            series,
            q,
        )
    )


STOCHASTIC_SUMMARY = pd.DataFrame(
    [
        {
            "Paths":
                N_STOCHASTIC_PATHS,

            "HistoricalCalibrationObservations":
                len(
                    HISTORICAL_SHOCKS
                ),

            "LedoitWolfShrinkage":
                shrinkage_intensity,

            "FundamentalDrawClippingRate":
                CLIPPING_RATE,

            "PEMeanReversionStrength":
                PE_MEAN_REVERSION_STRENGTH,

            "CurrentPrice":
                CURRENT_PRICE,

            "CurrentPE":
                CURRENT_PE,

            "HistoricalPEMedian":
                HISTORICAL_PE_MEDIAN,

            "ScoreP05":
                quantile(
                    SIMULATED_INTEGRATED_SCORE,
                    0.05,
                ),

            "ScoreMedian":
                quantile(
                    SIMULATED_INTEGRATED_SCORE,
                    0.50,
                ),

            "ScoreP95":
                quantile(
                    SIMULATED_INTEGRATED_SCORE,
                    0.95,
                ),

            "PriceP05":
                quantile(
                    SIMULATED_PRICE,
                    0.05,
                ),

            "PriceMedian":
                quantile(
                    SIMULATED_PRICE,
                    0.50,
                ),

            "PriceP95":
                quantile(
                    SIMULATED_PRICE,
                    0.95,
                ),

            "ProbabilityPositiveReturn":
                np.mean(
                    SIMULATED_RETURN
                    > 0
                ),

            "ProbabilityLoss20Pct":
                np.mean(
                    SIMULATED_RETURN
                    <= -0.20
                ),

            "ProbabilityGain20Pct":
                np.mean(
                    SIMULATED_RETURN
                    >= 0.20
                ),

            "ProbabilityIntegratedScoreAbove50":
                np.mean(
                    SIMULATED_INTEGRATED_SCORE
                    > 50
                ),

            "ProbabilityTop3Rank":
                np.mean(
                    SIMULATED_RANK
                    <= 3
                ),

            "ProbabilityRank4":
                np.mean(
                    SIMULATED_RANK
                    == 4
                ),

            "ProbabilityRank5":
                np.mean(
                    SIMULATED_RANK
                    == 5
                ),
        }
    ]
)


# ============================================================
# RANK DISTRIBUTION
# ============================================================

rank_distribution = []


for rank in range(
    1,
    6
):

    rank_distribution.append(
        {
            "Rank":
                rank,

            "Probability":
                np.mean(
                    SIMULATED_RANK
                    == rank
                ),
        }
    )


RANK_DISTRIBUTION = pd.DataFrame(
    rank_distribution
)


# ============================================================
# FINAL SIMULATION GOVERNANCE SUMMARY
# ============================================================

SIMULATION_GOVERNANCE = pd.DataFrame(
    [
        {
            "WeightSimulations":
                N_WEIGHT_SIMULATIONS,

            "RankingConvergenceStatus":
                CONVERGENCE_STATUS,

            "MaxRank1ProbabilityChange50kTo100k":
                MAX_CONVERGENCE_CHANGE,

            "FundamentalSimulationPaths":
                N_STOCHASTIC_PATHS,

            "HistoricalFundamentalObservations":
                len(
                    HISTORICAL_SHOCKS
                ),

            "LedoitWolfShrinkage":
                shrinkage_intensity,

            "FundamentalClippingRate":
                CLIPPING_RATE,

            "PEMeanReversionStrength":
                PE_MEAN_REVERSION_STRENGTH,

            "RandomSeed":
                RANDOM_SEED,

            "SimulationStatus":
                (
                    "ROBUST"
                    if (
                        MAX_CONVERGENCE_CHANGE
                        <= 0.01
                        and
                        CLIPPING_RATE
                        <= 0.10
                    )
                    else
                    "REVIEW"
                ),
        }
    ]
)


# ============================================================
# SAVE TABLES
# ============================================================

CONVERGENCE.to_csv(
    RESULTS
    / "Monte_Carlo_Rank_Convergence_100K.csv",
    index=False,
)


LEADERSHIP_100K.to_csv(
    RESULTS
    / "Monte_Carlo_Leadership_100K.csv",
    index=False,
)


HISTORICAL_SHOCKS.to_csv(
    RESULTS
    / "Historical_Fundamental_Shock_Calibration.csv",
    index=False,
)


CORRELATION_DF.to_csv(
    RESULTS
    / "Fundamental_Shock_Correlation_Matrix.csv"
)


# Full 50k path dataset deliberately retained:
# useful for dashboard slicing and reproducibility.
PATHS.to_csv(
    RESULTS
    / "Glenmark_Stochastic_Simulation_Paths.csv",
    index=False,
)


STOCHASTIC_SUMMARY.to_csv(
    RESULTS
    / "Glenmark_Stochastic_Simulation_Summary.csv",
    index=False,
)


RANK_DISTRIBUTION.to_csv(
    RESULTS
    / "Glenmark_Stochastic_Rank_Distribution.csv",
    index=False,
)


SIMULATION_GOVERNANCE.to_csv(
    RESULTS
    / "Stochastic_Simulation_Governance.csv",
    index=False,
)


# ============================================================
# P37 — MONTE CARLO CONVERGENCE
# ============================================================

fig = px.line(
    CONVERGENCE,
    x="Simulations",
    y="ProbabilityRank1",
    color="Company",
    markers=True,
    title=(
        "Monte Carlo Rank-1 Probability Convergence"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Number of Weight Simulations",
    yaxis_title="Probability of Rank #1",
    yaxis_tickformat=".0%",
)


fig.write_html(
    FIGURES
    / "P37_Monte_Carlo_Rank1_Convergence.html"
)


# ============================================================
# P38 — FUNDAMENTAL CORRELATION
# ============================================================

fig = px.imshow(
    CORRELATION_DF,
    text_auto=".2f",
    aspect="auto",
    color_continuous_midpoint=0,
    title=(
        "Empirical Correlation of Fundamental Shocks"
    ),
)


fig.update_layout(
    template="plotly_white",
)


fig.write_html(
    FIGURES
    / "P38_Fundamental_Shock_Correlation.html"
)


# ============================================================
# P39 — STOCHASTIC IMPLIED-PRICE DISTRIBUTION
# ============================================================

fig = px.histogram(
    PATHS,
    x="ImpliedPrice",
    nbins=90,
    title=(
        "Glenmark Stochastic P/E-Based "
        "Implied Price Distribution"
    ),
)


fig.add_vline(
    x=CURRENT_PRICE,
    line_dash="dash",
    annotation_text="Current Price",
)


fig.add_vline(
    x=float(
        glenmark_consensus[
            "ConsensusTargetPrice"
        ]
    ),
    line_dash="dot",
    annotation_text="Bloomberg Consensus Target",
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Scenario-Implied Price",
    yaxis_title="Simulation Count",
)


fig.write_html(
    FIGURES
    / "P39_Glenmark_Stochastic_Implied_Price_Distribution.html"
)


# ============================================================
# P40 — STOCHASTIC SCORE DISTRIBUTION
# ============================================================

fig = px.histogram(
    PATHS,
    x="IntegratedScore",
    nbins=70,
    title=(
        "Glenmark Stochastic Integrated-Score Distribution"
    ),
)


fig.add_vline(
    x=float(
        glenmark_master[
            "IntegratedResearchScore"
        ]
    ),
    line_dash="dash",
    annotation_text="Current Integrated Score",
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Scenario Integrated Research Score",
    yaxis_title="Simulation Count",
)


fig.write_html(
    FIGURES
    / "P40_Glenmark_Stochastic_Score_Distribution.html"
)


# ============================================================
# P41 — STOCHASTIC PE vs PRICE
# ============================================================

# Sample 5,000 points for browser performance.
scatter_sample = (
    PATHS.sample(
        n=min(
            5_000,
            len(
                PATHS
            ),
        ),
        random_state=RANDOM_SEED,
    )
)


fig = px.scatter(
    scatter_sample,
    x="FuturePE",
    y="ImpliedPrice",
    color="EPSGrowth",
    hover_data={
        "IntegratedScore": ":.1f",
        "PeerRank": True,
        "RevenueGrowth": ":.1%",
        "EBITDAGrowth": ":.1%",
        "EPSGrowth": ":.1%",
    },
    title=(
        "Glenmark Valuation Regime vs "
        "Scenario-Implied Equity Price"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Simulated Future P/E",
    yaxis_title="Scenario-Implied Price",
)


fig.write_html(
    FIGURES
    / "P41_Glenmark_PE_vs_Implied_Price.html"
)


# ============================================================
# P42 — GLENMARK STOCHASTIC RANK DISTRIBUTION
# ============================================================

fig = px.bar(
    RANK_DISTRIBUTION,
    x="Rank",
    y="Probability",
    text="Probability",
    title=(
        "Glenmark Peer-Rank Distribution "
        "Across Stochastic Fundamental Paths"
    ),
)


fig.update_traces(
    texttemplate="%{text:.1%}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    xaxis=dict(
        dtick=1
    ),
    yaxis_tickformat=".0%",
    yaxis_title="Probability",
)


fig.write_html(
    FIGURES
    / "P42_Glenmark_Stochastic_Rank_Distribution.html"
)


# ============================================================
# P43 — PRICE QUANTILE FAN
# ============================================================

price_quantiles = pd.DataFrame(
    {
        "Percentile": [
            "5th",
            "25th",
            "50th",
            "75th",
            "95th",
        ],

        "ImpliedPrice": [
            quantile(
                SIMULATED_PRICE,
                0.05,
            ),
            quantile(
                SIMULATED_PRICE,
                0.25,
            ),
            quantile(
                SIMULATED_PRICE,
                0.50,
            ),
            quantile(
                SIMULATED_PRICE,
                0.75,
            ),
            quantile(
                SIMULATED_PRICE,
                0.95,
            ),
        ],
    }
)


fig = px.bar(
    price_quantiles,
    x="Percentile",
    y="ImpliedPrice",
    text="ImpliedPrice",
    title=(
        "Glenmark Stochastic Implied-Price Quantiles"
    ),
)


fig.add_hline(
    y=CURRENT_PRICE,
    line_dash="dash",
    annotation_text="Current Price",
)


fig.update_traces(
    texttemplate="₹%{text:,.0f}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Scenario-Implied Price",
)


fig.write_html(
    FIGURES
    / "P43_Glenmark_Stochastic_Price_Quantiles.html"
)


# ============================================================
# CONSOLE OUTPUT
# ============================================================

print("=" * 88)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 11 - STOCHASTIC SIMULATION LAB")
print("=" * 88)


print("\nMONTE CARLO RANKING CONVERGENCE\n")


convergence_display = (
    CONVERGENCE
    .pivot(
        index="Company",
        columns="Simulations",
        values="ProbabilityRank1",
    )
)


print(
    convergence_display
    .to_string()
)


print(
    f"\nMaximum probability change "
    f"(50k -> 100k): "
    f"{MAX_CONVERGENCE_CHANGE:.4%}"
)


print(
    f"Convergence status: "
    f"{CONVERGENCE_STATUS}"
)


print(
    "\n"
    + "=" * 88
)


print(
    " FUNDAMENTAL STOCHASTIC CALIBRATION"
)


print(
    "=" * 88
)


print(
    f"Historical complete observations: "
    f"{len(HISTORICAL_SHOCKS)}"
)


print(
    f"Ledoit-Wolf shrinkage intensity: "
    f"{shrinkage_intensity:.4f}"
)


print(
    f"Simulation clipping rate: "
    f"{CLIPPING_RATE:.2%}"
)


print("\nFundamental shock correlation:\n")


print(
    CORRELATION_DF
    .round(3)
    .to_string()
)


print(
    "\n"
    + "=" * 88
)


print(
    " GLENMARK STOCHASTIC OUTCOME SUMMARY"
)


print(
    "=" * 88
)


summary = (
    STOCHASTIC_SUMMARY
    .iloc[0]
)


print(
    f"Simulation paths:                 "
    f"{N_STOCHASTIC_PATHS:,}"
)


print(
    f"Current price:                    "
    f"₹{CURRENT_PRICE:,.2f}"
)


print(
    f"Current P/E:                      "
    f"{CURRENT_PE:.2f}x"
)


print(
    f"Historical median P/E:            "
    f"{HISTORICAL_PE_MEDIAN:.2f}x"
)


print(
    f"Integrated score 5th percentile:  "
    f"{summary['ScoreP05']:.2f}"
)


print(
    f"Integrated score median:          "
    f"{summary['ScoreMedian']:.2f}"
)


print(
    f"Integrated score 95th percentile: "
    f"{summary['ScoreP95']:.2f}"
)


print(
    f"Implied price 5th percentile:     "
    f"₹{summary['PriceP05']:,.2f}"
)


print(
    f"Implied price median:             "
    f"₹{summary['PriceMedian']:,.2f}"
)


print(
    f"Implied price 95th percentile:    "
    f"₹{summary['PriceP95']:,.2f}"
)


print(
    f"Probability positive return:      "
    f"{summary['ProbabilityPositiveReturn']:.1%}"
)


print(
    f"Probability loss >=20%:           "
    f"{summary['ProbabilityLoss20Pct']:.1%}"
)


print(
    f"Probability gain >=20%:           "
    f"{summary['ProbabilityGain20Pct']:.1%}"
)


print(
    f"Probability score > 50:           "
    f"{summary['ProbabilityIntegratedScoreAbove50']:.1%}"
)


print(
    f"Probability Glenmark Top 3:       "
    f"{summary['ProbabilityTop3Rank']:.1%}"
)


print(
    f"Probability Glenmark Rank #4:     "
    f"{summary['ProbabilityRank4']:.1%}"
)


print(
    f"Probability Glenmark Rank #5:     "
    f"{summary['ProbabilityRank5']:.1%}"
)


print(
    "\n"
    + "=" * 88
)


print(
    " SIMULATION GOVERNANCE"
)


print(
    "=" * 88
)


print(
    SIMULATION_GOVERNANCE
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 88
)


print(
    " PHASE 11 COMPLETE"
)


print(
    "=" * 88
)


print("\nOutputs saved:")


for output in [
    "Monte_Carlo_Rank_Convergence_100K.csv",
    "Monte_Carlo_Leadership_100K.csv",
    "Historical_Fundamental_Shock_Calibration.csv",
    "Fundamental_Shock_Correlation_Matrix.csv",
    "Glenmark_Stochastic_Simulation_Paths.csv",
    "Glenmark_Stochastic_Simulation_Summary.csv",
    "Glenmark_Stochastic_Rank_Distribution.csv",
    "Stochastic_Simulation_Governance.csv",
]:

    print(
        f"  results/{output}"
    )


print("\nInteractive figures:")


for figure in [
    "P37_Monte_Carlo_Rank1_Convergence.html",
    "P38_Fundamental_Shock_Correlation.html",
    "P39_Glenmark_Stochastic_Implied_Price_Distribution.html",
    "P40_Glenmark_Stochastic_Score_Distribution.html",
    "P41_Glenmark_PE_vs_Implied_Price.html",
    "P42_Glenmark_Stochastic_Rank_Distribution.html",
    "P43_Glenmark_Stochastic_Price_Quantiles.html",
]:

    print(
        f"  {figure}"
    )


print("\nNEXT:")

print(
    "Post-simulation QA addendum, then "
    "Phase 10B final dashboard + Streamlit integration."
)