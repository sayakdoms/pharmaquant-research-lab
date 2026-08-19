from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 11B
# FINAL CALIBRATED EMPIRICAL BOOTSTRAP ENGINE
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
N_PATHS = 50_000

PE_MEAN_REVERSION_GRID = [
    0.25,
    0.50,
    0.75,
]

PILLARS = [
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "IntegratedValuationScore",
    "QuantPerformanceScore",
    "RiskScore",
]

PILLAR_WEIGHTS = np.array([
    0.20,
    0.20,
    0.15,
    0.15,
    0.20,
    0.10,
], dtype=float)


# ============================================================
# INPUTS
# ============================================================

FILES = {
    "integrated":
        RESULTS / "Integrated_Quant_Fundamental_Master.csv",

    "kpi":
        RESULTS / "Python_Peer_Fundamental_KPI_Scorecard.csv",

    "expectations":
        RESULTS / "Consensus_Expectations_Intelligence.csv",

    "consensus":
        RESULTS / "Consensus_Visualization_Master.csv",

    "trends":
        RESULTS / "Python_Peer_Fundamental_Trends.csv",

    "valuation_long":
        PROCESSED / "glenmark_valuation_history_long.csv",

    "preferred_model":
        RESULTS / "Stochastic_Preferred_Model_11A.csv",
}


for name, path in FILES.items():

    if not path.exists():

        raise FileNotFoundError(
            f"Required Phase 11B input missing: "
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

PREFERRED = pd.read_csv(
    FILES["preferred_model"]
)


# ============================================================
# MODEL-SELECTION VALIDATION
# ============================================================

preferred_name = str(
    PREFERRED[
        "PreferredModel"
    ].iloc[0]
)


if preferred_name != "Empirical Bootstrap":

    raise RuntimeError(
        "Phase 11B expects Empirical Bootstrap "
        f"from Phase 11A, but observed: {preferred_name}"
    )


# ============================================================
# NUMERIC CLEANING
# ============================================================

def coerce_numeric(df, cols):

    for col in cols:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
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


rng = np.random.default_rng(
    RANDOM_SEED
)


# ============================================================
# BUILD HISTORICAL JOINT FUNDAMENTAL SHOCKS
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


required_metrics = [
    "Revenue",
    "EBITDA",
    "EBITDA Margin",
    "EPS",
]


missing = [
    metric
    for metric in required_metrics
    if metric not in trend_wide.columns
]


if missing:

    raise RuntimeError(
        f"Missing fundamental trend metrics: {missing}"
    )


trend_wide = (
    trend_wide
    .sort_values(
        [
            "Company",
            "FiscalYear",
        ]
    )
)


trend_wide[
    "RevenueGrowth"
] = (
    trend_wide
    .groupby("Company")["Revenue"]
    .pct_change(fill_method=None)
)


trend_wide[
    "EBITDAGrowth"
] = (
    trend_wide
    .groupby("Company")["EBITDA"]
    .pct_change(fill_method=None)
)


trend_wide[
    "EPSGrowth"
] = (
    trend_wide
    .groupby("Company")["EPS"]
    .pct_change(fill_method=None)
)


trend_wide[
    "MarginChange"
] = (
    trend_wide
    .groupby("Company")["EBITDA Margin"]
    .diff()
)


FACTORS = [
    "RevenueGrowth",
    "EBITDAGrowth",
    "EPSGrowth",
    "MarginChange",
]


HIST = (
    trend_wide[
        [
            "Company",
            "FiscalYear",
            *FACTORS,
        ]
    ]
    .dropna()
    .copy()
)


if len(HIST) < 10:

    raise RuntimeError(
        "Insufficient historical observations."
    )


HIST_MATRIX = (
    HIST[
        FACTORS
    ]
    .to_numpy(
        dtype=float
    )
)


HIST_MEAN = (
    HIST_MATRIX.mean(
        axis=0
    )
)


CENTERED_SHOCKS = (
    HIST_MATRIX
    - HIST_MEAN
)


# ============================================================
# GLENMARK BASE EXPECTATIONS
# ============================================================

g_exp = (
    EXPECTATIONS[
        EXPECTATIONS["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


BASE_VECTOR = np.array([
    g_exp[
        "Revenue_Growth_FY27E"
    ],
    g_exp[
        "EBITDA_Growth_FY27E"
    ],
    g_exp[
        "EPS_Growth_FY27E"
    ],
    g_exp[
        "EBITDA_Margin_Change_FY27E"
    ],
], dtype=float)


# ============================================================
# GLENMARK P/E HISTORY
# ============================================================

pe_hist = (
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


pe_hist[
    "Value"
] = pd.to_numeric(
    pe_hist["Value"],
    errors="coerce",
)


pe_hist = (
    pe_hist
    .dropna()
    .query("Value > 0")
    .sort_values("Date")
)


PE_VALUES = (
    pe_hist["Value"]
    .to_numpy(
        dtype=float
    )
)


CURRENT_PE = float(
    PE_VALUES[-1]
)


HISTORICAL_PE_MEDIAN = float(
    np.median(
        PE_VALUES
    )
)


# ============================================================
# CURRENT PRICE
# ============================================================

g_consensus = (
    CONSENSUS[
        CONSENSUS["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


CURRENT_PRICE = float(
    g_consensus[
        "CurrentPrice"
    ]
)


CONSENSUS_TARGET = float(
    g_consensus[
        "ConsensusTargetPrice"
    ]
)


# ============================================================
# PEER ARRAYS
# ============================================================

kpi_companies = (
    KPI[
        "Company"
    ]
    .astype(str)
    .tolist()
)


g_kpi_idx = (
    kpi_companies.index(
        "Glenmark"
    )
)


peer_rev = (
    KPI[
        "Revenue_Growth_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


peer_ebitda = (
    KPI[
        "EBITDA_Growth_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


peer_eps = (
    KPI[
        "EPS_Growth_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


exp_companies = (
    EXPECTATIONS[
        "Company"
    ]
    .astype(str)
    .tolist()
)


g_exp_idx = (
    exp_companies.index(
        "Glenmark"
    )
)


peer_margin = (
    EXPECTATIONS[
        "EBITDA_Margin_Change_FY27E"
    ]
    .to_numpy(
        dtype=float
    )
)


# ============================================================
# PERCENTILE HELPERS
# ============================================================

def percentile_for_value(
    values: np.ndarray,
    target_index: int,
):

    target = values[
        target_index
    ]

    less = np.sum(
        values < target
    )

    equal = np.sum(
        values == target
    )

    avg_rank = (
        less
        +
        (equal + 1)
        / 2
    )

    return (
        avg_rank
        /
        len(values)
        *
        100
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


# ============================================================
# BASE SCORES
# ============================================================

fixed_rev_cagr_score = (
    percentile_for_value(
        KPI[
            "Revenue_CAGR_FY22_26"
        ]
        .to_numpy(
            dtype=float
        ),
        g_kpi_idx,
    )
)


base_margin_percentile = (
    percentile_for_value(
        peer_margin,
        g_exp_idx,
    )
)


g_master = (
    MASTER[
        MASTER[
            "Company"
        ]
        == "Glenmark"
    ]
    .iloc[0]
)


BASE_PROFITABILITY = float(
    g_master[
        "ProfitabilityScore"
    ]
)


BASE_BALANCE = float(
    g_master[
        "BalanceSheetScore"
    ]
)


BASE_VALUATION = float(
    g_master[
        "IntegratedValuationScore"
    ]
)


BASE_QUANT = float(
    g_master[
        "QuantPerformanceScore"
    ]
)


BASE_RISK = float(
    g_master[
        "RiskScore"
    ]
)


BASE_INTEGRATED = float(
    g_master[
        "IntegratedResearchScore"
    ]
)


current_pe_attr = (
    100
    -
    empirical_percentile(
        PE_VALUES,
        CURRENT_PE
    )
)


peer_scores = (
    MASTER[
        [
            "Company",
            "IntegratedResearchScore",
        ]
    ]
    .set_index("Company")[
        "IntegratedResearchScore"
    ]
)


# ============================================================
# PLAUSIBILITY BOUNDS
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


# ============================================================
# COMMON EMPIRICAL BOOTSTRAP SAMPLE
#
# Same fundamental draws are reused across all P/E
# mean-reversion assumptions.
#
# That isolates valuation-model sensitivity cleanly.
# ============================================================

sampled_idx = rng.integers(
    0,
    len(
        CENTERED_SHOCKS
    ),
    size=N_PATHS,
)


bootstrap_shocks = (
    CENTERED_SHOCKS[
        sampled_idx
    ]
)


SIM_FUNDAMENTALS_RAW = (
    BASE_VECTOR
    +
    bootstrap_shocks
)


SIM_FUNDAMENTALS = (
    SIM_FUNDAMENTALS_RAW
    .copy()
)


clipping_events = 0


for j, factor in enumerate(
    FACTORS
):

    low, high = (
        BOUNDS[
            factor
        ]
    )


    before = (
        SIM_FUNDAMENTALS[
            :,
            j
        ]
        .copy()
    )


    SIM_FUNDAMENTALS[
        :,
        j
    ] = np.clip(
        before,
        low,
        high,
    )


    clipping_events += int(
        np.sum(
            before
            !=
            SIM_FUNDAMENTALS[
                :,
                j
            ]
        )
    )


CLIPPING_RATE = (
    clipping_events
    /
    (
        N_PATHS
        *
        len(
            FACTORS
        )
    )
)


# ============================================================
# COMMON HISTORICAL P/E DRAWS
#
# Same sampled regimes used across 25/50/75%.
# ============================================================

sampled_pe = rng.choice(
    PE_VALUES,
    size=N_PATHS,
    replace=True,
)


# ============================================================
# PRECOMPUTE FUNDAMENTAL-DRIVEN SCORES
# ============================================================

growth_scores = np.empty(
    N_PATHS
)


profitability_scores = np.empty(
    N_PATHS
)


for i in range(
    N_PATHS
):

    rev = peer_rev.copy()

    rev[
        g_kpi_idx
    ] = (
        SIM_FUNDAMENTALS[
            i,
            0
        ]
    )


    ebitda = (
        peer_ebitda.copy()
    )

    ebitda[
        g_kpi_idx
    ] = (
        SIM_FUNDAMENTALS[
            i,
            1
        ]
    )


    eps = peer_eps.copy()

    eps[
        g_kpi_idx
    ] = (
        SIM_FUNDAMENTALS[
            i,
            2
        ]
    )


    growth_scores[
        i
    ] = np.mean([
        fixed_rev_cagr_score,

        percentile_for_value(
            rev,
            g_kpi_idx,
        ),

        percentile_for_value(
            ebitda,
            g_kpi_idx,
        ),

        percentile_for_value(
            eps,
            g_kpi_idx,
        ),
    ])


    margin = (
        peer_margin.copy()
    )

    margin[
        g_exp_idx
    ] = (
        SIM_FUNDAMENTALS[
            i,
            3
        ]
    )


    future_margin_pct = (
        percentile_for_value(
            margin,
            g_exp_idx,
        )
    )


    profitability_scores[
        i
    ] = np.clip(
        BASE_PROFITABILITY
        +
        0.25
        *
        (
            future_margin_pct
            -
            base_margin_percentile
        ),
        0,
        100,
    )


# ============================================================
# RUN THREE VALUATION CALIBRATIONS
# ============================================================

summary_rows = []
path_blocks = []


for kappa in (
    PE_MEAN_REVERSION_GRID
):

    future_pe = (
        (
            1
            -
            kappa
        )
        *
        CURRENT_PE
        +
        kappa
        *
        sampled_pe
    )


    eps_growth = (
        SIM_FUNDAMENTALS[
            :,
            2
        ]
    )


    implied_price = (
        CURRENT_PRICE
        *
        (
            1
            +
            eps_growth
        )
        *
        (
            future_pe
            /
            CURRENT_PE
        )
    )


    implied_return = (
        implied_price
        /
        CURRENT_PRICE
        -
        1
    )


    valuation_scores = np.empty(
        N_PATHS
    )


    integrated_scores = np.empty(
        N_PATHS
    )


    ranks = np.empty(
        N_PATHS,
        dtype=int
    )


    for i in range(
        N_PATHS
    ):

        future_pe_pct = (
            empirical_percentile(
                PE_VALUES,
                future_pe[
                    i
                ]
            )
        )


        future_attr = (
            100
            -
            future_pe_pct
        )


        valuation_score = np.clip(
            BASE_VALUATION
            +
            (
                future_attr
                -
                current_pe_attr
            ),
            0,
            100,
        )


        valuation_scores[
            i
        ] = (
            valuation_score
        )


        pillars = np.array([
            growth_scores[
                i
            ],

            profitability_scores[
                i
            ],

            BASE_BALANCE,

            valuation_score,

            BASE_QUANT,

            BASE_RISK,
        ])


        integrated_score = float(
            np.dot(
                pillars,
                PILLAR_WEIGHTS,
            )
        )


        integrated_scores[
            i
        ] = (
            integrated_score
        )


        temp = peer_scores.copy()

        temp.loc[
            "Glenmark"
        ] = (
            integrated_score
        )


        ranks[
            i
        ] = int(
            temp
            .rank(
                ascending=False,
                method="min",
            )
            .loc[
                "Glenmark"
            ]
        )


    label = (
        f"{int(kappa * 100)}% "
        f"Mean Reversion"
    )


    summary_rows.append(
        {
            "Scenario":
                label,

            "PEMeanReversionStrength":
                kappa,

            "Paths":
                N_PATHS,

            "ClippingRate":
                CLIPPING_RATE,

            "FuturePE_P05":
                np.quantile(
                    future_pe,
                    0.05,
                ),

            "FuturePE_Median":
                np.quantile(
                    future_pe,
                    0.50,
                ),

            "FuturePE_P95":
                np.quantile(
                    future_pe,
                    0.95,
                ),

            "ScoreP05":
                np.quantile(
                    integrated_scores,
                    0.05,
                ),

            "ScoreMedian":
                np.quantile(
                    integrated_scores,
                    0.50,
                ),

            "ScoreP95":
                np.quantile(
                    integrated_scores,
                    0.95,
                ),

            "PriceP05":
                np.quantile(
                    implied_price,
                    0.05,
                ),

            "PriceMedian":
                np.quantile(
                    implied_price,
                    0.50,
                ),

            "PriceP95":
                np.quantile(
                    implied_price,
                    0.95,
                ),

            "ProbabilityPositiveReturn":
                np.mean(
                    implied_return > 0
                ),

            "ProbabilityLoss20Pct":
                np.mean(
                    implied_return
                    <= -0.20
                ),

            "ProbabilityGain20Pct":
                np.mean(
                    implied_return
                    >= 0.20
                ),

            "ProbabilityAboveConsensusTarget":
                np.mean(
                    implied_price
                    >
                    CONSENSUS_TARGET
                ),

            "ProbabilityScoreAbove50":
                np.mean(
                    integrated_scores
                    > 50
                ),

            "ProbabilityTop3":
                np.mean(
                    ranks <= 3
                ),

            "ProbabilityRank4":
                np.mean(
                    ranks == 4
                ),

            "ProbabilityRank5":
                np.mean(
                    ranks == 5
                ),
        }
    )


    path_blocks.append(
        pd.DataFrame(
            {
                "Scenario":
                    label,

                "PEMeanReversionStrength":
                    kappa,

                "FuturePE":
                    future_pe,

                "GrowthScore":
                    growth_scores,

                "ProfitabilityScore":
                    profitability_scores,

                "ValuationScore":
                    valuation_scores,

                "IntegratedScore":
                    integrated_scores,

                "PeerRank":
                    ranks,

                "ImpliedPrice":
                    implied_price,

                "ImpliedReturn":
                    implied_return,
            }
        )
    )


SUMMARY = pd.DataFrame(
    summary_rows
)


PATHS = pd.concat(
    path_blocks,
    ignore_index=True,
)


# ============================================================
# FINAL CASE SELECTION
#
# 50% is retained as the preferred central calibration
# because:
# - it is exactly the pre-specified baseline from Phase 11,
# - 25/75% are sensitivity boundaries,
# - model selection occurred in 11A, not by cherry-picking
#   whichever valuation assumption produces nicer outcomes.
# ============================================================

FINAL_KAPPA = 0.50


FINAL_ROW = (
    SUMMARY[
        SUMMARY[
            "PEMeanReversionStrength"
        ]
        == FINAL_KAPPA
    ]
    .iloc[0]
)


# ============================================================
# SENSITIVITY STABILITY
# ============================================================

median_price_range = (
    SUMMARY[
        "PriceMedian"
    ]
    .max()
    -
    SUMMARY[
        "PriceMedian"
    ]
    .min()
)


top3_range = (
    SUMMARY[
        "ProbabilityTop3"
    ]
    .max()
    -
    SUMMARY[
        "ProbabilityTop3"
    ]
    .min()
)


score_median_range = (
    SUMMARY[
        "ScoreMedian"
    ]
    .max()
    -
    SUMMARY[
        "ScoreMedian"
    ]
    .min()
)


if (
    CLIPPING_RATE <= 0.10
    and
    score_median_range <= 5
):

    CALIBRATION_STATUS = (
        "ROBUST WITH VALUATION SENSITIVITY"
    )

else:

    CALIBRATION_STATUS = (
        "REVIEW"
    )


# ============================================================
# SAVE
# ============================================================

SUMMARY.to_csv(
    RESULTS
    / "Final_Bootstrap_Valuation_Sensitivity_11B.csv",
    index=False,
)


PATHS.to_csv(
    RESULTS
    / "Final_Bootstrap_Simulation_Paths_11B.csv",
    index=False,
)


FINAL = pd.DataFrame(
    [
        {
            "PreferredModel":
                "Empirical Bootstrap",

            "FinalPEMeanReversionStrength":
                FINAL_KAPPA,

            "Paths":
                N_PATHS,

            "HistoricalShockObservations":
                len(HIST),

            "ClippingRate":
                CLIPPING_RATE,

            "CurrentPrice":
                CURRENT_PRICE,

            "ConsensusTargetPrice":
                CONSENSUS_TARGET,

            "CurrentPE":
                CURRENT_PE,

            "HistoricalMedianPE":
                HISTORICAL_PE_MEDIAN,

            "ScoreP05":
                FINAL_ROW[
                    "ScoreP05"
                ],

            "ScoreMedian":
                FINAL_ROW[
                    "ScoreMedian"
                ],

            "ScoreP95":
                FINAL_ROW[
                    "ScoreP95"
                ],

            "PriceP05":
                FINAL_ROW[
                    "PriceP05"
                ],

            "PriceMedian":
                FINAL_ROW[
                    "PriceMedian"
                ],

            "PriceP95":
                FINAL_ROW[
                    "PriceP95"
                ],

            "ProbabilityPositiveReturn":
                FINAL_ROW[
                    "ProbabilityPositiveReturn"
                ],

            "ProbabilityLoss20Pct":
                FINAL_ROW[
                    "ProbabilityLoss20Pct"
                ],

            "ProbabilityGain20Pct":
                FINAL_ROW[
                    "ProbabilityGain20Pct"
                ],

            "ProbabilityAboveConsensusTarget":
                FINAL_ROW[
                    "ProbabilityAboveConsensusTarget"
                ],

            "ProbabilityScoreAbove50":
                FINAL_ROW[
                    "ProbabilityScoreAbove50"
                ],

            "ProbabilityTop3":
                FINAL_ROW[
                    "ProbabilityTop3"
                ],

            "ProbabilityRank4":
                FINAL_ROW[
                    "ProbabilityRank4"
                ],

            "ProbabilityRank5":
                FINAL_ROW[
                    "ProbabilityRank5"
                ],

            "MedianPriceSensitivityRange":
                median_price_range,

            "Top3ProbabilitySensitivityRange":
                top3_range,

            "ScoreMedianSensitivityRange":
                score_median_range,

            "CalibrationStatus":
                CALIBRATION_STATUS,

            "SelectionRationale":
                (
                    "Empirical Bootstrap selected in Phase 11A; "
                    "50% P/E mean reversion retained as the "
                    "pre-specified central valuation calibration, "
                    "with 25% and 75% used as sensitivity bounds."
                ),
        }
    ]
)


FINAL.to_csv(
    RESULTS
    / "Final_Stochastic_Model_11B.csv",
    index=False,
)


# ============================================================
# P49 — P/E MEAN-REVERSION SENSITIVITY
# ============================================================

fig = px.bar(
    SUMMARY,
    x="Scenario",
    y="PriceMedian",
    color="PEMeanReversionStrength",
    text="PriceMedian",
    title=(
        "Glenmark Median Implied Price "
        "Across P/E Mean-Reversion Assumptions"
    ),
)


fig.add_hline(
    y=CURRENT_PRICE,
    line_dash="dash",
    annotation_text="Current Price",
)


fig.add_hline(
    y=CONSENSUS_TARGET,
    line_dash="dot",
    annotation_text="Consensus Target",
)


fig.update_traces(
    texttemplate="₹%{text:,.0f}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Median Scenario-Implied Price",
)


fig.write_html(
    FIGURES
    / "P49_PE_Mean_Reversion_Price_Sensitivity.html"
)


# ============================================================
# P50 — PRICE QUANTILE COMPARISON
# ============================================================

price_long = (
    SUMMARY[
        [
            "Scenario",
            "PriceP05",
            "PriceMedian",
            "PriceP95",
        ]
    ]
    .melt(
        id_vars="Scenario",
        var_name="Quantile",
        value_name="ImpliedPrice",
    )
)


fig = px.bar(
    price_long,
    x="Scenario",
    y="ImpliedPrice",
    color="Quantile",
    barmode="group",
    title=(
        "Final Bootstrap Price Quantiles "
        "Across Valuation Calibrations"
    ),
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Scenario-Implied Price",
)


fig.write_html(
    FIGURES
    / "P50_Final_Bootstrap_Price_Quantiles.html"
)


# ============================================================
# P51 — TOP-3 / RANK-5 SENSITIVITY
# ============================================================

rank_long = (
    SUMMARY[
        [
            "Scenario",
            "ProbabilityTop3",
            "ProbabilityRank5",
        ]
    ]
    .melt(
        id_vars="Scenario",
        var_name="Outcome",
        value_name="Probability",
    )
)


rank_long[
    "Outcome"
] = (
    rank_long[
        "Outcome"
    ]
    .replace(
        {
            "ProbabilityTop3":
                "Top 3",

            "ProbabilityRank5":
                "Rank #5",
        }
    )
)


fig = px.bar(
    rank_long,
    x="Scenario",
    y="Probability",
    color="Outcome",
    barmode="group",
    text="Probability",
    title=(
        "Glenmark Rank Sensitivity "
        "to P/E Mean Reversion"
    ),
)


fig.update_traces(
    texttemplate="%{text:.1%}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    yaxis_tickformat=".0%",
    yaxis_title="Probability",
)


fig.write_html(
    FIGURES
    / "P51_Final_Bootstrap_Rank_Sensitivity.html"
)


# ============================================================
# P52 — RETURN DISTRIBUTION COMPARISON
# ============================================================

sample = (
    PATHS
    .groupby(
        "Scenario",
        group_keys=False,
    )
    .sample(
        n=min(
            10_000,
            N_PATHS,
        ),
        random_state=RANDOM_SEED,
    )
)


fig = px.histogram(
    sample,
    x="ImpliedReturn",
    color="Scenario",
    nbins=90,
    barmode="overlay",
    opacity=0.45,
    title=(
        "Glenmark Implied-Return Distribution "
        "Across Valuation Calibrations"
    ),
)


fig.add_vline(
    x=0,
    line_dash="dash",
)


fig.update_layout(
    template="plotly_white",
    xaxis_tickformat=".0%",
    xaxis_title="Scenario-Implied Return",
    yaxis_title="Simulation Count",
)


fig.write_html(
    FIGURES
    / "P52_Final_Bootstrap_Return_Distributions.html"
)


# ============================================================
# P53 — SCORE QUANTILES
# ============================================================

score_long = (
    SUMMARY[
        [
            "Scenario",
            "ScoreP05",
            "ScoreMedian",
            "ScoreP95",
        ]
    ]
    .melt(
        id_vars="Scenario",
        var_name="Quantile",
        value_name="IntegratedScore",
    )
)


fig = px.bar(
    score_long,
    x="Scenario",
    y="IntegratedScore",
    color="Quantile",
    barmode="group",
    title=(
        "Glenmark Integrated-Score Quantiles "
        "Across Final Bootstrap Calibrations"
    ),
)


fig.add_hline(
    y=BASE_INTEGRATED,
    line_dash="dash",
    annotation_text="Current Integrated Score",
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Integrated Research Score",
)


fig.write_html(
    FIGURES
    / "P53_Final_Bootstrap_Score_Quantiles.html"
)


# ============================================================
# CONSOLE
# ============================================================

print("=" * 94)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 11B - FINAL CALIBRATED BOOTSTRAP ENGINE")
print("=" * 94)


print("\nFINAL BOOTSTRAP VALUATION SENSITIVITY\n")


display_cols = [
    "Scenario",
    "PEMeanReversionStrength",
    "ClippingRate",
    "FuturePE_P05",
    "FuturePE_Median",
    "FuturePE_P95",
    "ScoreP05",
    "ScoreMedian",
    "ScoreP95",
    "PriceP05",
    "PriceMedian",
    "PriceP95",
    "ProbabilityPositiveReturn",
    "ProbabilityLoss20Pct",
    "ProbabilityGain20Pct",
    "ProbabilityAboveConsensusTarget",
    "ProbabilityTop3",
    "ProbabilityRank4",
    "ProbabilityRank5",
]


print(
    SUMMARY[
        display_cols
    ].to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 94
)


print(
    " FINAL STOCHASTIC MODEL"
)


print(
    "=" * 94
)


print(
    f"Preferred stochastic engine:      "
    f"Empirical Bootstrap"
)


print(
    f"Historical calibration rows:      "
    f"{len(HIST)}"
)


print(
    f"Simulation paths:                 "
    f"{N_PATHS:,}"
)


print(
    f"Final P/E mean reversion:         "
    f"{FINAL_KAPPA:.0%}"
)


print(
    f"Fundamental clipping rate:        "
    f"{CLIPPING_RATE:.2%}"
)


print(
    f"Current price:                    "
    f"₹{CURRENT_PRICE:,.2f}"
)


print(
    f"Consensus target:                 "
    f"₹{CONSENSUS_TARGET:,.2f}"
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
    f"Final score range (5/50/95):      "
    f"{FINAL_ROW['ScoreP05']:.2f} / "
    f"{FINAL_ROW['ScoreMedian']:.2f} / "
    f"{FINAL_ROW['ScoreP95']:.2f}"
)


print(
    f"Final price range (5/50/95):      "
    f"₹{FINAL_ROW['PriceP05']:,.0f} / "
    f"₹{FINAL_ROW['PriceMedian']:,.0f} / "
    f"₹{FINAL_ROW['PriceP95']:,.0f}"
)


print(
    f"Probability positive return:      "
    f"{FINAL_ROW['ProbabilityPositiveReturn']:.1%}"
)


print(
    f"Probability loss >=20%:           "
    f"{FINAL_ROW['ProbabilityLoss20Pct']:.1%}"
)


print(
    f"Probability gain >=20%:           "
    f"{FINAL_ROW['ProbabilityGain20Pct']:.1%}"
)


print(
    f"Probability above consensus:      "
    f"{FINAL_ROW['ProbabilityAboveConsensusTarget']:.1%}"
)


print(
    f"Probability Glenmark Top 3:       "
    f"{FINAL_ROW['ProbabilityTop3']:.1%}"
)


print(
    f"Probability Glenmark Rank #5:     "
    f"{FINAL_ROW['ProbabilityRank5']:.1%}"
)


print(
    f"Median-price sensitivity range:   "
    f"₹{median_price_range:,.0f}"
)


print(
    f"Top-3 probability sensitivity:    "
    f"{top3_range:.1%}"
)


print(
    f"Score-median sensitivity range:   "
    f"{score_median_range:.2f}"
)


print(
    f"CALIBRATION STATUS:               "
    f"{CALIBRATION_STATUS}"
)


print(
    "\n"
    + "=" * 94
)


print(
    " PHASE 11B COMPLETE"
)


print(
    "=" * 94
)


print("\nOutputs saved:")

print(
    "  results/"
    "Final_Bootstrap_Valuation_Sensitivity_11B.csv"
)

print(
    "  results/"
    "Final_Bootstrap_Simulation_Paths_11B.csv"
)

print(
    "  results/"
    "Final_Stochastic_Model_11B.csv"
)


print("\nInteractive figures:")

for figure in [
    "P49_PE_Mean_Reversion_Price_Sensitivity.html",
    "P50_Final_Bootstrap_Price_Quantiles.html",
    "P51_Final_Bootstrap_Rank_Sensitivity.html",
    "P52_Final_Bootstrap_Return_Distributions.html",
    "P53_Final_Bootstrap_Score_Quantiles.html",
]:

    print(
        f"  {figure}"
    )


print("\nNEXT:")

print(
    "Post-simulation QA addendum, then "
    "Phase 10B final dashboard + Streamlit integration."
)