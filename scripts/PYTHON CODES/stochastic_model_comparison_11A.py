from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.covariance import LedoitWolf


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 11A
# STOCHASTIC MODEL COMPARISON & HEAVY-TAIL UPGRADE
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

# Student-t degrees of freedom.
# Heavy-tailed but finite variance.
STUDENT_T_DF = 6

# Partial valuation mean reversion.
PE_MEAN_REVERSION_STRENGTH = 0.50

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
])


# ============================================================
# INPUT FILES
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
}


for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Phase 11A input: {name} -> {path}"
        )


# ============================================================
# LOAD
# ============================================================

MASTER = pd.read_csv(FILES["integrated"])
KPI = pd.read_csv(FILES["kpi"])
EXPECTATIONS = pd.read_csv(FILES["expectations"])
CONSENSUS = pd.read_csv(FILES["consensus"])
TRENDS = pd.read_csv(FILES["trends"])
VALUATION_LONG = pd.read_csv(FILES["valuation_long"])


# ============================================================
# NUMERIC CLEANING
# ============================================================

def coerce_numeric(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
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
# RANDOM GENERATOR
# ============================================================

rng = np.random.default_rng(
    RANDOM_SEED
)


# ============================================================
# BUILD HISTORICAL FUNDAMENTAL SHOCKS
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
        f"Missing trend metrics: {missing}"
    )


trend_wide = trend_wide.sort_values(
    [
        "Company",
        "FiscalYear",
    ]
)


trend_wide["RevenueGrowth"] = (
    trend_wide
    .groupby("Company")["Revenue"]
    .pct_change(fill_method=None)
)


trend_wide["EBITDAGrowth"] = (
    trend_wide
    .groupby("Company")["EBITDA"]
    .pct_change(fill_method=None)
)


trend_wide["EPSGrowth"] = (
    trend_wide
    .groupby("Company")["EPS"]
    .pct_change(fill_method=None)
)


trend_wide["MarginChange"] = (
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
        "Too few historical observations for model comparison."
    )


HIST_MATRIX = HIST[
    FACTORS
].to_numpy(dtype=float)


HIST_MEAN = HIST_MATRIX.mean(
    axis=0
)


CENTERED = (
    HIST_MATRIX
    - HIST_MEAN
)


# ============================================================
# BASELINE LEDOIT-WOLF COVARIANCE
# ============================================================

lw = LedoitWolf(
    assume_centered=True
)

lw.fit(CENTERED)

LW_COV = lw.covariance_

LW_SHRINKAGE = float(
    lw.shrinkage_
)


# ============================================================
# ROBUST WINSORIZATION
# ============================================================

def winsorize_columns(
    matrix: np.ndarray,
    lower_q=0.05,
    upper_q=0.95,
):

    out = matrix.copy()

    for j in range(
        out.shape[1]
    ):

        low = np.quantile(
            out[:, j],
            lower_q
        )

        high = np.quantile(
            out[:, j],
            upper_q
        )

        out[:, j] = np.clip(
            out[:, j],
            low,
            high
        )

    return out


CENTERED_WINS = winsorize_columns(
    CENTERED,
    0.05,
    0.95,
)


lw_wins = LedoitWolf(
    assume_centered=True
)

lw_wins.fit(
    CENTERED_WINS
)


WINS_COV = lw_wins.covariance_

WINS_SHRINKAGE = float(
    lw_wins.shrinkage_
)


# ============================================================
# GLENMARK BASE EXPECTATION VECTOR
# ============================================================

g_exp = (
    EXPECTATIONS[
        EXPECTATIONS["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


BASE_VECTOR = np.array([
    g_exp["Revenue_Growth_FY27E"],
    g_exp["EBITDA_Growth_FY27E"],
    g_exp["EPS_Growth_FY27E"],
    g_exp["EBITDA_Margin_Change_FY27E"],
], dtype=float)


# ============================================================
# GLENMARK VALUATION HISTORY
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
    ][["Date", "Value"]]
    .copy()
)


pe_hist["Value"] = pd.to_numeric(
    pe_hist["Value"],
    errors="coerce",
)


pe_hist = (
    pe_hist
    .dropna()
    .query("Value > 0")
    .sort_values("Date")
)


CURRENT_PE = float(
    pe_hist["Value"].iloc[-1]
)


PE_VALUES = (
    pe_hist["Value"]
    .to_numpy(dtype=float)
)


g_consensus = (
    CONSENSUS[
        CONSENSUS["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


CURRENT_PRICE = float(
    g_consensus["CurrentPrice"]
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
        (equal + 1) / 2
    )

    return (
        avg_rank
        /
        len(values)
        *
        100
    )


def empirical_percentile(
    historical_values: np.ndarray,
    value: float,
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
# BASE PILLAR INFORMATION
# ============================================================

g_master = (
    MASTER[
        MASTER["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


BASE_PROFITABILITY = float(
    g_master["ProfitabilityScore"]
)

BASE_BALANCE = float(
    g_master["BalanceSheetScore"]
)

BASE_VALUATION = float(
    g_master["IntegratedValuationScore"]
)

BASE_QUANT = float(
    g_master["QuantPerformanceScore"]
)

BASE_RISK = float(
    g_master["RiskScore"]
)


CURRENT_PE_ATTRACTIVENESS = (
    100
    -
    empirical_percentile(
        PE_VALUES,
        CURRENT_PE
    )
)


# ============================================================
# PEER EXPECTATION ARRAYS
# ============================================================

kpi_companies = (
    KPI["Company"]
    .astype(str)
    .tolist()
)

g_kpi_idx = (
    kpi_companies.index(
        "Glenmark"
    )
)


peer_rev = KPI[
    "Revenue_Growth_FY27E"
].to_numpy(dtype=float)


peer_ebitda = KPI[
    "EBITDA_Growth_FY27E"
].to_numpy(dtype=float)


peer_eps = KPI[
    "EPS_Growth_FY27E"
].to_numpy(dtype=float)


fixed_rev_cagr_score = (
    percentile_for_value(
        KPI[
            "Revenue_CAGR_FY22_26"
        ].to_numpy(
            dtype=float
        ),
        g_kpi_idx,
    )
)


exp_companies = (
    EXPECTATIONS["Company"]
    .astype(str)
    .tolist()
)

g_exp_idx = (
    exp_companies.index(
        "Glenmark"
    )
)


peer_margin = EXPECTATIONS[
    "EBITDA_Margin_Change_FY27E"
].to_numpy(dtype=float)


BASE_MARGIN_PERCENTILE = (
    percentile_for_value(
        peer_margin,
        g_exp_idx,
    )
)


peer_integrated = (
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
# STOCHASTIC MODEL GENERATORS
# ============================================================

def generate_gaussian():

    shocks = rng.multivariate_normal(
        mean=np.zeros(
            len(FACTORS)
        ),
        cov=LW_COV,
        size=N_PATHS,
    )

    return BASE_VECTOR + shocks


def generate_bootstrap():

    sampled_idx = rng.integers(
        0,
        len(CENTERED),
        size=N_PATHS,
    )

    shocks = CENTERED[
        sampled_idx
    ]

    return BASE_VECTOR + shocks


def generate_student_t():

    # To preserve target covariance C for multivariate t:
    #
    # scale_matrix =
    # C * (df - 2) / df
    #
    # because Cov(t) = scale * df/(df-2)
    scale_cov = (
        LW_COV
        *
        (STUDENT_T_DF - 2)
        /
        STUDENT_T_DF
    )


    z = rng.multivariate_normal(
        mean=np.zeros(
            len(FACTORS)
        ),
        cov=scale_cov,
        size=N_PATHS,
    )


    chi2 = rng.chisquare(
        STUDENT_T_DF,
        size=N_PATHS,
    )


    shocks = (
        z
        /
        np.sqrt(
            chi2[:, None]
            /
            STUDENT_T_DF
        )
    )


    return BASE_VECTOR + shocks


def generate_robust_gaussian():

    shocks = rng.multivariate_normal(
        mean=np.zeros(
            len(FACTORS)
        ),
        cov=WINS_COV,
        size=N_PATHS,
    )

    return BASE_VECTOR + shocks


MODEL_GENERATORS = {
    "Gaussian":
        generate_gaussian,

    "Empirical Bootstrap":
        generate_bootstrap,

    "Student-t":
        generate_student_t,

    "Winsorized Gaussian":
        generate_robust_gaussian,
}


# ============================================================
# COMMON VALUATION DRAWS
#
# Use a separate empirical P/E draw for each model.
# ============================================================

def simulate_future_pe():

    hist_draw = rng.choice(
        PE_VALUES,
        size=N_PATHS,
        replace=True,
    )

    return (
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
        hist_draw
    )


# ============================================================
# EVALUATE A MODEL
# ============================================================

def evaluate_model(
    model_name,
    simulated_fundamentals,
):

    clipping_events = 0


    sim = (
        simulated_fundamentals
        .copy()
    )


    for j, factor in enumerate(
        FACTORS
    ):

        low, high = BOUNDS[
            factor
        ]

        before = sim[
            :,
            j
        ].copy()


        sim[
            :,
            j
        ] = np.clip(
            before,
            low,
            high
        )


        clipping_events += int(
            np.sum(
                before
                !=
                sim[:, j]
            )
        )


    clipping_rate = (
        clipping_events
        /
        (
            N_PATHS
            *
            len(FACTORS)
        )
    )


    future_pe = (
        simulate_future_pe()
    )


    eps_growth = (
        sim[:, 2]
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

        # --------------------------
        # Growth score
        # --------------------------

        rev = peer_rev.copy()
        rev[
            g_kpi_idx
        ] = sim[
            i,
            0
        ]


        ebitda = peer_ebitda.copy()
        ebitda[
            g_kpi_idx
        ] = sim[
            i,
            1
        ]


        eps = peer_eps.copy()
        eps[
            g_kpi_idx
        ] = sim[
            i,
            2
        ]


        growth_score = np.mean([
            fixed_rev_cagr_score,
            percentile_for_value(
                rev,
                g_kpi_idx
            ),
            percentile_for_value(
                ebitda,
                g_kpi_idx
            ),
            percentile_for_value(
                eps,
                g_kpi_idx
            ),
        ])


        # --------------------------
        # Profitability
        # --------------------------

        margin = peer_margin.copy()
        margin[
            g_exp_idx
        ] = sim[
            i,
            3
        ]


        future_margin_pct = (
            percentile_for_value(
                margin,
                g_exp_idx
            )
        )


        profitability = np.clip(
            BASE_PROFITABILITY
            +
            0.25
            *
            (
                future_margin_pct
                -
                BASE_MARGIN_PERCENTILE
            ),
            0,
            100,
        )


        # --------------------------
        # Valuation
        # --------------------------

        future_pe_pct = (
            empirical_percentile(
                PE_VALUES,
                future_pe[
                    i
                ]
            )
        )


        future_attractiveness = (
            100
            -
            future_pe_pct
        )


        valuation = np.clip(
            BASE_VALUATION
            +
            (
                future_attractiveness
                -
                CURRENT_PE_ATTRACTIVENESS
            ),
            0,
            100,
        )


        pillars = np.array([
            growth_score,
            profitability,
            BASE_BALANCE,
            valuation,
            BASE_QUANT,
            BASE_RISK,
        ])


        score = float(
            np.dot(
                pillars,
                PILLAR_WEIGHTS,
            )
        )


        integrated_scores[
            i
        ] = score


        temp = peer_integrated.copy()

        temp.loc[
            "Glenmark"
        ] = score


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


    summary = {
        "Model":
            model_name,

        "Paths":
            N_PATHS,

        "ClippingRate":
            clipping_rate,

        "ScoreP05":
            np.quantile(
                integrated_scores,
                0.05
            ),

        "ScoreMedian":
            np.quantile(
                integrated_scores,
                0.50
            ),

        "ScoreP95":
            np.quantile(
                integrated_scores,
                0.95
            ),

        "PriceP05":
            np.quantile(
                implied_price,
                0.05
            ),

        "PriceMedian":
            np.quantile(
                implied_price,
                0.50
            ),

        "PriceP95":
            np.quantile(
                implied_price,
                0.95
            ),

        "ProbabilityPositiveReturn":
            np.mean(
                implied_return > 0
            ),

        "ProbabilityLoss20Pct":
            np.mean(
                implied_return <= -0.20
            ),

        "ProbabilityGain20Pct":
            np.mean(
                implied_return >= 0.20
            ),

        "ProbabilityTop3":
            np.mean(
                ranks <= 3
            ),

        "ProbabilityRank5":
            np.mean(
                ranks == 5
            ),

        "ScoreStd":
            np.std(
                integrated_scores,
                ddof=1
            ),

        "PriceStd":
            np.std(
                implied_price,
                ddof=1
            ),
    }


    paths = pd.DataFrame({
        "Model":
            model_name,

        "IntegratedScore":
            integrated_scores,

        "PeerRank":
            ranks,

        "ImpliedPrice":
            implied_price,

        "ImpliedReturn":
            implied_return,
    })


    return summary, paths


# ============================================================
# RUN ALL MODELS
# ============================================================

summaries = []
path_blocks = []


for model_name, generator in (
    MODEL_GENERATORS.items()
):

    simulated_fundamentals = (
        generator()
    )


    summary, paths = evaluate_model(
        model_name,
        simulated_fundamentals,
    )


    summaries.append(
        summary
    )

    path_blocks.append(
        paths
    )


MODEL_SUMMARY = pd.DataFrame(
    summaries
)


ALL_PATHS = pd.concat(
    path_blocks,
    ignore_index=True,
)


# ============================================================
# MODEL GOVERNANCE SCORING
#
# Lower clipping is better.
# Lower tail-width is preferred only modestly;
# we do NOT reward unrealistically narrow distributions.
#
# We compare each model cross-sectionally.
# ============================================================

def percentile_score(
    series,
    higher_is_better=True,
):

    x = pd.to_numeric(
        series,
        errors="coerce",
    )

    score = (
        x.rank(
            pct=True,
            method="average"
        )
        *
        100
    )

    if not higher_is_better:
        score = (
            100
            -
            score
            +
            100
            /
            max(
                1,
                x.notna().sum()
            )
        )

    return score


MODEL_SUMMARY[
    "Score_Clipping"
] = percentile_score(
    MODEL_SUMMARY[
        "ClippingRate"
    ],
    higher_is_better=False,
)


MODEL_SUMMARY[
    "Score_RankStability"
] = percentile_score(
    MODEL_SUMMARY[
        "ProbabilityRank5"
    ],
    higher_is_better=False,
)


# Penalize excessively huge price intervals.
MODEL_SUMMARY[
    "PriceIntervalWidth"
] = (
    MODEL_SUMMARY[
        "PriceP95"
    ]
    -
    MODEL_SUMMARY[
        "PriceP05"
    ]
)


MODEL_SUMMARY[
    "Score_TailPlausibility"
] = percentile_score(
    MODEL_SUMMARY[
        "PriceIntervalWidth"
    ],
    higher_is_better=False,
)


# Reward empirical realism:
# bootstrap gets structural bonus because it resamples
# realized joint shocks rather than imposing a parametric shape.
MODEL_SUMMARY[
    "EmpiricalRealismScore"
] = MODEL_SUMMARY[
    "Model"
].map({
    "Gaussian":
        50.0,

    "Empirical Bootstrap":
        100.0,

    "Student-t":
        75.0,

    "Winsorized Gaussian":
        65.0,
})


# Composite model-governance score
MODEL_SUMMARY[
    "ModelGovernanceScore"
] = (
    0.35
    *
    MODEL_SUMMARY[
        "Score_Clipping"
    ]
    +
    0.20
    *
    MODEL_SUMMARY[
        "Score_RankStability"
    ]
    +
    0.25
    *
    MODEL_SUMMARY[
        "Score_TailPlausibility"
    ]
    +
    0.20
    *
    MODEL_SUMMARY[
        "EmpiricalRealismScore"
    ]
)


MODEL_SUMMARY[
    "GovernanceRank"
] = (
    MODEL_SUMMARY[
        "ModelGovernanceScore"
    ]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int)
)


# ============================================================
# HARD GOVERNANCE FILTER
# ============================================================

MODEL_SUMMARY[
    "HardGovernanceStatus"
] = np.where(
    MODEL_SUMMARY[
        "ClippingRate"
    ]
    <= 0.10,
    "PASS",
    "REVIEW",
)


# Preferred model:
# highest governance score among hard-pass models.
PASSING = MODEL_SUMMARY[
    MODEL_SUMMARY[
        "HardGovernanceStatus"
    ]
    == "PASS"
].copy()


if not PASSING.empty:

    preferred = (
        PASSING
        .sort_values(
            "ModelGovernanceScore",
            ascending=False,
        )
        .iloc[0]
    )

else:

    preferred = (
        MODEL_SUMMARY
        .sort_values(
            "ModelGovernanceScore",
            ascending=False,
        )
        .iloc[0]
    )


PREFERRED_MODEL = str(
    preferred[
        "Model"
    ]
)


# ============================================================
# SAVE RESULTS
# ============================================================

MODEL_SUMMARY.to_csv(
    RESULTS
    / "Stochastic_Model_Comparison_11A.csv",
    index=False,
)


ALL_PATHS.to_csv(
    RESULTS
    / "Stochastic_Model_Comparison_Paths_11A.csv",
    index=False,
)


pd.DataFrame(
    [
        {
            "PreferredModel":
                PREFERRED_MODEL,

            "PreferredGovernanceScore":
                preferred[
                    "ModelGovernanceScore"
                ],

            "PreferredClippingRate":
                preferred[
                    "ClippingRate"
                ],

            "PreferredPriceP05":
                preferred[
                    "PriceP05"
                ],

            "PreferredPriceMedian":
                preferred[
                    "PriceMedian"
                ],

            "PreferredPriceP95":
                preferred[
                    "PriceP95"
                ],

            "PreferredProbabilityTop3":
                preferred[
                    "ProbabilityTop3"
                ],

            "PreferredProbabilityRank5":
                preferred[
                    "ProbabilityRank5"
                ],

            "SelectionRule":
                (
                    "Highest governance score "
                    "among models with clipping <=10%"
                ),
        }
    ]
).to_csv(
    RESULTS
    / "Stochastic_Preferred_Model_11A.csv",
    index=False,
)


# ============================================================
# P44 — MODEL CLIPPING COMPARISON
# ============================================================

fig = px.bar(
    MODEL_SUMMARY,
    x="Model",
    y="ClippingRate",
    color="HardGovernanceStatus",
    text="ClippingRate",
    title=(
        "Stochastic Model Comparison — "
        "Fundamental Clipping Rate"
    ),
)


fig.add_hline(
    y=0.10,
    line_dash="dash",
    annotation_text="10% Governance Threshold",
)


fig.update_traces(
    texttemplate="%{text:.1%}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    yaxis_tickformat=".0%",
    yaxis_title="Clipping Rate",
)


fig.write_html(
    FIGURES
    / "P44_Stochastic_Model_Clipping_Comparison.html"
)


# ============================================================
# P45 — IMPLIED PRICE INTERVALS
# ============================================================

price_interval_long = MODEL_SUMMARY[
    [
        "Model",
        "PriceP05",
        "PriceMedian",
        "PriceP95",
    ]
].melt(
    id_vars="Model",
    var_name="Percentile",
    value_name="ImpliedPrice",
)


fig = px.bar(
    price_interval_long,
    x="Model",
    y="ImpliedPrice",
    color="Percentile",
    barmode="group",
    title=(
        "Stochastic Model Comparison — "
        "Implied Price Quantiles"
    ),
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Scenario-Implied Price",
)


fig.write_html(
    FIGURES
    / "P45_Stochastic_Model_Price_Quantiles.html"
)


# ============================================================
# P46 — TOP-3 PROBABILITY
# ============================================================

fig = px.bar(
    MODEL_SUMMARY,
    x="Model",
    y="ProbabilityTop3",
    color="ModelGovernanceScore",
    text="ProbabilityTop3",
    title=(
        "Glenmark Top-3 Probability "
        "Across Stochastic Models"
    ),
)


fig.update_traces(
    texttemplate="%{text:.1%}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    yaxis_tickformat=".0%",
    yaxis_title="Probability Glenmark Ranks Top 3",
)


fig.write_html(
    FIGURES
    / "P46_Stochastic_Model_Top3_Probability.html"
)


# ============================================================
# P47 — GOVERNANCE SCORE
# ============================================================

fig = px.bar(
    MODEL_SUMMARY.sort_values(
        "ModelGovernanceScore",
        ascending=True,
    ),
    x="ModelGovernanceScore",
    y="Model",
    orientation="h",
    color="HardGovernanceStatus",
    text="ModelGovernanceScore",
    title=(
        "Stochastic Model Governance Ranking"
    ),
)


fig.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Governance Score / 100",
    yaxis_title="",
)


fig.write_html(
    FIGURES
    / "P47_Stochastic_Model_Governance_Ranking.html"
)


# ============================================================
# P48 — SCORE DISTRIBUTION COMPARISON
# ============================================================

fig = px.violin(
    ALL_PATHS,
    x="Model",
    y="IntegratedScore",
    color="Model",
    box=True,
    points=False,
    title=(
        "Integrated Score Distribution "
        "Across Stochastic Specifications"
    ),
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Integrated Research Score",
    showlegend=False,
)


fig.write_html(
    FIGURES
    / "P48_Stochastic_Model_Score_Distributions.html"
)


# ============================================================
# CONSOLE OUTPUT
# ============================================================

print("=" * 92)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 11A - STOCHASTIC MODEL COMPARISON")
print("=" * 92)


print("\nSTOCHASTIC MODEL COMPARISON\n")


display_cols = [
    "Model",
    "ClippingRate",
    "ScoreP05",
    "ScoreMedian",
    "ScoreP95",
    "PriceP05",
    "PriceMedian",
    "PriceP95",
    "ProbabilityPositiveReturn",
    "ProbabilityLoss20Pct",
    "ProbabilityTop3",
    "ProbabilityRank5",
    "ModelGovernanceScore",
    "HardGovernanceStatus",
    "GovernanceRank",
]


print(
    MODEL_SUMMARY[
        display_cols
    ]
    .sort_values(
        "GovernanceRank"
    )
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 92
)


print(
    " MODEL SELECTION"
)


print(
    "=" * 92
)


print(
    f"Historical observations:        "
    f"{len(HIST)}"
)


print(
    f"Baseline Ledoit-Wolf shrinkage: "
    f"{LW_SHRINKAGE:.4f}"
)


print(
    f"Winsorized LW shrinkage:        "
    f"{WINS_SHRINKAGE:.4f}"
)


print(
    f"Student-t degrees of freedom:   "
    f"{STUDENT_T_DF}"
)


print(
    f"Preferred stochastic model:     "
    f"{PREFERRED_MODEL}"
)


print(
    f"Preferred governance score:     "
    f"{preferred['ModelGovernanceScore']:.1f}/100"
)


print(
    f"Preferred clipping rate:        "
    f"{preferred['ClippingRate']:.2%}"
)


print(
    f"Preferred implied-price range:  "
    f"₹{preferred['PriceP05']:,.0f} "
    f"to "
    f"₹{preferred['PriceP95']:,.0f}"
)


print(
    f"Preferred Top-3 probability:    "
    f"{preferred['ProbabilityTop3']:.1%}"
)


print(
    "\n"
    + "=" * 92
)


print(
    " PHASE 11A COMPLETE"
)


print(
    "=" * 92
)


print("\nOutputs saved:")

print(
    "  results/"
    "Stochastic_Model_Comparison_11A.csv"
)

print(
    "  results/"
    "Stochastic_Model_Comparison_Paths_11A.csv"
)

print(
    "  results/"
    "Stochastic_Preferred_Model_11A.csv"
)


print("\nInteractive figures:")

for figure in [
    "P44_Stochastic_Model_Clipping_Comparison.html",
    "P45_Stochastic_Model_Price_Quantiles.html",
    "P46_Stochastic_Model_Top3_Probability.html",
    "P47_Stochastic_Model_Governance_Ranking.html",
    "P48_Stochastic_Model_Score_Distributions.html",
]:

    print(
        f"  {figure}"
    )


print("\nNEXT:")

print(
    "Phase 11B - Calibrated Final Stochastic Engine "
    "using the preferred specification."
)