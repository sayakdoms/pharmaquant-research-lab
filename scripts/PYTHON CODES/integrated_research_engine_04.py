from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 04
# INTEGRATED QUANT + FUNDAMENTAL RESEARCH ENGINE
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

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


# ============================================================
# LOAD DATA
# ============================================================

fundamental_file = (
    RESULTS
    / "Python_Peer_Fundamental_KPI_Scorecard.csv"
)

matlab_perf_file = (
    RESULTS
    / "Performance_Summary.csv"
)

matlab_rank_file = (
    RESULTS
    / "Preliminary_Quant_Ranking.csv"
)

valuation_file = (
    RESULTS
    / "Glenmark_Composite_Valuation_Regime.csv"
)

validation_file = (
    RESULTS
    / "Master_Model_Validation_Scorecard.csv"
)

for path in [
    fundamental_file,
    matlab_perf_file,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file missing: {path}"
        )


FUND = pd.read_csv(
    fundamental_file
)

QUANT = pd.read_csv(
    matlab_perf_file
)


# ============================================================
# NORMALIZE COMPANY NAMES
# ============================================================

def normalize_company_name(value: str) -> str:

    text = str(value).strip()

    mapping = {
        "SunPharma": "Sun Pharma",
        "DrReddys": "Dr Reddy's",
        "Dr Reddy's": "Dr Reddy's",
        "Glenmark": "Glenmark",
        "Cipla": "Cipla",
        "Lupin": "Lupin",
        "Sun Pharma": "Sun Pharma",
    }

    return mapping.get(
        text,
        text,
    )


FUND["Company"] = (
    FUND["Company"]
    .apply(
        normalize_company_name
    )
)


QUANT["Asset"] = (
    QUANT["Asset"]
    .apply(
        normalize_company_name
    )
)


QUANT = QUANT.rename(
    columns={
        "Asset": "Company"
    }
)


# ============================================================
# VALIDATION
# ============================================================

expected_quant_columns = {
    "Company",
    "CAGR",
    "AnnualizedVolatility",
    "SharpeRatio",
    "SortinoRatio",
    "MaximumDrawdown",
    "Beta_NIFTY50",
    "Beta_NIFTYPharma",
}


missing_quant = (
    expected_quant_columns
    - set(
        QUANT.columns
    )
)


if missing_quant:

    raise RuntimeError(
        "Performance_Summary.csv "
        f"missing columns: "
        f"{sorted(missing_quant)}"
    )


expected_fund_columns = {
    "Company",
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "ValuationScore",
    "FundamentalScore",
}


missing_fund = (
    expected_fund_columns
    - set(
        FUND.columns
    )
)


if missing_fund:

    raise RuntimeError(
        "Fundamental KPI scorecard "
        f"missing columns: "
        f"{sorted(missing_fund)}"
    )


# ============================================================
# MERGE QUANT + FUNDAMENTAL DATA
# ============================================================

MASTER = FUND.merge(
    QUANT[
        [
            "Company",
            "CAGR",
            "AnnualizedVolatility",
            "SharpeRatio",
            "SortinoRatio",
            "MaximumDrawdown",
            "Beta_NIFTY50",
            "Alpha_NIFTY50",
            "R2_NIFTY50",
            "Beta_NIFTYPharma",
            "Alpha_NIFTYPharma",
            "R2_NIFTYPharma",
        ]
    ],
    on="Company",
    how="left",
)


# ============================================================
# PERCENTILE SCORING
# ============================================================

def percentile_score(
    series: pd.Series,
    higher_is_better: bool = True,
) -> pd.Series:

    x = pd.to_numeric(
        series,
        errors="coerce",
    )

    rank = x.rank(
        pct=True,
        method="average",
    )

    if not higher_is_better:

        n_valid = max(
            1,
            x.notna().sum(),
        )

        rank = (
            1
            - rank
            + 1 / n_valid
        )

    return rank * 100


# ============================================================
# QUANT PERFORMANCE SCORE
# ============================================================

MASTER[
    "Score_Quant_CAGR"
] = percentile_score(
    MASTER["CAGR"]
)

MASTER[
    "Score_Quant_Sharpe"
] = percentile_score(
    MASTER["SharpeRatio"]
)

MASTER[
    "Score_Quant_Sortino"
] = percentile_score(
    MASTER["SortinoRatio"]
)


MASTER[
    "QuantPerformanceScore"
] = (
    MASTER[
        [
            "Score_Quant_CAGR",
            "Score_Quant_Sharpe",
            "Score_Quant_Sortino",
        ]
    ]
    .mean(
        axis=1,
        skipna=True,
    )
)


# ============================================================
# RISK SCORE
#
# Lower volatility / drawdown / beta exposure is rewarded.
#
# This is deliberately separate from return performance.
# ============================================================

MASTER[
    "Score_Risk_Volatility"
] = percentile_score(
    MASTER[
        "AnnualizedVolatility"
    ],
    higher_is_better=False,
)


MASTER[
    "Score_Risk_Drawdown"
] = percentile_score(
    MASTER[
        "MaximumDrawdown"
    ],
    higher_is_better=True,
)


# Beta closer to 1 is not automatically "better".
# For this score, lower sector sensitivity is treated as
# lower systematic-risk exposure.

MASTER[
    "Score_Risk_SectorBeta"
] = percentile_score(
    MASTER[
        "Beta_NIFTYPharma"
    ],
    higher_is_better=False,
)


MASTER[
    "RiskScore"
] = (
    MASTER[
        [
            "Score_Risk_Volatility",
            "Score_Risk_Drawdown",
            "Score_Risk_SectorBeta",
        ]
    ]
    .mean(
        axis=1,
        skipna=True,
    )
)


# ============================================================
# MODEL CONFIDENCE SCORE
#
# Uses model-governance outputs generated by MATLAB.
#
# For now this is a shared system-level confidence score
# because the governance tests describe the research stack,
# not each company independently.
# ============================================================

model_confidence = np.nan


if validation_file.exists():

    VALIDATION = pd.read_csv(
        validation_file
    )

    if "Score" in VALIDATION.columns:

        scores = pd.to_numeric(
            VALIDATION["Score"],
            errors="coerce",
        )

        model_confidence = (
            scores.mean()
        )


MASTER[
    "ModelConfidenceScore"
] = model_confidence


# ============================================================
# GLENMARK HISTORICAL VALUATION OVERLAY
# ============================================================

MASTER[
    "HistoricalValuationAttractiveness"
] = np.nan


if valuation_file.exists():

    GLENMARK_VAL = pd.read_csv(
        valuation_file
    )

    if (
        not GLENMARK_VAL.empty
        and
        "HistoricalValuationAttractiveness"
        in GLENMARK_VAL.columns
    ):

        val_score = pd.to_numeric(
            GLENMARK_VAL[
                "HistoricalValuationAttractiveness"
            ],
            errors="coerce",
        ).iloc[0]

        MASTER.loc[
            MASTER["Company"]
            == "Glenmark",
            "HistoricalValuationAttractiveness",
        ] = val_score


# ============================================================
# REFINED VALUATION SCORE
#
# Peer valuation is preferred when available.
# For Glenmark, if peer valuation is missing, historical
# valuation attractiveness is used as a fallback.
# ============================================================

MASTER[
    "IntegratedValuationScore"
] = MASTER[
    "ValuationScore"
]


glenmark_mask = (
    MASTER["Company"]
    == "Glenmark"
)


MASTER.loc[
    glenmark_mask
    &
    MASTER[
        "IntegratedValuationScore"
    ].isna(),
    "IntegratedValuationScore",
] = MASTER.loc[
    glenmark_mask,
    "HistoricalValuationAttractiveness",
]


# ============================================================
# INTEGRATED RESEARCH SCORE
#
# Transparent pillar weights:
#
# Growth             20%
# Profitability      20%
# Balance Sheet      15%
# Valuation          15%
# Quant Performance  20%
# Risk               10%
#
# Model confidence is reported separately and NOT used to
# inflate the investment score.
# ============================================================

PILLAR_WEIGHTS = {
    "GrowthScore": 0.20,
    "ProfitabilityScore": 0.20,
    "BalanceSheetScore": 0.15,
    "IntegratedValuationScore": 0.15,
    "QuantPerformanceScore": 0.20,
    "RiskScore": 0.10,
}


def weighted_score(
    row: pd.Series,
) -> float:

    numerator = 0.0
    denominator = 0.0

    for column, weight in (
        PILLAR_WEIGHTS.items()
    ):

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


MASTER[
    "IntegratedResearchScore"
] = MASTER.apply(
    weighted_score,
    axis=1,
)


MASTER[
    "IntegratedResearchRank"
] = (
    MASTER[
        "IntegratedResearchScore"
    ]
    .rank(
        ascending=False,
        method="min",
    )
    .astype("Int64")
)


# ============================================================
# CLASSIFICATION
#
# This is a research profile classification,
# NOT a buy/sell recommendation.
# ============================================================

def classify_score(score):

    if pd.isna(score):
        return "INSUFFICIENT DATA"

    if score >= 75:
        return "STRONG RESEARCH PROFILE"

    if score >= 60:
        return "FAVORABLE RESEARCH PROFILE"

    if score >= 45:
        return "BALANCED / MIXED PROFILE"

    return "WEAKER RELATIVE PROFILE"


MASTER[
    "ResearchProfile"
] = (
    MASTER[
        "IntegratedResearchScore"
    ]
    .apply(
        classify_score
    )
)


# ============================================================
# PILLAR TABLE
# ============================================================

PILLARS = MASTER[
    [
        "Company",
        "GrowthScore",
        "ProfitabilityScore",
        "BalanceSheetScore",
        "IntegratedValuationScore",
        "QuantPerformanceScore",
        "RiskScore",
        "ModelConfidenceScore",
        "IntegratedResearchScore",
        "IntegratedResearchRank",
        "ResearchProfile",
    ]
].copy()


PILLARS = PILLARS.sort_values(
    "IntegratedResearchRank"
)


# ============================================================
# SAVE CORE OUTPUTS
# ============================================================

MASTER.to_csv(
    RESULTS
    / "Integrated_Quant_Fundamental_Master.csv",
    index=False,
)


PILLARS.to_csv(
    RESULTS
    / "Integrated_Research_Scorecard.csv",
    index=False,
)


# ============================================================
# WEIGHT SENSITIVITY
#
# Test whether rankings collapse if pillar weights shift.
# ============================================================

weight_sets = {

    "Balanced": {
        "GrowthScore": 0.20,
        "ProfitabilityScore": 0.20,
        "BalanceSheetScore": 0.15,
        "IntegratedValuationScore": 0.15,
        "QuantPerformanceScore": 0.20,
        "RiskScore": 0.10,
    },

    "GrowthTilt": {
        "GrowthScore": 0.30,
        "ProfitabilityScore": 0.15,
        "BalanceSheetScore": 0.10,
        "IntegratedValuationScore": 0.10,
        "QuantPerformanceScore": 0.25,
        "RiskScore": 0.10,
    },

    "QualityTilt": {
        "GrowthScore": 0.15,
        "ProfitabilityScore": 0.30,
        "BalanceSheetScore": 0.20,
        "IntegratedValuationScore": 0.10,
        "QuantPerformanceScore": 0.15,
        "RiskScore": 0.10,
    },

    "ValueTilt": {
        "GrowthScore": 0.15,
        "ProfitabilityScore": 0.15,
        "BalanceSheetScore": 0.15,
        "IntegratedValuationScore": 0.30,
        "QuantPerformanceScore": 0.15,
        "RiskScore": 0.10,
    },

    "RiskAware": {
        "GrowthScore": 0.15,
        "ProfitabilityScore": 0.20,
        "BalanceSheetScore": 0.15,
        "IntegratedValuationScore": 0.10,
        "QuantPerformanceScore": 0.20,
        "RiskScore": 0.20,
    },
}


sensitivity_rows = []


for scenario, weights in (
    weight_sets.items()
):

    scores = []

    for _, row in MASTER.iterrows():

        numerator = 0
        denominator = 0

        for (
            pillar,
            weight,
        ) in weights.items():

            value = row[pillar]

            if pd.notna(value):

                numerator += (
                    value * weight
                )

                denominator += weight

        score = (
            numerator / denominator
            if denominator > 0
            else np.nan
        )

        scores.append(score)


    temp = MASTER[
        ["Company"]
    ].copy()

    temp[
        "Scenario"
    ] = scenario

    temp[
        "Score"
    ] = scores

    temp[
        "Rank"
    ] = (
        temp["Score"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    sensitivity_rows.append(
        temp
    )


SENSITIVITY = pd.concat(
    sensitivity_rows,
    ignore_index=True,
)


SENSITIVITY.to_csv(
    RESULTS
    / "Integrated_Score_Weight_Sensitivity.csv",
    index=False,
)


# ============================================================
# RANK STABILITY
# ============================================================

rank_matrix = (
    SENSITIVITY
    .pivot(
        index="Company",
        columns="Scenario",
        values="Rank",
    )
)


RANK_STABILITY = pd.DataFrame(
    {
        "Company":
            rank_matrix.index,

        "MeanRank":
            rank_matrix.mean(
                axis=1
            ),

        "BestRank":
            rank_matrix.min(
                axis=1
            ),

        "WorstRank":
            rank_matrix.max(
                axis=1
            ),

        "RankRange":
            (
                rank_matrix.max(
                    axis=1
                )
                -
                rank_matrix.min(
                    axis=1
                )
            ),
    }
).reset_index(drop=True)


RANK_STABILITY.to_csv(
    RESULTS
    / "Integrated_Rank_Stability.csv",
    index=False,
)


# ============================================================
# FIGURE P12 — INTEGRATED RESEARCH SCORE
# ============================================================

plot_data = (
    PILLARS
    .sort_values(
        "IntegratedResearchScore",
        ascending=True,
    )
)


fig = px.bar(
    plot_data,
    x="IntegratedResearchScore",
    y="Company",
    orientation="h",
    color="IntegratedResearchScore",
    text="IntegratedResearchScore",
    title=(
        "PharmaQuant Integrated Research Ranking"
    ),
)


fig.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    xaxis_title=(
        "Integrated Research Score / 100"
    ),
    yaxis_title="",
)


fig.write_html(
    FIGURES
    / "P12_Integrated_Research_Ranking.html"
)


# ============================================================
# FIGURE P13 — SIX-PILLAR RADAR
# ============================================================

radar_pillars = [
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "IntegratedValuationScore",
    "QuantPerformanceScore",
    "RiskScore",
]


radar_names = [
    "Growth",
    "Profitability",
    "Balance Sheet",
    "Valuation",
    "Quant Performance",
    "Risk",
]


fig = go.Figure()


for company in COMPANY_ORDER:

    row = MASTER[
        MASTER["Company"]
        == company
    ]

    if row.empty:
        continue

    values = [

        row[
            pillar
        ].iloc[0]

        for pillar
        in radar_pillars
    ]


    fig.add_trace(
        go.Scatterpolar(
            r=values + [
                values[0]
            ],
            theta=radar_names + [
                radar_names[0]
            ],
            fill="toself",
            name=company,
            opacity=0.45,
        )
    )


fig.update_layout(
    template="plotly_white",
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0,100],
        )
    ),
    title=(
        "Integrated Research Pillar Map"
    ),
)


fig.write_html(
    FIGURES
    / "P13_Integrated_Pillar_Radar.html"
)


# ============================================================
# FIGURE P14 — FUNDAMENTAL vs QUANT
# ============================================================

fig = px.scatter(
    MASTER,
    x="FundamentalScore",
    y="QuantPerformanceScore",
    size="IntegratedResearchScore",
    color="RiskScore",
    text="Company",
    hover_name="Company",
    title=(
        "Fundamental Strength vs Quant Performance"
    ),
)


fig.update_traces(
    textposition="top center"
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Fundamental Score",
    yaxis_title="Quant Performance Score",
)


fig.write_html(
    FIGURES
    / "P14_Fundamental_vs_Quant.html"
)


# ============================================================
# FIGURE P15 — RISK vs RETURN
# ============================================================

fig = px.scatter(
    MASTER,
    x="AnnualizedVolatility",
    y="CAGR",
    size="IntegratedResearchScore",
    color="RiskScore",
    text="Company",
    hover_name="Company",
    title=(
        "Risk-Return Opportunity Map"
    ),
)


fig.update_traces(
    textposition="top center"
)


fig.update_layout(
    template="plotly_white",
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    xaxis_title=(
        "Annualized Volatility"
    ),
    yaxis_title="CAGR",
)


fig.write_html(
    FIGURES
    / "P15_Integrated_Risk_Return_Map.html"
)


# ============================================================
# FIGURE P16 — WEIGHT SENSITIVITY HEATMAP
# ============================================================

heatmap_data = (
    SENSITIVITY
    .pivot(
        index="Company",
        columns="Scenario",
        values="Rank",
    )
)


fig = px.imshow(
    heatmap_data,
    text_auto=".0f",
    aspect="auto",
    title=(
        "Integrated Ranking Sensitivity "
        "to Research-Pillar Weights"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Weighting Scenario",
    yaxis_title="Company",
)


fig.write_html(
    FIGURES
    / "P16_Integrated_Rank_Sensitivity.html"
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("=" * 76)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 04 - INTEGRATED RESEARCH ENGINE")
print("=" * 76)


print("\nINTEGRATED RESEARCH SCORECARD\n")


print(
    PILLARS.to_string(
        index=False
    )
)


print("\n" + "=" * 76)
print(" RANK STABILITY")
print("=" * 76)


print(
    RANK_STABILITY
    .sort_values(
        "MeanRank"
    )
    .to_string(
        index=False
    )
)


leader = (
    PILLARS
    .sort_values(
        "IntegratedResearchRank"
    )
    .iloc[0]
)


print("\n" + "=" * 76)
print(" PHASE 04 COMPLETE")
print("=" * 76)


print(
    f"Top integrated research profile: "
    f"{leader['Company']}"
)


print(
    f"Integrated score: "
    f"{leader['IntegratedResearchScore']:.1f} / 100"
)


print(
    f"Research profile: "
    f"{leader['ResearchProfile']}"
)


print(
    f"Model confidence score: "
    f"{model_confidence:.1f} / 100"
)


print("\nOutputs saved:")

print(
    "results/"
    "Integrated_Quant_Fundamental_Master.csv"
)

print(
    "results/"
    "Integrated_Research_Scorecard.csv"
)

print(
    "results/"
    "Integrated_Score_Weight_Sensitivity.csv"
)

print(
    "results/"
    "Integrated_Rank_Stability.csv"
)


print("\nInteractive figures:")

print(
    "P12_Integrated_Research_Ranking.html"
)

print(
    "P13_Integrated_Pillar_Radar.html"
)

print(
    "P14_Fundamental_vs_Quant.html"
)

print(
    "P15_Integrated_Risk_Return_Map.html"
)

print(
    "P16_Integrated_Rank_Sensitivity.html"
)


print("\nIMPORTANT:")
print(
    "Integrated Research Score is a transparent "
    "relative-research framework, NOT an investment "
    "recommendation."
)


print("\nNEXT:")
print(
    "Python Phase 05 - "
    "Consensus, Target Price & Expectations Intelligence"
)