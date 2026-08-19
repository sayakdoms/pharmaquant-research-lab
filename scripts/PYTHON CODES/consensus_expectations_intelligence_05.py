from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 05
# CONSENSUS, TARGET PRICE & EXPECTATIONS INTELLIGENCE
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
PROCESSED = PROJECT_ROOT / "data" / "processed"
RAW = PROJECT_ROOT / "data" / "raw"
FIGURES = PROJECT_ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# CORE FILES
# ============================================================

KPI_FILE = RESULTS / "Python_Peer_Fundamental_KPI_Scorecard.csv"

INTEGRATED_FILE = RESULTS / "Integrated_Quant_Fundamental_Master.csv"

SURPRISE_FILE = PROCESSED / "glenmark_earnings_surprises_clean.csv"

VALUATION_FILE = RESULTS / "Glenmark_Current_Valuation_Regime.csv"

FUND_LONG_FILE = PROCESSED / "peer_fundamentals_long.csv"

PEER_COMPS_FILE = PROCESSED / "peer_comps_snapshot_clean.csv"


# ============================================================
# OPTIONAL STRUCTURED CONSENSUS FILE
#
# If we later obtain a clean Bloomberg export, the script
# will consume it automatically.
#
# Expected optional columns:
#
# Company
# CurrentPrice
# TargetPrice
# BuyCount
# HoldCount
# SellCount
# AnalystCount
#
# ============================================================

OPTIONAL_CONSENSUS_FILE = (
    PROCESSED
    / "peer_consensus_snapshot_clean.csv"
)


COMPANY_ORDER = [
    "Glenmark",
    "Sun Pharma",
    "Cipla",
    "Dr Reddy's",
    "Lupin",
]


# ============================================================
# LOAD
# ============================================================

for file in [
    KPI_FILE,
    INTEGRATED_FILE,
    FUND_LONG_FILE,
]:

    if not file.exists():
        raise FileNotFoundError(
            f"Required Phase-05 input missing: {file}"
        )


KPI = pd.read_csv(KPI_FILE)
INTEGRATED = pd.read_csv(INTEGRATED_FILE)
FUND_LONG = pd.read_csv(FUND_LONG_FILE)


if SURPRISE_FILE.exists():
    SURPRISES = pd.read_csv(SURPRISE_FILE)
else:
    SURPRISES = pd.DataFrame()


if VALUATION_FILE.exists():
    GLENMARK_VALUATION = pd.read_csv(VALUATION_FILE)
else:
    GLENMARK_VALUATION = pd.DataFrame()


if PEER_COMPS_FILE.exists():
    PEER_COMPS = pd.read_csv(PEER_COMPS_FILE)
else:
    PEER_COMPS = pd.DataFrame()


if OPTIONAL_CONSENSUS_FILE.exists():
    CONSENSUS = pd.read_csv(
        OPTIONAL_CONSENSUS_FILE
    )
else:
    CONSENSUS = pd.DataFrame()


# ============================================================
# NORMALIZE COMPANY NAMES
# ============================================================

def normalize_company(value):

    text = str(value).strip()

    mapping = {
        "Glenmark": "Glenmark",
        "SunPharma": "Sun Pharma",
        "Sun Pharma": "Sun Pharma",
        "Cipla": "Cipla",
        "DrReddys": "Dr Reddy's",
        "Dr Reddy's": "Dr Reddy's",
        "Lupin": "Lupin",
    }

    return mapping.get(text, text)


for df in [
    KPI,
    INTEGRATED,
    FUND_LONG,
    PEER_COMPS,
    CONSENSUS,
]:

    if (
        not df.empty
        and "Company" in df.columns
    ):

        df["Company"] = (
            df["Company"]
            .apply(normalize_company)
        )


# ============================================================
# HELPER — PERCENTILE SCORE
# ============================================================

def percentile_score(
    series: pd.Series,
    higher_is_better=True,
):

    x = pd.to_numeric(
        series,
        errors="coerce",
    )

    result = x.rank(
        pct=True,
        method="average",
    )

    if not higher_is_better:

        n = max(
            1,
            x.notna().sum(),
        )

        result = (
            1
            - result
            + 1 / n
        )

    return result * 100


# ============================================================
# BUILD EXPECTATIONS MASTER
# ============================================================

columns_needed = [
    "Company",
    "Revenue_FY26",
    "Revenue_Growth_FY27E",
    "Revenue_Growth_FY28E",
    "EBITDA_FY26",
    "EBITDA_Growth_FY27E",
    "EBITDA_Margin_FY26",
    "EBITDA_Margin_FY27E",
    "EPS_FY26",
    "EPS_Growth_FY27E",
    "FundamentalScore",
]


available = [
    column
    for column in columns_needed
    if column in KPI.columns
]


EXPECTATIONS = KPI[
    available
].copy()


# ============================================================
# IMPLIED MARGIN CHANGE
# ============================================================

if (
    "EBITDA_Margin_FY26"
    in EXPECTATIONS.columns
    and
    "EBITDA_Margin_FY27E"
    in EXPECTATIONS.columns
):

    EXPECTATIONS[
        "EBITDA_Margin_Change_FY27E"
    ] = (
        EXPECTATIONS[
            "EBITDA_Margin_FY27E"
        ]
        -
        EXPECTATIONS[
            "EBITDA_Margin_FY26"
        ]
    )


# ============================================================
# FORWARD GROWTH COMPOSITE
# ============================================================

growth_components = [
    "Revenue_Growth_FY27E",
    "Revenue_Growth_FY28E",
    "EBITDA_Growth_FY27E",
    "EPS_Growth_FY27E",
]


for column in growth_components:

    if column in EXPECTATIONS.columns:

        EXPECTATIONS[
            f"Score_{column}"
        ] = percentile_score(
            EXPECTATIONS[column]
        )


score_columns = [
    f"Score_{column}"
    for column in growth_components
    if f"Score_{column}"
    in EXPECTATIONS.columns
]


EXPECTATIONS[
    "ForwardGrowthScore"
] = (
    EXPECTATIONS[
        score_columns
    ]
    .mean(
        axis=1,
        skipna=True,
    )
)


# ============================================================
# MARGIN EXPECTATION SCORE
# ============================================================

if (
    "EBITDA_Margin_Change_FY27E"
    in EXPECTATIONS.columns
):

    EXPECTATIONS[
        "MarginExpansionScore"
    ] = percentile_score(
        EXPECTATIONS[
            "EBITDA_Margin_Change_FY27E"
        ]
    )

else:

    EXPECTATIONS[
        "MarginExpansionScore"
    ] = np.nan


# ============================================================
# GLENMARK EXECUTION / SURPRISE HISTORY
# ============================================================

EXPECTATIONS[
    "HistoricalExecutionScore"
] = np.nan


GLENMARK_EXECUTION = {}


if not SURPRISES.empty:

    if (
        "ObservationType"
        in SURPRISES.columns
    ):

        realized = SURPRISES[
            SURPRISES[
                "ObservationType"
            ]
            == "Realized"
        ].copy()

    else:

        realized = SURPRISES.copy()


    if "%Surp" in realized.columns:

        surprise = pd.to_numeric(
            realized["%Surp"],
            errors="coerce",
        ).dropna()


        if not surprise.empty:

            beat_rate = (
                surprise > 0
            ).mean()

            median_surprise = (
                surprise.median()
            )

            mean_surprise = (
                surprise.mean()
            )

            # Transparent execution score:
            #
            # 70% beat rate
            # 30% normalized surprise direction

            normalized_surprise = (
                50
                +
                np.clip(
                    median_surprise,
                    -25,
                    25,
                )
                * 2
            )

            execution_score = (
                0.70
                * beat_rate
                * 100
                +
                0.30
                * normalized_surprise
            )


            EXPECTATIONS.loc[
                EXPECTATIONS[
                    "Company"
                ]
                == "Glenmark",
                "HistoricalExecutionScore",
            ] = execution_score


            GLENMARK_EXECUTION = {
                "BeatRate":
                    beat_rate,

                "MeanSurprisePct":
                    mean_surprise,

                "MedianSurprisePct":
                    median_surprise,

                "ExecutionScore":
                    execution_score,
            }


# ============================================================
# OPTIONAL STRUCTURED ANALYST CONSENSUS
# ============================================================

EXPECTATIONS[
    "TargetPriceUpside"
] = np.nan

EXPECTATIONS[
    "BuyShare"
] = np.nan

EXPECTATIONS[
    "HoldShare"
] = np.nan

EXPECTATIONS[
    "SellShare"
] = np.nan

EXPECTATIONS[
    "AnalystConsensusScore"
] = np.nan


if not CONSENSUS.empty:

    required_consensus = {
        "Company",
        "CurrentPrice",
        "TargetPrice",
    }

    if required_consensus.issubset(
        CONSENSUS.columns
    ):

        CONSENSUS[
            "CurrentPrice"
        ] = pd.to_numeric(
            CONSENSUS[
                "CurrentPrice"
            ],
            errors="coerce",
        )

        CONSENSUS[
            "TargetPrice"
        ] = pd.to_numeric(
            CONSENSUS[
                "TargetPrice"
            ],
            errors="coerce",
        )


        CONSENSUS[
            "TargetPriceUpside"
        ] = (
            CONSENSUS[
                "TargetPrice"
            ]
            /
            CONSENSUS[
                "CurrentPrice"
            ]
            - 1
        )


        recommendation_cols = [
            "BuyCount",
            "HoldCount",
            "SellCount",
        ]


        if all(
            column
            in CONSENSUS.columns
            for column
            in recommendation_cols
        ):

            for column in recommendation_cols:

                CONSENSUS[column] = (
                    pd.to_numeric(
                        CONSENSUS[column],
                        errors="coerce",
                    )
                )


            total = (
                CONSENSUS[
                    recommendation_cols
                ]
                .sum(
                    axis=1
                )
            )


            CONSENSUS[
                "BuyShare"
            ] = (
                CONSENSUS[
                    "BuyCount"
                ]
                /
                total
            )


            CONSENSUS[
                "HoldShare"
            ] = (
                CONSENSUS[
                    "HoldCount"
                ]
                /
                total
            )


            CONSENSUS[
                "SellShare"
            ] = (
                CONSENSUS[
                    "SellCount"
                ]
                /
                total
            )


        keep = [
            "Company",
            "TargetPriceUpside",
        ]


        for column in [
            "BuyShare",
            "HoldShare",
            "SellShare",
        ]:

            if column in CONSENSUS.columns:
                keep.append(column)


        EXPECTATIONS = (
            EXPECTATIONS
            .drop(
                columns=[
                    column
                    for column
                    in [
                        "TargetPriceUpside",
                        "BuyShare",
                        "HoldShare",
                        "SellShare",
                    ]
                    if column
                    in EXPECTATIONS.columns
                ]
            )
            .merge(
                CONSENSUS[
                    keep
                ],
                on="Company",
                how="left",
            )
        )


        EXPECTATIONS[
            "Score_TargetPrice"
        ] = percentile_score(
            EXPECTATIONS[
                "TargetPriceUpside"
            ]
        )


        if (
            "BuyShare"
            in EXPECTATIONS.columns
        ):

            EXPECTATIONS[
                "Score_BuyShare"
            ] = percentile_score(
                EXPECTATIONS[
                    "BuyShare"
                ]
            )


            EXPECTATIONS[
                "AnalystConsensusScore"
            ] = (
                EXPECTATIONS[
                    [
                        "Score_TargetPrice",
                        "Score_BuyShare",
                    ]
                ]
                .mean(
                    axis=1,
                    skipna=True,
                )
            )

        else:

            EXPECTATIONS[
                "AnalystConsensusScore"
            ] = (
                EXPECTATIONS[
                    "Score_TargetPrice"
                ]
            )


# ============================================================
# EXPECTATIONS INTELLIGENCE SCORE
#
# Structured information only.
#
# Forward growth          60%
# Margin expansion        25%
# Historical execution    15%
#
# Historical execution currently applies only to Glenmark.
# Missing components are reweighted dynamically.
# ============================================================

EXPECTATION_WEIGHTS = {
    "ForwardGrowthScore": 0.60,
    "MarginExpansionScore": 0.25,
    "HistoricalExecutionScore": 0.15,
}


def dynamic_weighted_score(
    row,
    weights,
):

    numerator = 0
    denominator = 0

    for column, weight in (
        weights.items()
    ):

        value = row.get(
            column,
            np.nan,
        )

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


EXPECTATIONS[
    "ExpectationsScore"
] = EXPECTATIONS.apply(
    lambda row:
        dynamic_weighted_score(
            row,
            EXPECTATION_WEIGHTS,
        ),
    axis=1,
)


EXPECTATIONS[
    "ExpectationsRank"
] = (
    EXPECTATIONS[
        "ExpectationsScore"
    ]
    .rank(
        ascending=False,
        method="min",
    )
    .astype("Int64")
)


# ============================================================
# EXPECTATION PROFILE CLASSIFICATION
# ============================================================

def expectation_profile(score):

    if pd.isna(score):
        return "INSUFFICIENT DATA"

    if score >= 75:
        return "HIGH EXPECTATION MOMENTUM"

    if score >= 60:
        return "POSITIVE EXPECTATION PROFILE"

    if score >= 40:
        return "MIXED EXPECTATION PROFILE"

    return "WEAK EXPECTATION PROFILE"


EXPECTATIONS[
    "ExpectationProfile"
] = (
    EXPECTATIONS[
        "ExpectationsScore"
    ]
    .apply(
        expectation_profile
    )
)


# ============================================================
# MERGE WITH INTEGRATED RESEARCH SCORE
# ============================================================

integration_columns = [
    "Company",
    "IntegratedResearchScore",
    "IntegratedResearchRank",
]


available_integration = [
    column
    for column in integration_columns
    if column in INTEGRATED.columns
]


FINAL = EXPECTATIONS.merge(
    INTEGRATED[
        available_integration
    ],
    on="Company",
    how="left",
)


# ============================================================
# EXPECTATIONS vs RESEARCH GAP
#
# Positive = market/fundamental expectations stronger than
# existing integrated research profile.
# ============================================================

if (
    "IntegratedResearchScore"
    in FINAL.columns
):

    FINAL[
        "ExpectationsResearchGap"
    ] = (
        FINAL[
            "ExpectationsScore"
        ]
        -
        FINAL[
            "IntegratedResearchScore"
        ]
    )


# ============================================================
# GLENMARK VALUATION CONTEXT
# ============================================================

FINAL[
    "HistoricalValuationPercentile"
] = np.nan


if not GLENMARK_VALUATION.empty:

    if (
        "HistoricalPercentile"
        in GLENMARK_VALUATION.columns
    ):

        mean_percentile = (
            pd.to_numeric(
                GLENMARK_VALUATION[
                    "HistoricalPercentile"
                ],
                errors="coerce",
            )
            .mean()
        )


        FINAL.loc[
            FINAL["Company"]
            == "Glenmark",
            "HistoricalValuationPercentile",
        ] = mean_percentile


# ============================================================
# SAVE
# ============================================================

FINAL = FINAL.sort_values(
    "ExpectationsRank"
)


FINAL.to_csv(
    RESULTS
    / "Consensus_Expectations_Intelligence.csv",
    index=False,
)


if GLENMARK_EXECUTION:

    pd.DataFrame(
        [GLENMARK_EXECUTION]
    ).to_csv(
        RESULTS
        / "Glenmark_Execution_vs_Expectations.csv",
        index=False,
    )


# ============================================================
# FIGURE P17 — FORWARD EXPECTATIONS
# ============================================================

growth_plot = FINAL[
    [
        "Company",
        "Revenue_Growth_FY27E",
        "EBITDA_Growth_FY27E",
        "EPS_Growth_FY27E",
    ]
].copy()


growth_long = growth_plot.melt(
    id_vars="Company",
    var_name="ExpectationMetric",
    value_name="Growth",
)


fig = px.bar(
    growth_long,
    x="Company",
    y="Growth",
    color="ExpectationMetric",
    barmode="group",
    title=(
        "FY2027E Forward Growth Expectations"
    ),
)


fig.update_layout(
    template="plotly_white",
    yaxis_tickformat=".0%",
    yaxis_title="Expected Growth",
)


fig.write_html(
    FIGURES
    / "P17_Forward_Growth_Expectations.html"
)


# ============================================================
# FIGURE P18 — EXPECTATIONS SCORE
# ============================================================

plot_data = (
    FINAL
    .sort_values(
        "ExpectationsScore",
        ascending=True,
    )
)


fig = px.bar(
    plot_data,
    x="ExpectationsScore",
    y="Company",
    orientation="h",
    color="ExpectationsScore",
    text="ExpectationsScore",
    title=(
        "PharmaQuant Expectations Intelligence Ranking"
    ),
)


fig.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Expectations Score / 100",
    yaxis_title="",
)


fig.write_html(
    FIGURES
    / "P18_Expectations_Intelligence_Ranking.html"
)


# ============================================================
# FIGURE P19 — EXPECTATIONS vs INTEGRATED RESEARCH
# ============================================================

if (
    "IntegratedResearchScore"
    in FINAL.columns
):

    fig = px.scatter(
        FINAL,
        x="IntegratedResearchScore",
        y="ExpectationsScore",
        size="ForwardGrowthScore",
        color="MarginExpansionScore",
        text="Company",
        hover_name="Company",
        title=(
            "Current Research Strength "
            "vs Forward Expectations"
        ),
    )


    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=100,
        y1=100,
        line=dict(
            dash="dash",
        ),
    )


    fig.update_traces(
        textposition="top center"
    )


    fig.update_layout(
        template="plotly_white",
        xaxis_title=(
            "Integrated Research Score"
        ),
        yaxis_title=(
            "Forward Expectations Score"
        ),
    )


    fig.write_html(
        FIGURES
        / "P19_Research_vs_Expectations.html"
    )


# ============================================================
# FIGURE P20 — MARGIN EXPANSION
# ============================================================

if (
    "EBITDA_Margin_Change_FY27E"
    in FINAL.columns
):

    fig = px.bar(
        FINAL.sort_values(
            "EBITDA_Margin_Change_FY27E"
        ),
        x="Company",
        y="EBITDA_Margin_Change_FY27E",
        color="EBITDA_Margin_Change_FY27E",
        text="EBITDA_Margin_Change_FY27E",
        title=(
            "FY2027E EBITDA Margin "
            "Expansion / Compression"
        ),
    )


    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside",
    )


    fig.update_layout(
        template="plotly_white",
        yaxis_title=(
            "Margin Change"
        ),
    )


    fig.write_html(
        FIGURES
        / "P20_Forward_Margin_Change.html"
    )


# ============================================================
# FIGURE P21 — GLENMARK EXECUTION HISTORY
# ============================================================

if (
    not SURPRISES.empty
    and "%Surp"
    in SURPRISES.columns
    and "Ann Date"
    in SURPRISES.columns
):

    plot_surprise = SURPRISES.copy()


    if (
        "ObservationType"
        in plot_surprise.columns
    ):

        plot_surprise = (
            plot_surprise[
                plot_surprise[
                    "ObservationType"
                ]
                == "Realized"
            ]
        )


    plot_surprise[
        "SurprisePct"
    ] = pd.to_numeric(
        plot_surprise["%Surp"],
        errors="coerce",
    )


    plot_surprise[
        "Ann Date"
    ] = pd.to_datetime(
        plot_surprise["Ann Date"],
        errors="coerce",
    )


    plot_surprise = (
        plot_surprise
        .dropna(
            subset=[
                "Ann Date",
                "SurprisePct",
            ]
        )
        .sort_values(
            "Ann Date"
        )
    )


    fig = go.Figure()


    fig.add_trace(
        go.Bar(
            x=plot_surprise[
                "Ann Date"
            ],
            y=plot_surprise[
                "SurprisePct"
            ],
            name="EPS Surprise %",
        )
    )


    fig.add_hline(
        y=0,
        line_dash="dash",
    )


    fig.update_layout(
        template="plotly_white",
        title=(
            "Glenmark Earnings Surprise History"
        ),
        xaxis_title="Announcement Date",
        yaxis_title="Surprise (%)",
    )


    fig.write_html(
        FIGURES
        / "P21_Glenmark_Earnings_Surprise_History.html"
    )


# ============================================================
# OPTIONAL TARGET PRICE FIGURE
# ============================================================

if (
    "TargetPriceUpside"
    in FINAL.columns
    and
    FINAL[
        "TargetPriceUpside"
    ].notna().any()
):

    fig = px.bar(
        FINAL,
        x="Company",
        y="TargetPriceUpside",
        color="TargetPriceUpside",
        text="TargetPriceUpside",
        title=(
            "Analyst Consensus Target-Price Upside"
        ),
    )


    fig.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
    )


    fig.update_layout(
        template="plotly_white",
        yaxis_tickformat=".0%",
        yaxis_title=(
            "Implied Upside / Downside"
        ),
    )


    fig.write_html(
        FIGURES
        / "P22_Target_Price_Upside.html"
    )


# ============================================================
# CONSOLE
# ============================================================

print("=" * 76)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 05 - CONSENSUS & EXPECTATIONS INTELLIGENCE")
print("=" * 76)


display_columns = [
    "Company",
    "Revenue_Growth_FY27E",
    "EBITDA_Growth_FY27E",
    "EPS_Growth_FY27E",
    "EBITDA_Margin_Change_FY27E",
    "ForwardGrowthScore",
    "MarginExpansionScore",
    "HistoricalExecutionScore",
    "ExpectationsScore",
    "ExpectationsRank",
    "ExpectationProfile",
]


display_columns = [
    column
    for column
    in display_columns
    if column in FINAL.columns
]


print("\nEXPECTATIONS INTELLIGENCE SCORECARD\n")


print(
    FINAL[
        display_columns
    ].to_string(
        index=False
    )
)


if (
    "ExpectationsResearchGap"
    in FINAL.columns
):

    print(
        "\n"
        + "=" * 76
    )

    print(
        " EXPECTATIONS vs INTEGRATED RESEARCH GAP"
    )

    print(
        "=" * 76
    )


    print(
        FINAL[
            [
                "Company",
                "IntegratedResearchScore",
                "ExpectationsScore",
                "ExpectationsResearchGap",
            ]
        ]
        .sort_values(
            "ExpectationsResearchGap",
            ascending=False,
        )
        .to_string(
            index=False
        )
    )


if GLENMARK_EXECUTION:

    print(
        "\n"
        + "=" * 76
    )

    print(
        " GLENMARK HISTORICAL EXECUTION"
    )

    print(
        "=" * 76
    )


    print(
        pd.DataFrame(
            [GLENMARK_EXECUTION]
        ).to_string(
            index=False
        )
    )


leader = (
    FINAL
    .sort_values(
        "ExpectationsRank"
    )
    .iloc[0]
)


print(
    "\n"
    + "=" * 76
)

print(
    " PHASE 05 COMPLETE"
)

print(
    "=" * 76
)


print(
    f"Highest forward expectations profile: "
    f"{leader['Company']}"
)


print(
    f"Expectations score: "
    f"{leader['ExpectationsScore']:.1f} / 100"
)


print(
    f"Profile: "
    f"{leader['ExpectationProfile']}"
)


print(
    "\nStructured analyst consensus file detected: "
    f"{not CONSENSUS.empty}"
)


print("\nOutputs saved:")

print(
    "results/"
    "Consensus_Expectations_Intelligence.csv"
)

print(
    "results/"
    "Glenmark_Execution_vs_Expectations.csv"
)


print("\nInteractive figures:")

print(
    "P17_Forward_Growth_Expectations.html"
)

print(
    "P18_Expectations_Intelligence_Ranking.html"
)

print(
    "P19_Research_vs_Expectations.html"
)

print(
    "P20_Forward_Margin_Change.html"
)

print(
    "P21_Glenmark_Earnings_Surprise_History.html"
)


if (
    "TargetPriceUpside"
    in FINAL.columns
    and
    FINAL[
        "TargetPriceUpside"
    ].notna().any()
):

    print(
        "P22_Target_Price_Upside.html"
    )


print("\nREFERENCE NOTE:")

print(
    "Bloomberg earnings-estimate screenshots "
    "remain reference evidence only and are not "
    "used as numerical calculation inputs."
)


print("\nNEXT:")

print(
    "Python Phase 06 - "
    "Interactive Plotly Research Dashboard"
)