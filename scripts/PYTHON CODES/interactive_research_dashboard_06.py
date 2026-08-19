from __future__ import annotations

from pathlib import Path
from datetime import datetime
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 06
# INTERACTIVE PLOTLY RESEARCH DASHBOARD
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"
DASHBOARD = PROJECT_ROOT / "dashboard"

DASHBOARD.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "integrated":
        RESULTS / "Integrated_Quant_Fundamental_Master.csv",

    "scorecard":
        RESULTS / "Integrated_Research_Scorecard.csv",

    "expectations":
        RESULTS / "Consensus_Expectations_Intelligence.csv",

    "consensus":
        RESULTS / "Consensus_Visualization_Master.csv",

    "rank_stability":
        RESULTS / "Integrated_Rank_Stability.csv",

    "weight_sensitivity":
        RESULTS / "Integrated_Score_Weight_Sensitivity.csv",

    "valuation":
        RESULTS / "Glenmark_Current_Valuation_Regime.csv",

    "valuation_composite":
        RESULTS / "Glenmark_Composite_Valuation_Regime.csv",

    "rerating":
        RESULTS / "Glenmark_Rerating_Summary.csv",

    "glenmark_execution":
        RESULTS / "Glenmark_Execution_vs_Expectations.csv",
}


for name, path in FILES.items():

    if not path.exists():

        raise FileNotFoundError(
            f"Required Phase 06 input missing: "
            f"{name} -> {path}"
        )


# ============================================================
# LOAD
# ============================================================

INTEGRATED = pd.read_csv(
    FILES["integrated"]
)

SCORECARD = pd.read_csv(
    FILES["scorecard"]
)

EXPECTATIONS = pd.read_csv(
    FILES["expectations"]
)

CONSENSUS = pd.read_csv(
    FILES["consensus"]
)

RANK_STABILITY = pd.read_csv(
    FILES["rank_stability"]
)

WEIGHT_SENSITIVITY = pd.read_csv(
    FILES["weight_sensitivity"]
)

VALUATION = pd.read_csv(
    FILES["valuation"]
)

VALUATION_COMPOSITE = pd.read_csv(
    FILES["valuation_composite"]
)

RERATING = pd.read_csv(
    FILES["rerating"]
)

GLENMARK_EXECUTION = pd.read_csv(
    FILES["glenmark_execution"]
)


# ============================================================
# HELPERS
# ============================================================

def numeric(df, columns):

    for column in columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )


numeric(
    INTEGRATED,
    [
        "IntegratedResearchScore",
        "FundamentalScore",
        "QuantPerformanceScore",
        "RiskScore",
        "GrowthScore",
        "ProfitabilityScore",
        "BalanceSheetScore",
        "IntegratedValuationScore",
        "CAGR",
        "AnnualizedVolatility",
        "SharpeRatio",
        "SortinoRatio",
    ],
)


numeric(
    EXPECTATIONS,
    [
        "ExpectationsScore",
        "Revenue_Growth_FY27E",
        "EBITDA_Growth_FY27E",
        "EPS_Growth_FY27E",
        "EBITDA_Margin_Change_FY27E",
        "ExpectationsResearchGap",
    ],
)


numeric(
    CONSENSUS,
    [
        "AnalystConsensusScore",
        "TargetPriceUpside",
        "AnalystCount",
        "IntegratedResearchScore",
        "ExpectationsScore",
    ],
)


numeric(
    VALUATION,
    [
        "CurrentMultiple",
        "HistoricalMean",
        "HistoricalPercentile",
        "ZScore",
        "PremiumDiscountToMean",
    ],
)


# ============================================================
# GLOBAL DISPLAY ORDER
# ============================================================

COMPANY_ORDER = [
    "Sun Pharma",
    "Lupin",
    "Cipla",
    "Glenmark",
    "Dr Reddy's",
]


# ============================================================
# EXECUTIVE KPIs
# ============================================================

leader = (
    INTEGRATED
    .sort_values(
        "IntegratedResearchScore",
        ascending=False,
    )
    .iloc[0]
)


glenmark = (
    INTEGRATED[
        INTEGRATED["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


sun_expectation = (
    EXPECTATIONS
    .sort_values(
        "ExpectationsScore",
        ascending=False,
    )
    .iloc[0]
)


top_consensus = (
    CONSENSUS
    .sort_values(
        "AnalystConsensusScore",
        ascending=False,
    )
    .iloc[0]
)


top_upside = (
    CONSENSUS
    .sort_values(
        "TargetPriceUpside",
        ascending=False,
    )
    .iloc[0]
)


valuation_percentile = float(
    VALUATION_COMPOSITE[
        "MeanHistoricalPercentile"
    ].iloc[0]
)


valuation_regime = str(
    VALUATION_COMPOSITE[
        "OverallValuationRegime"
    ].iloc[0]
)


model_confidence = pd.to_numeric(
    INTEGRATED[
        "ModelConfidenceScore"
    ],
    errors="coerce",
).dropna()


if len(model_confidence):

    model_confidence = float(
        model_confidence.iloc[0]
    )

else:

    model_confidence = np.nan


# ============================================================
# FIGURE 1
# INTEGRATED RESEARCH RANKING
# ============================================================

ranking = (
    INTEGRATED
    .sort_values(
        "IntegratedResearchScore",
        ascending=True,
    )
)


fig_ranking = px.bar(
    ranking,
    x="IntegratedResearchScore",
    y="Company",
    orientation="h",
    color="IntegratedResearchScore",
    text="IntegratedResearchScore",
    title=(
        "Integrated Quant + Fundamental Research Ranking"
    ),
    hover_data={
        "GrowthScore": ":.1f",
        "ProfitabilityScore": ":.1f",
        "BalanceSheetScore": ":.1f",
        "IntegratedValuationScore": ":.1f",
        "QuantPerformanceScore": ":.1f",
        "RiskScore": ":.1f",
    },
)


fig_ranking.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)


fig_ranking.update_layout(
    template="plotly_white",
    height=470,
    coloraxis_showscale=False,
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=50,
    ),
    xaxis_title="Integrated Research Score / 100",
    yaxis_title="",
)


# ============================================================
# FIGURE 2
# SIX-PILLAR RESEARCH RADAR
# ============================================================

radar_fields = [
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "IntegratedValuationScore",
    "QuantPerformanceScore",
    "RiskScore",
]


radar_labels = [
    "Growth",
    "Profitability",
    "Balance Sheet",
    "Valuation",
    "Quant Performance",
    "Risk",
]


fig_radar = go.Figure()


for company in COMPANY_ORDER:

    subset = INTEGRATED[
        INTEGRATED["Company"]
        == company
    ]

    if subset.empty:
        continue

    row = subset.iloc[0]

    values = [
        row.get(
            field,
            np.nan,
        )
        for field
        in radar_fields
    ]

    values = [
        0 if pd.isna(x)
        else float(x)
        for x in values
    ]

    fig_radar.add_trace(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=radar_labels + [
                radar_labels[0]
            ],
            fill="toself",
            name=company,
            opacity=0.38,
        )
    )


fig_radar.update_layout(
    template="plotly_white",
    height=520,
    title="Six-Pillar Research Architecture",
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 100],
        )
    ),
    legend=dict(
        orientation="h",
        y=-0.15,
    ),
    margin=dict(
        l=60,
        r=60,
        t=70,
        b=100,
    ),
)


# ============================================================
# FIGURE 3
# RISK / RETURN MAP
# ============================================================

fig_risk_return = px.scatter(
    INTEGRATED,
    x="AnnualizedVolatility",
    y="CAGR",
    size="IntegratedResearchScore",
    color="RiskScore",
    text="Company",
    hover_name="Company",
    hover_data={
        "SharpeRatio": ":.3f",
        "SortinoRatio": ":.3f",
        "QuantPerformanceScore": ":.1f",
        "RiskScore": ":.1f",
    },
    title="Historical Risk–Return Opportunity Map",
)


fig_risk_return.update_traces(
    textposition="top center"
)


fig_risk_return.update_layout(
    template="plotly_white",
    height=500,
    xaxis_tickformat=".0%",
    yaxis_tickformat=".0%",
    xaxis_title="Annualized Volatility",
    yaxis_title="Historical CAGR",
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=60,
    ),
)


# ============================================================
# FIGURE 4
# RESEARCH vs FORWARD EXPECTATIONS
# ============================================================

fig_expectations = px.scatter(
    CONSENSUS,
    x="IntegratedResearchScore",
    y="ExpectationsScore",
    size="AnalystCount",
    color="TargetPriceUpside",
    text="Company",
    hover_name="Company",
    hover_data={
        "AnalystConsensusScore": ":.1f",
        "TargetPriceUpside": ":.1%",
        "AnalystCount": True,
    },
    title=(
        "Integrated Research Strength vs Forward Expectations"
    ),
)


fig_expectations.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=100,
    y1=100,
    line=dict(
        dash="dash",
        width=1,
    ),
)


fig_expectations.update_traces(
    textposition="top center"
)


fig_expectations.update_layout(
    template="plotly_white",
    height=500,
    xaxis_title="Integrated Research Score",
    yaxis_title="Forward Expectations Score",
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=60,
    ),
)


# ============================================================
# FIGURE 5
# ANALYST CONSENSUS / TARGET UPSIDE
# ============================================================

fig_consensus = px.scatter(
    CONSENSUS,
    x="AnalystConsensusScore",
    y="TargetPriceUpside",
    size="AnalystCount",
    color="ExpectationsScore",
    text="Company",
    hover_name="Company",
    hover_data={
        "IntegratedResearchScore": ":.1f",
        "ExpectationsScore": ":.1f",
        "AnalystCount": True,
    },
    title=(
        "Bloomberg Analyst Sentiment vs Consensus Target Upside"
    ),
)


fig_consensus.update_traces(
    textposition="top center"
)


fig_consensus.update_layout(
    template="plotly_white",
    height=500,
    xaxis_title="Analyst Consensus Score / 100",
    yaxis_title="Target-Price Upside",
    yaxis_tickformat=".0%",
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=60,
    ),
)


# ============================================================
# FIGURE 6
# BUY / HOLD / SELL DISTRIBUTION
# ============================================================

rec_long = CONSENSUS[
    [
        "Company",
        "BuyCount",
        "HoldCount",
        "SellCount",
    ]
].melt(
    id_vars="Company",
    var_name="Recommendation",
    value_name="Analysts",
)


rec_long["Recommendation"] = (
    rec_long[
        "Recommendation"
    ]
    .str.replace(
        "Count",
        "",
        regex=False,
    )
)


fig_recommendations = px.bar(
    rec_long,
    x="Company",
    y="Analysts",
    color="Recommendation",
    barmode="stack",
    text="Analysts",
    title=(
        "Bloomberg Analyst Recommendation Distribution"
    ),
)


fig_recommendations.update_layout(
    template="plotly_white",
    height=470,
    xaxis_title="",
    yaxis_title="Number of Analysts",
    legend_title="",
    margin=dict(
        l=60,
        r=40,
        t=70,
        b=60,
    ),
)


# ============================================================
# FIGURE 7
# GLENMARK HISTORICAL VALUATION REGIME
# ============================================================

valuation_plot = VALUATION.copy()


fig_valuation = px.bar(
    valuation_plot,
    x="Metric",
    y="HistoricalPercentile",
    color="HistoricalPercentile",
    text="HistoricalPercentile",
    title=(
        "Glenmark Current Valuation vs Five-Year History"
    ),
)


fig_valuation.add_hline(
    y=80,
    line_dash="dash",
    annotation_text="Historically Expensive",
)


fig_valuation.add_hline(
    y=20,
    line_dash="dot",
    annotation_text="Historically Cheap",
)


fig_valuation.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)


fig_valuation.update_layout(
    template="plotly_white",
    height=480,
    yaxis_range=[0, 105],
    yaxis_title="Historical Percentile",
    xaxis_title="",
    coloraxis_showscale=False,
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=60,
    ),
)


# ============================================================
# FIGURE 8
# RERATING SUMMARY
# ============================================================

rerating_long = RERATING[
    [
        "Metric",
        "MultipleChange",
    ]
].copy()


fig_rerating = px.bar(
    rerating_long,
    x="Metric",
    y="MultipleChange",
    color="MultipleChange",
    text="MultipleChange",
    title=(
        "Glenmark Five-Year Valuation Multiple Expansion"
    ),
)


fig_rerating.update_traces(
    texttemplate="%{text:.0%}",
    textposition="outside",
)


fig_rerating.update_layout(
    template="plotly_white",
    height=480,
    yaxis_tickformat=".0%",
    yaxis_title="Change in Valuation Multiple",
    xaxis_title="",
    coloraxis_showscale=False,
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=60,
    ),
)


# ============================================================
# FIGURE 9
# RANK WEIGHT SENSITIVITY
# ============================================================

sensitivity_matrix = (
    WEIGHT_SENSITIVITY
    .pivot(
        index="Company",
        columns="Scenario",
        values="Rank",
    )
)


fig_sensitivity = px.imshow(
    sensitivity_matrix,
    text_auto=".0f",
    aspect="auto",
    title=(
        "Integrated Ranking Sensitivity to Research-Pillar Weights"
    ),
)


fig_sensitivity.update_layout(
    template="plotly_white",
    height=430,
    xaxis_title="Weighting Scenario",
    yaxis_title="",
    coloraxis_colorbar_title="Rank",
    margin=dict(
        l=80,
        r=50,
        t=70,
        b=70,
    ),
)


# ============================================================
# FIGURE 10
# EXPECTATIONS GAP
# ============================================================

gap = EXPECTATIONS[
    [
        "Company",
        "ExpectationsResearchGap",
    ]
].dropna().copy()


gap = gap.sort_values(
    "ExpectationsResearchGap"
)


fig_gap = px.bar(
    gap,
    x="ExpectationsResearchGap",
    y="Company",
    orientation="h",
    color="ExpectationsResearchGap",
    text="ExpectationsResearchGap",
    title=(
        "Forward Expectations vs Current Research Profile"
    ),
)


fig_gap.add_vline(
    x=0,
    line_dash="dash",
)


fig_gap.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside",
)


fig_gap.update_layout(
    template="plotly_white",
    height=450,
    xaxis_title=(
        "Expectations Score − Integrated Research Score"
    ),
    yaxis_title="",
    coloraxis_showscale=False,
    margin=dict(
        l=60,
        r=50,
        t=70,
        b=60,
    ),
)


# ============================================================
# TABLE
# EXECUTIVE PEER SCORECARD
# ============================================================

table_data = (
    CONSENSUS
    .merge(
        INTEGRATED[
            [
                "Company",
                "FundamentalScore",
                "QuantPerformanceScore",
                "RiskScore",
            ]
        ],
        on="Company",
        how="left",
        suffixes=("", "_Integrated"),
    )
)


table_data = (
    table_data
    .sort_values(
        "IntegratedResearchScore",
        ascending=False,
    )
)


fig_table = go.Figure(
    data=[
        go.Table(
            header=dict(
                values=[
                    "<b>Company</b>",
                    "<b>Integrated</b>",
                    "<b>Fundamental</b>",
                    "<b>Quant</b>",
                    "<b>Risk</b>",
                    "<b>Expectations</b>",
                    "<b>Analyst Consensus</b>",
                    "<b>Target Upside</b>",
                ],
                align="center",
            ),

            cells=dict(
                values=[
                    table_data[
                        "Company"
                    ],

                    table_data[
                        "IntegratedResearchScore"
                    ].round(1),

                    table_data[
                        "FundamentalScore"
                    ].round(1),

                    table_data[
                        "QuantPerformanceScore"
                    ].round(1),

                    table_data[
                        "RiskScore"
                    ].round(1),

                    table_data[
                        "ExpectationsScore"
                    ].round(1),

                    table_data[
                        "AnalystConsensusScore"
                    ].round(1),

                    (
                        table_data[
                            "TargetPriceUpside"
                        ]
                        * 100
                    ).round(1).astype(str)
                    + "%",
                ],
                align="center",
                height=30,
            ),
        )
    ]
)


fig_table.update_layout(
    height=340,
    title="Executive Peer Research Scorecard",
    margin=dict(
        l=10,
        r=10,
        t=60,
        b=10,
    ),
)


# ============================================================
# INTERPRETIVE INSIGHTS
# ============================================================

glenmark_consensus = (
    CONSENSUS[
        CONSENSUS["Company"]
        == "Glenmark"
    ]
    .iloc[0]
)


sun = (
    CONSENSUS[
        CONSENSUS["Company"]
        == "Sun Pharma"
    ]
    .iloc[0]
)


insights = [
    (
        f"<b>Sun Pharma leads the integrated framework</b> "
        f"with a research score of "
        f"{leader['IntegratedResearchScore']:.1f}/100 "
        f"and also carries the strongest forward-expectations "
        f"profile."
    ),

    (
        f"<b>Glenmark displays a sharp quant/fundamental divergence:</b> "
        f"its Quant Performance Score is "
        f"{glenmark['QuantPerformanceScore']:.1f}/100, "
        f"while its Integrated Research Score is only "
        f"{glenmark['IntegratedResearchScore']:.1f}/100."
    ),

    (
        f"<b>Glenmark analyst sentiment remains extremely positive</b> "
        f"at {glenmark_consensus['AnalystConsensusScore']:.1f}/100, "
        f"but consensus target upside is only "
        f"{glenmark_consensus['TargetPriceUpside']:.1%}."
    ),

    (
        f"<b>Glenmark's composite historical valuation percentile is "
        f"{valuation_percentile:.1f}</b>, placing it in the "
        f"'{html.escape(valuation_regime)}' regime."
    ),

    (
        f"<b>Sun Pharma combines analyst and model strength:</b> "
        f"analyst consensus "
        f"{sun['AnalystConsensusScore']:.1f}/100, "
        f"target upside {sun['TargetPriceUpside']:.1%}, "
        f"and expectations score "
        f"{sun['ExpectationsScore']:.1f}/100."
    ),

    (
        f"<b>Model-governance confidence is "
        f"{model_confidence:.1f}/100</b>, "
        f"but is intentionally reported separately from "
        f"company investment scores."
    ),
]


# ============================================================
# PLOTLY HTML CONVERSION
# ============================================================

def chart_html(
    fig,
    include_js=False,
):

    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=(
            "cdn"
            if include_js
            else False
        ),
        config={
            "displaylogo": False,
            "responsive": True,
        },
    )


# Only first chart includes Plotly JS.
chart_blocks = {

    "ranking":
        chart_html(
            fig_ranking,
            include_js=True,
        ),

    "radar":
        chart_html(fig_radar),

    "risk_return":
        chart_html(fig_risk_return),

    "expectations":
        chart_html(fig_expectations),

    "consensus":
        chart_html(fig_consensus),

    "recommendations":
        chart_html(fig_recommendations),

    "valuation":
        chart_html(fig_valuation),

    "rerating":
        chart_html(fig_rerating),

    "sensitivity":
        chart_html(fig_sensitivity),

    "gap":
        chart_html(fig_gap),

    "table":
        chart_html(fig_table),
}


# ============================================================
# CSS / MASTER HTML
# ============================================================

generated_at = datetime.now().strftime(
    "%d %b %Y, %H:%M"
)


html_document = f"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>
PharmaQuant Research Lab
</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #f4f7fb;
    font-family:
        Inter,
        Segoe UI,
        Arial,
        sans-serif;
    color: #18212f;
}}

.hero {{
    background:
        linear-gradient(
            120deg,
            #0b1739,
            #17376e
        );
    color: white;
    padding:
        42px
        7vw
        38px
        7vw;
}}

.hero h1 {{
    margin: 0;
    font-size: 38px;
    letter-spacing: -1px;
}}

.hero h2 {{
    margin-top: 8px;
    margin-bottom: 6px;
    font-size: 19px;
    font-weight: 500;
    opacity: 0.92;
}}

.hero p {{
    max-width: 900px;
    line-height: 1.6;
    opacity: 0.83;
}}

.container {{
    width: min(
        1480px,
        94vw
    );
    margin:
        28px
        auto
        60px
        auto;
}}

.section-title {{
    margin-top: 42px;
    margin-bottom: 16px;
    font-size: 25px;
    color: #17233f;
}}

.subtitle {{
    color: #637086;
    margin-top: -8px;
    margin-bottom: 20px;
}}

.kpi-grid {{
    display: grid;
    grid-template-columns:
        repeat(
            auto-fit,
            minmax(
                190px,
                1fr
            )
        );
    gap: 15px;
    margin-top: 25px;
}}

.kpi {{
    background: white;
    border-radius: 14px;
    padding: 19px 20px;
    box-shadow:
        0 5px 22px
        rgba(
            15,
            35,
            75,
            0.07
        );
    border:
        1px solid
        #e6ebf3;
}}

.kpi-label {{
    color: #718096;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}}

.kpi-value {{
    font-size: 27px;
    font-weight: 700;
    margin-top: 8px;
    color: #10234f;
}}

.kpi-note {{
    margin-top: 5px;
    font-size: 12px;
    color: #7c8799;
}}

.grid-2 {{
    display: grid;
    grid-template-columns:
        repeat(
            2,
            minmax(
                0,
                1fr
            )
        );
    gap: 18px;
}}

.chart-card {{
    background: white;
    border-radius: 15px;
    padding: 8px;
    box-shadow:
        0 5px 22px
        rgba(
            15,
            35,
            75,
            0.07
        );
    border:
        1px solid
        #e7ebf2;
    overflow: hidden;
}}

.full {{
    grid-column:
        1 / -1;
}}

.insight-box {{
    background: white;
    border-radius: 15px;
    padding: 24px 28px;
    border:
        1px solid
        #e6ebf3;
    box-shadow:
        0 5px 22px
        rgba(
            15,
            35,
            75,
            0.07
        );
}}

.insight-box li {{
    margin-bottom: 14px;
    line-height: 1.55;
}}

.method-box {{
    padding: 22px 26px;
    background: #edf3ff;
    border-left:
        5px solid
        #315aa9;
    border-radius: 10px;
    line-height: 1.6;
}}

.footer {{
    text-align: center;
    color: #818b9b;
    padding:
        40px
        20px;
    font-size: 13px;
}}

@media (
    max-width: 900px
) {{

    .grid-2 {{
        grid-template-columns:
            1fr;
    }}

    .hero h1 {{
        font-size: 31px;
    }}

}}

</style>

</head>

<body>


<section class="hero">

<h1>
PharmaQuant Research Lab
</h1>

<h2>
Integrated Indian Pharmaceutical Equity Research Platform
</h2>

<p>
Bloomberg-derived market and fundamental data integrated
with MATLAB quantitative research, Python peer analytics,
valuation-regime modelling, model-governance testing,
forward expectations and analyst-consensus intelligence.
</p>

<p>
Dashboard generated:
<b>{generated_at}</b>
</p>

</section>


<div class="container">


<h2 class="section-title">
Executive Research Snapshot
</h2>

<div class="kpi-grid">


<div class="kpi">

<div class="kpi-label">
Top Integrated Profile
</div>

<div class="kpi-value">
{html.escape(str(leader["Company"]))}
</div>

<div class="kpi-note">
{leader["IntegratedResearchScore"]:.1f}/100
</div>

</div>


<div class="kpi">

<div class="kpi-label">
Glenmark Quant Score
</div>

<div class="kpi-value">
{glenmark["QuantPerformanceScore"]:.1f}
</div>

<div class="kpi-note">
Historical quant performance / 100
</div>

</div>


<div class="kpi">

<div class="kpi-label">
Top Expectations
</div>

<div class="kpi-value">
{html.escape(str(sun_expectation["Company"]))}
</div>

<div class="kpi-note">
{sun_expectation["ExpectationsScore"]:.1f}/100
</div>

</div>


<div class="kpi">

<div class="kpi-label">
Strongest Analyst Consensus
</div>

<div class="kpi-value">
{html.escape(str(top_consensus["Company"]))}
</div>

<div class="kpi-note">
{top_consensus["AnalystConsensusScore"]:.1f}/100
</div>

</div>


<div class="kpi">

<div class="kpi-label">
Highest Consensus Upside
</div>

<div class="kpi-value">
{html.escape(str(top_upside["Company"]))}
</div>

<div class="kpi-note">
{top_upside["TargetPriceUpside"]:.1%}
</div>

</div>


<div class="kpi">

<div class="kpi-label">
Model Confidence
</div>

<div class="kpi-value">
{model_confidence:.1f}
</div>

<div class="kpi-note">
Governance score / 100
</div>

</div>


<div class="kpi">

<div class="kpi-label">
Glenmark Valuation
</div>

<div class="kpi-value">
{valuation_percentile:.1f}th
</div>

<div class="kpi-note">
Historical composite percentile
</div>

</div>


</div>


<h2 class="section-title">
Integrated Peer Research
</h2>

<p class="subtitle">
Cross-sectional view combining fundamentals,
valuation, historical quantitative performance and risk.
</p>


<div class="grid-2">

<div class="chart-card">
{chart_blocks["ranking"]}
</div>

<div class="chart-card">
{chart_blocks["radar"]}
</div>

<div class="chart-card full">
{chart_blocks["table"]}
</div>

</div>


<h2 class="section-title">
Quantitative Risk & Performance
</h2>

<div class="grid-2">

<div class="chart-card">
{chart_blocks["risk_return"]}
</div>

<div class="chart-card">
{chart_blocks["sensitivity"]}
</div>

</div>


<h2 class="section-title">
Forward Expectations & Analyst Intelligence
</h2>

<p class="subtitle">
Forward financial expectations are kept separate
from analyst recommendations and target-price consensus.
</p>


<div class="grid-2">

<div class="chart-card">
{chart_blocks["expectations"]}
</div>

<div class="chart-card">
{chart_blocks["gap"]}
</div>

<div class="chart-card">
{chart_blocks["consensus"]}
</div>

<div class="chart-card">
{chart_blocks["recommendations"]}
</div>

</div>


<h2 class="section-title">
Glenmark Valuation & Rerating
</h2>

<div class="grid-2">

<div class="chart-card">
{chart_blocks["valuation"]}
</div>

<div class="chart-card">
{chart_blocks["rerating"]}
</div>

</div>


<h2 class="section-title">
Research Interpretation
</h2>


<div class="insight-box">

<ul>

{''.join(
    f"<li>{item}</li>"
    for item
    in insights
)}

</ul>

</div>


<h2 class="section-title">
Methodological Guardrails
</h2>


<div class="method-box">

<b>PharmaQuant is a research framework,
not an automated investment recommendation system.</b>

<br><br>

Company scores are relative peer-research measures.
Model-confidence scores are intentionally separated
from investment scores.

<br><br>

Bloomberg analyst-consensus values were manually
transcribed and validated from Bloomberg Terminal
reference captures where a reliable structured export
was unavailable.

<br><br>

Historical performance does not imply future returns.
Forward estimates and analyst targets represent
expectations rather than realized outcomes.

</div>


</div>


<div class="footer">

PharmaQuant Research Lab |
MATLAB Quantitative Engine + Python Research Intelligence

</div>


</body>
</html>
"""


# ============================================================
# SAVE DASHBOARD
# ============================================================

OUTPUT = (
    DASHBOARD
    / "PharmaQuant_Interactive_Research_Dashboard.html"
)


OUTPUT.write_text(
    html_document,
    encoding="utf-8",
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("=" * 78)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 06 - INTERACTIVE RESEARCH DASHBOARD")
print("=" * 78)


print("\nEXECUTIVE SNAPSHOT\n")


print(
    f"Top integrated profile:       "
    f"{leader['Company']} "
    f"({leader['IntegratedResearchScore']:.1f}/100)"
)


print(
    f"Glenmark integrated score:    "
    f"{glenmark['IntegratedResearchScore']:.1f}/100"
)


print(
    f"Glenmark quant score:         "
    f"{glenmark['QuantPerformanceScore']:.1f}/100"
)


print(
    f"Top expectations profile:     "
    f"{sun_expectation['Company']} "
    f"({sun_expectation['ExpectationsScore']:.1f}/100)"
)


print(
    f"Top analyst consensus:        "
    f"{top_consensus['Company']} "
    f"({top_consensus['AnalystConsensusScore']:.1f}/100)"
)


print(
    f"Highest target upside:        "
    f"{top_upside['Company']} "
    f"({top_upside['TargetPriceUpside']:.1%})"
)


print(
    f"Glenmark valuation percentile:"
    f" {valuation_percentile:.1f}"
)


print(
    f"Model confidence:             "
    f"{model_confidence:.1f}/100"
)


print("\n" + "=" * 78)
print(" PHASE 06 COMPLETE")
print("=" * 78)


print("\nDashboard created:")

print(
    f"  {OUTPUT}"
)


print("\nDashboard modules:")

print(
    "  01 Executive Research Snapshot"
)

print(
    "  02 Integrated Peer Research"
)

print(
    "  03 Quantitative Risk & Performance"
)

print(
    "  04 Forward Expectations & Analyst Intelligence"
)

print(
    "  05 Glenmark Valuation & Rerating"
)

print(
    "  06 Research Interpretation"
)

print(
    "  07 Methodological Guardrails"
)


print("\nNEXT:")

print(
    "Python Phase 07 - "
    "Streamlit Interactive Research Application"
)