from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 07
# STREAMLIT INTERACTIVE RESEARCH APPLICATION
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
PROCESSED = PROJECT_ROOT / "data" / "processed"


# ============================================================
# STREAMLIT PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PharmaQuant Research Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DATA LOADERS
# ============================================================

@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


INTEGRATED = load_csv(
    RESULTS / "Integrated_Quant_Fundamental_Master.csv"
)

EXPECTATIONS = load_csv(
    RESULTS / "Consensus_Expectations_Intelligence.csv"
)

CONSENSUS = load_csv(
    RESULTS / "Consensus_Visualization_Master.csv"
)

VALUATION = load_csv(
    RESULTS / "Glenmark_Current_Valuation_Regime.csv"
)

VALUATION_COMPOSITE = load_csv(
    RESULTS / "Glenmark_Composite_Valuation_Regime.csv"
)

RERATING = load_csv(
    RESULTS / "Glenmark_Rerating_Summary.csv"
)

RANK_STABILITY = load_csv(
    RESULTS / "Integrated_Rank_Stability.csv"
)

WEIGHT_SENSITIVITY = load_csv(
    RESULTS / "Integrated_Score_Weight_Sensitivity.csv"
)

TRENDS = load_csv(
    RESULTS / "Python_Peer_Fundamental_Trends.csv"
)

SURPRISES = load_csv(
    PROCESSED / "glenmark_earnings_surprises_clean.csv"
)


# ============================================================
# REQUIRED DATA CHECK
# ============================================================

required_frames = {
    "Integrated research": INTEGRATED,
    "Expectations": EXPECTATIONS,
    "Consensus": CONSENSUS,
}

missing_core = [
    name
    for name, df in required_frames.items()
    if df.empty
]

if missing_core:

    st.error(
        "Missing required Phase 07 inputs: "
        + ", ".join(missing_core)
    )

    st.stop()


# ============================================================
# NUMERIC CLEANING
# ============================================================

def coerce_numeric(df: pd.DataFrame, columns):

    for column in columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )


coerce_numeric(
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
        "MaximumDrawdown",
        "Beta_NIFTY50",
        "Beta_NIFTYPharma",
        "ModelConfidenceScore",
    ],
)

coerce_numeric(
    EXPECTATIONS,
    [
        "ExpectationsScore",
        "Revenue_Growth_FY27E",
        "Revenue_Growth_FY28E",
        "EBITDA_Growth_FY27E",
        "EPS_Growth_FY27E",
        "EBITDA_Margin_Change_FY27E",
        "ExpectationsResearchGap",
    ],
)

coerce_numeric(
    CONSENSUS,
    [
        "BuyCount",
        "HoldCount",
        "SellCount",
        "AnalystCount",
        "AnalystConsensusScore",
        "TargetPriceUpside",
        "IntegratedResearchScore",
        "ExpectationsScore",
    ],
)

coerce_numeric(
    VALUATION,
    [
        "CurrentMultiple",
        "HistoricalMean",
        "HistoricalPercentile",
        "ZScore",
        "PremiumDiscountToMean",
    ],
)

coerce_numeric(
    RERATING,
    [
        "StartMultiple",
        "CurrentMultiple",
        "MultipleChange",
        "PriceChange",
    ],
)


# ============================================================
# GLOBAL COMPANY SET
# ============================================================

companies = (
    INTEGRATED["Company"]
    .dropna()
    .astype(str)
    .tolist()
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("PharmaQuant")

st.sidebar.caption(
    "Integrated quantitative + fundamental "
    "Indian pharmaceutical equity research."
)

selected_company = st.sidebar.selectbox(
    "Company deep dive",
    options=companies,
    index=(
        companies.index("Glenmark")
        if "Glenmark" in companies
        else 0
    ),
)

st.sidebar.divider()

st.sidebar.subheader("Research Lens")

research_lens = st.sidebar.radio(
    "Primary lens",
    [
        "Integrated",
        "Fundamental",
        "Quant",
        "Risk",
        "Expectations",
        "Analyst Consensus",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Research framework only — not an automated "
    "investment recommendation system."
)


# ============================================================
# HEADER
# ============================================================

st.title("📊 PharmaQuant Research Lab")

st.markdown(
    """
    **Integrated Indian Pharmaceutical Equity Research Platform**

    Bloomberg-derived market and fundamental data combined with
    MATLAB quantitative research and Python analytics.
    """
)


# ============================================================
# EXECUTIVE SNAPSHOT
# ============================================================

leader = (
    INTEGRATED
    .sort_values(
        "IntegratedResearchScore",
        ascending=False,
    )
    .iloc[0]
)

top_expectation = (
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

model_confidence = pd.to_numeric(
    INTEGRATED["ModelConfidenceScore"],
    errors="coerce",
).dropna()

model_confidence_value = (
    float(model_confidence.iloc[0])
    if len(model_confidence)
    else np.nan
)


col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Top Integrated",
    leader["Company"],
    f"{leader['IntegratedResearchScore']:.1f}/100",
)

col2.metric(
    "Top Expectations",
    top_expectation["Company"],
    f"{top_expectation['ExpectationsScore']:.1f}/100",
)

col3.metric(
    "Top Analyst Consensus",
    top_consensus["Company"],
    f"{top_consensus['AnalystConsensusScore']:.1f}/100",
)

col4.metric(
    "Highest Target Upside",
    top_upside["Company"],
    f"{top_upside['TargetPriceUpside']:.1%}",
)

col5.metric(
    "Model Confidence",
    f"{model_confidence_value:.1f}/100",
)


st.divider()


# ============================================================
# MAIN TABS
# ============================================================

tabs = st.tabs(
    [
        "🏆 Integrated Ranking",
        "🧭 Company Deep Dive",
        "📈 Quant & Risk",
        "💼 Fundamentals",
        "🔮 Expectations",
        "🧑‍💼 Analyst Consensus",
        "💰 Glenmark Valuation",
        "🛡️ Model Governance",
    ]
)


# ============================================================
# TAB 1 — INTEGRATED RANKING
# ============================================================

with tabs[0]:

    st.subheader("Integrated Research Ranking")

    ranking = (
        INTEGRATED
        .sort_values(
            "IntegratedResearchScore",
            ascending=True,
        )
    )

    fig = px.bar(
        ranking,
        x="IntegratedResearchScore",
        y="Company",
        orientation="h",
        color="IntegratedResearchScore",
        text="IntegratedResearchScore",
        title="Integrated Quant + Fundamental Ranking",
    )

    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Score / 100",
        yaxis_title="",
        coloraxis_showscale=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    st.subheader("Six-Pillar Architecture")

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
        "Quant",
        "Risk",
    ]

    fig = go.Figure()

    for company in companies:

        row = INTEGRATED[
            INTEGRATED["Company"] == company
        ]

        if row.empty:
            continue

        row = row.iloc[0]

        values = [
            0 if pd.isna(row.get(field))
            else float(row.get(field))
            for field in radar_fields
        ]

        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                name=company,
                opacity=0.35,
            )
        )

    fig.update_layout(
        template="plotly_white",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
            )
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    display_cols = [
        "Company",
        "IntegratedResearchScore",
        "GrowthScore",
        "ProfitabilityScore",
        "BalanceSheetScore",
        "IntegratedValuationScore",
        "QuantPerformanceScore",
        "RiskScore",
    ]

    st.dataframe(
        INTEGRATED[
            display_cols
        ]
        .sort_values(
            "IntegratedResearchScore",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TAB 2 — COMPANY DEEP DIVE
# ============================================================

with tabs[1]:

    st.subheader(
        f"{selected_company} — Research Profile"
    )

    row = INTEGRATED[
        INTEGRATED["Company"]
        == selected_company
    ].iloc[0]

    expectation_row = EXPECTATIONS[
        EXPECTATIONS["Company"]
        == selected_company
    ]

    consensus_row = CONSENSUS[
        CONSENSUS["Company"]
        == selected_company
    ]

    a, b, c, d = st.columns(4)

    a.metric(
        "Integrated Score",
        f"{row['IntegratedResearchScore']:.1f}",
    )

    b.metric(
        "Fundamental Score",
        f"{row['FundamentalScore']:.1f}",
    )

    c.metric(
        "Quant Score",
        f"{row['QuantPerformanceScore']:.1f}",
    )

    d.metric(
        "Risk Score",
        f"{row['RiskScore']:.1f}",
    )


    pillar_values = pd.DataFrame(
        {
            "Pillar": [
                "Growth",
                "Profitability",
                "Balance Sheet",
                "Valuation",
                "Quant",
                "Risk",
            ],
            "Score": [
                row["GrowthScore"],
                row["ProfitabilityScore"],
                row["BalanceSheetScore"],
                row["IntegratedValuationScore"],
                row["QuantPerformanceScore"],
                row["RiskScore"],
            ],
        }
    )

    fig = px.bar(
        pillar_values,
        x="Pillar",
        y="Score",
        color="Score",
        text="Score",
        title=f"{selected_company} Research Pillars",
    )

    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_range=[0, 105],
        coloraxis_showscale=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    if not expectation_row.empty:

        exp = expectation_row.iloc[0]

        st.markdown("### Forward Expectations")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "FY27 Revenue Growth",
            f"{exp['Revenue_Growth_FY27E']:.1%}",
        )

        c2.metric(
            "FY27 EBITDA Growth",
            f"{exp['EBITDA_Growth_FY27E']:.1%}",
        )

        c3.metric(
            "FY27 EPS Growth",
            f"{exp['EPS_Growth_FY27E']:.1%}",
        )

        c4.metric(
            "Expectations Score",
            f"{exp['ExpectationsScore']:.1f}",
        )


    if not consensus_row.empty:

        con = consensus_row.iloc[0]

        st.markdown("### Analyst Consensus")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Buy",
            int(con["BuyCount"]),
        )

        c2.metric(
            "Hold",
            int(con["HoldCount"]),
        )

        c3.metric(
            "Sell",
            int(con["SellCount"]),
        )

        c4.metric(
            "Target Upside",
            f"{con['TargetPriceUpside']:.1%}",
        )


# ============================================================
# TAB 3 — QUANT & RISK
# ============================================================

with tabs[2]:

    st.subheader("Historical Risk–Return Map")

    fig = px.scatter(
        INTEGRATED,
        x="AnnualizedVolatility",
        y="CAGR",
        size="QuantPerformanceScore",
        color="RiskScore",
        text="Company",
        hover_name="Company",
        hover_data={
            "SharpeRatio": ":.3f",
            "SortinoRatio": ":.3f",
            "MaximumDrawdown": ":.1%",
            "Beta_NIFTY50": ":.2f",
            "Beta_NIFTYPharma": ":.2f",
        },
    )

    fig.update_traces(
        textposition="top center"
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        xaxis_title="Annualized Volatility",
        yaxis_title="CAGR",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    st.subheader("Quant Metrics")

    quant_cols = [
        "Company",
        "CAGR",
        "AnnualizedVolatility",
        "SharpeRatio",
        "SortinoRatio",
        "MaximumDrawdown",
        "Beta_NIFTY50",
        "Beta_NIFTYPharma",
        "QuantPerformanceScore",
        "RiskScore",
    ]

    st.dataframe(
        INTEGRATED[
            quant_cols
        ],
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TAB 4 — FUNDAMENTALS
# ============================================================

with tabs[3]:

    st.subheader("Fundamental Peer Scorecard")

    fundamental_cols = [
        "Company",
        "FundamentalScore",
        "GrowthScore",
        "ProfitabilityScore",
        "BalanceSheetScore",
        "IntegratedValuationScore",
    ]

    st.dataframe(
        INTEGRATED[
            fundamental_cols
        ]
        .sort_values(
            "FundamentalScore",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )


    if not TRENDS.empty:

        st.subheader("Peer Fundamental Trends")

        metric_options = (
            TRENDS["Metric"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_metric = st.selectbox(
            "Trend metric",
            metric_options,
        )

        trend_plot = TRENDS[
            TRENDS["Metric"]
            == selected_metric
        ].copy()

        fig = px.line(
            trend_plot,
            x="FiscalYear",
            y="Value",
            color="Company",
            markers=True,
            title=f"{selected_metric} Trend",
        )

        fig.update_layout(
            template="plotly_white",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# ============================================================
# TAB 5 — EXPECTATIONS
# ============================================================

with tabs[4]:

    st.subheader("Forward Expectations Ranking")

    expectations_plot = (
        EXPECTATIONS
        .sort_values(
            "ExpectationsScore",
            ascending=True,
        )
    )

    fig = px.bar(
        expectations_plot,
        x="ExpectationsScore",
        y="Company",
        orientation="h",
        color="ExpectationsScore",
        text="ExpectationsScore",
    )

    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )

    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        xaxis_title="Expectations Score / 100",
        yaxis_title="",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    st.subheader(
        "Integrated Research vs Forward Expectations"
    )

    merged = EXPECTATIONS.merge(
        INTEGRATED[
            [
                "Company",
                "IntegratedResearchScore",
            ]
        ],
        on="Company",
        how="left",
        suffixes=("", "_Integrated"),
    )

    fig = px.scatter(
        merged,
        x="IntegratedResearchScore",
        y="ExpectationsScore",
        text="Company",
        color="ExpectationsResearchGap",
        hover_name="Company",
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
        xaxis_title="Integrated Research Score",
        yaxis_title="Expectations Score",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 6 — ANALYST CONSENSUS
# ============================================================

with tabs[5]:

    st.subheader("Buy / Hold / Sell Distribution")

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
        rec_long["Recommendation"]
        .str.replace(
            "Count",
            "",
            regex=False,
        )
    )

    fig = px.bar(
        rec_long,
        x="Company",
        y="Analysts",
        color="Recommendation",
        barmode="stack",
        text="Analysts",
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_title="Number of Analysts",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    st.subheader(
        "Analyst Consensus vs Target Upside"
    )

    fig = px.scatter(
        CONSENSUS,
        x="AnalystConsensusScore",
        y="TargetPriceUpside",
        size="AnalystCount",
        color="ExpectationsScore",
        text="Company",
        hover_name="Company",
    )

    fig.update_traces(
        textposition="top center"
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_tickformat=".0%",
        xaxis_title="Analyst Consensus Score",
        yaxis_title="Target-Price Upside",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 7 — GLENMARK VALUATION
# ============================================================

with tabs[6]:

    st.subheader(
        "Glenmark Historical Valuation Regime"
    )

    if not VALUATION.empty:

        fig = px.bar(
            VALUATION,
            x="Metric",
            y="HistoricalPercentile",
            color="HistoricalPercentile",
            text="HistoricalPercentile",
        )

        fig.add_hline(
            y=80,
            line_dash="dash",
        )

        fig.add_hline(
            y=20,
            line_dash="dot",
        )

        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
        )

        fig.update_layout(
            template="plotly_white",
            yaxis_range=[0, 105],
            coloraxis_showscale=False,
            yaxis_title="Historical Percentile",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    if not RERATING.empty:

        st.subheader(
            "Five-Year Multiple Expansion"
        )

        fig = px.bar(
            RERATING,
            x="Metric",
            y="MultipleChange",
            color="MultipleChange",
            text="MultipleChange",
        )

        fig.update_traces(
            texttemplate="%{text:.0%}",
            textposition="outside",
        )

        fig.update_layout(
            template="plotly_white",
            yaxis_tickformat=".0%",
            yaxis_title="Multiple Change",
            coloraxis_showscale=False,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    if not VALUATION_COMPOSITE.empty:

        regime = (
            VALUATION_COMPOSITE.iloc[0]
        )

        st.info(
            f"Composite historical percentile: "
            f"{regime['MeanHistoricalPercentile']:.1f} | "
            f"Valuation attractiveness: "
            f"{regime['HistoricalValuationAttractiveness']:.1f}/100 | "
            f"Regime: {regime['OverallValuationRegime']}"
        )


# ============================================================
# TAB 8 — MODEL GOVERNANCE
# ============================================================

with tabs[7]:

    st.subheader("Model Confidence")

    st.metric(
        "Model Governance Confidence",
        f"{model_confidence_value:.1f}/100",
    )


    if not RANK_STABILITY.empty:

        st.subheader(
            "Integrated Rank Stability"
        )

        st.dataframe(
            RANK_STABILITY
            .sort_values(
                "MeanRank"
            ),
            use_container_width=True,
            hide_index=True,
        )


    if not WEIGHT_SENSITIVITY.empty:

        st.subheader(
            "Weight Sensitivity Heatmap"
        )

        matrix = (
            WEIGHT_SENSITIVITY
            .pivot(
                index="Company",
                columns="Scenario",
                values="Rank",
            )
        )

        fig = px.imshow(
            matrix,
            text_auto=".0f",
            aspect="auto",
        )

        fig.update_layout(
            template="plotly_white",
            xaxis_title="Scenario",
            yaxis_title="",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    st.markdown(
        """
        ### Governance principles

        - Model-confidence scores are kept separate from company scores.
        - Rankings are tested under alternative weighting schemes.
        - Historical performance is not treated as a forecast.
        - Analyst consensus is displayed separately from PharmaQuant scoring.
        - Bloomberg screenshot-transcribed consensus values are clearly identified as manually validated reference captures.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PharmaQuant Research Lab | "
    "MATLAB Quantitative Engine + Python Research Intelligence"
)