from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PHASE 10B
# FINAL STREAMLIT RESEARCH APPLICATION
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
PROCESSED = PROJECT_ROOT / "data" / "processed"


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PharmaQuant Research Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# LOADERS
# ============================================================

@st.cache_data
def load_csv(path: Path):

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


FILES = {
    "integrated":
        RESULTS / "Integrated_Quant_Fundamental_Master.csv",

    "expectations":
        RESULTS / "Consensus_Expectations_Intelligence.csv",

    "consensus":
        RESULTS / "Consensus_Visualization_Master.csv",

    "valuation":
        RESULTS / "Glenmark_Current_Valuation_Regime.csv",

    "valuation_composite":
        RESULTS / "Glenmark_Composite_Valuation_Regime.csv",

    "rerating":
        RESULTS / "Glenmark_Rerating_Summary.csv",

    "rank_stability":
        RESULTS / "Integrated_Rank_Stability.csv",

    "weight_sensitivity":
        RESULTS / "Integrated_Score_Weight_Sensitivity.csv",

    "trends":
        RESULTS / "Python_Peer_Fundamental_Trends.csv",

    "scenario":
        RESULTS / "Glenmark_Fundamental_Valuation_Scenarios.csv",

    "scenario_rank":
        RESULTS / "Glenmark_Scenario_Rank_Impact.csv",

    "scenario_robustness":
        RESULTS / "Glenmark_Fundamental_Valuation_Robustness.csv",

    "mc_robustness":
        RESULTS / "Monte_Carlo_Ranking_Robustness.csv",

    "mc_rank_prob":
        RESULTS / "Monte_Carlo_Rank_Probabilities.csv",

    "mc_pairwise":
        RESULTS / "Monte_Carlo_Pairwise_Win_Probabilities.csv",

    "mc_leadership_100k":
        RESULTS / "Monte_Carlo_Leadership_100K.csv",

    "mc_convergence":
        RESULTS / "Monte_Carlo_Rank_Convergence_100K.csv",

    "drivers":
        RESULTS / "Integrated_Ranking_Driver_Analysis.csv",

    "contributions":
        RESULTS / "Integrated_Score_Pillar_Contributions.csv",

    "explainability":
        RESULTS / "Integrated_Ranking_Explainability_Summary.csv",

    "model_comparison":
        RESULTS / "Stochastic_Model_Comparison_11A.csv",

    "final_bootstrap":
        RESULTS / "Final_Bootstrap_Valuation_Sensitivity_11B.csv",

    "final_stochastic":
        RESULTS / "Final_Stochastic_Model_11B.csv",

    "post_sim_governance":
        RESULTS / "Post_Simulation_Governance_Addendum_11C.csv",

    "phase10_governance":
        RESULTS / "Final_Model_Governance_Synthesis.csv",

    "phase10_qa":
        RESULTS / "Final_Analytical_QA_Checks.csv",

    "phase11c_qa":
        RESULTS / "Post_Simulation_QA_11C.csv",
}


DATA = {
    name: load_csv(path)
    for name, path in FILES.items()
}


required = [
    "integrated",
    "expectations",
    "consensus",
    "post_sim_governance",
    "final_stochastic",
]


missing = [
    name
    for name in required
    if DATA[name].empty
]


if missing:

    st.error(
        "Missing final PharmaQuant inputs: "
        + ", ".join(missing)
    )

    st.stop()


INTEGRATED = DATA["integrated"]
EXPECTATIONS = DATA["expectations"]
CONSENSUS = DATA["consensus"]


# ============================================================
# HELPERS
# ============================================================

def numeric(
    df,
    columns,
):

    if df.empty:
        return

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
        "GrowthScore",
        "ProfitabilityScore",
        "BalanceSheetScore",
        "IntegratedValuationScore",
        "QuantPerformanceScore",
        "RiskScore",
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


numeric(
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


numeric(
    CONSENSUS,
    [
        "CurrentPrice",
        "ConsensusTargetPrice",
        "TargetPriceUpside",
        "BuyCount",
        "HoldCount",
        "SellCount",
        "AnalystCount",
        "AnalystConsensusScore",
    ],
)


# ============================================================
# FINAL GOVERNANCE VALUES
# ============================================================

POST_GOV = DATA[
    "post_sim_governance"
].iloc[0]


UPDATED_GOVERNANCE = float(
    POST_GOV[
        "UpdatedGovernanceScore"
    ]
)


UPDATED_STATUS = str(
    POST_GOV[
        "UpdatedGovernanceStatus"
    ]
)


PHASE11C_QA = DATA[
    "phase11c_qa"
]


POST_QA_PASS_RATE = (
    (
        PHASE11C_QA[
            "Status"
        ]
        == "PASS"
    ).mean()
    * 100
)


FINAL_STOCHASTIC = DATA[
    "final_stochastic"
].iloc[0]


# ============================================================
# SIDEBAR
# ============================================================

companies = (
    INTEGRATED[
        "Company"
    ]
    .astype(str)
    .tolist()
)


st.sidebar.title(
    "PharmaQuant"
)


st.sidebar.caption(
    "Integrated pharmaceutical equity "
    "research and model-governance platform."
)


selected_company = st.sidebar.selectbox(
    "Company deep dive",
    companies,
    index=(
        companies.index(
            "Glenmark"
        )
        if "Glenmark"
        in companies
        else 0
    ),
)


st.sidebar.divider()


st.sidebar.metric(
    "Final Governance",
    f"{UPDATED_GOVERNANCE:.1f}/100",
)


st.sidebar.success(
    UPDATED_STATUS
)


st.sidebar.caption(
    "Final QA: "
    f"{POST_QA_PASS_RATE:.0f}%"
)


st.sidebar.divider()


st.sidebar.markdown(
    """
    **Research architecture**

    MATLAB → Quant engine  
    Python → Fundamentals + valuation  
    Integration → Peer scoring  
    Vulnerability → Scenario stress  
    Monte Carlo → Ranking robustness  
    Bootstrap → Stochastic valuation  
    Governance → QA + publication controls
    """
)


# ============================================================
# HEADER
# ============================================================

st.title(
    "📊 PharmaQuant Research Lab"
)


st.markdown(
    """
    ### Integrated Indian Pharmaceutical Equity Research Platform

    Bloomberg-derived market and fundamental data integrated with
    quantitative modelling, fundamental analytics, valuation regimes,
    expectations intelligence, analyst consensus, stochastic simulation,
    explainability and model governance.
    """
)


st.success(
    f"Final Governance: "
    f"{UPDATED_GOVERNANCE:.1f}/100 — "
    f"{UPDATED_STATUS}"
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


top_exp = (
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


mc100 = DATA[
    "mc_leadership_100k"
]


mc_leader = (
    mc100
    .sort_values(
        "ProbabilityRank1_100K",
        ascending=False,
    )
    .iloc[0]
)


c1, c2, c3, c4, c5 = st.columns(5)


c1.metric(
    "Top Integrated",
    leader[
        "Company"
    ],
    f"{leader['IntegratedResearchScore']:.1f}/100",
)


c2.metric(
    "Top Expectations",
    top_exp[
        "Company"
    ],
    f"{top_exp['ExpectationsScore']:.1f}/100",
)


c3.metric(
    "Strongest Analyst Consensus",
    top_consensus[
        "Company"
    ],
    f"{top_consensus['AnalystConsensusScore']:.1f}/100",
)


c4.metric(
    "Highest Target Upside",
    top_upside[
        "Company"
    ],
    f"{top_upside['TargetPriceUpside']:.1%}",
)


c5.metric(
    "100k Monte Carlo Leader",
    mc_leader[
        "Company"
    ],
    f"{mc_leader['ProbabilityRank1_100K']:.1%}",
)


st.divider()


# ============================================================
# TABS
# ============================================================

tabs = st.tabs(
    [
        "🏆 Integrated",
        "🧭 Company Deep Dive",
        "📈 Quant & Risk",
        "💼 Fundamentals",
        "🔮 Expectations",
        "🧑‍💼 Analyst Consensus",
        "💰 Glenmark Valuation",
        "🧪 Vulnerability",
        "🎲 Monte Carlo",
        "🔍 Explainability",
        "🧬 Stochastic Lab",
        "🛡 Governance",
    ]
)


# ============================================================
# TAB 1 — INTEGRATED
# ============================================================

with tabs[0]:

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
        title=(
            "Integrated Quant + Fundamental Ranking"
        ),
    )


    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )


    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        xaxis_title="Integrated Research Score / 100",
        yaxis_title="",
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    radar_fields = [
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
        "Quant",
        "Risk",
    ]


    fig = go.Figure()


    for company in companies:

        row = INTEGRATED[
            INTEGRATED[
                "Company"
            ]
            == company
        ].iloc[0]


        values = [
            float(
                row[field]
            )
            for field
            in radar_fields
        ]


        fig.add_trace(
            go.Scatterpolar(
                r=values
                + [
                    values[0]
                ],

                theta=radar_names
                + [
                    radar_names[0]
                ],

                fill="toself",
                name=company,
                opacity=0.35,
            )
        )


    fig.update_layout(
        template="plotly_white",
        polar=dict(
            radialaxis=dict(
                range=[
                    0,
                    100,
                ],
                visible=True,
            )
        ),
        title=(
            "Six-Pillar Research Architecture"
        ),
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 2 — COMPANY DEEP DIVE
# ============================================================

with tabs[1]:

    st.subheader(
        f"{selected_company} — Research Profile"
    )


    row = INTEGRATED[
        INTEGRATED[
            "Company"
        ]
        == selected_company
    ].iloc[0]


    cols = st.columns(6)


    metrics = [
        (
            "Integrated",
            "IntegratedResearchScore",
        ),
        (
            "Fundamental",
            "FundamentalScore",
        ),
        (
            "Growth",
            "GrowthScore",
        ),
        (
            "Profitability",
            "ProfitabilityScore",
        ),
        (
            "Quant",
            "QuantPerformanceScore",
        ),
        (
            "Risk",
            "RiskScore",
        ),
    ]


    for col, (
        label,
        field,
    ) in zip(
        cols,
        metrics,
    ):

        col.metric(
            label,
            f"{row[field]:.1f}",
        )


    pillar_df = pd.DataFrame(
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
                row[
                    "GrowthScore"
                ],
                row[
                    "ProfitabilityScore"
                ],
                row[
                    "BalanceSheetScore"
                ],
                row[
                    "IntegratedValuationScore"
                ],
                row[
                    "QuantPerformanceScore"
                ],
                row[
                    "RiskScore"
                ],
            ],
        }
    )


    fig = px.bar(
        pillar_df,
        x="Pillar",
        y="Score",
        color="Score",
        text="Score",
        title=(
            f"{selected_company} Pillar Profile"
        ),
    )


    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )


    fig.update_layout(
        template="plotly_white",
        yaxis_range=[
            0,
            105,
        ],
        coloraxis_showscale=False,
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 3 — QUANT & RISK
# ============================================================

with tabs[2]:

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
        title=(
            "Historical Risk–Return Opportunity Map"
        ),
    )


    fig.update_traces(
        textposition="top center"
    )


    fig.update_layout(
        template="plotly_white",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 4 — FUNDAMENTALS
# ============================================================

with tabs[3]:

    st.dataframe(
        INTEGRATED[
            [
                "Company",
                "FundamentalScore",
                "GrowthScore",
                "ProfitabilityScore",
                "BalanceSheetScore",
                "IntegratedValuationScore",
            ]
        ]
        .sort_values(
            "FundamentalScore",
            ascending=False,
        ),
        use_container_width=True,
        hide_index=True,
    )


    trends = DATA[
        "trends"
    ]


    if not trends.empty:

        metric = st.selectbox(
            "Fundamental trend",
            trends[
                "Metric"
            ]
            .dropna()
            .unique(),
        )


        plot = trends[
            trends[
                "Metric"
            ]
            == metric
        ]


        fig = px.line(
            plot,
            x="FiscalYear",
            y="Value",
            color="Company",
            markers=True,
            title=f"{metric} Trend",
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# ============================================================
# TAB 5 — EXPECTATIONS
# ============================================================

with tabs[4]:

    fig = px.bar(
        EXPECTATIONS
        .sort_values(
            "ExpectationsScore",
            ascending=True,
        ),
        x="ExpectationsScore",
        y="Company",
        orientation="h",
        color="ExpectationsScore",
        text="ExpectationsScore",
        title=(
            "Forward Expectations Intelligence"
        ),
    )


    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )


    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 6 — ANALYST CONSENSUS
# ============================================================

with tabs[5]:

    rec = CONSENSUS[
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


    rec[
        "Recommendation"
    ] = (
        rec[
            "Recommendation"
        ]
        .str.replace(
            "Count",
            "",
            regex=False,
        )
    )


    fig = px.bar(
        rec,
        x="Company",
        y="Analysts",
        color="Recommendation",
        barmode="stack",
        text="Analysts",
        title=(
            "Bloomberg Analyst Recommendation Distribution"
        ),
    )


    fig.update_layout(
        template="plotly_white"
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


    fig = px.scatter(
        CONSENSUS,
        x="AnalystConsensusScore",
        y="TargetPriceUpside",
        size="AnalystCount",
        color="ExpectationsScore",
        text="Company",
        title=(
            "Analyst Conviction vs Target-Price Upside"
        ),
    )


    fig.update_traces(
        textposition="top center"
    )


    fig.update_layout(
        template="plotly_white",
        yaxis_tickformat=".0%",
    )


    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# TAB 7 — GLENMARK VALUATION
# ============================================================

with tabs[6]:

    valuation = DATA[
        "valuation"
    ]


    if not valuation.empty:

        fig = px.bar(
            valuation,
            x="Metric",
            y="HistoricalPercentile",
            color="HistoricalPercentile",
            text="HistoricalPercentile",
            title=(
                "Glenmark Historical Valuation Regime"
            ),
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
            yaxis_range=[
                0,
                105,
            ],
            coloraxis_showscale=False,
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# ============================================================
# TAB 8 — VULNERABILITY
# ============================================================

with tabs[7]:

    scenario = DATA[
        "scenario"
    ]


    robustness = DATA[
        "scenario_robustness"
    ]


    if not robustness.empty:

        r = robustness.iloc[0]


        st.metric(
            "Fundamental / Valuation Robustness",
            f"{r['FundamentalValuationRobustness']:.1f}/100",
        )


    if not scenario.empty:

        fig = px.bar(
            scenario,
            x="Scenario",
            y="IntegratedResearchScore",
            color="IntegratedResearchScore",
            text="IntegratedResearchScore",
            title=(
                "Glenmark Score Under "
                "Bear → Bull Scenarios"
            ),
        )


        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
        )


        fig.update_layout(
            template="plotly_white",
            yaxis_range=[
                0,
                100,
            ],
            coloraxis_showscale=False,
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    scenario_rank = DATA[
        "scenario_rank"
    ]


    if not scenario_rank.empty:

        fig = px.line(
            scenario_rank,
            x="Scenario",
            y="GlenmarkRank",
            markers=True,
            title=(
                "Glenmark Relative Rank "
                "Across Scenario Cases"
            ),
        )


        fig.update_yaxes(
            autorange="reversed",
            dtick=1,
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# ============================================================
# TAB 9 — MONTE CARLO
# ============================================================

with tabs[8]:

    conv = DATA[
        "mc_convergence"
    ]


    if not conv.empty:

        fig = px.line(
            conv,
            x="Simulations",
            y="ProbabilityRank1",
            color="Company",
            markers=True,
            title=(
                "Rank-1 Probability Convergence "
                "to 100,000 Simulations"
            ),
        )


        fig.update_layout(
            template="plotly_white",
            yaxis_tickformat=".0%",
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    rank_prob = DATA[
        "mc_rank_prob"
    ]


    if not rank_prob.empty:

        rank_cols = [
            column
            for column
            in rank_prob.columns
            if column.startswith(
                "ProbabilityRank"
            )
        ]


        matrix = (
            rank_prob
            .set_index(
                "Company"
            )[
                rank_cols
            ]
        )


        matrix.columns = [
            column.replace(
                "Probability",
                ""
            )
            for column
            in matrix.columns
        ]


        fig = px.imshow(
            matrix,
            text_auto=".1%",
            aspect="auto",
            title=(
                "Monte Carlo Probability "
                "of Each Peer Rank"
            ),
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    st.dataframe(
        DATA[
            "mc_robustness"
        ],
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TAB 10 — EXPLAINABILITY
# ============================================================

with tabs[9]:

    contributions = DATA[
        "contributions"
    ]


    if not contributions.empty:

        fig = px.bar(
            contributions,
            x="Company",
            y="ScoreContribution",
            color="Pillar",
            barmode="stack",
            title=(
                "Integrated Score "
                "Contribution Decomposition"
            ),
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    drivers = DATA[
        "drivers"
    ]


    if not drivers.empty:

        matrix = (
            drivers
            .pivot(
                index="Company",
                columns="Pillar",
                values="RelativeGap",
            )
        )


        fig = px.imshow(
            matrix,
            text_auto=".1f",
            aspect="auto",
            color_continuous_midpoint=0,
            title=(
                "Pillar Strength / Weakness "
                "vs Peer Median"
            ),
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    if not DATA[
        "explainability"
    ].empty:

        st.dataframe(
            DATA[
                "explainability"
            ],
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# TAB 11 — STOCHASTIC LAB
# ============================================================

with tabs[10]:

    model_compare = DATA[
        "model_comparison"
    ]


    st.subheader(
        "Stochastic Model Selection"
    )


    if not model_compare.empty:

        fig = px.bar(
            model_compare
            .sort_values(
                "ModelGovernanceScore"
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
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    final_bootstrap = DATA[
        "final_bootstrap"
    ]


    st.subheader(
        "Final Empirical Bootstrap "
        "Valuation Sensitivity"
    )


    if not final_bootstrap.empty:

        price_long = (
            final_bootstrap[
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
                "Implied-Price Quantiles "
                "Across P/E Mean-Reversion Assumptions"
            ),
        )


        fig.add_hline(
            y=float(
                FINAL_STOCHASTIC[
                    "CurrentPrice"
                ]
            ),
            line_dash="dash",
            annotation_text=(
                "Current Price"
            ),
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


        rank_long = (
            final_bootstrap[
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


        fig = px.bar(
            rank_long,
            x="Scenario",
            y="Probability",
            color="Outcome",
            barmode="group",
            title=(
                "Glenmark Rank Probability "
                "Across Final Valuation Calibrations"
            ),
        )


        fig.update_layout(
            template="plotly_white",
            yaxis_tickformat=".0%",
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    st.markdown(
        "### Final calibrated stochastic model"
    )


    s = FINAL_STOCHASTIC


    c1, c2, c3, c4 = st.columns(4)


    c1.metric(
        "Preferred Model",
        s[
            "PreferredModel"
        ],
    )


    c2.metric(
        "Fundamental Clipping",
        f"{s['ClippingRate']:.2%}",
    )


    c3.metric(
        "Median Implied Price",
        f"₹{s['PriceMedian']:,.0f}",
    )


    c4.metric(
        "Top-3 Probability",
        f"{s['ProbabilityTop3']:.1%}",
    )


    st.info(
        "Scenario-implied price distributions are "
        "model outputs, not objective market probabilities "
        "or investment recommendations."
    )


# ============================================================
# TAB 12 — GOVERNANCE
# ============================================================

with tabs[11]:

    st.subheader(
        "Final Model Governance"
    )


    c1, c2, c3, c4 = st.columns(4)


    c1.metric(
        "Final Governance",
        f"{UPDATED_GOVERNANCE:.1f}/100",
    )


    c2.metric(
        "Post-Simulation QA",
        f"{POST_QA_PASS_RATE:.0f}%",
    )


    c3.metric(
        "Preferred Stochastic Model",
        POST_GOV[
            "FinalStochasticModel"
        ],
    )


    c4.metric(
        "Final Clipping Rate",
        f"{POST_GOV['FinalClippingRate']:.2%}",
    )


    st.success(
        UPDATED_STATUS
    )


    phase10 = DATA[
        "phase10_governance"
    ]


    if not phase10.empty:

        p = phase10.iloc[0]


        governance_components = pd.DataFrame(
            {
                "Component": [
                    "Data Readiness",
                    "MATLAB Model Confidence",
                    "Fundamental / Valuation Robustness",
                    "Monte Carlo Ranking Robustness",
                    "Final QA",
                ],

                "Score": [
                    p[
                        "DataReadinessScore"
                    ],
                    p[
                        "MATLABModelConfidence"
                    ],
                    p[
                        "FundamentalValuationRobustness"
                    ],
                    p[
                        "MonteCarloRankingRobustness"
                    ],
                    p[
                        "FinalQAPassRate"
                    ],
                ],
            }
        )


        fig = px.bar(
            governance_components,
            x="Component",
            y="Score",
            color="Score",
            text="Score",
            title=(
                "Model-Governance Components"
            ),
        )


        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
        )


        fig.update_layout(
            template="plotly_white",
            yaxis_range=[
                0,
                105,
            ],
            coloraxis_showscale=False,
        )


        st.plotly_chart(
            fig,
            use_container_width=True,
        )


    st.markdown(
        """
        ### Final governance principles

        - 67/67 Phase-10 analytical QA checks passed.
        - 44/44 post-simulation QA checks passed.
        - 100,000 randomized-weight simulations demonstrate numerical convergence.
        - The original over-dispersed Gaussian stochastic specification was not accepted.
        - Four stochastic models were compared.
        - Empirical Bootstrap was selected under explicit governance criteria.
        - Final fundamental clipping fell below the 10% threshold.
        - P/E mean-reversion assumptions were stress-tested at 25%, 50% and 75%.
        - Company research scores remain separate from model-confidence scores.
        - Analyst consensus remains separate from PharmaQuant scoring.
        - Stochastic price distributions are scenario outputs, not forecasts.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()


st.caption(
    "PharmaQuant Research Lab | "
    "MATLAB Quantitative Engine + "
    "Python Research Intelligence | "
    f"Final Governance {UPDATED_GOVERNANCE:.1f}/100"
)