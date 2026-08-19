from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 05C
# CONSENSUS VISUALIZATION EXTENSION
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

CONSENSUS_FILE = (
    PROCESSED
    / "peer_consensus_snapshot_clean.csv"
)

INTEGRATED_FILE = (
    RESULTS
    / "Integrated_Quant_Fundamental_Master.csv"
)

EXPECTATIONS_FILE = (
    RESULTS
    / "Consensus_Expectations_Intelligence.csv"
)


for file in [
    CONSENSUS_FILE,
    INTEGRATED_FILE,
    EXPECTATIONS_FILE,
]:
    if not file.exists():
        raise FileNotFoundError(
            f"Required Phase 05C input missing: {file}"
        )


CONSENSUS = pd.read_csv(CONSENSUS_FILE)
INTEGRATED = pd.read_csv(INTEGRATED_FILE)
EXPECTATIONS = pd.read_csv(EXPECTATIONS_FILE)


# ============================================================
# VALIDATION
# ============================================================

required_consensus = {
    "Company",
    "BuyCount",
    "HoldCount",
    "SellCount",
    "AnalystCount",
    "TargetPriceUpside",
    "AnalystConsensusScore",
}

missing = required_consensus - set(CONSENSUS.columns)

if missing:
    raise RuntimeError(
        "Consensus snapshot missing columns: "
        f"{sorted(missing)}"
    )


required_integrated = {
    "Company",
    "IntegratedResearchScore",
}

missing = required_integrated - set(INTEGRATED.columns)

if missing:
    raise RuntimeError(
        "Integrated research file missing columns: "
        f"{sorted(missing)}"
    )


required_expectations = {
    "Company",
    "ExpectationsScore",
}

missing = required_expectations - set(EXPECTATIONS.columns)

if missing:
    raise RuntimeError(
        "Expectations file missing columns: "
        f"{sorted(missing)}"
    )


# ============================================================
# NUMERIC CLEANING
# ============================================================

numeric_consensus = [
    "BuyCount",
    "HoldCount",
    "SellCount",
    "AnalystCount",
    "TargetPriceUpside",
    "AnalystConsensusScore",
]

for column in numeric_consensus:
    CONSENSUS[column] = pd.to_numeric(
        CONSENSUS[column],
        errors="coerce",
    )


INTEGRATED["IntegratedResearchScore"] = pd.to_numeric(
    INTEGRATED["IntegratedResearchScore"],
    errors="coerce",
)


EXPECTATIONS["ExpectationsScore"] = pd.to_numeric(
    EXPECTATIONS["ExpectationsScore"],
    errors="coerce",
)


# ============================================================
# MASTER CONSENSUS VISUAL DATASET
# ============================================================

MASTER = (
    CONSENSUS
    .merge(
        INTEGRATED[
            [
                "Company",
                "IntegratedResearchScore",
            ]
        ],
        on="Company",
        how="left",
    )
    .merge(
        EXPECTATIONS[
            [
                "Company",
                "ExpectationsScore",
            ]
        ],
        on="Company",
        how="left",
    )
)


MASTER.to_csv(
    RESULTS
    / "Consensus_Visualization_Master.csv",
    index=False,
)


# ============================================================
# P23 — BUY / HOLD / SELL DISTRIBUTION
# ============================================================

recommendation_long = MASTER[
    [
        "Company",
        "BuyCount",
        "HoldCount",
        "SellCount",
    ]
].melt(
    id_vars="Company",
    var_name="Recommendation",
    value_name="AnalystCount",
)


recommendation_long["Recommendation"] = (
    recommendation_long["Recommendation"]
    .str.replace(
        "Count",
        "",
        regex=False,
    )
)


fig = px.bar(
    recommendation_long,
    x="Company",
    y="AnalystCount",
    color="Recommendation",
    barmode="stack",
    text="AnalystCount",
    title=(
        "Bloomberg Analyst Recommendation Distribution"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="",
    yaxis_title="Number of Analysts",
    legend_title="Recommendation",
)


fig.write_html(
    FIGURES
    / "P23_Buy_Hold_Sell_Distribution.html"
)


# ============================================================
# P24 — ANALYST CONSENSUS vs INTEGRATED RESEARCH
# ============================================================

fig = px.scatter(
    MASTER,
    x="IntegratedResearchScore",
    y="AnalystConsensusScore",
    size="AnalystCount",
    color="TargetPriceUpside",
    text="Company",
    hover_name="Company",
    hover_data={
        "IntegratedResearchScore": ":.1f",
        "AnalystConsensusScore": ":.1f",
        "TargetPriceUpside": ":.1%",
        "AnalystCount": True,
    },
    title=(
        "Analyst Consensus vs PharmaQuant Integrated Research"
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
    xaxis_title="Integrated Research Score / 100",
    yaxis_title="Analyst Consensus Score / 100",
)


fig.write_html(
    FIGURES
    / "P24_Analyst_Consensus_vs_Integrated_Research.html"
)


# ============================================================
# P25 — TARGET UPSIDE vs FORWARD EXPECTATIONS
# ============================================================

fig = px.scatter(
    MASTER,
    x="ExpectationsScore",
    y="TargetPriceUpside",
    size="AnalystCount",
    color="AnalystConsensusScore",
    text="Company",
    hover_name="Company",
    hover_data={
        "ExpectationsScore": ":.1f",
        "TargetPriceUpside": ":.1%",
        "AnalystConsensusScore": ":.1f",
        "AnalystCount": True,
    },
    title=(
        "Consensus Target Upside vs Forward Expectations"
    ),
)


fig.update_traces(
    textposition="top center"
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Forward Expectations Score / 100",
    yaxis_title="Consensus Target-Price Upside",
    yaxis_tickformat=".0%",
)


fig.write_html(
    FIGURES
    / "P25_Target_Upside_vs_Expectations.html"
)


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("=" * 76)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 05C - CONSENSUS VISUALIZATION EXTENSION")
print("=" * 76)


display = MASTER[
    [
        "Company",
        "BuyCount",
        "HoldCount",
        "SellCount",
        "AnalystCount",
        "AnalystConsensusScore",
        "TargetPriceUpside",
        "IntegratedResearchScore",
        "ExpectationsScore",
    ]
].copy()


print("\nCONSENSUS VISUALIZATION MASTER\n")

print(
    display.to_string(
        index=False
    )
)


print("\n" + "=" * 76)
print(" PHASE 05C COMPLETE")
print("=" * 76)


print(
    f"Companies visualized: {len(MASTER)}"
)


print("\nInteractive figures created:")

print(
    "P23_Buy_Hold_Sell_Distribution.html"
)

print(
    "P24_Analyst_Consensus_vs_Integrated_Research.html"
)

print(
    "P25_Target_Upside_vs_Expectations.html"
)


print("\nOutput saved:")

print(
    "results/"
    "Consensus_Visualization_Master.csv"
)


print("\nNEXT:")

print(
    "Python Phase 06 - "
    "Interactive Plotly Research Dashboard"
)