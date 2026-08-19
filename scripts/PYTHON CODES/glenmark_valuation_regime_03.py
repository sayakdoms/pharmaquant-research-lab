from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 03
# GLENMARK VALUATION REGIME & RERATING ANALYTICS
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# FILES
# ============================================================

VALUATION_FILE = (
    PROCESSED
    / "glenmark_valuation_history.csv"
)

VALUATION_LONG_FILE = (
    PROCESSED
    / "glenmark_valuation_history_long.csv"
)

SURPRISE_FILE = (
    PROCESSED
    / "glenmark_earnings_surprises_clean.csv"
)

FUNDAMENTAL_FILE = (
    RESULTS
    / "Python_Peer_Fundamental_KPI_Scorecard.csv"
)


# ============================================================
# VALIDATION
# ============================================================

required_files = [
    VALUATION_FILE,
    VALUATION_LONG_FILE,
    SURPRISE_FILE,
]

for file in required_files:

    if not file.exists():

        raise FileNotFoundError(
            f"Required Phase-01 output missing: {file}"
        )


valuation = pd.read_csv(
    VALUATION_FILE
)

valuation_long = pd.read_csv(
    VALUATION_LONG_FILE
)

surprises = pd.read_csv(
    SURPRISE_FILE
)


valuation["Date"] = pd.to_datetime(
    valuation["Date"],
    errors="coerce",
)

valuation_long["Date"] = pd.to_datetime(
    valuation_long["Date"],
    errors="coerce",
)


if "Ann Date" in surprises.columns:

    surprises["Ann Date"] = pd.to_datetime(
        surprises["Ann Date"],
        errors="coerce",
    )


valuation = (
    valuation
    .dropna(
        subset=["Date"]
    )
    .sort_values("Date")
    .reset_index(drop=True)
)


valuation_long = (
    valuation_long
    .dropna(
        subset=["Date"]
    )
    .sort_values("Date")
    .reset_index(drop=True)
)


# ============================================================
# DETECT VALUATION METRICS DYNAMICALLY
# ============================================================

NON_METRIC_COLUMNS = {
    "Company",
    "Date",
    "Price",
}


metric_columns = [

    column

    for column in valuation.columns

    if column
    not in NON_METRIC_COLUMNS
]


if not metric_columns:

    raise RuntimeError(
        "No historical valuation metrics detected."
    )


print("=" * 72)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 03 - GLENMARK VALUATION REGIME")
print("=" * 72)

print("\nHistorical valuation metrics detected:")

for metric in metric_columns:
    print(f"  {metric}")


# ============================================================
# METRIC FRIENDLY NAMES
# ============================================================

def friendly_metric_name(metric: str) -> str:

    x = metric.upper()

    if "PE_RATIO" in x:
        return "P/E"

    if (
        "EBITDA" in x
        and "EV" in x
    ):
        return "EV / EBITDA"

    if (
        "SALES" in x
        and "EV" in x
    ):
        return "EV / Sales"

    if (
        "BOOK" in x
        or "PB" in x
    ):
        return "Price / Book"

    return metric.replace(
        "_",
        " ",
    )


FRIENDLY = {
    metric:
        friendly_metric_name(metric)

    for metric
    in metric_columns
}


# ============================================================
# ROBUST Z-SCORE / PERCENTILES
# ============================================================

def standard_zscore(
    series: pd.Series,
) -> pd.Series:

    x = pd.to_numeric(
        series,
        errors="coerce",
    )

    mean = x.mean()
    std = x.std(ddof=1)

    if (
        not np.isfinite(std)
        or std == 0
    ):
        return pd.Series(
            np.nan,
            index=x.index,
        )

    return (
        x - mean
    ) / std



def robust_zscore(
    series: pd.Series,
) -> pd.Series:

    x = pd.to_numeric(
        series,
        errors="coerce",
    )

    median = x.median()

    mad = (
        x - median
    ).abs().median()

    if (
        not np.isfinite(mad)
        or mad == 0
    ):
        return pd.Series(
            np.nan,
            index=x.index,
        )

    return (
        0.6745
        * (x - median)
        / mad
    )



def percentile_rank(
    series: pd.Series,
) -> pd.Series:

    return (
        pd.to_numeric(
            series,
            errors="coerce",
        )
        .rank(
            pct=True,
            method="average",
        )
        * 100
    )


# ============================================================
# BUILD VALUATION ANALYTICS
# ============================================================

analytics = valuation.copy()


for metric in metric_columns:

    analytics[metric] = pd.to_numeric(
        analytics[metric],
        errors="coerce",
    )

    analytics[
        f"{metric}_ZScore"
    ] = standard_zscore(
        analytics[metric]
    )

    analytics[
        f"{metric}_RobustZ"
    ] = robust_zscore(
        analytics[metric]
    )

    analytics[
        f"{metric}_Percentile"
    ] = percentile_rank(
        analytics[metric]
    )


analytics.to_csv(
    RESULTS
    / "Glenmark_Valuation_Regime_History.csv",
    index=False,
)


# ============================================================
# LATEST VALUATION SNAPSHOT
# ============================================================

snapshot_rows = []


for metric in metric_columns:

    valid = analytics[
        analytics[metric].notna()
    ]

    if valid.empty:
        continue

    latest = valid.iloc[-1]

    current = float(
        latest[metric]
    )

    historical_mean = float(
        valid[metric].mean()
    )

    historical_median = float(
        valid[metric].median()
    )

    historical_min = float(
        valid[metric].min()
    )

    historical_max = float(
        valid[metric].max()
    )

    percentile = float(
        latest[
            f"{metric}_Percentile"
        ]
    )

    zscore = float(
        latest[
            f"{metric}_ZScore"
        ]
    )

    robust_z = float(
        latest[
            f"{metric}_RobustZ"
        ]
    )

    premium_to_mean = (
        current
        / historical_mean
        - 1
        if historical_mean != 0
        else np.nan
    )

    if percentile >= 80:

        regime = "EXPENSIVE"

    elif percentile >= 60:

        regime = "ABOVE NORMAL"

    elif percentile >= 40:

        regime = "NORMAL"

    elif percentile >= 20:

        regime = "BELOW NORMAL"

    else:

        regime = "CHEAP"

    snapshot_rows.append(
        {
            "Metric":
                FRIENDLY[metric],

            "RawField":
                metric,

            "LatestDate":
                latest["Date"],

            "CurrentMultiple":
                current,

            "HistoricalMean":
                historical_mean,

            "HistoricalMedian":
                historical_median,

            "HistoricalMinimum":
                historical_min,

            "HistoricalMaximum":
                historical_max,

            "HistoricalPercentile":
                percentile,

            "ZScore":
                zscore,

            "RobustZScore":
                robust_z,

            "PremiumDiscountToMean":
                premium_to_mean,

            "ValuationRegime":
                regime,
        }
    )


SNAPSHOT = pd.DataFrame(
    snapshot_rows
)


SNAPSHOT.to_csv(
    RESULTS
    / "Glenmark_Current_Valuation_Regime.csv",
    index=False,
)


# ============================================================
# COMPOSITE VALUATION REGIME
#
# Lower percentile = cheaper relative to own history.
# We therefore convert historical percentile into an
# attractiveness score.
# ============================================================

if not SNAPSHOT.empty:

    SNAPSHOT[
        "HistoricalAttractivenessScore"
    ] = (
        100
        - SNAPSHOT[
            "HistoricalPercentile"
        ]
    )

    composite_attractiveness = (
        SNAPSHOT[
            "HistoricalAttractivenessScore"
        ]
        .mean()
    )

    composite_percentile = (
        SNAPSHOT[
            "HistoricalPercentile"
        ]
        .mean()
    )

else:

    composite_attractiveness = np.nan
    composite_percentile = np.nan


if composite_percentile >= 80:

    overall_regime = (
        "HISTORICALLY EXPENSIVE"
    )

elif composite_percentile >= 60:

    overall_regime = (
        "ABOVE HISTORICAL NORMAL"
    )

elif composite_percentile >= 40:

    overall_regime = (
        "NEAR HISTORICAL NORMAL"
    )

elif composite_percentile >= 20:

    overall_regime = (
        "BELOW HISTORICAL NORMAL"
    )

else:

    overall_regime = (
        "HISTORICALLY CHEAP"
    )


COMPOSITE = pd.DataFrame(
    [
        {
            "Company":
                "Glenmark",

            "MeanHistoricalPercentile":
                composite_percentile,

            "HistoricalValuationAttractiveness":
                composite_attractiveness,

            "OverallValuationRegime":
                overall_regime,

            "MetricsUsed":
                len(SNAPSHOT),
        }
    ]
)


COMPOSITE.to_csv(
    RESULTS
    / "Glenmark_Composite_Valuation_Regime.csv",
    index=False,
)


# ============================================================
# PRICE RERATING ANALYTICS
# ============================================================

price = pd.to_numeric(
    analytics["Price"],
    errors="coerce",
)


valid_price = analytics[
    price.notna()
].copy()


if len(valid_price) >= 2:

    first_price = float(
        valid_price[
            "Price"
        ].iloc[0]
    )

    latest_price = float(
        valid_price[
            "Price"
        ].iloc[-1]
    )

    price_change = (
        latest_price
        / first_price
        - 1
    )

else:

    first_price = np.nan
    latest_price = np.nan
    price_change = np.nan


rerating_rows = []


for metric in metric_columns:

    valid = analytics[
        analytics[metric].notna()
    ]

    if len(valid) < 2:
        continue

    start_multiple = float(
        valid[metric].iloc[0]
    )

    current_multiple = float(
        valid[metric].iloc[-1]
    )

    multiple_change = (
        current_multiple
        / start_multiple
        - 1
        if start_multiple != 0
        else np.nan
    )

    rerating_rows.append(
        {
            "Metric":
                FRIENDLY[metric],

            "StartMultiple":
                start_multiple,

            "CurrentMultiple":
                current_multiple,

            "MultipleChange":
                multiple_change,

            "PriceChange":
                price_change,
        }
    )


RERATING = pd.DataFrame(
    rerating_rows
)


RERATING.to_csv(
    RESULTS
    / "Glenmark_Rerating_Summary.csv",
    index=False,
)


# ============================================================
# FUNDAMENTAL BACKDROP
#
# Pull Glenmark FY26/FY27 metrics from Phase 02.
# ============================================================

fundamental_context = {}


if FUNDAMENTAL_FILE.exists():

    kpi = pd.read_csv(
        FUNDAMENTAL_FILE
    )

    glenmark = kpi[
        kpi["Company"]
        == "Glenmark"
    ]

    if not glenmark.empty:

        row = glenmark.iloc[0]

        for column in [
            "Revenue_CAGR_FY22_26",
            "Revenue_Growth_FY27E",
            "EBITDA_Margin_FY26",
            "EBITDA_Margin_FY27E",
            "EPS_Growth_FY27E",
            "RND_Intensity_FY26",
            "Net_Debt_to_EBITDA",
            "FundamentalScore",
        ]:

            if column in row.index:

                fundamental_context[
                    column
                ] = row[column]


FUNDAMENTAL_CONTEXT = pd.DataFrame(
    [
        {
            "Company":
                "Glenmark",

            **fundamental_context,
        }
    ]
)


FUNDAMENTAL_CONTEXT.to_csv(
    RESULTS
    / "Glenmark_Valuation_Fundamental_Context.csv",
    index=False,
)


# ============================================================
# EARNINGS SURPRISE ANALYTICS
# ============================================================

SURPRISE_SUMMARY = pd.DataFrame()


if not surprises.empty:

    realized = surprises.copy()

    if (
        "ObservationType"
        in realized.columns
    ):

        realized = realized[
            realized[
                "ObservationType"
            ]
            == "Realized"
        ]

    if "%Surp" in realized.columns:

        surprise_pct = pd.to_numeric(
            realized["%Surp"],
            errors="coerce",
        )

        valid_surprises = surprise_pct.dropna()

        if not valid_surprises.empty:

            beats = (
                valid_surprises > 0
            ).sum()

            misses = (
                valid_surprises < 0
            ).sum()

            neutral = (
                valid_surprises == 0
            ).sum()

            SURPRISE_SUMMARY = pd.DataFrame(
                [
                    {
                        "HistoricalEvents":
                            len(
                                valid_surprises
                            ),

                        "PositiveSurprises":
                            int(beats),

                        "NegativeSurprises":
                            int(misses),

                        "Neutral":
                            int(neutral),

                        "BeatRate":
                            beats
                            / len(
                                valid_surprises
                            ),

                        "MeanSurprisePct":
                            valid_surprises.mean(),

                        "MedianSurprisePct":
                            valid_surprises.median(),

                        "BestSurprisePct":
                            valid_surprises.max(),

                        "WorstSurprisePct":
                            valid_surprises.min(),
                    }
                ]
            )


if not SURPRISE_SUMMARY.empty:

    SURPRISE_SUMMARY.to_csv(
        RESULTS
        / "Glenmark_Earnings_Surprise_Summary.csv",
        index=False,
    )


# ============================================================
# FIGURE P07 — PRICE + VALUATION MULTIPLES
# ============================================================

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[
        0.45,
        0.55,
    ],
)


fig.add_trace(
    go.Scatter(
        x=analytics["Date"],
        y=analytics["Price"],
        name="Glenmark Price",
        mode="lines",
        line=dict(
            width=2.4
        ),
    ),
    row=1,
    col=1,
)


for metric in metric_columns:

    fig.add_trace(
        go.Scatter(
            x=analytics["Date"],
            y=analytics[metric],
            name=FRIENDLY[metric],
            mode="lines",
        ),
        row=2,
        col=1,
    )


fig.update_layout(
    template="plotly_white",
    height=800,
    title=(
        "Glenmark Price & Historical Valuation Regimes"
    ),
    hovermode="x unified",
)


fig.update_yaxes(
    title_text="Share Price",
    row=1,
    col=1,
)


fig.update_yaxes(
    title_text="Valuation Multiple",
    row=2,
    col=1,
)


# ============================================================
# SAVE HELPER
# ============================================================

def save_figure(
    fig,
    stem: str,
):

    html_path = (
        FIGURES
        / f"{stem}.html"
    )

    png_path = (
        FIGURES
        / f"{stem}.png"
    )

    fig.write_html(
        html_path,
        include_plotlyjs="cdn",
    )

    try:

        fig.write_image(
            png_path,
            scale=2,
        )

    except Exception as exc:

        warnings.warn(
            f"PNG export failed for "
            f"{stem}: {exc}"
        )


save_figure(
    fig,
    "P07_Glenmark_Valuation_Regimes",
)


# ============================================================
# FIGURE P08 — HISTORICAL PERCENTILE DASHBOARD
# ============================================================

percentile_plot = SNAPSHOT.copy()


if not percentile_plot.empty:

    fig = px.bar(
        percentile_plot,
        x="Metric",
        y="HistoricalPercentile",
        color="HistoricalPercentile",
        text="HistoricalPercentile",
        range_y=[
            0,
            100,
        ],
        title=(
            "Glenmark Current Valuation "
            "| Historical Percentile"
        ),
    )

    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )

    fig.add_hline(
        y=80,
        line_dash="dash",
        annotation_text="Historically Expensive",
    )

    fig.add_hline(
        y=20,
        line_dash="dot",
        annotation_text="Historically Cheap",
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_title=(
            "Historical Percentile"
        ),
    )

    save_figure(
        fig,
        "P08_Valuation_Historical_Percentiles",
    )


# ============================================================
# FIGURE P09 — VALUATION Z-SCORES
# ============================================================

z_rows = []


for metric in metric_columns:

    valid = analytics[
        analytics[
            f"{metric}_ZScore"
        ].notna()
    ]

    for _, row in valid.iterrows():

        z_rows.append(
            {
                "Date":
                    row["Date"],

                "Metric":
                    FRIENDLY[metric],

                "ZScore":
                    row[
                        f"{metric}_ZScore"
                    ],
            }
        )


Z_HISTORY = pd.DataFrame(
    z_rows
)


if not Z_HISTORY.empty:

    fig = px.line(
        Z_HISTORY,
        x="Date",
        y="ZScore",
        color="Metric",
        title=(
            "Glenmark Historical "
            "Valuation Z-Scores"
        ),
    )

    fig.add_hline(
        y=2,
        line_dash="dash",
    )

    fig.add_hline(
        y=0,
        line_dash="dot",
    )

    fig.add_hline(
        y=-2,
        line_dash="dash",
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_title="Z-Score",
        hovermode="x unified",
    )

    save_figure(
        fig,
        "P09_Valuation_ZScore_History",
    )


# ============================================================
# FIGURE P10 — PRICE + EARNINGS SURPRISES
# ============================================================

if (
    not surprises.empty
    and "Ann Date"
    in surprises.columns
):

    event_data = surprises.copy()

    event_data = event_data[
        event_data[
            "Ann Date"
        ].notna()
    ]


    fig = go.Figure()


    fig.add_trace(
        go.Scatter(
            x=analytics["Date"],
            y=analytics["Price"],
            mode="lines",
            name="Glenmark Price",
        )
    )


    if "%Surp" in event_data.columns:

        event_data[
            "SurpriseNumeric"
        ] = pd.to_numeric(
            event_data["%Surp"],
            errors="coerce",
        )


        # Map nearest valuation-history price
        prices_for_events = []


        for date in event_data[
            "Ann Date"
        ]:

            distances = (
                analytics["Date"]
                - date
            ).abs()

            if distances.empty:

                prices_for_events.append(
                    np.nan
                )

            else:

                nearest_index = (
                    distances.idxmin()
                )

                prices_for_events.append(
                    analytics.loc[
                        nearest_index,
                        "Price",
                    ]
                )


        event_data[
            "EventPrice"
        ] = prices_for_events


        beats = event_data[
            event_data[
                "SurpriseNumeric"
            ] > 0
        ]


        misses = event_data[
            event_data[
                "SurpriseNumeric"
            ] < 0
        ]


        fig.add_trace(
            go.Scatter(
                x=beats["Ann Date"],
                y=beats["EventPrice"],
                mode="markers",
                name="EPS Beat",
                marker=dict(
                    symbol="triangle-up",
                    size=11,
                ),
                customdata=(
                    beats[
                        "SurpriseNumeric"
                    ]
                ),
                hovertemplate=(
                    "Date=%{x}"
                    "<br>Price=%{y:.2f}"
                    "<br>Surprise=%{customdata:.2f}%"
                    "<extra></extra>"
                ),
            )
        )


        fig.add_trace(
            go.Scatter(
                x=misses["Ann Date"],
                y=misses["EventPrice"],
                mode="markers",
                name="EPS Miss",
                marker=dict(
                    symbol="triangle-down",
                    size=11,
                ),
                customdata=(
                    misses[
                        "SurpriseNumeric"
                    ]
                ),
                hovertemplate=(
                    "Date=%{x}"
                    "<br>Price=%{y:.2f}"
                    "<br>Surprise=%{customdata:.2f}%"
                    "<extra></extra>"
                ),
            )
        )


    fig.update_layout(
        template="plotly_white",
        title=(
            "Glenmark Price with "
            "Earnings Surprise Events"
        ),
        xaxis_title="Date",
        yaxis_title="Share Price",
        hovermode="x unified",
    )


    save_figure(
        fig,
        "P10_Price_Earnings_Surprise_Timeline",
    )


# ============================================================
# FIGURE P11 — CURRENT vs HISTORICAL AVERAGE
# ============================================================

if not SNAPSHOT.empty:

    compare = SNAPSHOT[
        [
            "Metric",
            "CurrentMultiple",
            "HistoricalMean",
        ]
    ].melt(
        id_vars="Metric",
        var_name="Measure",
        value_name="Multiple",
    )


    fig = px.bar(
        compare,
        x="Metric",
        y="Multiple",
        color="Measure",
        barmode="group",
        title=(
            "Current Glenmark Valuation "
            "vs 5-Year Historical Average"
        ),
    )


    fig.update_layout(
        template="plotly_white",
        yaxis_title="Valuation Multiple",
    )


    save_figure(
        fig,
        "P11_Current_vs_Historical_Valuation",
    )


# ============================================================
# FINAL CONSOLE OUTPUT
# ============================================================

print("\n" + "=" * 72)
print(" CURRENT GLENMARK VALUATION REGIME")
print("=" * 72)

if not SNAPSHOT.empty:

    print(
        SNAPSHOT[
            [
                "Metric",
                "CurrentMultiple",
                "HistoricalMean",
                "HistoricalPercentile",
                "ZScore",
                "PremiumDiscountToMean",
                "ValuationRegime",
            ]
        ].to_string(
            index=False
        )
    )


print("\n" + "=" * 72)
print(" COMPOSITE VALUATION REGIME")
print("=" * 72)

print(
    COMPOSITE.to_string(
        index=False
    )
)


if not RERATING.empty:

    print("\n" + "=" * 72)
    print(" FIVE-YEAR RERATING SUMMARY")
    print("=" * 72)

    print(
        RERATING.to_string(
            index=False
        )
    )


if not SURPRISE_SUMMARY.empty:

    print("\n" + "=" * 72)
    print(" EARNINGS SURPRISE SUMMARY")
    print("=" * 72)

    print(
        SURPRISE_SUMMARY.to_string(
            index=False
        )
    )


print("\n" + "=" * 72)
print(" PHASE 03 COMPLETE")
print("=" * 72)

print(
    f"Valuation metrics analyzed: "
    f"{len(SNAPSHOT)}"
)

print(
    f"Composite historical percentile: "
    f"{composite_percentile:.1f}"
)

print(
    f"Historical valuation attractiveness: "
    f"{composite_attractiveness:.1f} / 100"
)

print(
    f"Overall regime: "
    f"{overall_regime}"
)

print("\nOutputs saved:")

print(
    "results/"
    "Glenmark_Current_Valuation_Regime.csv"
)

print(
    "results/"
    "Glenmark_Composite_Valuation_Regime.csv"
)

print(
    "results/"
    "Glenmark_Rerating_Summary.csv"
)

print(
    "results/"
    "Glenmark_Earnings_Surprise_Summary.csv"
)

print("\nInteractive + static figures:")

for number, name in [
    (
        "P07",
        "Glenmark Valuation Regimes",
    ),
    (
        "P08",
        "Historical Percentiles",
    ),
    (
        "P09",
        "Valuation Z-Scores",
    ),
    (
        "P10",
        "Earnings Surprise Timeline",
    ),
    (
        "P11",
        "Current vs Historical Valuation",
    ),
]:

    print(
        f"{number} - {name}"
    )


print("\nNEXT:")
print(
    "Python Phase 04 - "
    "MATLAB Quant + Python Fundamental Integration"
)