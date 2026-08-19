from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PHARMAQUANT RESEARCH LAB
# PYTHON PHASE 09
# MONTE CARLO RANKING ROBUSTNESS & EXPLAINABILITY
# ============================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]

RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT
# ============================================================

MASTER_FILE = (
    RESULTS
    / "Integrated_Quant_Fundamental_Master.csv"
)

if not MASTER_FILE.exists():

    raise FileNotFoundError(
        f"Required Phase 09 input missing: {MASTER_FILE}"
    )


MASTER = pd.read_csv(
    MASTER_FILE
)


# ============================================================
# CONFIGURATION
# ============================================================

PILLARS = [
    "GrowthScore",
    "ProfitabilityScore",
    "BalanceSheetScore",
    "IntegratedValuationScore",
    "QuantPerformanceScore",
    "RiskScore",
]


PILLAR_LABELS = {
    "GrowthScore":
        "Growth",

    "ProfitabilityScore":
        "Profitability",

    "BalanceSheetScore":
        "Balance Sheet",

    "IntegratedValuationScore":
        "Valuation",

    "QuantPerformanceScore":
        "Quant Performance",

    "RiskScore":
        "Risk",
}


BASE_WEIGHTS = {
    "GrowthScore": 0.20,
    "ProfitabilityScore": 0.20,
    "BalanceSheetScore": 0.15,
    "IntegratedValuationScore": 0.15,
    "QuantPerformanceScore": 0.20,
    "RiskScore": 0.10,
}


N_SIMULATIONS = 20000

RANDOM_SEED = 20260819


# ============================================================
# VALIDATION
# ============================================================

required_columns = {
    "Company",
    "IntegratedResearchScore",
    *PILLARS,
}


missing = (
    required_columns
    - set(
        MASTER.columns
    )
)


if missing:

    raise RuntimeError(
        "Integrated master missing required columns: "
        f"{sorted(missing)}"
    )


for column in [
    "IntegratedResearchScore",
    *PILLARS,
]:

    MASTER[column] = pd.to_numeric(
        MASTER[column],
        errors="coerce",
    )


if MASTER["Company"].duplicated().any():

    duplicates = (
        MASTER.loc[
            MASTER["Company"].duplicated(
                keep=False
            ),
            "Company",
        ]
        .tolist()
    )

    raise RuntimeError(
        "Duplicate company rows detected: "
        f"{duplicates}"
    )


COMPANIES = (
    MASTER["Company"]
    .astype(str)
    .tolist()
)


N_COMPANIES = len(
    COMPANIES
)


if N_COMPANIES < 2:

    raise RuntimeError(
        "At least two companies are required."
    )


# ============================================================
# BASE SCORE REPLICATION CHECK
#
# Recalculate Phase-04 score using exact base weights.
# ============================================================

def weighted_score_matrix(
    score_matrix: np.ndarray,
    weights: np.ndarray,
):

    valid = np.isfinite(
        score_matrix
    )

    weighted_values = (
        np.where(
            valid,
            score_matrix,
            0.0,
        )
        * weights
    )

    available_weights = (
        valid
        * weights
    )

    denominator = (
        available_weights
        .sum(
            axis=1
        )
    )

    numerator = (
        weighted_values
        .sum(
            axis=1
        )
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full(
            score_matrix.shape[0],
            np.nan,
        ),
        where=(
            denominator > 0
        ),
    )


SCORE_MATRIX = (
    MASTER[
        PILLARS
    ]
    .to_numpy(
        dtype=float
    )
)


BASE_WEIGHT_VECTOR = np.array(
    [
        BASE_WEIGHTS[pillar]
        for pillar in PILLARS
    ],
    dtype=float,
)


BASE_RECALCULATED = (
    weighted_score_matrix(
        SCORE_MATRIX,
        BASE_WEIGHT_VECTOR,
    )
)


MASTER[
    "Phase09BaseRecalculated"
] = BASE_RECALCULATED


MASTER[
    "BaseReplicationError"
] = (
    MASTER[
        "Phase09BaseRecalculated"
    ]
    -
    MASTER[
        "IntegratedResearchScore"
    ]
).abs()


max_replication_error = float(
    MASTER[
        "BaseReplicationError"
    ]
    .max()
)


BASE_REPLICATION_STATUS = (
    "PASS"
    if max_replication_error
    <= 1e-8
    else "REVIEW"
)


# ============================================================
# MONTE CARLO WEIGHTS
#
# Dirichlet distribution:
# - weights are always >= 0
# - weights always sum to 1
#
# alpha > 1 discourages pathological 100%-one-factor cases.
# alpha = 2 creates broad but sensible weight uncertainty.
# ============================================================

rng = np.random.default_rng(
    RANDOM_SEED
)


DIRICHLET_ALPHA = np.array(
    [
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
    ]
)


RANDOM_WEIGHTS = rng.dirichlet(
    DIRICHLET_ALPHA,
    size=N_SIMULATIONS,
)


# ============================================================
# MONTE CARLO SCORE ENGINE
#
# Shape:
# simulations x companies
# ============================================================

MONTE_CARLO_SCORES = np.empty(
    (
        N_SIMULATIONS,
        N_COMPANIES,
    ),
    dtype=float,
)


for simulation in range(
    N_SIMULATIONS
):

    MONTE_CARLO_SCORES[
        simulation,
        :
    ] = weighted_score_matrix(
        SCORE_MATRIX,
        RANDOM_WEIGHTS[
            simulation
        ],
    )


# ============================================================
# RANK ENGINE
#
# Rank 1 = highest score.
# Random weights make exact ties extremely unlikely,
# but ordinal stable sorting is used.
# ============================================================

MONTE_CARLO_RANKS = np.empty(
    (
        N_SIMULATIONS,
        N_COMPANIES,
    ),
    dtype=int,
)


for simulation in range(
    N_SIMULATIONS
):

    scores = (
        MONTE_CARLO_SCORES[
            simulation
        ]
    )

    order = np.argsort(
        -scores,
        kind="stable",
    )

    ranks = np.empty(
        N_COMPANIES,
        dtype=int,
    )

    ranks[
        order
    ] = np.arange(
        1,
        N_COMPANIES + 1,
    )

    MONTE_CARLO_RANKS[
        simulation
    ] = ranks


# ============================================================
# WEIGHT DISTRIBUTION OUTPUT
# ============================================================

WEIGHT_DF = pd.DataFrame(
    RANDOM_WEIGHTS,
    columns=[
        PILLAR_LABELS[
            pillar
        ]
        for pillar
        in PILLARS
    ],
)


WEIGHT_SUMMARY = (
    WEIGHT_DF
    .describe(
        percentiles=[
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
        ]
    )
    .T
    .reset_index()
    .rename(
        columns={
            "index":
                "Pillar"
        }
    )
)


WEIGHT_SUMMARY.to_csv(
    RESULTS
    / "Monte_Carlo_Weight_Distribution_Summary.csv",
    index=False,
)


# ============================================================
# COMPANY ROBUSTNESS SUMMARY
# ============================================================

summary_rows = []


for company_index, company in enumerate(
    COMPANIES
):

    scores = (
        MONTE_CARLO_SCORES[
            :,
            company_index
        ]
    )

    ranks = (
        MONTE_CARLO_RANKS[
            :,
            company_index
        ]
    )


    probability_rank_1 = (
        ranks == 1
    ).mean()

    probability_top_2 = (
        ranks <= 2
    ).mean()

    probability_bottom_2 = (
        ranks
        >= max(
            1,
            N_COMPANIES - 1
        )
    ).mean()


    summary_rows.append(
        {
            "Company":
                company,

            "BaseIntegratedScore":
                MASTER.loc[
                    MASTER[
                        "Company"
                    ]
                    == company,
                    "IntegratedResearchScore",
                ].iloc[0],

            "MeanMonteCarloScore":
                scores.mean(),

            "MedianMonteCarloScore":
                np.median(
                    scores
                ),

            "ScoreStdDev":
                scores.std(
                    ddof=1
                ),

            "ScoreP05":
                np.quantile(
                    scores,
                    0.05,
                ),

            "ScoreP95":
                np.quantile(
                    scores,
                    0.95,
                ),

            "MeanRank":
                ranks.mean(),

            "MedianRank":
                np.median(
                    ranks
                ),

            "RankStdDev":
                ranks.std(
                    ddof=1
                ),

            "BestRank":
                ranks.min(),

            "WorstRank":
                ranks.max(),

            "ProbabilityRank1":
                probability_rank_1,

            "ProbabilityTop2":
                probability_top_2,

            "ProbabilityBottom2":
                probability_bottom_2,
        }
    )


ROBUSTNESS = pd.DataFrame(
    summary_rows
)


ROBUSTNESS[
    "RankStabilityScore"
] = np.clip(
    100
    * (
        1
        -
        ROBUSTNESS[
            "RankStdDev"
        ]
        /
        max(
            1,
            N_COMPANIES - 1,
        )
    ),
    0,
    100,
)


ROBUSTNESS = (
    ROBUSTNESS
    .sort_values(
        "MeanRank"
    )
    .reset_index(
        drop=True
    )
)


ROBUSTNESS.to_csv(
    RESULTS
    / "Monte_Carlo_Ranking_Robustness.csv",
    index=False,
)


# ============================================================
# RANK PROBABILITY MATRIX
# ============================================================

rank_probability_rows = []


for company_index, company in enumerate(
    COMPANIES
):

    ranks = (
        MONTE_CARLO_RANKS[
            :,
            company_index
        ]
    )

    row = {
        "Company":
            company
    }

    for rank in range(
        1,
        N_COMPANIES + 1,
    ):

        row[
            f"ProbabilityRank{rank}"
        ] = (
            ranks == rank
        ).mean()

    rank_probability_rows.append(
        row
    )


RANK_PROBABILITIES = pd.DataFrame(
    rank_probability_rows
)


RANK_PROBABILITIES.to_csv(
    RESULTS
    / "Monte_Carlo_Rank_Probabilities.csv",
    index=False,
)


# ============================================================
# PAIRWISE WIN PROBABILITY MATRIX
#
# P(A > B) under random research weights.
# ============================================================

PAIRWISE = pd.DataFrame(
    np.nan,
    index=COMPANIES,
    columns=COMPANIES,
)


for i, company_i in enumerate(
    COMPANIES
):

    for j, company_j in enumerate(
        COMPANIES
    ):

        if i == j:

            PAIRWISE.loc[
                company_i,
                company_j,
            ] = 0.50

            continue


        probability = (
            MONTE_CARLO_SCORES[
                :,
                i
            ]
            >
            MONTE_CARLO_SCORES[
                :,
                j
            ]
        ).mean()


        PAIRWISE.loc[
            company_i,
            company_j,
        ] = probability


PAIRWISE.index.name = (
    "Company"
)


PAIRWISE.to_csv(
    RESULTS
    / "Monte_Carlo_Pairwise_Win_Probabilities.csv"
)


# ============================================================
# EXPLAINABILITY
#
# Base score contribution:
#
# pillar contribution =
# pillar score * weight
#
# Then normalize contribution so it sums to the final score.
# ============================================================

contribution_rows = []


for _, row in MASTER.iterrows():

    company = row[
        "Company"
    ]

    valid_weights = []

    for pillar in PILLARS:

        if pd.notna(
            row[pillar]
        ):

            valid_weights.append(
                BASE_WEIGHTS[
                    pillar
                ]
            )


    valid_weight_sum = sum(
        valid_weights
    )


    for pillar in PILLARS:

        value = row[
            pillar
        ]

        base_weight = (
            BASE_WEIGHTS[
                pillar
            ]
        )


        if (
            pd.isna(value)
            or valid_weight_sum == 0
        ):

            effective_weight = np.nan

            contribution = np.nan

        else:

            effective_weight = (
                base_weight
                /
                valid_weight_sum
            )

            contribution = (
                value
                * effective_weight
            )


        contribution_rows.append(
            {
                "Company":
                    company,

                "Pillar":
                    PILLAR_LABELS[
                        pillar
                    ],

                "PillarRawField":
                    pillar,

                "PillarScore":
                    value,

                "BaseWeight":
                    base_weight,

                "EffectiveWeight":
                    effective_weight,

                "ScoreContribution":
                    contribution,
            }
        )


CONTRIBUTIONS = pd.DataFrame(
    contribution_rows
)


CONTRIBUTIONS.to_csv(
    RESULTS
    / "Integrated_Score_Pillar_Contributions.csv",
    index=False,
)


# ============================================================
# RELATIVE ADVANTAGE / DISADVANTAGE
#
# Compare each company pillar with peer median.
# ============================================================

peer_medians = (
    MASTER[
        PILLARS
    ]
    .median(
        axis=0,
        skipna=True,
    )
)


driver_rows = []


for _, row in MASTER.iterrows():

    company = row[
        "Company"
    ]


    for pillar in PILLARS:

        score = row[
            pillar
        ]

        median = (
            peer_medians[
                pillar
            ]
        )


        if (
            pd.isna(score)
            or pd.isna(median)
        ):

            relative_gap = np.nan

        else:

            relative_gap = (
                score
                - median
            )


        driver_rows.append(
            {
                "Company":
                    company,

                "Pillar":
                    PILLAR_LABELS[
                        pillar
                    ],

                "PillarScore":
                    score,

                "PeerMedian":
                    median,

                "RelativeGap":
                    relative_gap,
            }
        )


DRIVERS = pd.DataFrame(
    driver_rows
)


DRIVERS[
    "DriverType"
] = np.select(
    [
        DRIVERS[
            "RelativeGap"
        ]
        >= 15,

        DRIVERS[
            "RelativeGap"
        ]
        <= -15,
    ],
    [
        "MAJOR STRENGTH",
        "MAJOR WEAKNESS",
    ],
    default="NEUTRAL / MODERATE",
)


DRIVERS.to_csv(
    RESULTS
    / "Integrated_Ranking_Driver_Analysis.csv",
    index=False,
)


# ============================================================
# AUTOMATIC EXPLANATION TABLE
# ============================================================

explanation_rows = []


for company in COMPANIES:

    subset = (
        DRIVERS[
            DRIVERS[
                "Company"
            ]
            == company
        ]
        .dropna(
            subset=[
                "RelativeGap"
            ]
        )
    )


    strongest = (
        subset
        .sort_values(
            "RelativeGap",
            ascending=False,
        )
        .iloc[0]
    )


    weakest = (
        subset
        .sort_values(
            "RelativeGap",
            ascending=True,
        )
        .iloc[0]
    )


    robustness_row = (
        ROBUSTNESS[
            ROBUSTNESS[
                "Company"
            ]
            == company
        ]
        .iloc[0]
    )


    explanation_rows.append(
        {
            "Company":
                company,

            "StrongestPillar":
                strongest[
                    "Pillar"
                ],

            "StrongestRelativeGap":
                strongest[
                    "RelativeGap"
                ],

            "WeakestPillar":
                weakest[
                    "Pillar"
                ],

            "WeakestRelativeGap":
                weakest[
                    "RelativeGap"
                ],

            "ProbabilityRank1":
                robustness_row[
                    "ProbabilityRank1"
                ],

            "ProbabilityTop2":
                robustness_row[
                    "ProbabilityTop2"
                ],

            "MeanRank":
                robustness_row[
                    "MeanRank"
                ],

            "RankStabilityScore":
                robustness_row[
                    "RankStabilityScore"
                ],
        }
    )


EXPLANATIONS = pd.DataFrame(
    explanation_rows
)


EXPLANATIONS.to_csv(
    RESULTS
    / "Integrated_Ranking_Explainability_Summary.csv",
    index=False,
)


# ============================================================
# GLENMARK PAIRWISE SUMMARY
# ============================================================

if "Glenmark" in COMPANIES:

    GLENMARK_PAIRWISE = pd.DataFrame(
        {
            "Opponent":
                [
                    company
                    for company
                    in COMPANIES
                    if company
                    != "Glenmark"
                ],

            "ProbabilityGlenmarkOutranks":
                [
                    PAIRWISE.loc[
                        "Glenmark",
                        company,
                    ]
                    for company
                    in COMPANIES
                    if company
                    != "Glenmark"
                ],
        }
    )


    GLENMARK_PAIRWISE.to_csv(
        RESULTS
        / "Glenmark_Monte_Carlo_Pairwise_Probabilities.csv",
        index=False,
    )

else:

    GLENMARK_PAIRWISE = pd.DataFrame()


# ============================================================
# SYSTEM-LEVEL ROBUSTNESS
# ============================================================

base_ranking = (
    MASTER
    .sort_values(
        "IntegratedResearchScore",
        ascending=False,
    )[
        "Company"
    ]
    .tolist()
)


rank_1_counts = (
    MONTE_CARLO_RANKS
    == 1
).sum(
    axis=0
)


most_frequent_leader_index = int(
    np.argmax(
        rank_1_counts
    )
)


most_frequent_leader = (
    COMPANIES[
        most_frequent_leader_index
    ]
)


most_frequent_leader_probability = (
    rank_1_counts[
        most_frequent_leader_index
    ]
    /
    N_SIMULATIONS
)


mean_rank_std = float(
    ROBUSTNESS[
        "RankStdDev"
    ]
    .mean()
)


SYSTEM_ROBUSTNESS_SCORE = np.clip(
    100
    * (
        1
        -
        mean_rank_std
        /
        max(
            1,
            N_COMPANIES - 1,
        )
    ),
    0,
    100,
)


SYSTEM_SUMMARY = pd.DataFrame(
    [
        {
            "Simulations":
                N_SIMULATIONS,

            "RandomSeed":
                RANDOM_SEED,

            "WeightDistribution":
                "Dirichlet(alpha=2 for each pillar)",

            "BaseReplicationStatus":
                BASE_REPLICATION_STATUS,

            "MaximumBaseReplicationError":
                max_replication_error,

            "BaseRank1Company":
                base_ranking[0],

            "MostFrequentMonteCarloLeader":
                most_frequent_leader,

            "LeaderProbability":
                most_frequent_leader_probability,

            "MeanCompanyRankStdDev":
                mean_rank_std,

            "MonteCarloRankingRobustnessScore":
                SYSTEM_ROBUSTNESS_SCORE,
        }
    ]
)


SYSTEM_SUMMARY.to_csv(
    RESULTS
    / "Monte_Carlo_Ranking_System_Summary.csv",
    index=False,
)


# ============================================================
# P31 — RANK PROBABILITY HEATMAP
# ============================================================

rank_cols = [
    f"ProbabilityRank{rank}"
    for rank
    in range(
        1,
        N_COMPANIES + 1
    )
]


heatmap = (
    RANK_PROBABILITIES
    .set_index(
        "Company"
    )[
        rank_cols
    ]
)


heatmap.columns = [
    f"Rank {rank}"
    for rank
    in range(
        1,
        N_COMPANIES + 1
    )
]


fig = px.imshow(
    heatmap,
    text_auto=".1%",
    aspect="auto",
    title=(
        "Monte Carlo Probability of Each Peer Rank"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Outcome Rank",
    yaxis_title="",
    coloraxis_colorbar_title="Probability",
)


fig.write_html(
    FIGURES
    / "P31_Monte_Carlo_Rank_Probability_Heatmap.html"
)


# ============================================================
# P32 — TOP-2 / RANK-1 PROBABILITY
# ============================================================

prob_plot = (
    ROBUSTNESS[
        [
            "Company",
            "ProbabilityRank1",
            "ProbabilityTop2",
        ]
    ]
    .melt(
        id_vars="Company",
        var_name="ProbabilityType",
        value_name="Probability",
    )
)


prob_plot[
    "ProbabilityType"
] = (
    prob_plot[
        "ProbabilityType"
    ]
    .replace(
        {
            "ProbabilityRank1":
                "Rank #1",

            "ProbabilityTop2":
                "Top 2",
        }
    )
)


fig = px.bar(
    prob_plot,
    x="Company",
    y="Probability",
    color="ProbabilityType",
    barmode="group",
    text="Probability",
    title=(
        "Monte Carlo Leadership Probability"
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
    legend_title="",
)


fig.write_html(
    FIGURES
    / "P32_Monte_Carlo_Leadership_Probabilities.html"
)


# ============================================================
# P33 — SCORE DISTRIBUTION
# ============================================================

score_long_blocks = []


for index, company in enumerate(
    COMPANIES
):

    block = pd.DataFrame(
        {
            "Company":
                company,

            "Score":
                MONTE_CARLO_SCORES[
                    :,
                    index
                ],
        }
    )

    score_long_blocks.append(
        block
    )


SCORE_LONG = pd.concat(
    score_long_blocks,
    ignore_index=True,
)


fig = px.violin(
    SCORE_LONG,
    x="Company",
    y="Score",
    color="Company",
    box=True,
    points=False,
    title=(
        "Integrated Score Distribution "
        "Across Random Research Weights"
    ),
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Integrated Research Score",
    showlegend=False,
)


fig.write_html(
    FIGURES
    / "P33_Monte_Carlo_Score_Distributions.html"
)


# ============================================================
# P34 — PAIRWISE WIN PROBABILITY
# ============================================================

fig = px.imshow(
    PAIRWISE.astype(
        float
    ),
    text_auto=".1%",
    aspect="auto",
    title=(
        "Pairwise Probability of Outranking a Peer"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Opponent",
    yaxis_title="Company",
    coloraxis_colorbar_title="Win Probability",
)


fig.write_html(
    FIGURES
    / "P34_Pairwise_Ranking_Probability.html"
)


# ============================================================
# P35 — BASE SCORE CONTRIBUTION
# ============================================================

fig = px.bar(
    CONTRIBUTIONS,
    x="Company",
    y="ScoreContribution",
    color="Pillar",
    barmode="stack",
    title=(
        "Explainability: Contribution of Each Pillar "
        "to Integrated Research Score"
    ),
)


fig.update_layout(
    template="plotly_white",
    yaxis_title="Score Contribution",
    legend_title="Pillar",
)


fig.write_html(
    FIGURES
    / "P35_Integrated_Score_Contribution_Decomposition.html"
)


# ============================================================
# P36 — RELATIVE DRIVER HEATMAP
# ============================================================

driver_matrix = (
    DRIVERS
    .pivot(
        index="Company",
        columns="Pillar",
        values="RelativeGap",
    )
)


fig = px.imshow(
    driver_matrix,
    text_auto=".1f",
    aspect="auto",
    color_continuous_midpoint=0,
    title=(
        "Explainability: Pillar Strength / Weakness "
        "vs Peer Median"
    ),
)


fig.update_layout(
    template="plotly_white",
    xaxis_title="Research Pillar",
    yaxis_title="",
    coloraxis_colorbar_title="Score vs Median",
)


fig.write_html(
    FIGURES
    / "P36_Ranking_Driver_Explainability_Heatmap.html"
)


# ============================================================
# CONSOLE OUTPUT
# ============================================================

print("=" * 82)
print(" PHARMAQUANT RESEARCH LAB")
print(" PYTHON PHASE 09 - MONTE CARLO RANKING ROBUSTNESS")
print("=" * 82)


print("\nBASE SCORE REPLICATION\n")


print(
    MASTER[
        [
            "Company",
            "IntegratedResearchScore",
            "Phase09BaseRecalculated",
            "BaseReplicationError",
        ]
    ]
    .to_string(
        index=False
    )
)


print(
    f"\nReplication status: "
    f"{BASE_REPLICATION_STATUS}"
)


print(
    f"Maximum replication error: "
    f"{max_replication_error:.12f}"
)


print(
    "\n"
    + "=" * 82
)


print(
    " MONTE CARLO RANKING ROBUSTNESS"
)


print(
    "=" * 82
)


display_columns = [
    "Company",
    "MeanMonteCarloScore",
    "ScoreStdDev",
    "MeanRank",
    "RankStdDev",
    "BestRank",
    "WorstRank",
    "ProbabilityRank1",
    "ProbabilityTop2",
    "RankStabilityScore",
]


print(
    ROBUSTNESS[
        display_columns
    ]
    .to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 82
)


print(
    " INTEGRATED RANKING EXPLAINABILITY"
)


print(
    "=" * 82
)


print(
    EXPLANATIONS
    .sort_values(
        "MeanRank"
    )
    .to_string(
        index=False
    )
)


if not GLENMARK_PAIRWISE.empty:

    print(
        "\n"
        + "=" * 82
    )

    print(
        " GLENMARK PAIRWISE RANKING PROBABILITIES"
    )

    print(
        "=" * 82
    )


    print(
        GLENMARK_PAIRWISE
        .sort_values(
            "ProbabilityGlenmarkOutranks",
            ascending=False,
        )
        .to_string(
            index=False
        )
    )


print(
    "\n"
    + "=" * 82
)


print(
    " PHASE 09 COMPLETE"
)


print(
    "=" * 82
)


print(
    f"Monte Carlo simulations:             "
    f"{N_SIMULATIONS:,}"
)


print(
    f"Most frequent ranking leader:        "
    f"{most_frequent_leader}"
)


print(
    f"Probability leader ranks #1:         "
    f"{most_frequent_leader_probability:.1%}"
)


print(
    f"System ranking robustness:           "
    f"{SYSTEM_ROBUSTNESS_SCORE:.1f}/100"
)


print(
    f"Base score replication:              "
    f"{BASE_REPLICATION_STATUS}"
)


print("\nOutputs saved:")


for output in [
    "Monte_Carlo_Weight_Distribution_Summary.csv",
    "Monte_Carlo_Ranking_Robustness.csv",
    "Monte_Carlo_Rank_Probabilities.csv",
    "Monte_Carlo_Pairwise_Win_Probabilities.csv",
    "Integrated_Score_Pillar_Contributions.csv",
    "Integrated_Ranking_Driver_Analysis.csv",
    "Integrated_Ranking_Explainability_Summary.csv",
    "Glenmark_Monte_Carlo_Pairwise_Probabilities.csv",
    "Monte_Carlo_Ranking_System_Summary.csv",
]:

    print(
        f"  results/{output}"
    )


print("\nInteractive figures:")


for figure in [
    "P31_Monte_Carlo_Rank_Probability_Heatmap.html",
    "P32_Monte_Carlo_Leadership_Probabilities.html",
    "P33_Monte_Carlo_Score_Distributions.html",
    "P34_Pairwise_Ranking_Probability.html",
    "P35_Integrated_Score_Contribution_Decomposition.html",
    "P36_Ranking_Driver_Explainability_Heatmap.html",
]:

    print(
        f"  {figure}"
    )


print("\nNEXT:")

print(
    "Final analytical QA / model-governance synthesis "
    "and dashboard integration."
)